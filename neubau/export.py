"""Export of networks with ``torch.export``, so that they run where PyTorch runs, without NEUBAU.

:func:`export_network` traces a network, quantised or not, into a ``torch.export.ExportedProgram``:
a graph of PyTorch operators that holds the network's weights, which ``torch.export.save`` writes
to one file and ``torch.export.load`` reads back in a process that has PyTorch but not NEUBAU.
The program is also what PyTorch's ahead-of-time compilation (AOTInductor) and ExecuTorch take.
It takes inputs of the example's shapes, or of any batch size and sequence length.
"""

from __future__ import annotations

import inspect
import keyword
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.export import Dim
from torch.nn.attention import SDPBackend, sdpa_kernel

from neubau.constants import WILDCARD_DIM
from neubau.generation import _any_length_network, _sequence_length
from neubau.network import Network
from neubau.node_types.embeddings import PositionalEncodingNode
from neubau.node_types.io import InputNode
from neubau.node_types.moe import SparseTopKMoELayerNode
from neubau.node_types.population import SparseTopKEncoderPopulationLayerNode
from neubau.utils import keeping_training_modes, validate_flag, walk_child_nodes

# The oldest PyTorch whose torch.export takes a sequence length of any size through the
# layers' attention: older releases cannot prove a guard on the merged attention masks.
ANY_LENGTH_MIN_TORCH = (2, 13)


def export_network(
    network: Network,
    inputs: Mapping[str, Tensor],
    path: str | Path | None = None,
    *,
    any_batch: bool = False,
    any_length: bool = False,
) -> torch.export.ExportedProgram:
    """Return ``network`` exported by ``torch.export`` for inputs shaped like ``inputs``, and save it to ``path`` if given.

    ``inputs`` maps the network's input names to example tensors, as the network takes them;
    a name the network has no input of raises ``ValueError``.
    The program holds the network's computation in evaluation mode as a graph of PyTorch
    operators, with its weights, quantised ones included as their integers and scales, so it
    runs where PyTorch runs, without NEUBAU: ``torch.export.load(path).module()(**inputs)``
    returns the network's outputs by name. ``path``, by convention ending in ``.pt2``, is
    written with ``torch.export.save``.

    By default the program takes inputs of the shapes of ``inputs`` only. With ``any_batch``
    it takes any number of sequences: the first dimension of every input with one more
    dimension than its input node's schema may have any size from 1. With ``any_length`` it
    takes sequences of any length from 1 to the network's own, the length its inputs were
    built for (``max_seq_len`` for the factories' networks), as a network does that runs with
    a key-value cache: both dimensions of a causal mask, and the sequence dimension of every
    other input of that length, may then have any size in that range, and ``inputs`` may be
    shorter. That needs a network with causal layers, whose input gives the length; where its
    inputs take any length already, as those of the open models' builders such as
    :func:`~neubau.factories.build_llama_lm` do, its positional encodings give it. The
    example must then have at least 2 sequences, or positions, as ``torch.export`` fixes the
    sizes of 1 it traces with, and the input names must be Python identifiers other than
    keywords, such as ``from``. ``any_length`` needs PyTorch 2.13 or newer, and a composite
    node an inner network whose inputs take any length, as for a key-value cache: the inner
    inputs of one that :meth:`~neubau.network.Network.lock` made in a network of fixed length
    have that length, so ``any_length`` refuses it. A program that takes several shapes checks
    its inputs' shapes when called and raises for one outside them.

    The program holds no key-value cache, so each call computes whole sequences. Mixtures of
    experts need ``dispatch="fixed"`` (``network.set_run_settings(dispatch="fixed")``), the
    dispatch that compiles into one graph: the others read how many tokens each expert gets
    on the host. Population layers that route whole sequences
    (:class:`~neubau.node_types.population.SparseTopKEncoderPopulationLayerNode`), which pick
    each expert's sequences on the host, are refused. The training modes of the network's
    modules, its nodes' included, are restored afterwards. Attention is traced through
    PyTorch's math kernel, chosen with ``torch.nn.attention.sdpa_kernel``, whose choice holds in
    every thread while the export runs: attention computed meanwhile in other threads runs
    through that kernel too. Call the network in no other thread while it exports, as
    ``torch.export`` swaps its modules' calls for the trace's while it traces.
    """

    # Validate inputs
    if not isinstance(network, Network):
        raise ValueError(f"network must be a Network, got {type(network).__name__}")
    if not isinstance(inputs, Mapping) or not all(
        isinstance(name, str) and isinstance(value, Tensor) for name, value in inputs.items()
    ):
        raise ValueError("inputs must map the network's input names to tensors")
    any_batch = validate_flag("any_batch", any_batch)
    any_length = validate_flag("any_length", any_length)
    # The dispatch each mixture runs with in this network, whatever value it holds now
    if network._run_settings_plan is None:
        network._plan_run_settings()
    dispatched = sorted(
        {
            node.name
            for node, name, value in network._run_settings_plan or []
            if isinstance(node, SparseTopKMoELayerNode)
            and name == "dispatch"
            and (node._own_run_setting(name) if value is None else value) != "fixed"
        }
    )
    if dispatched:
        raise ValueError(
            f"export_network needs mixtures with dispatch='fixed', which compiles into one graph, but {dispatched} "
            "dispatch otherwise: network.set_run_settings(dispatch='fixed')"
        )
    # Population layers that route whole sequences pick each expert's sequences on the host
    sequence_routed = sorted(
        visit.node.name
        for visit in walk_child_nodes(network.nodes.values())
        if type(visit.node) is SparseTopKEncoderPopulationLayerNode
    )
    if sequence_routed:
        raise ValueError(
            f"export_network cannot export population layers that route whole sequences, {sequence_routed}, "
            "which pick each expert's sequences on the host"
        )
    length = _sequence_length(network) if any_length else None
    wildcard_sequences = length == WILDCARD_DIM
    if wildcard_sequences:
        # Inputs of any length already, as the open models' builders make them: as long as the
        # positional encodings reach
        length = min(
            (
                visit.node.max_len
                for visit in walk_child_nodes(network.nodes.values())
                if isinstance(visit.node, PositionalEncodingNode)
            ),
            default=None,
        )
    if any_length and length is None:
        raise ValueError(
            f"export_network with any_length needs a network with causal layers, whose input or positional "
            f"encoding gives the length of its sequences; network '{network.name}' has none that does"
        )
    named = any_batch or any_length
    # The program's forward takes the inputs as named parameters
    if named and not all(name.isidentifier() and not keyword.iskeyword(name) for name in inputs):
        raise ValueError(
            f"export_network with any_batch or any_length needs input names that are Python identifiers and "
            f"no keywords, got {sorted(inputs)}"
        )
    # The network would ignore an input it does not have, and the program take it
    input_names = {node.name for node in network.nodes.values() if isinstance(node, InputNode)}
    unknown = sorted(set(inputs) - input_names)
    if unknown:
        raise ValueError(f"Network '{network.name}' has no inputs {unknown}; its inputs are {sorted(input_names)}")

    # Trace the network in evaluation mode, through a copy with inputs of any length if asked. A
    # slice of a longer tensor would have torch.export guard against the length it was cut from
    inputs = {name: value.contiguous() for name, value in inputs.items()}
    traced = _any_length_network(network) if any_length else network
    shapes = (
        _dynamic_shapes(
            network, traced, inputs, any_batch=any_batch, length=length, wildcard_sequences=wildcard_sequences
        )
        if named
        else None
    )
    single = sorted(
        f"{name}.shape[{dim}]"
        for name, dims in (shapes or {}).items()
        for dim in dims or {}
        if inputs[name].shape[dim] < 2
    )
    if single:
        raise ValueError(
            f"export_network needs example inputs with at least 2 sequences and positions where the program "
            f"takes any number, since torch.export fixes the sizes of 1 it traces with; {single} are 1"
        )
    if any_length and _torch_release() < ANY_LENGTH_MIN_TORCH:
        raise ValueError(
            f"export_network with any_length needs PyTorch {'.'.join(map(str, ANY_LENGTH_MIN_TORCH))} or newer, "
            f"whose torch.export takes sequences of any length through attention; this is PyTorch "
            f"{torch.__version__}"
        )
    with keeping_training_modes(network):
        # The copy shares the network's modules, so this puts it in evaluation mode too
        network.eval()
        # Trace attention through PyTorch's math kernel. The program keeps
        # scaled_dot_product_attention and picks its kernel when it runs; tracing through the
        # memory-efficient kernel, which CUDA may pick for masked attention, pads the mask to a
        # multiple of 8 positions, and torch.export cannot prove the guard that adds for every length
        with sdpa_kernel(SDPBackend.MATH):
            if not named:
                program = torch.export.export(network, args=(), kwargs=dict(inputs), strict=False)
            else:
                program = torch.export.export(
                    _NamedInputs(traced, list(inputs)),
                    args=(),
                    kwargs=dict(inputs),
                    dynamic_shapes=shapes,
                    strict=False,
                )
    if path is not None:
        torch.export.save(program, Path(path))
    return program


def _torch_release() -> tuple[int, int]:
    """Return the major and minor release of the installed PyTorch, such as ``(2, 13)``, whatever its suffix."""

    match = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    if match is None:
        raise ValueError(f"Cannot read the release of PyTorch {torch.__version__!r}, expected 'MAJOR.MINOR...'")
    return int(match.group(1)), int(match.group(2))


def _dynamic_shapes(
    network: Network,
    traced: Network,
    inputs: Mapping[str, Tensor],
    *,
    any_batch: bool,
    length: int | None,
    wildcard_sequences: bool = False,
) -> dict[str, dict[int, Any] | None]:
    """Return the ``dynamic_shapes`` of ``torch.export`` for ``inputs``: which of their dimensions take any size.

    The batch dimension, the first of an input with one more dimension than its node's schema,
    with ``any_batch``; with a ``length``, the dimensions that ``traced``, the network with inputs
    of any length, has wildcards in where ``network`` has sizes, or where ``network`` has
    wildcards too with ``wildcard_sequences``, for a network whose inputs take any length.
    """

    batch = Dim("batch", min=1) if any_batch else None
    sequence = None if length is None else Dim("length", min=1, max=length)
    own = {node.name: node for node in network.nodes.values() if isinstance(node, InputNode)}
    wide = {node.name: node for node in traced.nodes.values() if isinstance(node, InputNode)}
    shapes: dict[str, dict[int, Any] | None] = {}
    for name, value in inputs.items():
        offset = 1 if value.ndim == len(own[name].schema) + 1 else 0
        dims: dict[int, Any] = {}
        if offset and batch is not None:
            dims[0] = batch
        if sequence is not None:
            for index, (size, any_size) in enumerate(zip(own[name].schema, wide[name].schema, strict=True)):
                if size != any_size or (size == WILDCARD_DIM and wildcard_sequences):
                    dims[index + offset] = sequence
        shapes[name] = dims or None
    return shapes


class _NamedInputs(torch.nn.Module):
    """Call a network through a ``forward`` that names its inputs.

    ``torch.export`` cannot match dynamic shapes to the inputs of a ``forward`` that takes only
    ``**kwargs``, as :meth:`Network.forward` does: in PyTorch 2.13 it fails once it has traced.
    """

    def __init__(self, network: Network, names: list[str]) -> None:
        """Hold ``network`` and give the module a ``forward`` that takes the inputs ``names``, in that order."""

        super().__init__()
        self.network = network
        signature = inspect.Signature(
            [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names]
        )

        def forward(*args: Any, **kwargs: Any) -> Any:
            """Call the network with the inputs bound to their names, by position or keyword."""

            return self.network(**signature.bind(*args, **kwargs).arguments)

        setattr(forward, "__signature__", signature)
        setattr(self, "forward", forward)


__all__ = ["export_network"]
