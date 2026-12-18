"""Export of networks with ``torch.export``, so that they run where PyTorch runs, without NEUBAU.

:func:`export_network` traces a network, quantised or not, into a ``torch.export.ExportedProgram``:
a graph of PyTorch operators that holds the network's weights, which ``torch.export.save`` writes
to one file and ``torch.export.load`` reads back in a process that has PyTorch but not NEUBAU.
The program is also what PyTorch's ahead-of-time compilation (AOTInductor) and ExecuTorch take.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor

from neubau.network import Network
from neubau.node_types.moe import SparseTopKMoELayerNode
from neubau.utils import walk_child_nodes


def export_network(
    network: Network, inputs: Mapping[str, Tensor], path: str | Path | None = None
) -> torch.export.ExportedProgram:
    """Return ``network`` exported by ``torch.export`` for inputs shaped like ``inputs``, and save it to ``path`` if given.

    ``inputs`` maps the network's input names to example tensors, as the network takes them.
    The program holds the network's computation in evaluation mode as a graph of PyTorch
    operators, with its weights, quantised ones included as their integers and scales, so it
    runs where PyTorch runs, without NEUBAU: ``torch.export.load(path).module()(**inputs)``
    returns the network's outputs by name. ``path``, by convention ending in ``.pt2``, is
    written with ``torch.export.save``.

    The program takes inputs of the shapes of ``inputs`` only: NEUBAU's input checks read sizes
    as Python integers, which fixes them at the example's, so shorter sequences are padded, as
    the pad mask allows. It holds no key-value cache, so each call computes whole sequences.
    Mixtures of experts need ``dispatch="fixed"`` (``network.set_run_settings(dispatch="fixed")``),
    the dispatch that compiles into one graph: the others read how many tokens each expert gets
    on the host. The modes of the network's modules are restored afterwards.
    """

    # Validate inputs
    if not isinstance(network, Network):
        raise ValueError(f"network must be a Network, got {type(network).__name__}")
    if not isinstance(inputs, Mapping) or not all(
        isinstance(name, str) and isinstance(value, Tensor) for name, value in inputs.items()
    ):
        raise ValueError("inputs must map the network's input names to tensors")
    dispatched = sorted(
        {
            visit.node.name
            for visit in walk_child_nodes(network.nodes.values())
            if isinstance(visit.node, SparseTopKMoELayerNode) and visit.node.dispatch != "fixed"
        }
    )
    if dispatched:
        raise ValueError(
            f"export_network needs mixtures with dispatch='fixed', which compiles into one graph, but {dispatched} "
            "dispatch otherwise: network.set_run_settings(dispatch='fixed')"
        )

    # Trace the network in evaluation mode
    modes = {module: module.training for module in network.modules()}
    try:
        network.eval()
        program = torch.export.export(network, args=(), kwargs=dict(inputs), strict=False)
    finally:
        for module, training in modes.items():
            module.training = training
    if path is not None:
        torch.export.save(program, Path(path))
    return program


__all__ = ["export_network"]
