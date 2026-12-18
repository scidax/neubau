"""Recipes that grow trained networks: wider and deeper step by step, and larger ones from smaller trained ones.

The node transformations (:mod:`neubau.transformations`) change one node at a time. These
recipes apply them to the layers of a network's stack, the encoder and causal encoder layers
among its top-level nodes, in place:

- :func:`widen_network` gives every layer's feed-forward layers more hidden units, its attention
  more heads, or both, keeping the network's function exactly;
- :func:`deepen_network` inserts new layers after given ones, which start at zero output and
  keep the function of a pre-norm network exactly, or start as copies of the layers before them;
- :func:`grow` runs a list of such steps and calls a repair, the caller's own training, after
  each, recording what every step changed and how far it moved the outputs;
- :func:`merge_networks` builds from several trained networks of one structure, such as branches
  trained from one base on different data, a network whose layers' feed-forward layers are
  mixtures of the branches' ones, with the mean of their other weights.

A step replaces parameters, so an optimiser made before it holds parameters the network no
longer has: a repair makes its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import torch

from neubau.network import Network
from neubau.node_types.base_node import Node
from neubau.node_types.transformer_blocks import EncoderLayer
from neubau.transformations import (
    _check_head_growth,
    _expert_copies,
    _mixture_of_copies,
    _own_feed_forward_layer,
    add_attention_heads,
    insert_node,
    output_drift,
    replace_ffn_node,
    replace_node,
    widen_feed_forward,
    zero_output_layer,
)
from neubau.utils import deepcopy_network


@dataclass(frozen=True, slots=True)
class GrowthRecord:
    """What one growth step did to a network.

    ``step`` describes the step, ``layers`` names the keys of the layers it changed or inserted,
    and ``parameters`` gives the network's parameter count before and after it. ``exact`` is
    True when the step kept the network's function, up to rounding, in evaluation mode, and
    ``drift``, when :func:`grow` had inputs to measure it on, is the largest change of an
    output (see :func:`~neubau.transformations.output_drift`), otherwise None.
    """

    step: str
    layers: tuple[str, ...]
    parameters: tuple[int, int]
    exact: bool
    drift: float | None = None


def stack_layers(network: Network) -> list[str]:
    """Return the keys of the encoder and causal encoder layers among ``network``'s top-level nodes, in the order the network runs them."""

    if network.execution_order is None:
        raise ValueError(f"Network '{network.name}' has no execution order. Link nodes before growing it.")
    return [key for key in network.execution_order if isinstance(network.nodes[key], EncoderLayer)]


def widen_network(
    network: Network,
    *,
    d_ff: int | None = None,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    init_std: float | None = None,
    generator: torch.Generator | None = None,
) -> GrowthRecord:
    """Widen every layer of ``network``'s stack in place: to ``d_ff`` hidden units, ``num_heads`` attention heads, or both.

    The feed-forward layers widen with :func:`~neubau.transformations.widen_feed_forward`, whose
    new hidden units start with zero output weights, and the attention with
    :func:`~neubau.transformations.add_attention_heads`, with ``num_kv_heads`` key and value heads,
    whose new heads start with zero columns of the output projection; so the network keeps its
    function exactly. ``init_std`` and ``generator`` are those functions'. A feed-forward node that
    several layers share, such as the expert pool of a population model, widens once and stays
    shared (:func:`~neubau.transformations.replace_ffn_node`). Heads go into encoder and causal
    encoder layers only, so a stack of other layers, such as a population model's, is refused
    before anything changes.
    """

    if d_ff is None and num_heads is None:
        raise ValueError("widen_network needs d_ff, num_heads or both")
    before = _parameter_count(network)
    layers = stack_layers(network)
    if not layers:
        raise ValueError(f"Network '{network.name}' has no encoder layers to widen")
    if num_heads is not None:
        for key in layers:
            _check_head_growth(network.nodes[key], num_heads, num_kv_heads)
    changed = set(_widen_feed_forward_layers(network, layers, d_ff, init_std, generator)) if d_ff is not None else set()
    if num_heads is not None:
        for key in layers:
            layer = cast(EncoderLayer, network.nodes[key])
            grown = add_attention_heads(
                layer, num_heads=num_heads, num_kv_heads=num_kv_heads, init_std=init_std, generator=generator
            )
            replace_node(network, key, grown.node)
            changed.add(key)
    sizes = ", ".join(
        f"{name}={value}"
        for name, value in (("d_ff", d_ff), ("num_heads", num_heads), ("num_kv_heads", num_kv_heads))
        if value is not None
    )
    return GrowthRecord(
        f"widen_network({sizes})",
        tuple(key for key in layers if key in changed),
        (before, _parameter_count(network)),
        True,
    )


def _widen_feed_forward_layers(
    network: Network,
    layers: list[str],
    d_ff: int,
    init_std: float | None,
    generator: torch.Generator | None,
) -> list[str]:
    """Give the feed-forward layers of ``layers`` ``d_ff`` hidden units; return the keys of the layers that changed."""

    # Plan before changing anything: once a shared node is replaced, its layers hold the new one
    plan: list[tuple[str, Node]] = []
    for key in layers:
        layer = cast(EncoderLayer, network.nodes[key])
        pool = layer.ffn_node
        holders = [other for other in layers if cast(EncoderLayer, network.nodes[other]).ffn_node is pool]
        if pool is None or len(holders) == 1:
            plan.append((key, layer))
        elif all(node is not pool for _, node in plan):
            plan.append(("", pool))
    changed: list[str] = []
    for key, node in plan:
        widened = widen_feed_forward(node, d_ff=d_ff, init_std=init_std, generator=generator).node
        if key:
            replace_node(network, key, widened)
            changed.append(key)
        else:
            changed.extend(replace_ffn_node(network, node, widened))
    return changed


def deepen_network(
    network: Network, *, after: Sequence[str] | None = None, init: Literal["zero", "copy"] = "zero"
) -> GrowthRecord:
    """Insert a new layer after each layer of ``network``'s stack that ``after`` names, in place.

    ``after`` lists layer keys of the stack (see :func:`stack_layers`); None takes every layer,
    which doubles the depth. Each new layer, named and keyed ``f"{key}_grown"`` (with a number
    added if that is taken), comes right after its layer:

    - ``init="zero"``: a layer from :func:`~neubau.transformations.zero_output_layer`, whose
      residual branches start at zero output. A pre-norm network keeps its function exactly; a
      post-norm one changes it, since the new layer still normalises its input.
    - ``init="copy"``: a copy of the layer before it, weights included, which then applies its
      function twice: not exact, but the new layer starts from what the trained one learnt. A
      layer with an ``ffn_node`` shares that node with its copy, as copies of nodes do.
    """

    if init not in ("zero", "copy"):
        raise ValueError(f"init must be 'zero' or 'copy', got {init!r}")
    layers = stack_layers(network)
    chosen = list(layers) if after is None else [str(key) for key in after]
    unknown = sorted(set(chosen) - set(layers))
    if unknown:
        raise ValueError(f"Network '{network.name}' has no stack layers {unknown}; its layers are {layers}")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"after names a layer more than once: {chosen}")
    before = _parameter_count(network)
    exact = True
    inserted: list[str] = []
    for key in [key for key in layers if key in chosen]:
        template = cast(EncoderLayer, network.nodes[key])
        new_key = _free_key(network, f"{key}_grown")
        if init == "zero":
            transformation = zero_output_layer(template, name=new_key)
            layer: Node = transformation.node
            exact = exact and transformation.exact
        else:
            layer = template.clone()
            layer.name = new_key
            exact = False
        insert_node(network, new_key, layer, after=key)
        inserted.append(new_key)
    return GrowthRecord(f"deepen_network(init={init!r})", tuple(inserted), (before, _parameter_count(network)), exact)


def grow(
    network: Network,
    steps: Sequence[Callable[[Network], GrowthRecord]],
    *,
    repair: Callable[[Network, GrowthRecord], None] | None = None,
    inputs: dict[str, Any] | None = None,
) -> list[GrowthRecord]:
    """Grow ``network`` in place by each of ``steps`` in turn, with ``repair`` after each; return their records.

    A step is a function that grows a network in place and returns its
    :class:`GrowthRecord`, such as ``functools.partial(widen_network, d_ff=256)`` or
    ``functools.partial(deepen_network, init="zero")``. With ``inputs``, keyword inputs of the
    network, each record's ``drift`` is how far the step moved the outputs on them, measured in
    evaluation mode on a copy of the network from before the step. ``repair(network, record)``,
    typically a short training run with an optimiser of its own, follows each step, after the
    drift is measured.
    """

    records: list[GrowthRecord] = []
    for step in steps:
        before = deepcopy_network(network) if inputs is not None else None
        record = step(network)
        if not isinstance(record, GrowthRecord):
            raise ValueError(f"A growth step must return a GrowthRecord, got {type(record).__name__}")
        if before is not None:
            record = replace(record, drift=output_drift(before, network, **cast(dict[str, Any], inputs)))
        records.append(record)
        if repair is not None:
            repair(network, record)
    return records


def merge_networks(
    networks: Sequence[Network],
    *,
    top_k: int = 2,
    capacity_factor: float = 0.0,
    name: str | None = None,
) -> Network:
    """Return a network whose layers' feed-forward layers are mixtures of those of ``networks``.

    ``networks`` are two or more trained networks of one structure: the same nodes under the
    same keys, with parameters of the same names and shapes, such as branches trained from one
    base on different data. The result has their structure and, for every parameter outside
    the stack layers' feed-forward layers, the mean of theirs. Each layer of the stack (see
    :func:`stack_layers`), which must have feed-forward layers of its own, gets a
    :class:`~neubau.node_types.moe.SparseTopKMoELayerNode` as its ``ffn_node``, named
    ``f"{layer}_moe"``, whose expert ``i`` holds the feed-forward weights of ``networks[i]``,
    with a new router choosing ``top_k`` of them, as in
    :func:`~neubau.transformations.dense_to_moe`. The result is named ``name``, by default after
    the first network, and is in its training mode.

    Merging equal networks keeps their function exactly, without a capacity limit; otherwise the
    mean weights and the untrained router move the outputs, and a repair by training follows,
    in which the router learns which branch's experts serve which tokens.
    """

    # Validate inputs
    networks = list(networks)
    if len(networks) < 2 or not all(isinstance(network, Network) for network in networks):
        raise ValueError("merge_networks needs two or more Networks")
    first = networks[0]
    shapes = _parameter_shapes(first)
    for network in networks[1:]:
        if list(network.nodes) != list(first.nodes) or _parameter_shapes(network) != shapes:
            raise ValueError(
                f"merge_networks needs networks of one structure, but '{network.name}' differs from '{first.name}' "
                "in its nodes or parameters"
            )
    layers = stack_layers(first)
    if not layers:
        raise ValueError(f"Network '{first.name}' has no encoder layers to merge")
    for key in layers:
        _own_feed_forward_layer(first.nodes[key], "merge_networks")
    if top_k > len(networks):
        raise ValueError(f"top_k={top_k} is larger than the {len(networks)} networks, which give one expert each")

    # The mean of every parameter
    merged = deepcopy_network(first)
    if name is not None:
        merged.name = name
    parameters = [dict(network.named_parameters()) for network in networks]
    with torch.no_grad():
        for parameter_name, parameter in merged.named_parameters():
            parameter.copy_(torch.stack([found[parameter_name].detach() for found in parameters]).mean(dim=0))

    # Mixtures of the networks' feed-forward layers
    for key in layers:
        sources = [cast(EncoderLayer, network.nodes[key]) for network in networks]
        experts: list[Node] = []
        for index, source in enumerate(sources):
            experts.extend(
                _expert_copies(
                    source.ffn,
                    source,
                    name=f"{source.name}_moe",
                    indices=[index],
                    dropout_p=source.ffn_dropout_p,
                    activation=source.activation,
                    noise_std=0.0,
                    generator=None,
                )
            )
        mixture = _mixture_of_copies(
            sources[0].ffn, name=f"{sources[0].name}_moe", top_k=top_k, capacity_factor=capacity_factor, experts=experts
        )
        layer = cast(EncoderLayer, cast(EncoderLayer, merged.nodes[key]).clone())
        layer.ffn_node = mixture
        layer._build_model()
        replace_node(merged, key, layer)
    return merged


def _parameter_count(network: Network) -> int:
    return sum(int(parameter.numel()) for parameter in network.parameters())


def _parameter_shapes(network: Network) -> list[tuple[str, tuple[int, ...]]]:
    return [(parameter_name, tuple(parameter.shape)) for parameter_name, parameter in network.named_parameters()]


def _free_key(network: Network, key: str) -> str:
    """Return ``key``, or ``key`` with the lowest number added that no node of ``network`` has as key or name."""

    taken = set(network.nodes) | {node.name for node in network.nodes.values()}
    candidate, number = key, 1
    while candidate in taken:
        candidate, number = f"{key}_{number}", number + 1
    return candidate


__all__ = [
    "GrowthRecord",
    "deepen_network",
    "grow",
    "merge_networks",
    "stack_layers",
    "widen_network",
]
