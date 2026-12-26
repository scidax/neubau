"""Recipes that grow trained networks: wider and deeper step by step, and larger ones from smaller trained ones.

The node transformations (:mod:`neubau.transformations`) change one node at a time. These
recipes apply them to the layers of a network's stack, the encoder and causal encoder layers
among its top-level nodes, in place:

- :func:`widen_network` gives every layer's feed-forward layers more hidden units, its attention
  more heads, or both, keeping the network's function exactly;
- :func:`widen_residual` widens the residual stream, ``d_model``, by a whole factor, keeping the
  network's function exactly too;
- :func:`deepen_network` inserts new layers after given ones, which start at zero output and
  keep the function of a pre-norm network exactly, or start as copies of the layers before them;
- :func:`grow` runs a list of such steps and calls a repair, the caller's own training, after
  each, recording what every step changed and how far it moved the outputs;
- :func:`merge_networks` builds from several trained networks of one structure, such as branches
  trained from one base on different data, a network whose layers' feed-forward layers are
  mixtures of the branches' ones, with the mean of their other weights.

A step replaces parameters, so an optimiser made before it holds parameters the network no
longer has: a repair makes its own. :func:`widen_network`, :func:`widen_residual`,
:func:`deepen_network` and :func:`merge_networks` refuse sharded networks (see
:func:`~neubau.distributed.shard_network`), whose nodes must not change: grow before sharding.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import torch
from torch import Tensor

from neubau.network import Network
from neubau.node_types.base_node import Node
from neubau.node_types.dense import FullyConnectedNode
from neubau.node_types.embeddings import EmbeddingNode, PositionalEncodingNode, TiedTokenProjectionNode
from neubau.node_types.io import InputNode, OutputNode
from neubau.node_types.moe import FFNExpertNode, MoELayerNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types.transformer_blocks import CausalEncoderLayer, EncoderLayer, FeedForwardBlock
from neubau.node_types.vision import LayerNormNode, RMSNormNode
from neubau.quantization import QuantizedLinear
from neubau.transformations import (
    NodeT,
    _adopt_settings,
    _check_head_growth,
    _expert_copies,
    _feed_forward_layers,
    _generator_device,
    _incoming,
    _keep_state,
    _mixture_like,
    _place_like,
    _rebuild_model,
    _refuse_quantized,
    _refuse_sharded,
    _replace_nodes,
    _validate_capacity_factor,
    _validate_count,
    _validate_non_negative,
    _mixture_of_copies,
    _own_feed_forward_layer,
    _with_ffn_node,
    add_attention_heads,
    insert_node,
    output_drift,
    replace_node,
    widen_feed_forward,
    zero_output_layer,
)
from neubau.utils import deepcopy_network, walk_child_nodes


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
    encoder layers only, so a stack of other layers, such as a population model's, is refused.
    Every wider layer is built before the network changes, and they replace the old ones at once
    (see :func:`~neubau.transformations.replace_node`): a layer that cannot widen, such as one
    with ``d_ff`` hidden units already, raises ``ValueError`` and leaves the network unchanged.
    """

    # Validate inputs
    if d_ff is None and num_heads is None:
        raise ValueError("widen_network needs d_ff, num_heads or both")
    if num_kv_heads is not None and num_heads is None:
        raise ValueError(f"widen_network takes num_kv_heads only with num_heads, got num_kv_heads={num_kv_heads!r}")
    _refuse_sharded(network)
    before = _parameter_count(network)
    layers = stack_layers(network)
    if not layers:
        raise ValueError(f"Network '{network.name}' has no encoder layers to widen")
    if num_heads is not None:
        for key in layers:
            _check_head_growth(network.nodes[key], num_heads, num_kv_heads)

    # Build every wider layer, then put them in at once
    replacements = _widened_feed_forward_layers(network, layers, d_ff, init_std, generator) if d_ff is not None else {}
    if num_heads is not None:
        for key in layers:
            layer = cast(EncoderLayer, replacements.get(key, network.nodes[key]))
            grown = add_attention_heads(
                layer, num_heads=num_heads, num_kv_heads=num_kv_heads, init_std=init_std, generator=generator
            )
            replacements[key] = grown.node
    _replace_nodes(network, replacements)
    sizes = ", ".join(
        f"{name}={value}"
        for name, value in (("d_ff", d_ff), ("num_heads", num_heads), ("num_kv_heads", num_kv_heads))
        if value is not None
    )
    return GrowthRecord(
        f"widen_network({sizes})",
        tuple(key for key in layers if key in replacements),
        (before, _parameter_count(network)),
        True,
    )


def _widened_feed_forward_layers(
    network: Network,
    layers: list[str],
    d_ff: int,
    init_std: float | None,
    generator: torch.Generator | None,
) -> dict[str, Node]:
    """Return copies of the layers under the keys ``layers`` whose feed-forward layers have ``d_ff`` hidden units, by key.

    A feed-forward node that several of the layers share widens once, and the copies of those
    layers hold the wider node, as :func:`~neubau.transformations.replace_ffn_node` gives it them.
    """

    # Plan: a shared node widens once
    plan: list[tuple[str, Node]] = []
    for key in layers:
        layer = cast(EncoderLayer, network.nodes[key])
        pool = layer.ffn_node
        holders = [other for other in layers if cast(EncoderLayer, network.nodes[other]).ffn_node is pool]
        if pool is None or len(holders) == 1:
            plan.append((key, layer))
        elif all(node is not pool for _, node in plan):
            plan.append(("", pool))

    # Widen each planned node, and give a widened shared node to the copies of its layers
    replacements: dict[str, Node] = {}
    for key, node in plan:
        widened = widen_feed_forward(node, d_ff=d_ff, init_std=init_std, generator=generator).node
        if key:
            replacements[key] = widened
            continue
        for holder, other in network.nodes.items():
            if isinstance(other, EncoderLayer) and other.ffn_node is node:
                replacements[holder] = _with_ffn_node(other, widened)
    return replacements


def widen_residual(
    network: Network,
    *,
    factor: int = 2,
    split_std: float | None = None,
    generator: torch.Generator | None = None,
) -> GrowthRecord:
    """Widen ``network``'s residual stream, ``d_model``, ``factor`` times, in place, keeping its function exactly.

    Every feature of the stream becomes ``factor`` copies of itself: the stream ``x`` becomes ``x``
    repeated ``factor`` times along its last dimension, as Shen et al. (2022) grow transformers in
    width. A layer norm or RMS norm over the copies computes the mean and variance, or the root
    mean square, of ``x`` itself, so with its scales and biases copied it outputs copies of what it
    did. Each weight that writes to the stream gets ``factor`` copies of its rows, so it writes
    copies, and each weight that reads it ``factor`` parts of its columns that add up to them, so
    its products stay as they were. The attention keeps its heads, their number and size, and the
    feed-forward layers their hidden units: only the stream widens. A layer that attended with
    ``torch.nn.MultiheadAttention``, whose heads must fill ``d_model``, attends with
    :class:`~neubau.node_types.layer_modules.GroupedQueryAttention` afterwards, which computes the
    same up to rounding. An embedding that multiplies its vectors by ``sqrt(d_model)`` divides its
    copies by ``sqrt(factor)``. A tied output head projects with the embedding's weights, whose
    copies would multiply the logits by ``factor`` (by ``sqrt(factor)`` with that scaling), so the
    norm node before it divides its scales and biases by as much; that norm must feed the head
    alone.

    The parts are the columns divided by ``factor`` plus noise that adds up to zero over the parts:
    draws from a normal distribution with standard deviation ``split_std``, by default that of the
    weight, using ``generator``, less their mean over the parts. With equal parts the copies of
    each feature would get the same gradients and stay copies, so the wider network could compute
    no more than the narrow one; the noise makes the copies' gradients differ, as Net2Net's random
    split does (Chen et al., 2016). ``split_std=0`` gives equal parts. A tied output head reads the
    stream through the embedding's copies, which start equal, since the embedding also writes the
    stream, and grow apart with the stream's copies.

    The network's top-level nodes may be inputs and outputs, token embeddings
    (:class:`~neubau.node_types.EmbeddingNode`), positional encodings, encoder and causal encoder
    layers, with feed-forward layers of their own, dense or gated, or an ``ffn_node`` that is a
    feed-forward node or a mixture of them (shared ones widen once and stay shared), layer and RMS
    norm nodes, tied output heads, and fully connected heads that read the stream and feed output
    nodes alone. A sinusoidal encoding becomes a learned one that holds copies of its table, since
    the sinusoids of a wider stream are others: ``max_len`` times the new ``d_model`` parameters,
    which then train. Other nodes are refused before anything changes, among them the population
    layers, whose attention has no head size of its own, and quantised nodes. The changed nodes are
    new objects that keep what copies of the old ones would: their names, options, run settings,
    modes, descriptions, metadata, histories and statistics, the placement of a mixture's experts
    (see :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`), and parameters that do
    not require gradients, except a learned table that replaces a sinusoidal one, which trains. An
    optimiser made before the step holds parameters the network no longer has.
    """

    # Validate inputs
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
        raise ValueError(f"factor must be an integer >= 2, got {factor!r}")
    if split_std is not None:
        split_std = _validate_non_negative("split_std", split_std)
    _refuse_sharded(network)

    def split(weight: Tensor) -> Tensor:
        """Return ``factor`` parts of ``weight``'s columns, side by side, that add up to them."""

        std = float(weight.detach().float().std()) if split_std is None else split_std
        draws = torch.randn((factor, *weight.shape), generator=generator, device=_generator_device(generator))
        draws = draws.to(device=weight.device, dtype=weight.dtype).mul_(std)
        parts = weight.detach() / factor + (draws - draws.mean(dim=0, keepdim=True))
        return torch.cat(list(parts.unbind(0)), dim=1)

    before = _parameter_count(network)
    layers = stack_layers(network)
    if not layers:
        raise ValueError(f"Network '{network.name}' has no encoder layers to widen")
    d_model = cast(EncoderLayer, network.nodes[layers[0]]).d_model
    problems = [
        f"{key!r}: {problem}"
        for key, node in network.nodes.items()
        if (problem := _residual_problem(network, key, node, d_model)) is not None
    ]
    if problems:
        raise ValueError(f"widen_residual cannot widen network '{network.name}': {'; '.join(problems)}")

    # The norms before tied heads divide their outputs by what the tied weights multiply the logits by
    divisors: dict[str, float] = {}
    for key, node in network.nodes.items():
        if isinstance(node, TiedTokenProjectionNode):
            embedding = cast(EmbeddingNode, node.embedding_node)
            divisors[_incoming(network, key)[0].source] = factor / (math.sqrt(factor) if embedding.scale else 1.0)

    # Build every node anew, then put them in at once
    built: dict[int, Node] = {}
    replacements = {
        key: _widened(node, factor, built, split, divisors.get(key, 1.0))
        for key, node in network.nodes.items()
        if not isinstance(node, (InputNode, OutputNode))
    }
    previous = {key: network.nodes[key] for key in replacements}
    _replace_nodes(network, replacements)
    # replace_node gives the new nodes the network's training mode; they keep the old ones' instead
    for key, node in replacements.items():
        _keep_training_modes(previous[key], node)
    return GrowthRecord(f"widen_residual(factor={factor})", tuple(layers), (before, _parameter_count(network)), True)


# The node types that widen_residual widens inside other nodes: in an ``ffn_node``, and a tied head's embedding
_CHILD_TYPES = (EmbeddingNode, FeedForwardBlock, FFNExpertNode, SoftmaxGatingNode, MoELayerNode)


def _residual_problem(network: Network, key: str, node: Node, d_model: int) -> str | None:
    """Return why :func:`widen_residual` cannot widen ``node``, the network's node ``key``, or None."""

    if isinstance(node, (InputNode, OutputNode)):
        return None
    for visit in _walk(node):
        model = visit.model
        if model is not None and any(isinstance(module, QuantizedLinear) for module in model.modules()):
            return f"{type(visit).__name__} {visit.name!r} is quantised"
    for visit in _walk(node):
        width = _stream_width(visit)
        if visit is node:
            if width is None:
                return f"{type(node).__name__} is not a node type that widen_residual widens"
        elif width is None or not isinstance(visit, _CHILD_TYPES):
            return f"it holds {type(visit).__name__} {visit.name!r}, which widen_residual does not widen inside a node"
        if width != d_model:
            return f"{type(visit).__name__} {visit.name!r} has a width of {width}, not the stack's d_model of {d_model}"
    if isinstance(node, FullyConnectedNode) and not all(
        isinstance(network.nodes[connection.target], OutputNode) for connection in network.connections.get(key, [])
    ):
        return "a fully connected node widens only as a head, whose outputs go to output nodes alone"
    if isinstance(node, TiedTokenProjectionNode):
        if not any(other is node.embedding_node for other in network.nodes.values()):
            return "its embedding is not a node of the network"
        incoming = _incoming(network, key)
        source = incoming[0].source if len(incoming) == 1 else None
        if source is None or not isinstance(network.nodes[source], (LayerNormNode, RMSNormNode)):
            return "a tied head needs a layer or RMS norm node before it, which makes up for the embedding's copies"
        if any(connection.target != key for connection in network.connections.get(source, [])):
            return f"the norm {source!r} before it feeds other nodes too, which its divided outputs would change"
    return None


def _stream_width(node: Node) -> int | None:
    """Return the width of the residual stream ``node`` reads or writes, or None for a node type :func:`widen_residual` does not widen."""

    if isinstance(node, (EmbeddingNode, PositionalEncodingNode, TiedTokenProjectionNode)):
        return None if node.d_model is None else int(node.d_model)
    if isinstance(node, (LayerNormNode, RMSNormNode)):
        return int(node.normalized_shape)
    if isinstance(node, FullyConnectedNode):
        return int(node.in_features)
    if type(node) in (EncoderLayer, CausalEncoderLayer, FeedForwardBlock, FFNExpertNode, SoftmaxGatingNode):
        return int(cast(Any, node).d_model)
    if type(node) in (MoELayerNode, SparseTopKMoELayerNode):
        return _stream_width(cast(MoELayerNode, node).gating_node)
    return None


def _walk(node: Node) -> list[Node]:
    """Return ``node`` and its child nodes, each once."""

    seen: dict[int, Node] = {}
    pending = [node]
    while pending:
        current = pending.pop()
        if id(current) not in seen:
            seen[id(current)] = current
            pending.extend(current.child_nodes())
    return list(seen.values())


def _tiled(tensor: Tensor, factor: int, dim: int, divisor: float = 1.0) -> Tensor:
    """Return ``factor`` copies of ``tensor`` side by side along ``dim``, divided by ``divisor``."""

    tiled = torch.cat([tensor.detach()] * factor, dim=dim)
    return tiled if divisor == 1.0 else tiled / divisor


def _widened(
    node: Node,
    factor: int,
    built: dict[int, Node],
    split: Callable[[Tensor], Tensor],
    divisor: float = 1.0,
) -> Node:
    """Return a node like ``node`` for a stream ``factor`` times as wide (see :func:`widen_residual`).

    ``built`` holds the nodes made already, by the ids of the old ones, and ``split`` gives the
    columns of a weight that reads the stream.
    """

    if id(node) in built:
        return built[id(node)]
    width = cast(int, _stream_width(node)) * factor
    payload = node.to_persisted_config() if not isinstance(node, TiedTokenProjectionNode) else {}
    # A sinusoidal encoding has a table but no parameters, and becomes a learned one of its dtype
    reference = next(
        (
            tensor
            for visit in _walk(node)
            if visit.model is not None
            for tensor in (*visit.model.parameters(), *visit.model.buffers())
            if tensor.is_floating_point()
        ),
        None,
    )

    def placed(new: NodeT) -> NodeT:
        """Move ``new`` to the device and dtype of ``node`` before weights are copied into it, which would round them.

        Only the module of ``new`` moves (see :func:`~neubau.transformations._place_like`): a
        layer's ``ffn_node`` is placed as its own node, and a mixture keeps its placed experts.
        """

        if reference is not None:
            _place_like(new, reference)
        return new

    new: Node
    with torch.no_grad():
        if isinstance(node, EmbeddingNode):
            new = placed(EmbeddingNode.from_persisted_config(name=node.name, payload={**payload, "d_model": width}))
            scale = math.sqrt(factor) if node.scale else 1.0
            cast(torch.nn.Embedding, new.model).weight.copy_(
                _tiled(cast(torch.nn.Embedding, node.model).weight, factor, 1, scale)
            )
        elif isinstance(node, PositionalEncodingNode):
            # The sinusoids of a wider stream differ from copies of these, so a learned table holds the copies
            encoding = "learned" if node.encoding == "sinusoidal" else node.encoding
            new = placed(
                PositionalEncodingNode.from_persisted_config(
                    name=node.name, payload={**payload, "d_model": width, "encoding": encoding}
                )
            )
            if encoding == "learned":
                if node.encoding == "sinusoidal":
                    old_table = cast(Tensor, getattr(node.model, "pe"))[0]
                else:
                    old_table = cast(
                        torch.nn.Embedding, cast(torch.nn.ModuleDict, node.model)["position_embedding"]
                    ).weight
                new_table = cast(torch.nn.Embedding, cast(torch.nn.ModuleDict, new.model)["position_embedding"])
                new_table.weight.copy_(_tiled(old_table, factor, 1))
        elif isinstance(node, (LayerNormNode, RMSNormNode)):
            new = placed(
                type(node).from_persisted_config(name=node.name, payload={**payload, "normalized_shape": width})
            )
            cast(torch.nn.Module, new.model).load_state_dict(
                {
                    name: _tiled(tensor, factor, 0, divisor)
                    for name, tensor in cast(torch.nn.Module, node.model).state_dict().items()
                }
            )
        elif isinstance(node, FullyConnectedNode):
            new = placed(
                FullyConnectedNode.from_persisted_config(name=node.name, payload={**payload, "in_features": width})
            )
            linear, new_linear = cast(torch.nn.Linear, node.model), cast(torch.nn.Linear, new.model)
            new_linear.weight.copy_(split(linear.weight))
            if linear.bias is not None:
                new_linear.bias.copy_(linear.bias)
        elif isinstance(node, TiedTokenProjectionNode):
            embedding = _widened(cast(EmbeddingNode, node.embedding_node), factor, built, split)
            new = TiedTokenProjectionNode(node.name, embedding_node=cast(EmbeddingNode, embedding), d_model=width)
        elif isinstance(node, (FeedForwardBlock, FFNExpertNode)):
            new = placed(type(node).from_persisted_config(name=node.name, payload={**payload, "d_model": width}))
            _widen_stack(cast(torch.nn.Module, node.model), cast(torch.nn.Module, new.model), node, factor, split)
        elif isinstance(node, SoftmaxGatingNode):
            new = placed(SoftmaxGatingNode.from_persisted_config(name=node.name, payload={**payload, "d_model": width}))
            router, new_router = cast(torch.nn.Linear, node.model), cast(torch.nn.Linear, new.model)
            new_router.weight.copy_(split(router.weight))
            new_router.bias.copy_(router.bias)
        elif isinstance(node, MoELayerNode):
            new = _mixture_like(
                node,
                name=node.name,
                gating_node=cast(SoftmaxGatingNode, _widened(node.gating_node, factor, built, split)),
                expert_nodes=[_widened(expert, factor, built, split) for expert in node.expert_nodes],
                d_model=width,
            )
        else:
            new = _widened_layer(cast(EncoderLayer, node), factor, built, split, placed)
    _adopt_settings(node, new)
    _keep_state(node, new)
    built[id(node)] = new
    return new


def _widened_layer(
    layer: EncoderLayer,
    factor: int,
    built: dict[int, Node],
    split: Callable[[Tensor], Tensor],
    placed: Callable[[EncoderLayer], EncoderLayer],
) -> EncoderLayer:
    """Return an encoder or causal encoder layer like ``layer`` for a stream ``factor`` times as wide, placed by ``placed``."""

    width = layer.d_model * factor
    ffn_node = None if layer.ffn_node is None else _widened(layer.ffn_node, factor, built, split)
    options = type(layer)._options_from_payload(layer.to_persisted_config())
    options.update(d_model=width, num_kv_heads=layer.num_kv_heads, head_dim=layer.head_dim)
    new = placed(type(layer)(name=layer.name, ffn_node=ffn_node, **options))
    attention, new_attention = layer.self_attn, new.self_attn
    new_attention.in_proj_weight.copy_(split(attention.in_proj_weight))
    if attention.in_proj_bias is not None and new_attention.in_proj_bias is not None:
        new_attention.in_proj_bias.copy_(attention.in_proj_bias)
    new_attention.out_proj.weight.copy_(_tiled(attention.out_proj.weight, factor, 0))
    if attention.out_proj.bias is not None and new_attention.out_proj.bias is not None:
        new_attention.out_proj.bias.copy_(_tiled(attention.out_proj.bias, factor, 0))
    for name in ("q_norm", "k_norm"):
        if getattr(attention, name, None) is not None:
            getattr(new_attention, name).load_state_dict(getattr(attention, name).state_dict())
    for old_norm, new_norm in ((layer.norm1, new.norm1), (layer.norm2, new.norm2)):
        new_norm.load_state_dict({name: _tiled(tensor, factor, 0) for name, tensor in old_norm.state_dict().items()})
    if layer.ffn_node is None:
        _widen_stack(layer.ffn, new.ffn, layer, factor, split)
    return new


def _widen_stack(
    stack: torch.nn.Module, new_stack: torch.nn.Module, owner: Node, factor: int, split: Callable[[Tensor], Tensor]
) -> None:
    """Fill the feed-forward stack ``new_stack`` with the weights of ``stack`` for a stream ``factor`` times as wide."""

    first, _, second = _feed_forward_layers(stack, owner)
    new_first, _, new_second = _feed_forward_layers(new_stack, owner)
    new_first.weight.copy_(split(first.weight))
    if first.bias is not None:
        new_first.bias.copy_(first.bias)
    new_second.weight.copy_(_tiled(second.weight, factor, 0))
    if second.bias is not None:
        new_second.bias.copy_(_tiled(second.bias, factor, 0))


def deepen_network(
    network: Network, *, after: str | Sequence[str] | None = None, init: Literal["zero", "copy"] = "zero"
) -> GrowthRecord:
    """Insert a new layer after each layer of ``network``'s stack that ``after`` names, in place.

    ``after`` is a layer key of the stack (see :func:`stack_layers`) or a list of them; None
    takes every layer, which doubles the depth. Each new layer, named and keyed
    ``f"{key}_grown"`` (with a number added if that is taken), comes right after its layer:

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
    if after is None:
        chosen = list(layers)
    elif isinstance(after, str):
        chosen = [after]
    else:
        chosen = [str(key) for key in after]
    unknown = sorted(set(chosen) - set(layers))
    if unknown:
        raise ValueError(f"Network '{network.name}' has no stack layers {unknown}; its layers are {layers}")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"after names a layer more than once: {chosen}")
    before = _parameter_count(network)
    exact = True
    # Every new layer first, then the insertions, so that a layer that cannot be made leaves the
    # network as it was
    planned: list[tuple[str, str, Node]] = []
    for key in [key for key in layers if key in chosen]:
        template = cast(EncoderLayer, network.nodes[key])
        new_key = _free_key(network, f"{key}_grown", also={planned_key for _, planned_key, _ in planned})
        if init == "zero":
            transformation = zero_output_layer(template, name=new_key)
            layer: Node = transformation.node
            exact = exact and transformation.exact
        else:
            layer = template.clone()
            layer.name = new_key
            exact = False
        planned.append((key, new_key, layer))
    for key, new_key, layer in planned:
        insert_node(network, new_key, layer, after=key)
    inserted = [new_key for _, new_key, _ in planned]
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

    ``networks`` are two or more trained networks of one structure, such as branches trained
    from one base on different data: they differ in their weights alone, and have the same nodes
    under the same keys, of the same types and saved options, such as ``norm_first`` or a
    layer's activation, with the same child nodes, connections and parameter shapes, each
    parameter of the same dtype and on the same device. A ``ValueError`` names the first other
    difference, before anything changes. The result has
    their structure and, for every parameter outside the stack layers' feed-forward layers, the
    mean of theirs. Each layer of the stack (see :func:`stack_layers`), which must have
    feed-forward layers of its own, gets a
    :class:`~neubau.node_types.moe.SparseTopKMoELayerNode` as its ``ffn_node``, named
    ``f"{layer}_moe"``, whose expert ``i`` holds the feed-forward weights of ``networks[i]``,
    with a new router choosing ``top_k`` of them, as in
    :func:`~neubau.transformations.dense_to_moe`, which takes ``top_k`` and ``capacity_factor``
    as this function does. The result is named ``name``, by default after the first network, and
    is in its training mode. Networks with quantised layers are refused, as by the
    transformations: their integer weights cannot be averaged.

    Merging equal networks keeps their function exactly, without a capacity limit; otherwise the
    mean weights and the untrained router move the outputs, and a repair by training follows,
    in which the router learns which branch's experts serve which tokens.
    """

    # Validate inputs
    networks = list(networks)
    if len(networks) < 2 or not all(isinstance(network, Network) for network in networks):
        raise ValueError("merge_networks needs two or more Networks")
    for network in networks:
        _refuse_sharded(network)
    top_k = _validate_count("top_k", top_k)
    capacity_factor = _validate_capacity_factor(capacity_factor)
    for network in networks:
        for node in network.nodes.values():
            _refuse_quantized(node, "merge_networks")
    first = networks[0]
    for index, network in enumerate(networks[1:], start=1):
        difference = _structure_difference(network, first)
        if difference is not None:
            raise ValueError(
                f"merge_networks needs networks of one structure, but networks[{index}] ('{network.name}') "
                f"differs from networks[0] ('{first.name}'): {difference}"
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
            sources[0].ffn,
            name=f"{sources[0].name}_moe",
            top_k=top_k,
            capacity_factor=capacity_factor,
            experts=experts,
            generator=None,
        )
        original = cast(EncoderLayer, merged.nodes[key])
        layer = cast(EncoderLayer, original.clone())
        layer.ffn_node = mixture
        _rebuild_model(layer, original)
        replace_node(merged, key, layer)
    return merged


def _structure_difference(network: Network, first: Network) -> str | None:
    """Return how ``network`` differs from ``first`` other than in its weights, the first difference found, or None.

    Networks of one structure have the same nodes under the same keys, each of the same type and
    saved options (see :meth:`~neubau.node_types.base_node.Node.to_persisted_config`) and with
    the same child nodes, and the same connections, and parameters of the same names, shapes,
    dtypes and devices.
    """

    def option(payload: dict[str, Any], name: str) -> str:
        """Describe the saved option ``name`` of ``payload``, which a node leaves out at its default."""

        return f"{name}={payload[name]!r}" if name in payload else f"{name} at its default"

    def parameter(shapes: dict[str, tuple[int, ...]], name: str) -> str:
        """Describe the parameter ``name`` among ``shapes``, by name, or say that there is none."""

        return f"the parameter {name!r} of shape {shapes[name]}" if name in shapes else f"no parameter {name!r}"

    def links(of: Network, source: str) -> list[tuple[str, int, int]]:
        """Return the target, output port and input port of each connection from ``source`` in ``of``, sorted."""

        return sorted((link.target, link.output_index, link.input_index) for link in of.connections.get(source, []))

    # The nodes, their types and saved options, and their child nodes. The order in which a network
    # lists them does not count: a loaded network lists them by key, a built one as they were added
    if set(network.nodes) != set(first.nodes):
        return f"it has the nodes {sorted(network.nodes)}, where networks[0] has {sorted(first.nodes)}"
    for key in first.nodes:
        node = network.nodes[key]
        if type(node) is not type(first.nodes[key]):
            return f"node {key!r} is a {type(node).__name__}, where networks[0] has a {type(first.nodes[key]).__name__}"
        visits = list(walk_child_nodes([node]))
        expected = list(walk_child_nodes([first.nodes[key]]))
        if len(visits) != len(expected):
            return f"node {key!r} has {len(visits) - 1} child nodes, where networks[0] has {len(expected) - 1}"
        paths = [visit.child_path for visit in visits]
        wanted_paths = [visit.child_path for visit in expected]
        if paths != wanted_paths:
            return f"node {key!r} has child nodes at the paths {paths[1:]}, where networks[0] has {wanted_paths[1:]}"
        for visit, wanted in zip(visits, expected, strict=True):
            where = f"node {key!r}" if not visit.child_path else f"the child node {visit.node.name!r} of node {key!r}"
            if type(visit.node) is not type(wanted.node):
                return f"{where} is a {type(visit.node).__name__}, where networks[0] has a {type(wanted.node).__name__}"
            payload, wanted_payload = visit.node.to_persisted_config(), wanted.node.to_persisted_config()
            for name in dict.fromkeys([*wanted_payload, *payload]):
                if (name in payload, payload.get(name)) != (name in wanted_payload, wanted_payload.get(name)):
                    return f"{where} has {option(payload, name)}, where networks[0] has {option(wanted_payload, name)}"

    # The connections and the parameters
    for source in dict.fromkeys([*first.connections, *network.connections]):
        if links(network, source) != links(first, source):
            return (
                f"node {source!r} feeds {links(network, source)} (target, output port, input port), "
                f"where networks[0] has it feed {links(first, source)}"
            )
    shapes, wanted_shapes = dict(_parameter_shapes(network)), dict(_parameter_shapes(first))
    for name in dict.fromkeys([*wanted_shapes, *shapes]):
        if shapes.get(name) != wanted_shapes.get(name):
            return f"it has {parameter(shapes, name)}, where networks[0] has {parameter(wanted_shapes, name)}"
    # The weights are averaged, and each expert is placed as its source's weights are
    wanted_parameters = dict(first.named_parameters())
    for name, found in network.named_parameters():
        expected_parameter = wanted_parameters[name]
        if (found.dtype, found.device) != (expected_parameter.dtype, expected_parameter.device):
            return (
                f"its parameter {name!r} is {found.dtype} on {found.device}, where networks[0] has "
                f"{expected_parameter.dtype} on {expected_parameter.device}"
            )
    return None


def _parameter_count(network: Network) -> int:
    """Return how many values the parameters of ``network`` hold, counting a shared parameter once."""

    return sum(int(parameter.numel()) for parameter in network.parameters())


def _parameter_shapes(network: Network) -> list[tuple[str, tuple[int, ...]]]:
    """Return the name and shape of every parameter of ``network``, in the order it lists them."""

    return [(parameter_name, tuple(parameter.shape)) for parameter_name, parameter in network.named_parameters()]


def _keep_training_modes(source: Node, target: Node) -> None:
    """Put each module of ``target`` and its child nodes in the mode of the module at the same place in ``source``."""

    modes = {
        (visit.child_path, name): module.training
        for visit in walk_child_nodes([source])
        if visit.node.model is not None
        for name, module in visit.node.model.named_modules()
    }
    for visit in walk_child_nodes([target]):
        if visit.node.model is not None:
            for name, module in visit.node.model.named_modules():
                module.training = modes.get((visit.child_path, name), module.training)


def _free_key(network: Network, key: str, *, also: Collection[str] = ()) -> str:
    """Return ``key``, or ``key`` with the lowest number added that no node of ``network`` has as key or name, nor ``also`` holds."""

    taken = set(network.nodes) | {node.name for node in network.nodes.values()} | set(also)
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
    "widen_residual",
]
