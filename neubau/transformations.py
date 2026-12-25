"""Transformations of trained nodes: wider, narrower and deeper layers, mixtures of experts and new layer types.

Each transformation returns a new node, built from a copy of the original, which stays as it
was, and says whether the new node keeps the original's function exactly (see
:class:`Transformation`). :func:`replace_node` puts a transformed node in the place of the
original in a network, and :func:`insert_node` adds one, such as a layer from
:func:`zero_output_layer`, to a stack; :func:`replace_ffn_node` gives every layer that shares a
feed-forward node, such as an expert pool, its transformed copy. :func:`output_drift` measures how far the outputs move;
approximate transformations, such as :func:`post_norm_to_pre_norm` and
:func:`learned_to_rotary`, need a short repair by training.

A transformation that draws weights takes a ``generator``. :func:`zero_output_layer`,
:func:`dense_to_moe`, :func:`dense_to_shared_moe` and :func:`split_expert` build nodes, whose
modules PyTorch initialises from its global stream; with a generator they draw from it alone and
leave the global stream as it was, so the same generator gives the same node in every process,
whatever was drawn before.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Generic, TypeVar, cast
import contextlib
import copy
import math

import torch
from torch import Tensor

from neubau.lora import _refuse_parting_adapters
from neubau.network import Connection, Network
from neubau.node_types.base_node import Node, keeping_placed_nodes
from neubau.node_types.embeddings import PositionalEncodingNode
from neubau.node_types.layer_modules import (
    DEFAULT_ROTARY_BASE,
    GatedFeedForward,
    GroupedQueryAttention,
    validate_positive_number,
)
from neubau.node_types.moe import FFNExpertNode, MoELayerNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types.population import (
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
)
from neubau.node_types.transformer_blocks import CausalEncoderLayer, DecoderLayer, EncoderLayer, FeedForwardBlock
from neubau.quantization import QuantizedLinear
from neubau.run_settings import UNSAVED_RUN_SETTINGS
from neubau.utils import validate_flag, walk_child_nodes

NodeT = TypeVar("NodeT", bound=Node)
LayerT = TypeVar("LayerT", bound=EncoderLayer)

# The node types whose feed-forward layers the transformations change, for error messages
_FEED_FORWARD_TYPES = "a FeedForwardBlock, an FFNExpertNode, a mixture of experts, or an encoder or decoder layer"


@dataclass(frozen=True, slots=True)
class Transformation(Generic[NodeT]):
    """A transformed node and whether it keeps the original node's function.

    ``exact`` is True when ``node`` gives the original's outputs for every input in evaluation
    mode, up to floating-point rounding, at every position that is not padding: a mixture of
    experts skips padded tokens and gives them zero output, where a dense layer computes one.
    ``note`` says why, or what moves the outputs and when they stay. In training mode dropout
    draws other masks, so outputs differ there anyway.
    """

    node: NodeT
    exact: bool
    note: str


# ---------------------------------------------------------------------------
# Feed-forward layers
# ---------------------------------------------------------------------------


def widen_feed_forward(
    node: NodeT,
    *,
    d_ff: int,
    init_std: float | None = None,
    generator: torch.Generator | None = None,
) -> Transformation[NodeT]:
    """Return a copy of ``node`` whose feed-forward layers have ``d_ff`` hidden units.

    ``node`` is a :class:`FeedForwardBlock`, an :class:`FFNExpertNode`, a mixture of experts
    (every expert widens) or an encoder, causal encoder or decoder layer (its own feed-forward
    layers, dense or gated, or those of its ``ffn_node``). The new hidden units come after the
    old ones. Their output weights are zero, so the node keeps its function exactly. Their
    biases, where the layers have biases, are zero, and their input weights, of the gate and the
    up projection in a gated layer, are drawn from a normal distribution with standard deviation
    ``init_std``, by default that of the layer's trained input weights, using ``generator``.
    The output weights get gradients at once and the input weights after the first update;
    with ``init_std=0`` the new units output zero and get no gradients, so they never learn.
    A node that counts statistics keeps its counts, each with its unit; the new units count from
    zero, so their ``unit_activity`` is a share of every token counted, including those from
    before they existed, until :meth:`~neubau.node_types.base_node.Node.reset_statistics`.
    """

    # Validate inputs
    d_ff = _validate_count("d_ff", d_ff)
    if init_std is not None:
        init_std = _validate_non_negative("init_std", init_std)
    _refuse_quantized(node, "widen_feed_forward")

    def widen(stack: torch.nn.Module, owner: Node) -> bool:
        """Give the feed-forward ``stack`` of ``owner`` the new hidden units, in place; it stays exact."""

        first, _, second = _feed_forward_layers(stack, owner)
        hidden = second.in_features
        extra = d_ff - hidden
        if extra <= 0:
            raise ValueError(f"d_ff must be larger than the {hidden} hidden units of {owner.name!r}, got {d_ff}")
        with torch.no_grad():
            std = float(first.weight.float().std()) if init_std is None else init_std

            def rows() -> Tensor:
                """Return input weights for the new units, ``(extra, in_features)``, drawn with ``std``."""

                drawn = torch.randn(
                    (extra, first.in_features), generator=generator, device=_generator_device(generator)
                )
                return drawn.mul_(std).to(first.weight)

            # The rows of a gated layer's input projection are the gate's, then the up projection's
            parts = [first.weight[:hidden], first.weight[hidden:]] if _is_gated(stack) else [first.weight]
            weight = torch.cat([tensor for part in parts for tensor in (part, rows())])
            bias = None
            if first.bias is not None:
                bias_parts = [first.bias[:hidden], first.bias[hidden:]] if _is_gated(stack) else [first.bias]
                bias = torch.cat([tensor for part in bias_parts for tensor in (part, part.new_zeros(extra))])
            _set_linear(first, weight, bias)
            _set_linear(second, torch.cat([second.weight, second.weight.new_zeros(second.out_features, extra)], 1))
            if isinstance(stack, GatedFeedForward):
                stack.d_ff = d_ff
        _remap_counts(owner, "active", (hidden,), lambda counts: torch.cat([counts, counts.new_zeros(extra)]))
        return True

    widened, _ = _edit_feed_forward(node, widen, "widen_feed_forward")
    return Transformation(
        cast(NodeT, widened),
        True,
        "The new hidden units have zero output weights, so they add nothing to the outputs until they train.",
    )


def add_attention_heads(
    layer: LayerT,
    *,
    num_heads: int,
    num_kv_heads: int | None = None,
    init_std: float | None = None,
    generator: torch.Generator | None = None,
) -> Transformation[LayerT]:
    """Return a copy of ``layer`` with ``num_heads`` query heads, whose new heads add zero to its output.

    ``layer`` is an :class:`EncoderLayer` or a :class:`CausalEncoderLayer`. The heads keep their
    size, ``head_dim``, so the new ones widen the attention rather than split it. ``num_kv_heads``,
    the key and value heads, defaults to ``num_heads`` in a layer whose every query head has its
    own, and to the layer's own number otherwise. Each key and value head serves ``num_heads //
    num_kv_heads`` consecutive query heads, at least as many as before, and the old query heads
    keep theirs: in each old group the new query heads follow the old ones, and new key and value
    heads serve new query heads alone.

    The new heads' query, key and value weights are drawn from a normal distribution with standard
    deviation ``init_std``, by default that of the layer's trained projection weights, using
    ``generator``, and their biases, where the projections have biases, are zero. Their columns of
    the output projection are zero, so the layer keeps its function. Those columns get gradients
    at once, the other new weights after the first update; with ``init_std=0`` the new heads
    output zero and get no gradients, so they never learn. The copy is a copy of the layer, as
    :meth:`~neubau.node_types.base_node.Node.clone` makes, with new attention: it has the layer's
    name, options, run settings, description, metadata, history and ``ffn_node``, the same node,
    and copies of its other weights, and the new attention's weights require gradients where the
    old ones did. Its statistics keep each old head's counts, and the new heads' start at zero.
    A layer that attended with ``torch.nn.MultiheadAttention`` attends with
    :class:`~neubau.node_types.layer_modules.GroupedQueryAttention` afterwards, since its heads no
    longer fill ``d_model``, which computes the same up to rounding. The copy of a layer that
    shares another layer's attention and norms (``shared_layer``) has its own, the shared norms'
    weights among them, and shares no longer.
    """

    # Validate inputs
    num_heads, num_kv_heads = _check_head_growth(layer, num_heads, num_kv_heads)
    if init_std is not None:
        init_std = _validate_non_negative("init_std", init_std)
    old_heads, old_kv_heads, head_dim = layer.num_heads, layer.num_kv_heads, layer.head_dim
    old_group = old_heads // old_kv_heads

    # Copy the layer and give it the attention that a layer with the new heads has
    options = type(layer)._options_from_payload(layer.to_persisted_config())
    options.update(num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim)
    built = type(layer)(name=layer.name, **options)
    attention = layer.self_attn
    grown_attention = built.self_attn
    grown_attention.to(device=attention.in_proj_weight.device, dtype=attention.in_proj_weight.dtype)
    grown_attention.train(attention.training)
    _keep_requires_grad(attention, grown_attention)
    grown = cast(LayerT, layer.clone())
    # A layer that shared its attention and norms gets its own: its heads are no longer the shared layer's
    grown.unshare_layer()
    grown.num_heads, grown.num_kv_heads, grown.self_attn = built.num_heads, built.num_kv_heads, grown_attention
    _rebuild_model(grown, layer)

    # Copy the weights, the old heads' among the new ones
    group = num_heads // num_kv_heads
    query_sources = [
        index * old_group + member if index < old_kv_heads and member < old_group else -1
        for index in range(num_kv_heads)
        for member in range(group)
    ]
    kv_sources = [index if index < old_kv_heads else -1 for index in range(num_kv_heads)]
    d_model = layer.d_model
    with torch.no_grad():
        weight = attention.in_proj_weight
        std = float(weight.float().std()) if init_std is None else init_std

        def heads(old: Tensor, sources: list[int], *, fill: Callable[[int], Tensor]) -> Tensor:
            """Return the rows of each head of ``sources``: those of the old head it names, or ``fill`` for -1."""

            return torch.cat([old[source] if source >= 0 else fill(index) for index, source in enumerate(sources)])

        def drawn(_: int) -> Tensor:
            """Return the weights of a new head, ``(head_dim, d_model)``, drawn with ``std``."""

            values = torch.randn((head_dim, d_model), generator=generator, device=_generator_device(generator))
            return values.mul_(std).to(weight)

        sizes = [old_heads * head_dim, old_kv_heads * head_dim, old_kv_heads * head_dim]
        query, key, value = (part.reshape(-1, head_dim, d_model) for part in weight.split(sizes))
        grown_attention.in_proj_weight.copy_(
            torch.cat(
                [
                    heads(query, query_sources, fill=drawn),
                    heads(key, kv_sources, fill=drawn),
                    heads(value, kv_sources, fill=drawn),
                ]
            )
        )
        if attention.in_proj_bias is not None and grown_attention.in_proj_bias is not None:
            zeros = attention.in_proj_bias.new_zeros(head_dim)
            query_bias, key_bias, value_bias = (
                part.reshape(-1, head_dim) for part in attention.in_proj_bias.split(sizes)
            )
            grown_attention.in_proj_bias.copy_(
                torch.cat(
                    [
                        heads(query_bias, query_sources, fill=lambda _: zeros),
                        heads(key_bias, kv_sources, fill=lambda _: zeros),
                        heads(value_bias, kv_sources, fill=lambda _: zeros),
                    ]
                )
            )
        # The output projection's columns of each head; zero for the new ones
        columns = attention.out_proj.weight.reshape(d_model, old_heads, head_dim).transpose(0, 1)
        zero_columns = columns.new_zeros(d_model, head_dim)
        grown_attention.out_proj.weight.copy_(
            torch.stack([columns[source] if source >= 0 else zero_columns for source in query_sources], dim=1).reshape(
                d_model, num_heads * head_dim
            )
        )
        if attention.out_proj.bias is not None and grown_attention.out_proj.bias is not None:
            grown_attention.out_proj.bias.copy_(attention.out_proj.bias)
        for name in ("q_norm", "k_norm"):
            if getattr(attention, name, None) is not None:
                getattr(grown_attention, name).load_state_dict(getattr(attention, name).state_dict())

    # The statistics: each old head's sums move with it, before the sums of the two sub-layers
    def head_sums(sums: Tensor) -> Tensor:
        """Return the layer's counted sums, ``(heads + 2,)``, for the grown heads: zero for the new ones."""

        zero = sums.new_zeros(1)
        per_head = [sums[source : source + 1] if source >= 0 else zero for source in query_sources]
        return torch.cat([*per_head, sums[old_heads:]])

    _remap_counts(grown, "sums", (old_heads + 2,), head_sums)
    return Transformation(
        grown,
        True,
        "The new heads have zero columns of the output projection, so they add nothing to the outputs until they train.",
    )


def prune_feed_forward(
    node: NodeT,
    *,
    d_ff: int | None = None,
    units: Sequence[int] | None = None,
) -> Transformation[NodeT]:
    """Return a copy of ``node`` without some of the hidden units of its feed-forward layers.

    ``node`` is one of the node types :func:`widen_feed_forward` takes. Give either ``units``,
    the hidden units to remove, the same in every feed-forward layer of ``node``, or ``d_ff``,
    how many to keep: in each layer the units with the largest product of the norm of their
    input weights and bias (of the gate, and of the up projection, in a gated layer) and the
    norm of their output weights. The kept units keep their order.

    Pruning keeps the function exactly only when no removed unit adds anything to the outputs:
    its output weights are zero, or its input weights are zero and its activation is zero at its
    bias, as for units that :func:`widen_feed_forward` added with ``init_std=0``, or in a gated
    layer its up projection's weights and bias are zero. ``exact`` reports this check.
    Otherwise the outputs move; :func:`output_drift` measures how far. A node that counts
    statistics keeps the counts of its kept units, such as their ``unit_activity``.
    """

    # Validate inputs
    if (d_ff is None) == (units is None):
        raise ValueError("prune_feed_forward needs exactly one of d_ff and units")
    keep_count = None if d_ff is None else _validate_count("d_ff", d_ff)
    removed_units: list[int] | None = None
    if units is not None:
        removed_units = [_validate_index("units", unit) for unit in units]
        if not removed_units:
            raise ValueError("units must name at least one hidden unit")
        if len(set(removed_units)) != len(removed_units):
            raise ValueError(f"units must not repeat a hidden unit, got {list(units)}")
        removed_units = sorted(removed_units)
    _refuse_quantized(node, "prune_feed_forward")

    def prune(stack: torch.nn.Module, owner: Node) -> bool:
        """Remove hidden units from the feed-forward ``stack`` of ``owner``, in place; return whether it stays exact."""

        first, activation, second = _feed_forward_layers(stack, owner)
        hidden = second.in_features
        gated = _is_gated(stack)
        with torch.no_grad():
            if removed_units is not None:
                if removed_units[-1] >= hidden or len(removed_units) >= hidden:
                    raise ValueError(
                        f"units must name fewer than all {hidden} hidden units of {owner.name!r}, "
                        f"each below {hidden}, got {removed_units}"
                    )
                removed = torch.tensor(removed_units, device=first.weight.device)
                kept_mask = torch.ones(hidden, dtype=torch.bool, device=first.weight.device)
                kept_mask[removed] = False
                kept = kept_mask.nonzero().flatten()
            else:
                assert keep_count is not None
                if keep_count >= hidden:
                    raise ValueError(
                        f"d_ff must be smaller than the {hidden} hidden units of {owner.name!r}, got {keep_count}"
                    )
                inputs = first.weight.float()
                if first.bias is not None:
                    inputs = torch.cat([inputs, first.bias.float().unsqueeze(-1)], dim=1)
                row_norms = inputs.norm(dim=1)
                scores = row_norms[:hidden] * second.weight.float().norm(dim=0)
                if gated:
                    scores = scores * row_norms[hidden:]
                order = torch.argsort(scores, descending=True, stable=True)
                kept, removed = order[:keep_count].sort().values, order[keep_count:].sort().values
            exact = _units_add_nothing(first, activation, second, removed, gated=gated)
            rows = torch.cat([kept, kept + hidden]) if gated else kept
            _set_linear(first, first.weight[rows], None if first.bias is None else first.bias[rows])
            _set_linear(second, second.weight[:, kept])
            if isinstance(stack, GatedFeedForward):
                stack.d_ff = int(kept.numel())
        _remap_counts(owner, "active", (hidden,), lambda counts: counts[kept.to(counts.device)])
        return exact

    pruned, exact = _edit_feed_forward(node, prune, "prune_feed_forward")
    note = (
        "Every removed hidden unit added nothing to the outputs."
        if exact
        else "Removed hidden units added to the outputs, which move; repair by training."
    )
    return Transformation(cast(NodeT, pruned), exact, note)


# ---------------------------------------------------------------------------
# Mixtures of experts
# ---------------------------------------------------------------------------


def dense_to_moe(
    node: Node,
    *,
    num_experts: int,
    top_k: int = 2,
    capacity_factor: float = 0.0,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
    share_layer: bool = False,
) -> Transformation[Node]:
    """Turn a dense feed-forward layer into a :class:`SparseTopKMoELayerNode` of copies of it.

    ``node`` is a :class:`FeedForwardBlock` or an :class:`FFNExpertNode`, which becomes a
    mixture of the same name, or an encoder or causal encoder layer with its own feed-forward
    layers, whose copy gets the mixture, named ``f"{name}_moe"``, as its ``ffn_node``. Every
    expert is an :class:`FFNExpertNode` with the weights of the feed-forward layers, plus normal
    noise of standard deviation ``noise_std`` drawn with ``generator``, gated
    (``gated_ffn=True``) where the layers are, such as the SwiGLU layers of Llama-style models,
    and without biases (``ffn_bias=False``) where the layers have none. The router starts with
    the initial weights of a new :class:`SoftmaxGatingNode`, drawn from ``generator`` as well
    (see :func:`_initial_weights_from`), by default from PyTorch's global stream; ``top_k`` and
    ``capacity_factor`` are the mixture's.

    The top-k combine weights of the mixture sum to one, so a mixture of equal experts gives
    the dense layer's outputs, up to rounding, whichever experts the router selects, as long as
    no expert drops a token at its capacity limit. The function is therefore kept exactly with
    ``noise_std=0`` and no limit (``capacity_factor=0``, the default here); with a limit, on the
    inputs for which :func:`dropped_pairs` gives 0. Input jitter and noisy gating act in
    training only. A router with zero weights would also keep the function, but it gives every
    expert the same probability, so the top-k ties send every token to the same experts, which
    then get the same gradients and stay equal; the router's own initial weights spread the
    tokens, so the experts receive different tokens and grow apart. The router gets gradients
    once they differ.

    The copy of a layer holds copies of the layer's attention and norms. With
    ``share_layer=True`` it holds none: it computes with the layer's own, with the layer as its
    ``shared_layer`` (see :class:`~neubau.node_types.EncoderLayer`), so the mixture is all it
    adds in memory and on disk. Saved beside the layer, such as into the directory of the model
    the layer belongs to, it writes the mixture's weights and a reference to the layer's state,
    which is the state the model was saved with for as long as the layer's weights and their
    ``requires_grad`` are unchanged; saved elsewhere, the layer is written with it, its dense
    feed-forward weights included, which stay in memory unused as well. The layer's attention
    and norms train and change for both: freeze the layer to train the mixture alone. A layer
    that shares another layer's attention and norms itself gives a copy that shares that layer.
    """

    # Validate inputs
    num_experts = _validate_count("num_experts", num_experts)
    top_k = _validate_count("top_k", top_k)
    noise_std = _validate_non_negative("noise_std", noise_std)
    capacity_factor = _validate_capacity_factor(capacity_factor)
    share_layer = validate_flag("share_layer", share_layer)
    if share_layer and isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        raise ValueError(
            f"share_layer=True needs an encoder layer, whose attention and norms the copy shares, got "
            f"{type(node).__name__} {node.name!r}"
        )
    _refuse_quantized(node, "dense_to_moe")
    layer: EncoderLayer | None = None
    stack: torch.nn.Module
    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        stack, name = cast(torch.nn.Module, node.model), node.name
        dropout_p, activation = node.dropout_p, node.activation
    else:
        layer = _own_feed_forward_layer(node, "dense_to_moe")
        stack, name = layer.ffn, f"{layer.name}_moe"
        dropout_p, activation = layer.ffn_dropout_p, layer.activation

    # Build the router and the experts
    expert_nodes = _expert_copies(
        stack,
        node,
        name=name,
        indices=range(num_experts),
        dropout_p=dropout_p,
        activation=activation,
        noise_std=noise_std,
        generator=generator,
    )
    mixture = _mixture_of_copies(
        stack, name=name, top_k=top_k, capacity_factor=capacity_factor, experts=expert_nodes, generator=generator
    )

    # Assemble the result
    transformed: Node
    if layer is None:
        _adopt_settings(node, mixture)
        _keep_state(node, mixture)
        transformed = mixture
    else:
        copied = cast(EncoderLayer, layer.clone())
        copied.ffn_node = mixture
        if share_layer and copied.shared_layer is None:
            # A copy of a layer that shares another's attention and norms shares that layer already
            copied.share_layer(layer)
        _rebuild_model(copied, layer)
        transformed = copied
    reasons = []
    if noise_std > 0:
        reasons.append("the experts carry noise, which moves the outputs")
    if capacity_factor > 0:
        reasons.append(
            "an expert drops the tokens beyond its capacity limit, which lose its share; the outputs "
            "stay exact on inputs for which dropped_pairs gives 0"
        )
    if reasons:
        return Transformation(transformed, False, "Not exact: " + "; ".join(reasons) + ".")
    return Transformation(
        transformed,
        True,
        "The experts are copies of the dense layer and their combine weights sum to one, with no capacity limit.",
    )


def dense_to_shared_moe(
    layers: Sequence[LayerT],
    *,
    experts_per_layer: int,
    top_k: int = 2,
    capacity_factor: float = 0.0,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
    name: str | None = None,
) -> list[Transformation[LayerT]]:
    """Return copies of encoder layers that share one :class:`SparseTopKMoELayerNode` of copies of their feed-forward layers.

    The layers, encoder or causal encoder layers with feed-forward layers of their own, of the
    same sizes, activation, dropout and kind (gated or not, with biases or not), turn into one
    mixture of experts, an expert pool, that every copy holds as its ``ffn_node``, as causal
    population layers share theirs: one router, named ``f"{name}_gate"``, and
    ``experts_per_layer`` copies of each layer's feed-forward layers in the layers' order, plus
    normal noise of standard deviation ``noise_std`` drawn with ``generator``, as the router's
    initial weights are (see :func:`_initial_weights_from`). ``name`` defaults
    to ``f"{layers[0].name}_shared_moe"``; ``top_k`` and ``capacity_factor`` are the mixture's.
    Put each copy in its layer's place with :func:`replace_node`, and keep the pool shared when
    transforming it with :func:`replace_ffn_node`.

    The router is new and sees only a token's hidden state, not its layer, so it sends the
    tokens of every layer to copies of any layer's feed-forward layers: with two layers or more
    the conversion is approximate and needs repair by training, after which every layer can draw
    on the feed-forward layers of all of them. With a single layer it is :func:`dense_to_moe`
    with ``num_experts=experts_per_layer``, and as exact.
    """

    # Validate inputs
    layers = list(layers)
    if not layers:
        raise ValueError("dense_to_shared_moe needs at least one layer")
    if len({id(layer) for layer in layers}) != len(layers):
        raise ValueError("dense_to_shared_moe needs every layer once")
    for layer in layers:
        _refuse_quantized(layer, "dense_to_shared_moe")
    first_layer = _own_feed_forward_layer(layers[0], "dense_to_shared_moe")

    def shape(layer: EncoderLayer) -> dict[str, Any]:
        """Return the sizes and kind of the feed-forward layers of ``layer``, which every layer must share."""

        first, _, _ = _feed_forward_layers(layer.ffn, layer)
        return {
            "d_model": layer.d_model,
            "d_ff": _hidden_units(layer.ffn, layer),
            "activation": layer.activation,
            "ffn_dropout_p": layer.ffn_dropout_p,
            "gated_ffn": _is_gated(layer.ffn),
            "ffn_bias": first.bias is not None,
        }

    expected = shape(first_layer)
    for layer in layers:
        own = _own_feed_forward_layer(layer, "dense_to_shared_moe")
        for field, value in shape(own).items():
            if value != expected[field]:
                raise ValueError(f"Layer {own.name!r} has {field} {value!r}, expected {expected[field]!r}")
    experts_per_layer = _validate_count("experts_per_layer", experts_per_layer)
    top_k = _validate_count("top_k", top_k)
    noise_std = _validate_non_negative("noise_std", noise_std)
    capacity_factor = _validate_capacity_factor(capacity_factor)
    if top_k > experts_per_layer * len(layers):
        raise ValueError(f"top_k must be at most the pool's {experts_per_layer * len(layers)} experts, got {top_k}")
    name = f"{first_layer.name}_shared_moe" if name is None else name
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty string, got {name!r}")

    # Build the pool: the copies of each layer's feed-forward layers, in the layers' order
    experts: list[Node] = []
    for index, layer in enumerate(layers):
        experts += _expert_copies(
            layer.ffn,
            layer,
            name=name,
            indices=range(index * experts_per_layer, (index + 1) * experts_per_layer),
            dropout_p=layer.ffn_dropout_p,
            activation=layer.activation,
            noise_std=noise_std,
            generator=generator,
        )
    mixture = _mixture_of_copies(
        first_layer.ffn, name=name, top_k=top_k, capacity_factor=capacity_factor, experts=experts, generator=generator
    )

    # Give every copy of a layer the pool
    if len(layers) > 1:
        exact, note = (
            False,
            "Not exact: the layers share one new router, which sends the tokens of every layer to copies of any "
            "layer's feed-forward layers; repair by training.",
        )
    elif noise_std > 0:
        exact, note = False, "Not exact: the experts carry noise, which moves the outputs."
    elif capacity_factor > 0:
        exact, note = (
            False,
            "Not exact: an expert drops the tokens beyond its capacity limit, which lose its share; the outputs "
            "stay exact on inputs for which dropped_pairs gives 0.",
        )
    else:
        exact, note = True, "The experts are copies of the layer's feed-forward layers, with no capacity limit."
    return [Transformation(cast(LayerT, _with_ffn_node(layer, mixture)), exact, note) for layer in layers]


def split_expert(
    node: NodeT,
    *,
    expert: int,
    noise_std: float = 0.0,
    generator: torch.Generator | None = None,
) -> Transformation[NodeT]:
    """Return a copy of ``node`` in which the expert at index ``expert`` is split into two.

    ``node`` is a :class:`MoELayerNode` or :class:`SparseTopKMoELayerNode`, or an encoder layer,
    causal population layers included, whose ``ffn_node`` is one. The new expert is appended
    as the last one: a copy of the split expert, plus normal noise of standard deviation
    ``noise_std`` drawn with ``generator``. The router gives the new expert the split expert's
    weights and both of them the split expert's bias lowered by log 2, so each gets half of the
    split expert's probability and every other expert keeps its own.

    A :class:`MoELayerNode` weights every expert by its probability, so without noise the split
    keeps its function exactly; its two equal halves then get the same gradients and stay
    equal, and only noise lets them grow apart. A :class:`SparseTopKMoELayerNode` normalises the
    weights of the ``top_k`` experts each token selects: a token keeps its output when the split
    expert is not among them, and with ``top_k=1`` also when the split expert's halved
    probability still exceeds every other expert's, as long as no expert drops tokens at its
    capacity limit, which one more expert lowers. Every other token now selects other experts
    or weights them differently, so the split is not exact there.
    """

    # Validate inputs
    expert = _validate_index("expert", expert)
    noise_std = _validate_non_negative("noise_std", noise_std)
    _refuse_quantized(node, "split_expert")

    def split(mixture: MoELayerNode) -> MoELayerNode:
        """Return a copy of ``mixture`` with the expert at index ``expert`` split into two."""

        experts = list(mixture.expert_nodes)
        if expert >= len(experts):
            raise ValueError(f"expert must be below the {len(experts)} experts of {mixture.name!r}, got {expert}")
        gate = mixture.gating_node
        linear = cast(torch.nn.Linear, gate.model)
        if linear.bias is None:
            raise ValueError(f"split_expert needs a router with a bias, but {gate.name!r} has none")

        # The router: the new expert's row copies the split expert's, and both lose log 2
        with _initial_weights_from(generator):
            new_gate = SoftmaxGatingNode(
                name=gate.name,
                d_model=gate.d_model,
                num_experts=gate.num_experts + 1,
                router_dtype=gate.router_dtype,
                use_noisy_gating=gate.use_noisy_gating,
            )
        _adopt_settings(gate, new_gate)
        with torch.no_grad():
            bias = torch.cat([linear.bias, linear.bias[expert : expert + 1]])
            bias[expert] -= math.log(2.0)
            bias[-1] -= math.log(2.0)
            new_linear = cast(torch.nn.Linear, new_gate.model)
            _set_linear(new_linear, torch.cat([linear.weight, linear.weight[expert : expert + 1]]), bias)
        _keep_state(gate, new_gate)

        # The experts: copies of the old ones, sharing as before, and a noisy copy of the split one
        copies: dict[int, Node] = {}
        for old in experts:
            if id(old) not in copies:
                copies[id(old)] = old.clone()
        new_experts = [copies[id(old)] for old in experts]
        names = {old.name for old in experts}
        count = len(experts)
        while f"{mixture.name}_expert_{count}" in names:
            count += 1
        new_expert = experts[expert].clone()
        new_expert.name = f"{mixture.name}_expert_{count}"
        if new_expert.model is not None:
            _add_noise(new_expert.model, noise_std, generator)
        # The new expert is placed on no device of its own, so it runs with the router
        router_device = new_gate.device
        if router_device is not None:
            new_expert.to(router_device)
        return _mixture_like(mixture, name=mixture.name, gating_node=new_gate, expert_nodes=[*new_experts, new_expert])

    split_node = cast(NodeT, _edit_mixture(node, split, "split_expert"))
    exact = _mixture_of(node, "split_expert").__class__ is MoELayerNode and noise_std == 0
    if exact:
        note = "Both halves get half of the split expert's probability in a mixture that weights every expert."
    elif noise_std > 0:
        note = "Not exact: the new expert carries noise, which moves the outputs."
    else:
        note = (
            "Not exact: tokens whose top-k experts include the split expert select other experts or weight "
            "them differently; the others keep their outputs while no expert drops tokens."
        )
    return Transformation(split_node, exact, note)


def dropped_pairs(node: SparseTopKMoELayerNode, x: Tensor, pad_mask: Tensor | None = None) -> int:
    """Return how many token-expert pairs ``node`` drops at its capacity limit on ``x``, in evaluation mode.

    ``x`` is ``(..., d_model)``, and ``pad_mask``, True at padding, has the shape of ``x``
    without its last dimension; padded rows take no capacity, as in the layer. The count
    follows the layer's rule: each token selects its ``top_k`` most probable experts, and an
    expert keeps at most ``int(capacity_factor * tokens * top_k // num_experts + 1)`` pairs.
    It is 0 without a limit (``capacity_factor <= 0``). A mixture from :func:`dense_to_moe`
    keeps the dense layer's outputs on the inputs for which this is 0.
    """

    if not isinstance(node, SparseTopKMoELayerNode):
        raise ValueError(f"dropped_pairs takes a SparseTopKMoELayerNode, got {type(node).__name__}")
    with _evaluation_mode([node]):
        tokens = x.reshape(-1, x.shape[-1])
        if pad_mask is not None:
            tokens = tokens[~pad_mask.reshape(-1)]
        if node.capacity_factor <= 0 or tokens.shape[0] == 0:
            return 0
        probabilities, _ = node.gating_node.probs_and_logits(tokens)
        num_experts = probabilities.shape[-1]
        k = min(node.top_k, num_experts)
        selected = torch.topk(probabilities, k=k, dim=-1).indices
        counts = torch.bincount(selected.reshape(-1), minlength=num_experts)
        capacity = int((node.capacity_factor * int(tokens.shape[0]) * k) // max(num_experts, 1) + 1)
        return int((counts - capacity).clamp(min=0).sum())


# ---------------------------------------------------------------------------
# Layers of a stack
# ---------------------------------------------------------------------------


def zero_output_layer(
    template: LayerT, *, name: str, generator: torch.Generator | None = None
) -> Transformation[LayerT]:
    """Return a new layer like ``template`` whose attention and feed-forward branches start at zero output.

    ``template`` is an :class:`EncoderLayer` or a :class:`CausalEncoderLayer`. The new layer,
    named ``name``, has the template's type, options, those of open models included (such as
    grouped-query attention, rotary positions, RMS norms and gated feed-forward layers), and own
    run settings, and new initial weights, drawn from ``generator`` (see
    :func:`_initial_weights_from`), by default from PyTorch's global stream; with an ``ffn_node``
    it gets a new node of the same kind, named ``f"{name}_moe"`` for a mixture and
    ``f"{name}_ffn"`` otherwise. The output
    projection of its attention and the output layer of every feed-forward stack are zero,
    weights and biases, so both residual branches add zero. They get gradients at once, and
    the other new weights after the first update.

    A pre-norm layer then passes its input through unchanged, so inserting it into a pre-norm
    stack (see :func:`insert_node`) keeps the network's function exactly. A post-norm layer
    still applies its two norms, ``norm2(norm1(x))``, which changes ``x`` unless every position
    of ``x`` is already normalised: not exact. Inserted after the last layer of a stack that
    ends in a norm, it changes the outputs only slightly, since that norm normalises ``x``
    anyway; between two layers it changes them more.
    """

    # Validate inputs
    if type(template) not in (EncoderLayer, CausalEncoderLayer):
        raise ValueError(
            "zero_output_layer takes an EncoderLayer or a CausalEncoderLayer, got "
            f"{type(template).__name__} {template.name!r}"
        )
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty string, got {name!r}")
    _refuse_quantized(template, "zero_output_layer")

    # Build the layer
    child = template.ffn_node
    new_child = None
    options = type(template)._options_from_payload(template.to_persisted_config())
    with _initial_weights_from(generator):
        if child is not None:
            new_child = _fresh_like(child, f"{name}_moe" if isinstance(child, MoELayerNode) else f"{name}_ffn")
        layer = cast(LayerT, type(template)(name=name, ffn_node=new_child, **options))
    _adopt_settings(template, layer)
    _place_like(layer, template.self_attn.in_proj_weight)
    _set_training_mode(layer, template.self_attn.training)

    # Zero the outputs of both residual branches
    with torch.no_grad():
        layer.self_attn.out_proj.weight.zero_()
        if layer.self_attn.out_proj.bias is not None:
            layer.self_attn.out_proj.bias.zero_()
        for stack, owner in _feed_forward_stacks(layer):
            _, _, second = _feed_forward_layers(stack, owner)
            second.weight.zero_()
            if second.bias is not None:
                second.bias.zero_()

    if template.norm_first:
        return Transformation(
            layer, True, "Both residual branches add zero, so the pre-norm layer passes its input on."
        )
    return Transformation(
        layer,
        False,
        "Not exact: both residual branches add zero, but the post-norm layer still normalises its input twice.",
    )


def post_norm_to_pre_norm(layers: Sequence[LayerT]) -> list[Transformation[LayerT]]:
    """Return pre-norm copies of the post-norm layers of a stack, given in the order they run.

    The layers are encoder or causal encoder layers, causal population layers included, with
    ``norm_first=False`` and norms of one kind, layer or RMS norms. Each copy keeps its layer's
    attention and feed-forward weights (an ``ffn_node`` stays shared) and takes
    ``norm_first=True``. The norms move by half a layer: in a post-norm stack ``norm1``
    normalises what the feed-forward layers read and ``norm2`` what the next layer's attention
    reads, so each copy's ``norm2`` takes the weights of its layer's ``norm1``, and its
    ``norm1`` those of the previous layer's ``norm2``. The first copy's ``norm1`` starts as a
    plain norm (weight 1, bias 0), and the last layer's ``norm2`` has no counterpart. Each norm's
    weights take the ``requires_grad`` of the weights they come from, the first copy's ``norm1``
    that of its layer's ``norm1``. A pre-norm stack needs one norm after its last layer; the
    encoder builders add one for both norm placements (``encoder_ln``).

    A copy of a layer that shares another layer's attention and norms (``shared_layer``) has its
    own and shares no longer, since its norms take other weights.

    The conversion is approximate: the residual stream is no longer normalised after every
    layer, so the outputs move and need a short repair by training. On a briefly trained
    post-norm model this mapping of the norms moved the outputs less, and repaired faster, than
    keeping every norm where it was.
    """

    # Validate inputs
    layers = list(layers)
    if not layers:
        raise ValueError("post_norm_to_pre_norm needs at least one layer")
    if len({id(layer) for layer in layers}) != len(layers):
        raise ValueError("post_norm_to_pre_norm needs every layer of the stack once")
    for layer in layers:
        if not isinstance(layer, EncoderLayer) or isinstance(layer, SparseTopKEncoderPopulationLayerNode):
            raise ValueError(
                "post_norm_to_pre_norm takes encoder and causal encoder layers, got "
                f"{type(layer).__name__} {getattr(layer, 'name', layer)!r}"
            )
        if layer.norm_first:
            raise ValueError(f"Layer {layer.name!r} is already pre-norm (norm_first=True)")
        if layer.d_model != layers[0].d_model:
            raise ValueError(f"Layer {layer.name!r} has d_model {layer.d_model}, expected {layers[0].d_model}")
        if layer.norm != layers[0].norm:
            raise ValueError(f"Layer {layer.name!r} has norm {layer.norm!r}, expected {layers[0].norm!r}")

    # Copy the layers and move their norms
    results: list[Transformation[LayerT]] = []
    for index, layer in enumerate(layers):
        copied = cast(LayerT, layer.clone())
        # The norms change, so a layer that shared its attention and norms gets its own
        copied.unshare_layer()
        copied.norm_first = True
        with torch.no_grad():
            copied.norm2.load_state_dict(layer.norm1.state_dict())
            if index == 0:
                cast(torch.nn.LayerNorm | torch.nn.RMSNorm, copied.norm1).reset_parameters()
            else:
                copied.norm1.load_state_dict(layers[index - 1].norm2.state_dict())
        # The weights move with their flags, so that frozen ones stay frozen
        _keep_requires_grad(layer.norm1, copied.norm2)
        if index > 0:
            _keep_requires_grad(layers[index - 1].norm2, copied.norm1)
        results.append(
            Transformation(
                copied,
                False,
                "Not exact: the residual stream is no longer normalised after every layer; repair by training.",
            )
        )
    return results


def learned_to_rotary(
    positions: PositionalEncodingNode,
    layers: Sequence[LayerT],
    *,
    rotary_base: float = DEFAULT_ROTARY_BASE,
) -> tuple[Transformation[PositionalEncodingNode], list[Transformation[LayerT]]]:
    """Move the positions of a stack from its positional-encoding node into its layers' attention, as rotary positions.

    ``positions`` is the node that adds learned or sinusoidal positions to the token
    embeddings, and ``layers`` are the encoder or causal encoder layers that read them. The
    first result is a copy of ``positions`` that adds none (``encoding="none"``) and keeps its
    dropout; the others are copies of the layers with ``rotary=True`` and ``rotary_base``, which
    turn their queries and keys by their positions. A copy's attention is a
    :class:`~neubau.node_types.layer_modules.GroupedQueryAttention` with the layer's weights,
    which without rotary positions gives the same outputs, so the attention changes by the
    rotary positions alone. Put the copies in the places of the originals with
    :func:`replace_node`. Causal population layers, which save no rotary positions, are
    refused, as are layers that already use them. A copy of a layer that shares another layer's
    attention and norms (``shared_layer``) has its own and shares no longer.

    The conversion is approximate: the tokens lose the absolute positions the node added, and
    attention sees how far apart two positions are instead. A layer gives the same outputs only
    on a single token at position 0, where the rotation is the identity, and the network's
    outputs move further than with the other transformations, so the repair by training takes
    longer: the network must learn to use the new positions.
    """

    # Validate inputs
    if not isinstance(positions, PositionalEncodingNode) or positions.encoding == "none":
        raise ValueError(
            "learned_to_rotary takes a PositionalEncodingNode with learned or sinusoidal positions, got "
            f"{type(positions).__name__} {getattr(positions, 'name', positions)!r}"
            + (" with encoding 'none'" if isinstance(positions, PositionalEncodingNode) else "")
        )
    rotary_base = validate_positive_number("rotary_base", rotary_base)
    layers = list(layers)
    if not layers:
        raise ValueError("learned_to_rotary needs at least one layer")
    if len({id(layer) for layer in layers}) != len(layers):
        raise ValueError("learned_to_rotary needs every layer of the stack once")
    for layer in layers:
        _refuse_quantized(layer, "learned_to_rotary")
    for layer in layers:
        if type(layer) not in (EncoderLayer, CausalEncoderLayer):
            raise ValueError(
                "learned_to_rotary takes encoder and causal encoder layers, got "
                f"{type(layer).__name__} {getattr(layer, 'name', layer)!r}"
            )
        if layer.rotary:
            raise ValueError(f"Layer {layer.name!r} already uses rotary positions")
        if layer.head_dim % 2:
            raise ValueError(f"Rotary positions need an even head_dim, but layer {layer.name!r} has {layer.head_dim}")
        if layer.d_model != positions.d_model:
            raise ValueError(f"Layer {layer.name!r} has d_model {layer.d_model}, expected {positions.d_model}")

    # The positional encoding adds none
    position_copy = PositionalEncodingNode.from_persisted_config(
        name=positions.name, payload={**positions.to_persisted_config(), "encoding": "none"}
    )
    _adopt_settings(positions, position_copy)
    _keep_state(positions, position_copy)
    _set_training_mode(position_copy, cast(torch.nn.Module, positions.model).training)
    position_result = Transformation(
        position_copy,
        False,
        "Not exact: the node adds no positions; the layers attend by rotary positions instead.",
    )

    # The layers attend with rotary positions and their own weights
    results: list[Transformation[LayerT]] = []
    for layer in layers:
        copied = cast(LayerT, layer.clone())
        # The attention changes, so a layer that shared its attention and norms gets its own
        copied.unshare_layer()
        old_attention = copied.self_attn
        attention = GroupedQueryAttention(
            copied.d_model,
            copied.num_heads,
            num_kv_heads=copied.num_kv_heads,
            head_dim=copied.head_dim,
            dropout=copied.attention_dropout_p,
            bias=copied.attention_bias,
            qk_norm=copied.qk_norm,
            norm_eps=copied.norm_eps,
            rotary=True,
            rotary_base=rotary_base,
            out_bias=copied.attention_out_bias,
        )
        attention.to(device=old_attention.in_proj_weight.device, dtype=old_attention.in_proj_weight.dtype)
        # MultiheadAttention names its weights as GroupedQueryAttention does
        attention.load_state_dict(old_attention.state_dict())
        _keep_requires_grad(old_attention, attention)
        attention.train(old_attention.training)
        copied.self_attn = attention
        copied.rotary, copied.rotary_base = True, rotary_base
        _rebuild_model(copied, layer)
        results.append(
            Transformation(
                copied,
                False,
                "Not exact: attention turns queries and keys by their positions; repair by training.",
            )
        )
    return position_result, results


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def replace_node(network: Network, key: str, node: Node) -> None:
    """Put ``node`` in the place of the node under ``key`` in ``network``, in place.

    ``node`` takes the replaced node's connections and the network's training mode. The network
    configures its schemas, registers its modules and sets its run settings; run settings that
    the network set for the replaced node or its child nodes alone
    (``Network.set_run_settings(nodes=...)``) carry over to the node and its child nodes at the
    same positions that take them. Raises ``ValueError``,
    and leaves the network unchanged, when ``node`` does not fit its inputs or its name is
    another node's, or when the network is sharded (see :func:`~neubau.distributed.shard_network`),
    whose FSDP units would keep running the replaced node. Other networks and parent nodes that hold the replaced node keep it, and an
    optimiser over the network's parameters needs the new ones.
    """

    # Validate inputs
    if key not in network.nodes:
        raise ValueError(f"Network '{network.name}' has no node {key!r}; available nodes: {sorted(network.nodes)}")
    if not isinstance(node, Node):
        raise ValueError(f"node must be a Node, got {type(node).__name__}")

    _replace_nodes(network, {key: node})


def replace_ffn_node(network: Network, old: Node, new: Node) -> list[str]:
    """Give every layer of ``network`` whose ``ffn_node`` is ``old`` the node ``new`` instead, in place.

    Several layers can share one ``ffn_node``, such as the expert pool of causal population
    layers or of the layers :func:`dense_to_shared_moe` returns. A transformation of one of the
    layers gives that layer a node of its own, which ends the sharing; to keep it, transform
    the shared node itself, as :func:`widen_feed_forward`, :func:`prune_feed_forward` and
    :func:`split_expert` take a mixture, and put the result in its place with this function.
    Each layer among ``network.nodes`` that holds ``old`` is replaced, all at once and as by
    :func:`replace_node`, by a copy that holds ``new``; a causal population layer's
    ``num_experts`` follows ``new``. Returns the keys of the replaced layers. Layers of other
    networks, and those inside other nodes, such as composite ones, keep ``old``. Raises
    ``ValueError``, and leaves the network unchanged, when no layer holds ``old`` or ``new``
    does not fit.
    """

    # Validate inputs
    if not isinstance(old, Node) or not isinstance(new, Node):
        raise ValueError(f"old and new must be nodes, got {type(old).__name__} and {type(new).__name__}")
    keys = [
        key
        for key, node in network.nodes.items()
        if isinstance(node, EncoderLayer) and getattr(node, "ffn_node", None) is old
    ]
    if not keys:
        raise ValueError(f"No layer of network '{network.name}' has the ffn_node {old.name!r}")
    _refuse_quantized(new, "replace_ffn_node")

    _replace_nodes(network, {key: _with_ffn_node(cast(EncoderLayer, network.nodes[key]), new) for key in keys})
    return keys


def _replace_nodes(network: Network, replacements: dict[str, Node]) -> None:
    """Put each node of ``replacements`` in the place of the node under its key, all at once (see :func:`replace_node`)."""

    # Replace the nodes and carry their run settings over
    previous = {key: network.nodes[key] for key in replacements}
    _restructure(network, {**network.nodes, **replacements}, network.connections)
    records = network._node_run_settings
    for key, node in replacements.items():
        _set_training_mode(node, network.training)
        targets = {visit.child_path: visit.node for visit in walk_child_nodes([node])}
        for visit in walk_child_nodes([previous[key]]):
            target = targets.get(visit.child_path)
            record = records.get(str(visit.node.object_id))
            if target is None or target is visit.node or not record:
                continue
            taken = {name: value for name, value in record.items() if name in type(target).RUN_SETTINGS}
            if taken:
                records.setdefault(str(target.object_id), {}).update(taken)
    present = {str(visit.node.object_id) for visit in walk_child_nodes(network.nodes.values())}
    network._node_run_settings = {object_id: values for object_id, values in records.items() if object_id in present}
    network._run_settings_plan = None
    network.apply_run_settings()


def insert_node(network: Network, key: str, node: Node, *, after: str, output_index: int = 0) -> None:
    """Insert ``node`` under ``key`` into ``network``, in place, on output port ``output_index`` of ``after``.

    The node's input port 0 takes that output, and every node that read it reads the node's
    output port 0 instead. The node's other input ports take what feeds the same ports of
    ``after``, such as the pad and causal masks of the layers of a stack. The node takes the
    network's training mode, and the network configures the node's schemas, registers its
    modules and sets its run settings. Raises
    ``ValueError``, and leaves the network unchanged, when ``node`` does not fit, ``key`` or
    its name is taken, or the network is sharded, as :func:`replace_node` says.
    """

    # Validate inputs
    if key in network.nodes:
        raise ValueError(f"Network '{network.name}' already has node {key!r}")
    if after not in network.nodes:
        raise ValueError(f"Network '{network.name}' has no node {after!r}; available nodes: {sorted(network.nodes)}")
    if not isinstance(node, Node):
        raise ValueError(f"node must be a Node, got {type(node).__name__}")
    output_index = _validate_index("output_index", output_index)
    after_outputs = network.nodes[after].output_schemas
    if after_outputs is not None and output_index >= len(after_outputs):
        raise ValueError(
            f"Network '{network.name}': {after!r} has no output port {output_index}; "
            f"available ports: 0..{len(after_outputs) - 1}"
        )

    # Rewire: the readers of the output read the node instead, and the node reads the output
    connections: dict[str, list[Connection]] = {}
    for source, outgoing in network.connections.items():
        for connection in outgoing:
            if connection.source == after and connection.output_index == output_index:
                connection = Connection(key, connection.target, 0, connection.input_index)
            connections.setdefault(connection.source, []).append(connection)
    connections.setdefault(after, []).append(Connection(after, key, output_index, 0))
    for connection in _incoming(network, after):
        if connection.input_index > 0:
            connections.setdefault(connection.source, []).append(
                Connection(connection.source, key, connection.output_index, connection.input_index)
            )
    _restructure(network, {**network.nodes, key: node}, connections)
    _set_training_mode(node, network.training)
    network.apply_run_settings()


def output_drift(original: Node | Network, transformed: Node | Network, *args: Any, **kwargs: Any) -> float:
    """Return the largest absolute difference between the outputs of two nodes or two networks.

    Both run on the same inputs, positional and keyword ones, in evaluation mode and without
    gradients; every module's training mode is restored afterwards. Nodes compare their first
    output (the hidden states of a layer), networks every output. Raises ``ValueError`` when
    the outputs differ in names or shapes.
    """

    both_nodes = isinstance(original, Node) and isinstance(transformed, Node)
    if not both_nodes and not (isinstance(original, Network) and isinstance(transformed, Network)):
        raise ValueError(
            "output_drift compares two nodes or two networks, got "
            f"{type(original).__name__} and {type(transformed).__name__}"
        )
    with _evaluation_mode([original, transformed]):
        if isinstance(original, Network):
            before, after = original(*args, **kwargs), cast(Network, transformed)(*args, **kwargs)
            if sorted(before) != sorted(after):
                raise ValueError(f"The networks have different outputs: {sorted(before)} and {sorted(after)}")
            pairs = [(name, before[name], after[name]) for name in sorted(before)]
        else:
            pairs = [("output 0", original(*args, **kwargs)[0], transformed(*args, **kwargs)[0])]
        drift = 0.0
        for name, expected, actual in pairs:
            if not isinstance(expected, Tensor) or not isinstance(actual, Tensor):
                continue
            if expected.shape != actual.shape:
                raise ValueError(f"{name} has shape {tuple(actual.shape)}, expected {tuple(expected.shape)}")
            if expected.numel():
                drift = max(drift, float((actual.double() - expected.double()).abs().max()))
        return drift


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _incoming(network: Network, target: str) -> list[Connection]:
    """Return the connections into ``target``, ordered by input port."""

    incoming = [connection for outgoing in network.connections.values() for connection in outgoing]
    return sorted((connection for connection in incoming if connection.target == target), key=lambda c: c.input_index)


def _set_training_mode(node: Node, training: bool) -> None:
    """Put the modules of ``node`` and its child nodes in training mode, or in evaluation mode."""

    for visit in walk_child_nodes([node]):
        if visit.node.model is not None:
            visit.node.model.train(training)


def _refuse_sharded(network: Network) -> None:
    """Raise ``ValueError`` if ``network`` is sharded (see :func:`~neubau.distributed.shard_network`), whose nodes must not change."""

    sharded = bool(network._node_runners)
    if not sharded and torch.distributed.is_available():
        from torch.distributed.fsdp import FSDPModule

        sharded = isinstance(network, FSDPModule)
    if sharded:
        raise ValueError(
            f"Network '{network.name}' is sharded, and the nodes of a sharded network must not change: "
            "change them before sharding it (shard_network)"
        )


def _restructure(network: Network, nodes: dict[str, Node], connections: dict[str, list[Connection]]) -> None:
    """Give ``network`` new nodes and connections, or raise and leave it unchanged if they do not fit.

    A sharded network (see :func:`~neubau.distributed.shard_network`) is refused: its FSDP units
    would keep running the old nodes. So is a change that parts a layer from the nodes of the
    low-rank adapters attached to it (see :func:`~neubau.lora.add_lora_adapters`).
    """

    _refuse_sharded(network)
    _refuse_parting_adapters(network, nodes.values())
    network._validate_unique_node_names(nodes)
    previous = (
        network.nodes,
        network.connections,
        network.reverse_connections,
        network.execution_order,
        network._structure_dirty,
        network._node_modules,
        network._output_schemas_by_node,
    )
    schema_states = [
        (visit.node, visit.node._capture_schema_state())
        for visit in walk_child_nodes([*network.nodes.values(), *nodes.values()])
    ]
    network.nodes = nodes
    network.connections = connections
    network._structure_dirty = True
    try:
        network._update_graph_state(strict=True)
    except BaseException:
        (
            network.nodes,
            network.connections,
            network.reverse_connections,
            network.execution_order,
            network._structure_dirty,
            network._node_modules,
            network._output_schemas_by_node,
        ) = previous
        for schema_node, state in schema_states:
            schema_node._restore_schema_state(state)
        network._run_settings_plan = None
        raise


def _edit_feed_forward(node: Node, edit: Callable[[torch.nn.Module, Node], bool], operation: str) -> tuple[Node, bool]:
    """Return a copy of ``node`` in whose feed-forward stacks ``edit`` changed, and whether every edit was exact.

    ``edit`` changes a stack of the copy in place and returns whether it kept the stack's function.
    """

    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        copied = cast(FeedForwardBlock | FFNExpertNode, node.clone())
        stack = cast(torch.nn.Module, copied.model)
        exact = edit(stack, copied)
        copied.d_ff = _hidden_units(stack, copied)
        return copied, exact
    if isinstance(node, MoELayerNode):
        results: dict[int, tuple[Node, bool]] = {}
        for expert in node.expert_nodes:
            if id(expert) not in results:
                results[id(expert)] = _edit_feed_forward(expert, edit, operation)
        mixture = _mixture_like(
            node,
            name=node.name,
            gating_node=cast(SoftmaxGatingNode, node.gating_node.clone()),
            expert_nodes=[results[id(expert)][0] for expert in node.expert_nodes],
        )
        return mixture, all(exact for _, exact in results.values())
    layer = _layer_with_feed_forward(node, operation)
    copied_layer = layer.clone()
    if isinstance(layer, EncoderLayer) and layer.ffn_node is not None:
        child, exact = _edit_feed_forward(layer.ffn_node, edit, operation)
        cast(EncoderLayer, copied_layer).ffn_node = child
        _rebuild_model(cast(EncoderLayer, copied_layer), layer)
        return copied_layer, exact
    stack = cast(EncoderLayer | DecoderLayer, copied_layer).ffn
    exact = edit(stack, copied_layer)
    cast(EncoderLayer | DecoderLayer, copied_layer).d_ff = _hidden_units(stack, copied_layer)
    return copied_layer, exact


def _edit_mixture(node: Node, edit: Callable[[MoELayerNode], MoELayerNode], operation: str) -> Node:
    """Return ``edit``'s new mixture for a mixture, or a copy of a layer with it as its ``ffn_node``."""

    mixture = _mixture_of(node, operation)
    new_mixture = edit(mixture)
    if mixture is node:
        return new_mixture
    return _with_ffn_node(cast(EncoderLayer, node), new_mixture)


def _with_ffn_node(layer: EncoderLayer, ffn_node: Node) -> EncoderLayer:
    """Return a copy of ``layer`` that holds ``ffn_node``; a causal population layer's ``num_experts`` and ``d_ff`` follow it.

    The copy is in the training mode of ``layer``; ``ffn_node`` keeps its own.
    """

    if getattr(ffn_node, "d_model", layer.d_model) != layer.d_model:
        raise ValueError(
            f"Layer {layer.name!r} has d_model {layer.d_model}, but its new ffn_node {ffn_node.name!r} has "
            f"{getattr(ffn_node, 'd_model', None)}"
        )
    if isinstance(layer, SparseTopKCausalEncoderPopulationLayerNode) and not isinstance(
        ffn_node, SparseTopKMoELayerNode
    ):
        raise ValueError(
            f"The causal population layer {layer.name!r} needs a SparseTopKMoELayerNode as its ffn_node, "
            f"got {type(ffn_node).__name__} {ffn_node.name!r}"
        )
    copied = cast(EncoderLayer, layer.clone())
    copied.ffn_node = ffn_node
    if isinstance(copied, SparseTopKCausalEncoderPopulationLayerNode):
        experts = cast(SparseTopKMoELayerNode, ffn_node).expert_nodes
        copied.num_experts = len(experts)
        # The saved d_ff builds the pool when the layer is made without one: that of its experts
        widths = {int(width) for width in (getattr(expert, "d_ff", None) for expert in experts) if width is not None}
        if len(widths) == 1:
            copied.d_ff = widths.pop()
    _rebuild_model(copied, layer)
    return copied


def _rebuild_model(layer: EncoderLayer, original: Node) -> None:
    """Assemble the module of ``layer``, a copy whose modules changed, again, in the training mode of ``original``'s.

    ``EncoderLayer._build_model`` makes a new container for the layer's modules, which is in
    training mode while the modules keep their own modes; it takes the mode of the container of
    ``original`` instead, so that a copy of a layer in evaluation mode stays in it.
    """

    layer._build_model()
    if original.model is not None:
        cast(torch.nn.Module, layer.model).training = original.model.training


def _mixture_of(node: Node, operation: str) -> MoELayerNode:
    """Return ``node`` if it is a mixture, or the mixture an encoder layer holds as its ``ffn_node``."""

    if isinstance(node, MoELayerNode):
        return node
    if (
        isinstance(node, EncoderLayer)
        and not isinstance(node, SparseTopKEncoderPopulationLayerNode)
        and isinstance(node.ffn_node, MoELayerNode)
    ):
        return node.ffn_node
    raise ValueError(
        f"{operation} takes a mixture of experts or an encoder layer whose ffn_node is one, "
        f"got {type(node).__name__} {getattr(node, 'name', node)!r}"
    )


def _mixture_like(
    mixture: MoELayerNode,
    *,
    name: str,
    gating_node: SoftmaxGatingNode,
    expert_nodes: list[Node],
    d_model: int | None = None,
) -> MoELayerNode:
    """Return a mixture of the type and settings of ``mixture`` over the given router and experts, and ``d_model`` if given.

    The expert at each index of ``expert_nodes`` takes the place of the expert at that index of
    ``mixture``, and any after them are new. The placement of the experts carries over by index
    (see :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`): each expert must be on
    the device that its counterpart was placed on, and a new expert, which none was placed on, on
    the router's. A mixture under the name of ``mixture`` keeps what a copy of it would keep (see
    :func:`_keep_state`).
    """

    new: MoELayerNode
    if isinstance(mixture, SparseTopKMoELayerNode):
        new = SparseTopKMoELayerNode(
            name=name,
            d_model=mixture.d_model if d_model is None else d_model,
            num_experts=len(expert_nodes),
            top_k=mixture.top_k,
            capacity_factor=mixture.capacity_factor,
            gating_node=gating_node,
            expert_nodes=expert_nodes,
            input_jitter_eps=mixture.input_jitter_eps,
        )
    elif type(mixture) is MoELayerNode:
        new = MoELayerNode(name=name, gating_node=gating_node, expert_nodes=expert_nodes)
    else:
        raise ValueError(f"Mixtures of type {type(mixture).__name__} cannot be transformed")
    _adopt_settings(mixture, new)
    _set_training_mode(new, cast(torch.nn.Module, mixture.model).training)
    devices = getattr(mixture, "expert_devices", None)
    if isinstance(new, SparseTopKMoELayerNode) and devices is not None:
        new.expert_devices = tuple(
            devices[index] if index < len(devices) else None for index in range(len(expert_nodes))
        )
    if name == mixture.name:
        _keep_state(mixture, new)
    return new


def _fresh_like(node: Node, name: str) -> Node:
    """Return a new node, named ``name``, of the type and configuration of ``node``, with new weights.

    The new node and its child nodes are placed like their counterparts in ``node``, on their
    devices and in their floating dtypes, and a mixture's experts as the old ones were placed.
    """

    def placed(new: NodeT, old: Node) -> NodeT:
        """Return ``new``, moved to the device and floating dtype of the weights of ``old``."""

        parameters = [] if old.model is None else list(old.model.parameters())
        reference = next((parameter for parameter in parameters if parameter.is_floating_point()), None)
        if reference is not None:
            _place_like(new, reference)
        return new

    fresh: Node
    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        fresh = placed(type(node).from_persisted_config(name=name, payload=node.to_persisted_config()), node)
    elif isinstance(node, MoELayerNode):
        gate = node.gating_node
        fresh = _mixture_like(
            node,
            name=name,
            gating_node=placed(
                SoftmaxGatingNode.from_persisted_config(name=f"{name}_gate", payload=gate.to_persisted_config()),
                gate,
            ),
            expert_nodes=[
                _fresh_like(expert, f"{name}_expert_{index}") for index, expert in enumerate(node.expert_nodes)
            ],
        )
    else:
        raise ValueError(f"A layer whose ffn_node is a {type(node).__name__} cannot start at zero output")
    _adopt_settings(node, fresh)
    return fresh


def _feed_forward_stacks(node: Node) -> Iterator[tuple[torch.nn.Module, Node]]:
    """Yield the feed-forward stacks of a layer, or of its ``ffn_node``, with the node that owns each."""

    for visit in walk_child_nodes([node]):
        current = visit.node
        if isinstance(current, (FeedForwardBlock, FFNExpertNode)):
            yield cast(torch.nn.Module, current.model), current
        elif isinstance(current, (EncoderLayer, DecoderLayer)) and getattr(current, "ffn_node", None) is None:
            yield current.ffn, current


def _layer_with_feed_forward(node: Node, operation: str) -> EncoderLayer | DecoderLayer:
    """Return ``node`` if it is an encoder or decoder layer with feed-forward layers, else raise."""

    if isinstance(node, (EncoderLayer, DecoderLayer)) and not isinstance(node, SparseTopKEncoderPopulationLayerNode):
        return node
    raise ValueError(
        f"{operation} takes {_FEED_FORWARD_TYPES}, got {type(node).__name__} {getattr(node, 'name', node)!r}"
    )


def _own_feed_forward_layer(node: Node, operation: str) -> EncoderLayer:
    """Return ``node`` if it is an encoder layer with feed-forward layers of its own, else raise."""

    layer = _layer_with_feed_forward(node, operation)
    if not isinstance(layer, EncoderLayer):
        raise ValueError(f"{operation} cannot give the DecoderLayer {layer.name!r} a mixture: it takes no ffn_node")
    if layer.ffn_node is not None:
        raise ValueError(
            f"{operation} needs a layer with feed-forward layers of its own, but {layer.name!r} has the ffn_node "
            f"{layer.ffn_node.name!r}"
        )
    return layer


def _feed_forward_layers(
    stack: torch.nn.Module, owner: Node
) -> tuple[torch.nn.Linear, torch.nn.Module, torch.nn.Linear]:
    """Return the input projection, activation and output projection of a feed-forward stack.

    The stack is dense, ``Linear, activation, Dropout, Linear``, or a :class:`GatedFeedForward`,
    whose input projection computes the gate, then the up projection.
    """

    if isinstance(stack, GatedFeedForward):
        return stack.gate_up_proj, stack.activation, stack.down_proj
    if not (
        isinstance(stack, torch.nn.Sequential)
        and len(stack) == 4
        and isinstance(stack[0], torch.nn.Linear)
        and isinstance(stack[3], torch.nn.Linear)
    ):
        raise ValueError(
            f"Node {owner.name!r} has no feed-forward stack of Linear, activation, Dropout and Linear, "
            "nor a gated one"
        )
    return stack[0], stack[1], stack[3]


def _expert_copies(
    stack: torch.nn.Module,
    owner: Node,
    *,
    name: str,
    indices: Iterable[int],
    dropout_p: float,
    activation: Any,
    noise_std: float,
    generator: torch.Generator | None,
) -> list[Node]:
    """Return :class:`FFNExpertNode` copies of the feed-forward ``stack``, named ``f"{name}_expert_{index}"``, with noise."""

    first, _, second = _feed_forward_layers(stack, owner)
    experts: list[Node] = []
    for index in indices:
        # The copied weights replace the expert's initial ones, which a generator draws all the same
        with _initial_weights_from(generator):
            expert = FFNExpertNode(
                name=f"{name}_expert_{index}",
                d_model=first.in_features,
                d_ff=_hidden_units(stack, owner),
                dropout_p=dropout_p,
                activation=cast(Any, activation),
                gated_ffn=_is_gated(stack),
                ffn_bias=first.bias is not None,
            )
        _place_like(expert, first.weight)
        expert_model = cast(torch.nn.Module, expert.model)
        expert_first, _, expert_second = _feed_forward_layers(expert_model, expert)
        _copy_linear(first, expert_first)
        _copy_linear(second, expert_second)
        _add_noise(expert_model, noise_std, generator)
        experts.append(expert)
    return experts


def _mixture_of_copies(
    stack: torch.nn.Module,
    *,
    name: str,
    top_k: int,
    capacity_factor: float,
    experts: list[Node],
    generator: torch.Generator | None,
) -> SparseTopKMoELayerNode:
    """Return a mixture of ``experts`` with a new router, placed like ``stack`` and in its training mode.

    The router's initial weights are drawn from ``generator``, by default from the global stream.
    """

    reference = next(stack.parameters())
    with _initial_weights_from(generator):
        gating_node = SoftmaxGatingNode(name=f"{name}_gate", d_model=reference.shape[-1], num_experts=len(experts))
        _place_like(gating_node, reference)
        mixture = SparseTopKMoELayerNode(
            name=name,
            d_model=gating_node.d_model,
            num_experts=len(experts),
            top_k=top_k,
            capacity_factor=float(capacity_factor),
            gating_node=gating_node,
            expert_nodes=experts,
        )
    _set_training_mode(mixture, stack.training)
    return mixture


def _check_head_growth(layer: Node, num_heads: Any, num_kv_heads: Any) -> tuple[int, int]:
    """Return the query and the key and value heads :func:`add_attention_heads` gives ``layer``, after checking them."""

    if type(layer) not in (EncoderLayer, CausalEncoderLayer):
        raise ValueError(
            f"add_attention_heads takes an EncoderLayer or a CausalEncoderLayer, got {type(layer).__name__} "
            f"{layer.name!r}"
        )
    layer = cast(EncoderLayer, layer)
    heads = _validate_count("num_heads", num_heads)
    _refuse_quantized(layer, "add_attention_heads")
    old_heads, old_kv_heads = layer.num_heads, layer.num_kv_heads
    if heads <= old_heads:
        raise ValueError(f"num_heads must be larger than the {old_heads} heads of {layer.name!r}, got {heads}")
    if num_kv_heads is None:
        num_kv_heads = heads if old_kv_heads == old_heads else old_kv_heads
    kv_heads = _validate_count("num_kv_heads", num_kv_heads)
    old_group = old_heads // old_kv_heads
    if kv_heads < old_kv_heads or heads % kv_heads or heads // kv_heads < old_group:
        raise ValueError(
            f"num_kv_heads={kv_heads} must be at least the {old_kv_heads} key and value heads of {layer.name!r} "
            f"and divide num_heads={heads} into groups of at least its {old_group} query heads each"
        )
    return heads, kv_heads


def _refuse_quantized(node: Any, operation: str) -> None:
    """Raise if ``node`` or one of its child nodes has quantised layers, whose weights no transformation changes."""

    if not isinstance(node, Node):
        return
    for visit in walk_child_nodes([node]):
        model = visit.node.model
        if model is not None and any(isinstance(module, QuantizedLinear) for module in model.modules()):
            raise ValueError(
                f"{operation} cannot change quantised layers, and {visit.node.name!r} has some: "
                "transform the network before quantising it"
            )


def _is_gated(stack: torch.nn.Module) -> bool:
    """Return whether ``stack`` is a gated feed-forward layer."""

    return isinstance(stack, GatedFeedForward)


def _hidden_units(stack: torch.nn.Module, owner: Node) -> int:
    """Return the number of hidden units of a feed-forward stack."""

    return int(_feed_forward_layers(stack, owner)[2].in_features)


def _copy_linear(source: torch.nn.Linear, target: torch.nn.Linear) -> None:
    """Copy the weights of ``source`` into ``target`` of the same shape, and its bias, or zeros where it has none.

    Each copied parameter requires gradients as the one it copies does; a bias of zeros as the weight does.
    """

    with torch.no_grad():
        target.weight.copy_(source.weight)
        if target.bias is not None:
            if source.bias is None:
                target.bias.zero_()
            else:
                target.bias.copy_(source.bias)
    target.weight.requires_grad_(source.weight.requires_grad)
    if target.bias is not None:
        target.bias.requires_grad_((source.bias if source.bias is not None else source.weight).requires_grad)


def _set_linear(linear: torch.nn.Linear, weight: Tensor, bias: Tensor | None = None) -> None:
    """Give ``linear`` new parameters of the given values, keeping its bias when ``bias`` is None."""

    linear.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=linear.weight.requires_grad)
    if bias is not None and linear.bias is not None:
        linear.bias = torch.nn.Parameter(bias.detach().clone(), requires_grad=linear.bias.requires_grad)
    linear.out_features, linear.in_features = int(weight.shape[0]), int(weight.shape[1])


def _units_add_nothing(
    first: torch.nn.Linear, activation: torch.nn.Module, second: torch.nn.Linear, units: Tensor, *, gated: bool
) -> bool:
    """Return whether the hidden ``units`` add nothing to the outputs.

    A unit adds nothing with zero output weights, or zero input weights and zero activation at
    its bias, or in a gated layer zero weights and bias of its up projection.
    """

    def bias(rows: Tensor) -> Tensor:
        """Return the input projection's bias at ``rows``, or zeros where it has none."""

        return first.bias[rows] if first.bias is not None else first.weight.new_zeros(len(rows))

    silent = (second.weight[:, units] == 0).all(dim=0)
    silent |= (first.weight[units] == 0).all(dim=1) & (activation(bias(units)) == 0)
    if gated:
        up = units + second.in_features
        silent |= (first.weight[up] == 0).all(dim=1) & (bias(up) == 0)
    return bool(silent.all())


def _add_noise(module: torch.nn.Module, std: float, generator: torch.Generator | None) -> None:
    """Add normal noise of standard deviation ``std`` to every floating-point parameter of ``module``."""

    if std == 0:
        return
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.is_floating_point():
                noise = torch.randn(parameter.shape, generator=generator, device=_generator_device(generator))
                parameter.add_(noise.mul_(std).to(parameter))


def _place_like(node: Node, reference: Tensor) -> None:
    """Move the module of ``node``, a node built anew, to the device and floating dtype of ``reference``.

    The module holds those of the child nodes that ``node`` owns, such as a mixture's router and
    experts, but not that of a node it holds by reference, such as a layer's ``ffn_node``, which
    stays where it is. Experts placed on devices of their own (see
    :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`) stay there and take the
    dtype alone, as when a network moves.
    """

    model = node.model
    if model is None:
        return

    def convert(tensor: Tensor) -> Tensor:
        """Return ``tensor``, if it is floating-point in the dtype of ``reference``, on its own device."""

        return tensor.to(dtype=reference.dtype) if tensor.is_floating_point() else tensor

    with keeping_placed_nodes([node], convert):
        model.to(device=reference.device, dtype=reference.dtype)


def _adopt_settings(source: Node, target: Node) -> None:
    """Give ``target`` the schema reuse, statistics switch and own values of the run settings of ``source``.

    Only the run settings ``target`` takes carry over, and none that is never saved, such as
    ``kv_cache``; the statistics switch, only when ``target`` counts statistics.
    """

    target.schema_reuse = source.schema_reuse
    for name, value in source._own_run_settings.items():
        if name in type(target).RUN_SETTINGS and name not in UNSAVED_RUN_SETTINGS:
            setattr(target, name, value)
    if source.statistics_enabled and type(target).STATISTICS:
        target.statistics_enabled = True


def _keep_state(source: Node, target: Node) -> None:
    """Give ``target``, a node built anew in the place of ``source``, what a copy of ``source`` would keep.

    That is the description, metadata and history of ``source`` (see
    :meth:`~neubau.node_types.base_node.Node.clone`), its statistics when ``target`` counts them
    in counters of the same shapes, and whether each parameter requires gradients. Otherwise
    ``target`` counts its statistics from zero, and so do those its history records since the
    parent state.
    """

    target.description, target.metadata = source.description, copy.deepcopy(source.metadata)
    if "_history" in source.__dict__:
        target.__dict__["_history"] = copy.deepcopy(source.__dict__["_history"])
    counters: dict[str, Tensor] = source.__dict__.get("_statistics_counters", {})
    shapes = target._statistics_counter_shapes()
    if counters and all(tuple(counter.shape) == shapes.get(name) for name, counter in counters.items()):
        for store in ("_statistics_counters", "_statistics_saved", "_statistics_reset"):
            if store in source.__dict__:
                target.__dict__[store] = copy.deepcopy(source.__dict__[store])
    if source.model is not None and target.model is not None:
        _keep_requires_grad(source.model, target.model)


def _keep_requires_grad(source: torch.nn.Module, target: torch.nn.Module) -> None:
    """Make each parameter of ``target`` require gradients as the parameter of the same name in ``source`` does."""

    required = {name: parameter.requires_grad for name, parameter in source.named_parameters()}
    for name, parameter in target.named_parameters():
        if name in required:
            parameter.requires_grad_(required[name])


def _remap_counts(node: Node, name: str, shape: tuple[int, ...], remap: Callable[[Tensor], Tensor]) -> None:
    """Give the statistics counter ``name`` of ``node``, a copy whose units changed, the counts ``remap`` gives.

    ``remap`` maps counts of ``shape``, one entry per unit of the original, such as a hidden unit,
    to those of the copy's units: the counts of a kept unit move with it, and a new unit's are
    zero. It applies to the counter and to the counts the node's history and resets set aside
    for it, so that the statistics since the parent state stay consistent. Counts of another
    shape are left as they are, and the next count starts them again.
    """

    for store in ("_statistics_counters", "_statistics_saved", "_statistics_reset"):
        counts: dict[str, Tensor] = node.__dict__.get(store, {})
        if name in counts and tuple(counts[name].shape) == shape:
            counts[name] = remap(counts[name])


def _generator_device(generator: torch.Generator | None) -> torch.device:
    """Return the device on which ``generator`` draws."""

    return torch.device("cpu") if generator is None else generator.device


@contextlib.contextmanager
def _initial_weights_from(generator: torch.Generator | None) -> Iterator[None]:
    """Let the modules built in the block draw their initial weights from ``generator``.

    PyTorch's modules draw their initial weights from the global stream of the CPU. For the
    block that stream continues ``generator``, which afterwards stands where the block stopped
    drawing, and then gets its own state back: the same generator gives the same weights, and
    the global stream is left as it was. A generator of another device cannot lend its state to
    the CPU's stream and gives the block's stream its seed instead. Nothing in the block may
    draw from ``generator`` itself, whose state is on loan. Without a generator the block draws
    from the global stream, as modules do. The global stream is the process's: not for threads
    that draw from it at the same time.
    """

    if generator is None:
        yield
        return
    global_state = torch.default_generator.get_state()
    on_cpu = generator.device.type == "cpu"
    if on_cpu:
        torch.default_generator.set_state(generator.get_state())
    else:
        seed = torch.randint(2**62, (1,), generator=generator, device=generator.device)
        torch.default_generator.manual_seed(int(seed.item()))
    try:
        yield
    finally:
        if on_cpu:
            generator.set_state(torch.default_generator.get_state())
        torch.default_generator.set_state(global_state)


@contextlib.contextmanager
def _evaluation_mode(objects: Sequence[Node | Network]) -> Iterator[None]:
    """Run without gradients with every module of the nodes and networks in evaluation mode, then restore the modes."""

    modules: dict[int, tuple[torch.nn.Module, bool]] = {}
    for item in objects:
        roots: list[torch.nn.Module] = [item] if isinstance(item, Network) else []
        nodes = list(item.nodes.values()) if isinstance(item, Network) else [item]
        roots += [
            visit.node.model for visit in walk_child_nodes(nodes) if getattr(visit.node, "model", None) is not None
        ]
        for root in roots:
            for module in root.modules():
                modules.setdefault(id(module), (module, module.training))
    try:
        for module, _ in modules.values():
            module.training = False
        with torch.no_grad():
            yield
    finally:
        for module, training in modules.values():
            module.training = training


def _validate_count(name: str, value: Any) -> int:
    """Return ``value`` if it is an integer of at least 1."""

    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def _validate_index(name: str, value: Any) -> int:
    """Return ``value`` if it is an integer of at least 0."""

    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return int(value)


def _validate_capacity_factor(value: Any) -> float:
    """Return ``value`` as a float if it is a finite number, a mixture's ``capacity_factor``; 0 or less sets no limit."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"capacity_factor must be a finite number, got {value!r}")
    return float(value)


def _validate_non_negative(name: str, value: Any) -> float:
    """Return ``value`` as a float if it is a finite number of at least 0."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


__all__ = [
    "Transformation",
    "add_attention_heads",
    "dense_to_moe",
    "dense_to_shared_moe",
    "dropped_pairs",
    "insert_node",
    "learned_to_rotary",
    "output_drift",
    "post_norm_to_pre_norm",
    "prune_feed_forward",
    "replace_ffn_node",
    "replace_node",
    "split_expert",
    "widen_feed_forward",
    "zero_output_layer",
]
