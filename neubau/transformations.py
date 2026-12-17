"""Transformations of trained nodes: wider, narrower and deeper layers, and mixtures of experts.

Each transformation returns a new node, built from a copy of the original, which stays as it
was, and says whether the new node keeps the original's function exactly (see
:class:`Transformation`). :func:`replace_node` puts a transformed node in the place of the
original in a network, and :func:`insert_node` adds one, such as a layer from
:func:`zero_output_layer`, to a stack. :func:`output_drift` measures how far the outputs move;
approximate transformations need a short repair by training.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Generic, TypeVar, cast
import contextlib
import copy
import math

import torch
from torch import Tensor

from neubau.network import Connection, Network
from neubau.node_types.base_node import Node
from neubau.node_types.moe import FFNExpertNode, MoELayerNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types.population import (
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
)
from neubau.node_types.transformer_blocks import CausalEncoderLayer, DecoderLayer, EncoderLayer, FeedForwardBlock
from neubau.run_settings import UNSAVED_RUN_SETTINGS
from neubau.utils import walk_child_nodes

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
    layers, or those of its ``ffn_node``). The new hidden units come after the old ones. Their
    output weights are zero, so the node keeps its function exactly. Their biases are zero and
    their input weights are drawn from a normal distribution with standard deviation
    ``init_std``, by default that of the layer's trained input weights, using ``generator``.
    The output weights get gradients at once and the input weights after the first update;
    with ``init_std=0`` the new units output zero and get no gradients, so they never learn.
    """

    # Validate inputs
    d_ff = _validate_count("d_ff", d_ff)
    if init_std is not None:
        init_std = _validate_non_negative("init_std", init_std)

    def widen(stack: torch.nn.Sequential, owner: Node) -> bool:
        first, _, second = _feed_forward_layers(stack, owner)
        extra = d_ff - first.out_features
        if extra <= 0:
            raise ValueError(
                f"d_ff must be larger than the {first.out_features} hidden units of {owner.name!r}, got {d_ff}"
            )
        with torch.no_grad():
            std = float(first.weight.float().std()) if init_std is None else init_std
            rows = torch.randn(
                (extra, first.in_features), generator=generator, device=_generator_device(generator)
            ).mul_(std)
            first_bias = None if first.bias is None else torch.cat([first.bias, first.bias.new_zeros(extra)])
            _set_linear(first, torch.cat([first.weight, rows.to(first.weight)]), first_bias)
            _set_linear(second, torch.cat([second.weight, second.weight.new_zeros(second.out_features, extra)], 1))
        return True

    widened, _ = _edit_feed_forward(node, widen, "widen_feed_forward")
    return Transformation(
        cast(NodeT, widened),
        True,
        "The new hidden units have zero output weights, so they add nothing to the outputs until they train.",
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
    input weights and bias and the norm of their output weights. The kept units keep their order.

    Pruning keeps the function exactly only when no removed unit adds anything to the outputs:
    its output weights are zero, or its input weights are zero and its activation is zero at its
    bias, as for units that :func:`widen_feed_forward` added with ``init_std=0``. ``exact``
    reports this check. Otherwise the outputs move; :func:`output_drift` measures how far.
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

    def prune(stack: torch.nn.Sequential, owner: Node) -> bool:
        first, activation, second = _feed_forward_layers(stack, owner)
        hidden = first.out_features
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
                scores = inputs.norm(dim=1) * second.weight.float().norm(dim=0)
                order = torch.argsort(scores, descending=True, stable=True)
                kept, removed = order[:keep_count].sort().values, order[keep_count:].sort().values
            exact = _units_add_nothing(first, activation, second, removed)
            _set_linear(first, first.weight[kept], None if first.bias is None else first.bias[kept])
            _set_linear(second, second.weight[:, kept])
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
) -> Transformation[Node]:
    """Turn a dense feed-forward layer into a :class:`SparseTopKMoELayerNode` of copies of it.

    ``node`` is a :class:`FeedForwardBlock` or an :class:`FFNExpertNode`, which becomes a
    mixture of the same name, or an encoder or causal encoder layer with its own feed-forward
    layers, whose copy gets the mixture, named ``f"{name}_moe"``, as its ``ffn_node``. Every
    expert is a copy of the feed-forward layers, plus normal noise of standard deviation
    ``noise_std`` drawn with ``generator``. The router starts with the initial weights of a new
    :class:`SoftmaxGatingNode`; ``top_k`` and ``capacity_factor`` are the mixture's.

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
    """

    # Validate inputs
    num_experts = _validate_count("num_experts", num_experts)
    top_k = _validate_count("top_k", top_k)
    noise_std = _validate_non_negative("noise_std", noise_std)
    if isinstance(capacity_factor, bool) or not isinstance(capacity_factor, Real):
        raise ValueError(f"capacity_factor must be a number, got {capacity_factor!r}")
    layer: EncoderLayer | None = None
    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        stack, name = cast(torch.nn.Sequential, node.model), node.name
        d_model, d_ff, dropout_p, activation = node.d_model, node.d_ff, node.dropout_p, node.activation
    else:
        layer = _own_feed_forward_layer(node, "dense_to_moe")
        stack, name = layer.ffn, f"{layer.name}_moe"
        d_model, d_ff, dropout_p, activation = layer.d_model, layer.d_ff, layer.ffn_dropout_p, layer.activation
    first, _, _ = _feed_forward_layers(stack, node)

    # Build the router and the experts
    gating_node = SoftmaxGatingNode(name=f"{name}_gate", d_model=d_model, num_experts=num_experts)
    _place_like(gating_node, first.weight)
    expert_nodes: list[Node] = []
    for index in range(num_experts):
        expert = FFNExpertNode(
            name=f"{name}_expert_{index}",
            d_model=d_model,
            d_ff=d_ff,
            dropout_p=dropout_p,
            activation=cast(Any, activation),
        )
        expert.model = copy.deepcopy(stack)
        _add_noise(expert.model, noise_std, generator)
        expert_nodes.append(expert)
    mixture = SparseTopKMoELayerNode(
        name=name,
        d_model=d_model,
        num_experts=num_experts,
        top_k=top_k,
        capacity_factor=float(capacity_factor),
        gating_node=gating_node,
        expert_nodes=expert_nodes,
    )

    # Assemble the result
    transformed: Node
    if layer is None:
        _adopt_settings(node, mixture)
        mixture.description, mixture.metadata = node.description, copy.deepcopy(node.metadata)
        transformed = mixture
    else:
        copied = layer.clone()
        copied.ffn_node = mixture
        copied._build_model()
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

    def split(mixture: MoELayerNode) -> MoELayerNode:
        experts = list(mixture.expert_nodes)
        if expert >= len(experts):
            raise ValueError(f"expert must be below the {len(experts)} experts of {mixture.name!r}, got {expert}")
        gate = mixture.gating_node
        linear = cast(torch.nn.Linear, gate.model)
        if linear.bias is None:
            raise ValueError(f"split_expert needs a router with a bias, but {gate.name!r} has none")

        # The router: the new expert's row copies the split expert's, and both lose log 2
        new_gate = SoftmaxGatingNode(
            name=gate.name,
            d_model=gate.d_model,
            num_experts=gate.num_experts + 1,
            router_dtype=gate.router_dtype,
            use_noisy_gating=gate.use_noisy_gating,
        )
        _adopt_settings(gate, new_gate)
        new_gate.description, new_gate.metadata = gate.description, copy.deepcopy(gate.metadata)
        with torch.no_grad():
            bias = torch.cat([linear.bias, linear.bias[expert : expert + 1]])
            bias[expert] -= math.log(2.0)
            bias[-1] -= math.log(2.0)
            new_linear = cast(torch.nn.Linear, new_gate.model)
            _set_linear(new_linear, torch.cat([linear.weight, linear.weight[expert : expert + 1]]), bias)
            new_linear.requires_grad_(linear.weight.requires_grad)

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


def zero_output_layer(template: LayerT, *, name: str) -> Transformation[LayerT]:
    """Return a new layer like ``template`` whose attention and feed-forward branches start at zero output.

    ``template`` is an :class:`EncoderLayer` or a :class:`CausalEncoderLayer`. The new layer,
    named ``name``, has the template's type, options and own run settings and new initial
    weights; with an ``ffn_node`` it gets a new node of the same kind, named ``f"{name}_moe"``
    for a mixture and ``f"{name}_ffn"`` otherwise. The output projection of its attention and
    the output layer of every feed-forward stack are zero, weights and biases, so both
    residual branches add zero. They get gradients at once, and the other new weights after
    the first update.

    A pre-norm layer then passes its input through unchanged, so inserting it into a pre-norm
    stack (see :func:`insert_node`) keeps the network's function exactly. A post-norm layer
    still applies its two layer norms, ``norm2(norm1(x))``, which changes ``x`` unless every
    position of ``x`` already has zero mean and unit variance: not exact. Inserted after the
    last layer of a stack that ends in a layer norm, it changes the outputs only slightly,
    since that norm normalises ``x`` anyway; between two layers it changes them more.
    """

    # Validate inputs
    if type(template) not in (EncoderLayer, CausalEncoderLayer):
        raise ValueError(
            "zero_output_layer takes an EncoderLayer or a CausalEncoderLayer, got "
            f"{type(template).__name__} {template.name!r}"
        )
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty string, got {name!r}")

    # Build the layer
    child = template.ffn_node
    new_child = None
    if child is not None:
        new_child = _fresh_like(child, f"{name}_moe" if isinstance(child, MoELayerNode) else f"{name}_ffn")
    options = type(template)._options_from_payload(template.to_persisted_config())
    layer = cast(LayerT, type(template)(name=name, ffn_node=new_child, **options))
    _adopt_settings(template, layer)
    _place_like(layer, template.self_attn.in_proj_weight)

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
    ``norm_first=False``. Each copy keeps its layer's attention and feed-forward weights (an
    ``ffn_node`` stays shared) and takes ``norm_first=True``. The layer norms move by half a
    layer: in a post-norm stack ``norm1`` normalises what the feed-forward layers read and
    ``norm2`` what the next layer's attention reads, so each copy's ``norm2`` takes the weights
    of its layer's ``norm1``, and its ``norm1`` those of the previous layer's ``norm2``. The
    first copy's ``norm1`` starts as a plain layer norm (weight 1, bias 0), and the last
    layer's ``norm2`` has no counterpart. A pre-norm stack needs one layer norm after its last
    layer; the encoder builders add one for both norm placements (``encoder_ln``).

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

    # Copy the layers and move their norms
    results: list[Transformation[LayerT]] = []
    for index, layer in enumerate(layers):
        copied = cast(LayerT, layer.clone())
        copied.norm_first = True
        with torch.no_grad():
            copied.norm2.load_state_dict(layer.norm1.state_dict())
            if index == 0:
                cast(torch.nn.LayerNorm, copied.norm1).reset_parameters()
            else:
                copied.norm1.load_state_dict(layers[index - 1].norm2.state_dict())
        results.append(
            Transformation(
                copied,
                False,
                "Not exact: the residual stream is no longer normalised after every layer; repair by training.",
            )
        )
    return results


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
    another node's. Other networks and parent nodes that hold the replaced node keep it, and an
    optimiser over the network's parameters needs the new ones.
    """

    # Validate inputs
    if key not in network.nodes:
        raise ValueError(f"Network '{network.name}' has no node {key!r}; available nodes: {sorted(network.nodes)}")
    if not isinstance(node, Node):
        raise ValueError(f"node must be a Node, got {type(node).__name__}")

    # Replace the node and carry its run settings over
    previous = network.nodes[key]
    _restructure(network, {**network.nodes, key: node}, network.connections)
    _take_training_mode(network, node)
    records = network._node_run_settings
    targets = {visit.child_path: visit.node for visit in walk_child_nodes([node])}
    for visit in walk_child_nodes([previous]):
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
    ``ValueError``, and leaves the network unchanged, when ``node`` does not fit or ``key`` or
    its name is taken.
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
    _take_training_mode(network, node)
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


def _take_training_mode(network: Network, node: Node) -> None:
    """Put the modules of ``node`` and its child nodes in the training mode of ``network``."""

    for visit in walk_child_nodes([node]):
        if visit.node.model is not None:
            visit.node.model.train(network.training)


def _restructure(network: Network, nodes: dict[str, Node], connections: dict[str, list[Connection]]) -> None:
    """Give ``network`` new nodes and connections, or raise and leave it unchanged if they do not fit."""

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


def _edit_feed_forward(
    node: Node, edit: Callable[[torch.nn.Sequential, Node], bool], operation: str
) -> tuple[Node, bool]:
    """Return a copy of ``node`` in whose feed-forward stacks ``edit`` changed, and whether every edit was exact.

    ``edit`` changes a stack of the copy in place and returns whether it kept the stack's function.
    """

    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        copied = cast(FeedForwardBlock | FFNExpertNode, node.clone())
        stack = cast(torch.nn.Sequential, copied.model)
        exact = edit(stack, copied)
        copied.d_ff = int(cast(torch.nn.Linear, stack[0]).out_features)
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
        cast(EncoderLayer, copied_layer)._build_model()
        return copied_layer, exact
    stack = cast(torch.nn.Sequential, cast(EncoderLayer | DecoderLayer, copied_layer).ffn)
    exact = edit(stack, copied_layer)
    cast(EncoderLayer | DecoderLayer, copied_layer).d_ff = int(cast(torch.nn.Linear, stack[0]).out_features)
    return copied_layer, exact


def _edit_mixture(node: Node, edit: Callable[[MoELayerNode], MoELayerNode], operation: str) -> Node:
    """Return ``edit``'s new mixture for a mixture, or a copy of a layer with it as its ``ffn_node``."""

    mixture = _mixture_of(node, operation)
    new_mixture = edit(mixture)
    if mixture is node:
        return new_mixture
    copied = cast(EncoderLayer, node.clone())
    copied.ffn_node = new_mixture
    if isinstance(copied, SparseTopKCausalEncoderPopulationLayerNode):
        copied.num_experts = len(new_mixture.expert_nodes)
    copied._build_model()
    return copied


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
    mixture: MoELayerNode, *, name: str, gating_node: SoftmaxGatingNode, expert_nodes: list[Node]
) -> MoELayerNode:
    """Return a mixture of the type and settings of ``mixture`` over the given router and experts."""

    new: MoELayerNode
    if isinstance(mixture, SparseTopKMoELayerNode):
        new = SparseTopKMoELayerNode(
            name=name,
            d_model=mixture.d_model,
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
    if name == mixture.name:
        new.description, new.metadata = mixture.description, copy.deepcopy(mixture.metadata)
    return new


def _fresh_like(node: Node, name: str) -> Node:
    """Return a new node, named ``name``, of the type and configuration of ``node``, with new weights."""

    fresh: Node
    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        fresh = type(node).from_persisted_config(name=name, payload=node.to_persisted_config())
    elif isinstance(node, MoELayerNode):
        gate = node.gating_node
        fresh = _mixture_like(
            node,
            name=name,
            gating_node=SoftmaxGatingNode.from_persisted_config(
                name=f"{name}_gate", payload=gate.to_persisted_config()
            ),
            expert_nodes=[
                _fresh_like(expert, f"{name}_expert_{index}") for index, expert in enumerate(node.expert_nodes)
            ],
        )
    else:
        raise ValueError(f"A layer whose ffn_node is a {type(node).__name__} cannot start at zero output")
    _adopt_settings(node, fresh)
    return fresh


def _feed_forward_stacks(node: Node) -> Iterator[tuple[torch.nn.Sequential, Node]]:
    """Yield the feed-forward stacks of a layer, or of its ``ffn_node``, with the node that owns each."""

    for visit in walk_child_nodes([node]):
        current = visit.node
        if isinstance(current, (FeedForwardBlock, FFNExpertNode)):
            yield cast(torch.nn.Sequential, current.model), current
        elif isinstance(current, (EncoderLayer, DecoderLayer)) and getattr(current, "ffn_node", None) is None:
            yield cast(torch.nn.Sequential, current.ffn), current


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
    """Return the input layer, activation and output layer of a ``Linear, activation, Dropout, Linear`` stack."""

    if not (
        isinstance(stack, torch.nn.Sequential)
        and len(stack) == 4
        and isinstance(stack[0], torch.nn.Linear)
        and isinstance(stack[3], torch.nn.Linear)
    ):
        raise ValueError(f"Node {owner.name!r} has no feed-forward stack of Linear, activation, Dropout and Linear")
    return stack[0], stack[1], stack[3]


def _set_linear(linear: torch.nn.Linear, weight: Tensor, bias: Tensor | None = None) -> None:
    """Give ``linear`` new parameters of the given values, keeping its bias when ``bias`` is None."""

    linear.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=linear.weight.requires_grad)
    if bias is not None and linear.bias is not None:
        linear.bias = torch.nn.Parameter(bias.detach().clone(), requires_grad=linear.bias.requires_grad)
    linear.out_features, linear.in_features = int(weight.shape[0]), int(weight.shape[1])


def _units_add_nothing(
    first: torch.nn.Linear, activation: torch.nn.Module, second: torch.nn.Linear, units: Tensor
) -> bool:
    """Return whether the hidden ``units`` add nothing: zero output weights, or zero input and activation at the bias."""

    silent_outputs = (second.weight[:, units] == 0).all(dim=0)
    silent_inputs = (first.weight[units] == 0).all(dim=1)
    bias = first.bias[units] if first.bias is not None else first.weight.new_zeros(len(units))
    return bool((silent_outputs | (silent_inputs & (activation(bias) == 0))).all())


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
    """Move the modules of ``node`` and its child nodes to the device and floating dtype of ``reference``."""

    for visit in walk_child_nodes([node]):
        model = getattr(visit.node, "model", None)
        if model is not None:
            model.to(device=reference.device, dtype=reference.dtype)


def _adopt_settings(source: Node, target: Node) -> None:
    """Give ``target`` the schema reuse of ``source`` and its own values of the run settings both take."""

    target.schema_reuse = source.schema_reuse
    for name, value in source._own_run_settings.items():
        if name in type(target).RUN_SETTINGS and name not in UNSAVED_RUN_SETTINGS:
            setattr(target, name, value)


def _generator_device(generator: torch.Generator | None) -> torch.device:
    """Return the device on which ``generator`` draws."""

    return torch.device("cpu") if generator is None else generator.device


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


def _validate_non_negative(name: str, value: Any) -> float:
    """Return ``value`` as a float if it is a finite number of at least 0."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


__all__ = [
    "Transformation",
    "dense_to_moe",
    "dropped_pairs",
    "insert_node",
    "output_drift",
    "post_norm_to_pre_norm",
    "prune_feed_forward",
    "replace_node",
    "split_expert",
    "widen_feed_forward",
    "zero_output_layer",
]
