from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from neubau import (
    CausalEncoderLayer,
    DecoderLayer,
    EncoderLayer,
    FeedForwardBlock,
    FFNExpertNode,
    GatedFeedForward,
    InputNode,
    LayerNormNode,
    MoELayerNode,
    Network,
    Node,
    OutputNode,
    PositionalEncodingNode,
    SoftmaxGatingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
    add_attention_heads,
    dense_to_moe,
    dense_to_shared_moe,
    dropped_pairs,
    learned_to_rotary,
    output_drift,
    post_norm_to_pre_norm,
    prune_feed_forward,
    quantize,
    split_expert,
    widen_feed_forward,
    zero_output_layer,
)
from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.utils import make_causal_mask, walk_child_nodes

D_MODEL, HEADS, D_FF, SEQ = 8, 2, 16, 5
# Outputs of exact transformations agree up to float32 rounding
EXACT = 1e-5
# The layer options of open models: grouped-query attention, QK-norm, rotary positions, RMS norms, SwiGLU
OPEN_OPTIONS: dict[str, Any] = {
    "num_kv_heads": 1,
    "qk_norm": True,
    "rotary": True,
    "attention_bias": False,
    "norm": "rms",
    "gated_ffn": True,
    "ffn_bias": False,
}


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _hidden(batch: int = 3) -> torch.Tensor:
    return torch.randn(batch, SEQ, D_MODEL)


def _pad_mask(batch: int = 3) -> torch.Tensor:
    pad_mask = torch.zeros(batch, SEQ, dtype=torch.bool)
    pad_mask[-1, -2:] = True
    return pad_mask


def _train_norms(node: Node) -> None:
    # Give every norm the uneven weights and biases of a trained one
    for visit in walk_child_nodes([node]):
        model = visit.node.model
        if model is None:
            continue
        for module in model.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                with torch.no_grad():
                    cast(torch.Tensor, module.weight).copy_(1 + 0.3 * torch.randn_like(module.weight))
                    if getattr(module, "bias", None) is not None:
                        module.bias.copy_(0.2 * torch.randn_like(module.bias))


def _moe(name: str = "moe", *, num_experts: int = 4, capacity_factor: float = 0.0) -> SparseTopKMoELayerNode:
    return build_sparse_top2_moe_ffn_node(
        name=name, d_model=D_MODEL, d_ff=D_FF, num_experts=num_experts, capacity_factor=capacity_factor
    )


def _dense_moe(name: str = "dense", *, num_experts: int = 3) -> MoELayerNode:
    return MoELayerNode(
        name=name,
        gating_node=SoftmaxGatingNode(name=f"{name}_gate", d_model=D_MODEL, num_experts=num_experts),
        expert_nodes=[FFNExpertNode(name=f"{name}_expert_{i}", d_model=D_MODEL, d_ff=D_FF) for i in range(num_experts)],
    )


def _node(kind: str, *, norm_first: bool = False) -> Node:
    layer_options: dict[str, Any] = {"d_model": D_MODEL, "num_heads": HEADS, "d_ff": D_FF, "norm_first": norm_first}
    node: Node
    if kind == "feed_forward_block":
        node = FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=D_FF, activation="gelu")
    elif kind == "ffn_expert":
        node = FFNExpertNode("expert", d_model=D_MODEL, d_ff=D_FF)
    elif kind == "sparse_moe":
        node = _moe()
    elif kind == "dense_moe":
        node = _dense_moe()
    elif kind == "encoder":
        node = EncoderLayer("encoder", **layer_options)
    elif kind == "causal_encoder":
        node = CausalEncoderLayer("causal", **layer_options)
    elif kind == "causal_encoder_with_moe":
        node = CausalEncoderLayer("causal_moe", ffn_node=_moe("causal_moe_moe"), **layer_options)
    elif kind == "causal_population":
        node = SparseTopKCausalEncoderPopulationLayerNode(
            "population", num_experts=4, capacity_factor=0.0, **layer_options
        )
    elif kind == "decoder":
        node = DecoderLayer("decoder", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF)
    elif kind == "open_causal_encoder":
        # The layer options of Llama and Qwen3
        node = CausalEncoderLayer("open", activation="silu", **layer_options, **OPEN_OPTIONS)
    elif kind == "open_dense_encoder":
        node = EncoderLayer("open_dense", **layer_options, **{**OPEN_OPTIONS, "gated_ffn": False})
    else:
        raise AssertionError(kind)
    _train_norms(node)
    return node


def _arguments(node: Node) -> tuple[Any, ...]:
    x = _hidden()
    if isinstance(node, (CausalEncoderLayer, SparseTopKCausalEncoderPopulationLayerNode)):
        return x, _pad_mask(), make_causal_mask(SEQ)
    if isinstance(node, EncoderLayer):
        return x, _pad_mask()
    if isinstance(node, DecoderLayer):
        return x, None, torch.randn(3, SEQ + 1, D_MODEL), None, make_causal_mask(SEQ)
    return (x,)


def _hidden_sizes(node: Node) -> list[int]:
    sizes = []
    for visit in walk_child_nodes([node]):
        current = visit.node
        if isinstance(current, (FeedForwardBlock, FFNExpertNode)):
            sizes.append(cast(torch.nn.Linear, cast(torch.nn.Sequential, current.model)[0]).out_features)
        elif isinstance(current, (EncoderLayer, DecoderLayer)) and getattr(current, "ffn_node", None) is None:
            if isinstance(current.ffn, GatedFeedForward):
                assert current.ffn.d_ff == current.ffn.down_proj.in_features
                sizes.append(current.ffn.gate_up_proj.out_features // 2)
            else:
                sizes.append(cast(torch.nn.Linear, current.ffn[0]).out_features)
            assert sizes[-1] == current.d_ff
    return sizes


def _stack(node: Node) -> torch.nn.Sequential:
    if isinstance(node, (FeedForwardBlock, FFNExpertNode)):
        return cast(torch.nn.Sequential, node.model)
    return cast(EncoderLayer, node).ffn


def _weights(node: Node) -> dict[str, torch.Tensor]:
    return {
        f"{visit.node.name}.{name}": parameter.detach().clone()
        for visit in walk_child_nodes([node])
        if visit.node.model is not None
        for name, parameter in visit.node.model.named_parameters()
    }


def _distil(original: Node, transformed: Node, arguments: tuple[Any, ...], *, steps: int = 25) -> tuple[float, float]:
    # Train the transformed node towards the original's outputs; return the gap before and after
    transformed_model = cast(torch.nn.Module, transformed.model)
    transformed_model.eval()
    with torch.no_grad():
        target = original(*arguments)[0]
    optimizer = torch.optim.Adam(transformed_model.parameters(), lr=1e-2)
    gaps = []
    for _ in range(steps + 1):
        optimizer.zero_grad()
        gap = (transformed(*arguments)[0] - target).square().mean()
        gaps.append(float(gap.detach()))
        gap.backward()
        optimizer.step()
    return gaps[0], gaps[-1]


ALL_KINDS = [
    "feed_forward_block",
    "ffn_expert",
    "sparse_moe",
    "dense_moe",
    "encoder",
    "causal_encoder",
    "causal_encoder_with_moe",
    "causal_population",
    "decoder",
    "open_causal_encoder",
    "open_dense_encoder",
]


# Widening


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("norm_first", [False, True])
def test_widening_keeps_the_function_exactly(kind: str, norm_first: bool) -> None:
    node = _node(kind, norm_first=norm_first)
    before = _weights(node)
    arguments = _arguments(node)

    result = widen_feed_forward(node, d_ff=24)

    assert result.exact
    assert _hidden_sizes(result.node) == [24] * len(_hidden_sizes(node))
    assert output_drift(node, result.node, *arguments) < EXACT
    # The original is unchanged, and the widened node is a new object
    assert _hidden_sizes(node) == [D_FF] * len(_hidden_sizes(node))
    assert all(torch.equal(value, _weights(node)[name]) for name, value in before.items())
    assert result.node is not node and result.node.object_id != node.object_id
    assert type(result.node) is type(node) and result.node.name == node.name


def test_widened_units_start_with_zero_outputs_and_learn() -> None:
    node = _node("feed_forward_block")
    widened = cast(FeedForwardBlock, widen_feed_forward(node, d_ff=24).node)
    first, second = cast(torch.nn.Linear, _stack(widened)[0]), cast(torch.nn.Linear, _stack(widened)[3])
    assert torch.equal(second.weight[:, D_FF:], torch.zeros(D_MODEL, 8))
    assert torch.equal(cast(torch.Tensor, first.bias)[D_FF:], torch.zeros(8))
    assert float(first.weight[D_FF:].detach().abs().sum()) > 0

    optimizer = torch.optim.SGD(cast(torch.nn.Module, widened.model).parameters(), lr=0.1)
    x, target = _hidden(), _hidden()
    grads = []
    for _ in range(2):
        optimizer.zero_grad()
        (widened(x)[0] - target).square().mean().backward()
        grads.append((first.weight.grad[D_FF:].clone(), second.weight.grad[:, D_FF:].clone()))  # type: ignore[index]
        optimizer.step()
    # The output weights get gradients at once, the input weights after the first update
    assert float(grads[0][1].abs().sum()) > 0
    assert float(grads[0][0].abs().sum()) == 0
    assert float(grads[1][0].abs().sum()) > 0


def test_widening_draws_input_weights_with_the_given_spread_and_generator() -> None:
    node = _node("feed_forward_block")
    silent = cast(FeedForwardBlock, widen_feed_forward(node, d_ff=24, init_std=0.0).node)
    assert torch.equal(cast(torch.nn.Linear, _stack(silent)[0]).weight[D_FF:], torch.zeros(8, D_MODEL))

    first = widen_feed_forward(node, d_ff=24, init_std=0.5, generator=torch.Generator().manual_seed(3)).node
    second = widen_feed_forward(node, d_ff=24, init_std=0.5, generator=torch.Generator().manual_seed(3)).node
    assert torch.equal(_stack(first)[0].weight, _stack(second)[0].weight)


@pytest.mark.parametrize(
    ("node", "options", "message"),
    [
        (lambda: _node("feed_forward_block"), {"d_ff": D_FF}, "larger than the 16 hidden units"),
        (lambda: _node("feed_forward_block"), {"d_ff": 0}, "d_ff must be an integer >= 1"),
        (lambda: _node("feed_forward_block"), {"d_ff": 24, "init_std": -1.0}, "init_std must be"),
        (lambda: LayerNormNode("norm", normalized_shape=D_MODEL), {"d_ff": 24}, "widen_feed_forward takes"),
        (
            lambda: SparseTopKEncoderPopulationLayerNode(
                "population", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, num_experts=2
            ),
            {"d_ff": 24},
            "widen_feed_forward takes",
        ),
    ],
)
def test_widening_rejects_invalid_requests(node: Callable[[], Node], options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        widen_feed_forward(node(), **options)


# Pruning


@pytest.mark.parametrize(
    "kind",
    ["feed_forward_block", "causal_encoder", "sparse_moe", "decoder", "open_causal_encoder", "open_dense_encoder"],
)
def test_pruning_the_units_widening_added_is_exact(kind: str) -> None:
    node = _node(kind)
    widened = widen_feed_forward(node, d_ff=24).node

    result = prune_feed_forward(widened, units=list(range(D_FF, 24)))

    assert result.exact
    assert _hidden_sizes(result.node) == _hidden_sizes(node)
    assert output_drift(node, result.node, *_arguments(node)) < EXACT


def test_pruning_by_norm_removes_silent_units_first_and_exactly() -> None:
    node = _node("feed_forward_block")
    widened = widen_feed_forward(node, d_ff=24, init_std=0.0).node

    result = prune_feed_forward(widened, d_ff=D_FF)

    assert result.exact
    assert torch.equal(_stack(result.node)[0].weight, _stack(node)[0].weight)
    assert torch.equal(_stack(result.node)[3].weight, _stack(node)[3].weight)


def test_pruning_by_norm_keeps_the_units_with_the_largest_weights_and_moves_the_outputs() -> None:
    node = _node("feed_forward_block")
    first, second = cast(torch.nn.Linear, _stack(node)[0]), cast(torch.nn.Linear, _stack(node)[3])
    scores = torch.cat([first.weight, cast(torch.Tensor, first.bias).unsqueeze(-1)], 1).norm(dim=1)
    scores = scores * second.weight.norm(dim=0)
    kept = torch.topk(scores, 10).indices.sort().values

    result = prune_feed_forward(node, d_ff=10)

    assert not result.exact
    assert torch.equal(_stack(result.node)[0].weight, first.weight[kept])
    assert torch.equal(_stack(result.node)[3].weight, second.weight[:, kept])
    arguments = _arguments(node)
    drift = output_drift(node, result.node, *arguments)
    assert 0 < drift < math.inf
    before, after = _distil(node, result.node, arguments)
    assert after < before


def test_pruning_units_of_a_mixture_removes_them_from_every_expert() -> None:
    node = _node("sparse_moe")

    result = prune_feed_forward(node, units=[0, 5])

    assert _hidden_sizes(result.node) == [D_FF - 2] * 4
    mixture = cast(SparseTopKMoELayerNode, result.node)
    for old, new in zip(cast(SparseTopKMoELayerNode, node).expert_nodes, mixture.expert_nodes, strict=True):
        kept = [unit for unit in range(D_FF) if unit not in (0, 5)]
        assert torch.equal(_stack(new)[0].weight, _stack(old)[0].weight[kept])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "exactly one of d_ff and units"),
        ({"d_ff": 4, "units": [0]}, "exactly one of d_ff and units"),
        ({"d_ff": D_FF}, "smaller than the 16 hidden units"),
        ({"units": []}, "at least one hidden unit"),
        ({"units": [1, 1]}, "must not repeat"),
        ({"units": [D_FF]}, "fewer than all 16 hidden units"),
        ({"units": list(range(D_FF))}, "fewer than all 16 hidden units"),
        ({"units": [-1]}, "units must be an integer >= 0"),
    ],
)
def test_pruning_rejects_invalid_requests(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        prune_feed_forward(_node("feed_forward_block"), **options)


# Dense layers to mixtures


@pytest.mark.parametrize("dispatch", ["grouped", "loop", "fixed"])
@pytest.mark.parametrize("top_k", [1, 2, 3])
def test_a_mixture_of_copies_keeps_the_dense_function(dispatch: str, top_k: int) -> None:
    node = _node("feed_forward_block")

    result = dense_to_moe(node, num_experts=4, top_k=top_k)

    assert result.exact
    mixture = cast(SparseTopKMoELayerNode, result.node)
    assert isinstance(mixture, SparseTopKMoELayerNode) and mixture.name == node.name
    assert [expert.name for expert in mixture.expert_nodes] == [f"ffn_expert_{index}" for index in range(4)]
    mixture.dispatch = dispatch  # type: ignore[assignment]
    assert output_drift(node, mixture, _hidden()) < EXACT


@pytest.mark.parametrize("norm_first", [False, True])
def test_a_layer_gets_a_mixture_of_copies_of_its_feed_forward_layers(norm_first: bool) -> None:
    layer = cast(CausalEncoderLayer, _node("causal_encoder", norm_first=norm_first))

    result = dense_to_moe(layer, num_experts=3)

    converted = cast(CausalEncoderLayer, result.node)
    assert result.exact
    assert isinstance(converted.ffn_node, SparseTopKMoELayerNode) and converted.ffn_node.name == "causal_moe"
    assert layer.ffn_node is None
    arguments = _arguments(layer)
    with torch.no_grad():
        before, after = layer(*arguments)[0], converted(*arguments)[0]
    # The mixture gives zero output at padding, where the dense layer computes one
    padding = arguments[1]
    torch.testing.assert_close(after[~padding], before[~padding], rtol=0, atol=EXACT)
    assert output_drift(layer, converted, arguments[0], None, arguments[2]) < EXACT


def test_a_mixture_with_a_capacity_limit_is_exact_only_where_no_expert_drops_tokens() -> None:
    node = _node("feed_forward_block")
    x = torch.randn(4, 12, D_MODEL)

    tight = dense_to_moe(node, num_experts=4, capacity_factor=0.5)
    loose = dense_to_moe(node, num_experts=4, capacity_factor=4.0)

    assert not tight.exact and not loose.exact
    assert "dropped_pairs" in tight.note
    assert dropped_pairs(cast(SparseTopKMoELayerNode, tight.node), x) > 0
    assert output_drift(node, tight.node, x) > 1e-3
    assert dropped_pairs(cast(SparseTopKMoELayerNode, loose.node), x) == 0
    assert output_drift(node, loose.node, x) < EXACT


def test_dropped_pairs_counts_the_pairs_beyond_capacity_and_ignores_padding() -> None:
    mixture = _moe(capacity_factor=1.0)
    x = torch.randn(2, 6, D_MODEL)
    pad_mask = torch.zeros(2, 6, dtype=torch.bool)
    pad_mask[1] = True
    tokens = x[0]
    selected = torch.topk(mixture.gating_node(tokens)[0], 2).indices
    counts = torch.bincount(selected.reshape(-1), minlength=4)
    capacity = int((1.0 * 6 * 2) // 4 + 1)

    assert dropped_pairs(mixture, x, pad_mask) == int((counts - capacity).clamp(min=0).sum())
    assert dropped_pairs(_moe(capacity_factor=0.0), x) == 0
    with pytest.raises(ValueError, match="takes a SparseTopKMoELayerNode"):
        dropped_pairs(cast(Any, _dense_moe()), x)


def test_noisy_experts_move_the_outputs_and_the_experts_and_router_learn() -> None:
    node = _node("feed_forward_block")
    noisy = dense_to_moe(node, num_experts=4, noise_std=0.01, generator=torch.Generator().manual_seed(1))
    assert not noisy.exact
    assert 0 < output_drift(node, noisy.node, _hidden()) < 0.1

    exact = cast(SparseTopKMoELayerNode, dense_to_moe(node, num_experts=4).node)
    optimizer = torch.optim.Adam(cast(torch.nn.Module, exact.model).parameters(), lr=1e-2)
    x, target = torch.randn(4, 12, D_MODEL), torch.randn(4, 12, D_MODEL)
    for _ in range(3):
        optimizer.zero_grad()
        (exact(x)[0] - target).square().mean().backward()
        optimizer.step()
    # The experts received different tokens and grew apart, which gives the router gradients
    first, second = (cast(torch.nn.Linear, _stack(expert)[0]).weight for expert in exact.expert_nodes[:2])
    assert not torch.equal(first, second)
    router = cast(torch.nn.Linear, exact.gating_node.model)
    assert router.weight.grad is not None and float(router.weight.grad.abs().sum()) > 0


@pytest.mark.parametrize(
    ("node", "options", "message"),
    [
        (lambda: _node("causal_encoder_with_moe"), {"num_experts": 4}, "has the ffn_node"),
        (lambda: _node("decoder"), {"num_experts": 4}, "takes no ffn_node"),
        (lambda: _node("feed_forward_block"), {"num_experts": 1}, "num_experts must be >= 2"),
        (lambda: _node("feed_forward_block"), {"num_experts": 2, "top_k": 3}, "top_k must be in"),
        (lambda: _node("feed_forward_block"), {"num_experts": 2, "noise_std": -0.1}, "noise_std must be"),
        (lambda: _node("feed_forward_block"), {"num_experts": 2, "capacity_factor": math.nan}, "must be a finite"),
        (lambda: _node("feed_forward_block"), {"num_experts": 2, "capacity_factor": math.inf}, "must be a finite"),
        (lambda: LayerNormNode("norm", normalized_shape=D_MODEL), {"num_experts": 2}, "dense_to_moe takes"),
    ],
)
def test_dense_to_moe_rejects_invalid_requests(node: Callable[[], Node], options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dense_to_moe(node(), **options)


# Splitting experts


def test_splitting_an_expert_of_a_dense_mixture_keeps_its_function() -> None:
    mixture = _dense_moe()
    gate = cast(torch.nn.Linear, mixture.gating_node.model)

    result = split_expert(mixture, expert=1)

    split = cast(MoELayerNode, result.node)
    assert result.exact
    assert len(split.expert_nodes) == 4 and split.gating_node.num_experts == 4
    assert split.expert_nodes[3].name == "dense_expert_3"
    new_gate = cast(torch.nn.Linear, split.gating_node.model)
    assert torch.equal(new_gate.weight[3], gate.weight[1])
    torch.testing.assert_close(new_gate.bias[1], cast(torch.Tensor, gate.bias)[1] - math.log(2))  # type: ignore[index]
    torch.testing.assert_close(new_gate.bias[3], cast(torch.Tensor, gate.bias)[1] - math.log(2))  # type: ignore[index]
    assert output_drift(mixture, split, _hidden()) < EXACT


def test_splitting_a_top_k_expert_keeps_the_outputs_of_tokens_that_do_not_select_it() -> None:
    mixture = _moe()
    x = torch.randn(4, 12, D_MODEL)
    selected = torch.topk(mixture.gating_node(x)[0], 2).indices
    keeps = ~(selected == 0).any(dim=-1)

    result = split_expert(mixture, expert=0)

    assert not result.exact
    assert 0 < output_drift(mixture, result.node, x) < math.inf
    with torch.no_grad():
        before, after = mixture(x)[0], result.node(x)[0]
    assert keeps.any() and (~keeps).any()
    torch.testing.assert_close(after[keeps], before[keeps])
    assert float((after[~keeps] - before[~keeps]).abs().max()) > 1e-4
    gap_before, gap_after = _distil(mixture, result.node, (x,))
    assert gap_after < gap_before


@pytest.mark.parametrize("kind", ["causal_encoder_with_moe", "causal_population"])
def test_splitting_an_expert_of_a_layer_gives_the_layer_a_new_mixture(kind: str) -> None:
    layer = cast(CausalEncoderLayer, _node(kind))

    result = split_expert(layer, expert=2)

    converted = cast(CausalEncoderLayer, result.node)
    mixture = cast(SparseTopKMoELayerNode, converted.ffn_node)
    assert mixture is not layer.ffn_node and mixture.num_experts == 5
    if isinstance(converted, SparseTopKCausalEncoderPopulationLayerNode):
        assert converted.num_experts == 5
        assert converted(*_arguments(layer))[1].shape == (5,)
    assert 0 <= output_drift(layer, converted, *_arguments(layer)) < math.inf


def test_the_new_expert_and_its_router_row_learn() -> None:
    mixture = _dense_moe()
    noisy = split_expert(mixture, expert=0, noise_std=0.01, generator=torch.Generator().manual_seed(2))
    assert not noisy.exact
    split = cast(MoELayerNode, noisy.node)
    (split(_hidden())[0] - _hidden()).square().mean().backward()
    new_expert = cast(torch.nn.Linear, _stack(split.expert_nodes[3])[3])
    router = cast(torch.nn.Linear, split.gating_node.model)
    assert new_expert.weight.grad is not None and float(new_expert.weight.grad.abs().sum()) > 0
    assert router.weight.grad is not None and float(router.weight.grad[3].abs().sum()) > 0


@pytest.mark.parametrize(
    ("node", "options", "message"),
    [
        (_moe, {"expert": 4}, "below the 4 experts"),
        (_moe, {"expert": -1}, "expert must be an integer >= 0"),
        (_moe, {"expert": 0, "noise_std": math.nan}, "noise_std must be"),
        (lambda: _node("causal_encoder"), {"expert": 0}, "split_expert takes a mixture"),
        (lambda: _node("feed_forward_block"), {"expert": 0}, "split_expert takes a mixture"),
    ],
)
def test_split_expert_rejects_invalid_requests(node: Callable[[], Node], options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        split_expert(node(), **options)


# Deeper stacks


@pytest.mark.parametrize("layer_type", [EncoderLayer, CausalEncoderLayer])
@pytest.mark.parametrize("with_mixture", [False, True])
def test_a_zero_output_pre_norm_layer_passes_its_input_on(layer_type: type[EncoderLayer], with_mixture: bool) -> None:
    template = layer_type(
        "template",
        d_model=D_MODEL,
        num_heads=HEADS,
        d_ff=D_FF,
        norm_first=True,
        attention_dropout_p=0.1,
        ffn_dropout_p=0.1,
        ffn_node=_moe("template_moe") if with_mixture else None,
    )

    result = zero_output_layer(template, name="new")

    layer = result.node
    assert result.exact and type(layer) is layer_type and layer.name == "new"
    if with_mixture:
        mixture = cast(SparseTopKMoELayerNode, layer.ffn_node)
        assert mixture.name == "new_moe" and mixture is not template.ffn_node
        assert [expert.name for expert in mixture.expert_nodes] == [f"new_moe_expert_{index}" for index in range(4)]
    arguments = _arguments(template)
    # Also in training mode with dropout: both branches add exact zeros
    cast(torch.nn.Module, layer.model).train()
    assert torch.equal(layer(*arguments)[0], arguments[0])


def test_a_zero_output_post_norm_layer_normalises_its_input_twice() -> None:
    template = cast(CausalEncoderLayer, _node("causal_encoder"))

    result = zero_output_layer(template, name="new")

    layer = result.node
    assert not result.exact
    arguments = _arguments(template)
    with torch.no_grad():
        expected = layer.norm2(layer.norm1(arguments[0]))
        torch.testing.assert_close(layer(*arguments)[0], expected)
    assert 0 < float((expected - arguments[0]).abs().max()) < math.inf


def test_a_zero_output_layer_takes_the_template_options_and_new_weights() -> None:
    template = CausalEncoderLayer(
        "template",
        d_model=D_MODEL,
        num_heads=HEADS,
        d_ff=D_FF,
        norm_first=True,
        activation="relu",
        attention_dropout_p=0.2,
        ffn_dropout_p=0.3,
        residual_dropout_p=0.1,
        padding_side="right",
        activation_checkpointing=True,
    )

    layer = zero_output_layer(template, name="new").node

    assert layer.to_persisted_config() == template.to_persisted_config()
    assert (layer.padding_side, layer.activation_checkpointing) == ("right", True)
    assert not torch.equal(layer.self_attn.in_proj_weight, template.self_attn.in_proj_weight)
    assert torch.equal(layer.self_attn.out_proj.weight, torch.zeros(D_MODEL, D_MODEL))


def _new_weights(node: Node) -> dict[str, torch.Tensor]:
    return {
        f"{visit.node.name}.{key}": value.clone()
        for visit in walk_child_nodes([node])
        if visit.node.model is not None
        for key, value in visit.node.model.state_dict().items()
    }


@pytest.mark.parametrize(
    ("kind", "transform"),
    [
        ("causal_encoder", lambda node, generator: zero_output_layer(node, name="new", generator=generator)),
        ("causal_encoder_with_moe", lambda node, generator: zero_output_layer(node, name="new", generator=generator)),
        ("causal_encoder", lambda node, generator: dense_to_moe(node, num_experts=3, generator=generator)),
        ("ffn_expert", lambda node, generator: dense_to_moe(node, num_experts=3, noise_std=0.1, generator=generator)),
        (
            "causal_encoder",
            lambda node, generator: dense_to_shared_moe(
                [node], experts_per_layer=3, noise_std=0.1, generator=generator
            )[0],
        ),
    ],
    ids=["layer", "layer with a mixture", "mixture of a layer", "noisy mixture", "expert pool"],
)
def test_a_generator_gives_new_nodes_their_weights_and_leaves_the_global_stream(
    kind: str, transform: Callable[[Any, torch.Generator | None], Any]
) -> None:
    template = _node(kind, norm_first=True)

    def built(generator: torch.Generator) -> dict[str, torch.Tensor]:
        return _new_weights(transform(template, generator).node)

    torch.manual_seed(7)
    expected = torch.random.get_rng_state()
    weights = built(torch.Generator().manual_seed(3))
    # The global stream is where it was, whatever the transformation built
    assert torch.equal(torch.random.get_rng_state(), expected)

    # The same generator gives the same node, whatever the global stream holds
    torch.manual_seed(11)
    same = built(torch.Generator().manual_seed(3))
    assert weights.keys() == same.keys()
    assert all(torch.equal(value, same[key]) for key, value in weights.items())

    # Another generator gives other weights, and a generator's second node differs from its first
    other = built(torch.Generator().manual_seed(4))
    assert any(not torch.equal(value, other[key]) for key, value in weights.items())
    generator = torch.Generator().manual_seed(3)
    built(generator)
    second = built(generator)
    assert any(not torch.equal(value, second[key]) for key, value in weights.items())


def test_without_a_generator_new_nodes_draw_from_the_global_stream() -> None:
    template = cast(CausalEncoderLayer, _node("causal_encoder", norm_first=True))

    torch.manual_seed(5)
    first = zero_output_layer(template, name="new").node
    drawn = torch.random.get_rng_state()
    torch.manual_seed(5)
    again = zero_output_layer(template, name="new").node

    assert torch.equal(first.self_attn.in_proj_weight, again.self_attn.in_proj_weight)
    torch.manual_seed(5)
    assert not torch.equal(torch.random.get_rng_state(), drawn)


def test_the_zero_output_projections_learn_first() -> None:
    layer = zero_output_layer(cast(CausalEncoderLayer, _node("causal_encoder", norm_first=True)), name="new").node
    arguments = _arguments(layer)
    (layer(*arguments)[0] - _hidden()).square().mean().backward()

    def grad_sum(parameter: torch.Tensor) -> float:
        return 0.0 if parameter.grad is None else float(parameter.grad.abs().sum())

    assert grad_sum(layer.self_attn.out_proj.weight) > 0
    assert grad_sum(cast(torch.nn.Linear, layer.ffn[3]).weight) > 0
    assert grad_sum(layer.self_attn.in_proj_weight) == 0
    assert grad_sum(cast(torch.nn.Linear, layer.ffn[0]).weight) == 0


@pytest.mark.parametrize(
    ("template", "name", "message"),
    [
        (lambda: _node("causal_population", norm_first=True), "new", "takes an EncoderLayer or a CausalEncoderLayer"),
        (lambda: _node("decoder"), "new", "takes an EncoderLayer or a CausalEncoderLayer"),
        (lambda: _node("causal_encoder"), "", "name must be a non-empty string"),
    ],
)
def test_zero_output_layer_rejects_invalid_requests(template: Callable[[], Any], name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        zero_output_layer(template(), name=name)


# Post-norm to pre-norm


def test_post_norm_layers_become_pre_norm_with_their_norms_moved_by_half_a_layer() -> None:
    layers = [cast(CausalEncoderLayer, _node("causal_encoder")) for _ in range(3)]

    results = post_norm_to_pre_norm(layers)

    assert [result.exact for result in results] == [False] * 3
    for index, (layer, result) in enumerate(zip(layers, results, strict=True)):
        converted = result.node
        assert converted.norm_first and not layer.norm_first
        assert torch.equal(converted.self_attn.in_proj_weight, layer.self_attn.in_proj_weight)
        assert torch.equal(converted.norm2.weight, layer.norm1.weight)
        assert torch.equal(converted.norm2.bias, layer.norm1.bias)
        if index == 0:
            assert torch.equal(converted.norm1.weight, torch.ones(D_MODEL))
            assert torch.equal(converted.norm1.bias, torch.zeros(D_MODEL))
        else:
            assert torch.equal(converted.norm1.weight, layers[index - 1].norm2.weight)
            assert torch.equal(converted.norm1.bias, layers[index - 1].norm2.bias)
    arguments = _arguments(layers[0])
    assert 0 < output_drift(layers[0], results[0].node, *arguments) < math.inf
    before, after = _distil(layers[0], results[0].node, arguments)
    assert after < before


def test_a_converted_layer_keeps_sharing_its_mixture() -> None:
    layer = cast(CausalEncoderLayer, _node("causal_population"))

    converted = post_norm_to_pre_norm([layer])[0].node

    assert converted.ffn_node is layer.ffn_node and converted.norm_first
    assert torch.isfinite(converted(*_arguments(layer))[0]).all()


@pytest.mark.parametrize(
    ("layers", "message"),
    [
        (lambda: [], "at least one layer"),
        (lambda: [_node("causal_encoder", norm_first=True)], "already pre-norm"),
        (lambda: [_node("decoder")], "takes encoder and causal encoder layers"),
        (
            lambda: [
                EncoderLayer("a", d_model=8, num_heads=2, d_ff=8),
                EncoderLayer("b", d_model=4, num_heads=2, d_ff=8),
            ],
            "has d_model 4, expected 8",
        ),
    ],
)
def test_post_norm_to_pre_norm_rejects_invalid_requests(layers: Callable[[], list[Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        post_norm_to_pre_norm(layers())


def test_post_norm_to_pre_norm_rejects_a_repeated_layer() -> None:
    layer = _node("encoder")
    with pytest.raises(ValueError, match="every layer of the stack once"):
        post_norm_to_pre_norm([layer, layer])  # type: ignore[list-item]


# Measuring drift


def test_output_drift_runs_in_evaluation_mode_and_restores_the_modes() -> None:
    node = FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=D_FF, dropout_p=0.5)
    model = cast(torch.nn.Module, node.model)
    model.train()
    model[2].eval()

    assert output_drift(node, node.clone(), _hidden()) == 0.0
    assert model.training and not model[2].training


def test_output_drift_measures_the_largest_difference_of_the_first_outputs() -> None:
    first = EncoderLayer("first", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF)
    second = EncoderLayer("second", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF)
    x, pad_mask = _hidden(), _pad_mask()
    for layer in (first, second):
        cast(torch.nn.Module, layer.model).eval()
    with torch.no_grad():
        expected = float((first(x, pad_mask)[0] - second(x, pad_mask)[0]).abs().max())

    assert output_drift(first, second, x, pad_mask) == pytest.approx(expected)


def test_output_drift_compares_two_nodes_or_two_networks() -> None:
    node = FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=D_FF)
    with pytest.raises(ValueError, match="compares two nodes or two networks"):
        output_drift(node, cast(Any, torch.nn.Linear(D_MODEL, D_MODEL)), _hidden())


# Layers with the options of open models


def test_widened_gated_units_start_with_zero_outputs_and_learn() -> None:
    layer = cast(CausalEncoderLayer, _node("open_causal_encoder", norm_first=True))

    widened = cast(CausalEncoderLayer, widen_feed_forward(layer, d_ff=24).node)

    ffn = cast(GatedFeedForward, widened.ffn)
    old = cast(GatedFeedForward, layer.ffn)
    assert ffn.gate_up_proj.bias is None and ffn.down_proj.bias is None
    # The gate's rows, then the up projection's, each followed by the new units' rows
    assert torch.equal(ffn.gate_up_proj.weight[:D_FF], old.gate_up_proj.weight[:D_FF])
    assert torch.equal(ffn.gate_up_proj.weight[24 : 24 + D_FF], old.gate_up_proj.weight[D_FF:])
    assert torch.equal(ffn.down_proj.weight[:, D_FF:], torch.zeros(D_MODEL, 8))
    optimizer = torch.optim.SGD(cast(torch.nn.Module, widened.model).parameters(), lr=0.1)
    arguments = _arguments(layer)
    grads = []
    for _ in range(2):
        optimizer.zero_grad()
        (widened(*arguments)[0] - _hidden()).square().mean().backward()
        gate_up, down = cast(torch.Tensor, ffn.gate_up_proj.weight.grad), cast(torch.Tensor, ffn.down_proj.weight.grad)
        grads.append((gate_up[D_FF:24].clone(), gate_up[24 + D_FF :].clone(), down[:, D_FF:].clone()))
        optimizer.step()
    assert float(grads[0][2].abs().sum()) > 0
    assert float(grads[0][0].abs().sum()) == 0 and float(grads[0][1].abs().sum()) == 0
    assert float(grads[1][0].abs().sum()) > 0 and float(grads[1][1].abs().sum()) > 0


def test_pruning_a_gated_layer_keeps_the_gate_and_up_rows_of_the_kept_units() -> None:
    layer = cast(CausalEncoderLayer, _node("open_causal_encoder", norm_first=True))
    old = cast(GatedFeedForward, layer.ffn)

    result = prune_feed_forward(layer, units=[0, 3])

    ffn = cast(GatedFeedForward, cast(CausalEncoderLayer, result.node).ffn)
    kept = [unit for unit in range(D_FF) if unit not in (0, 3)]
    assert not result.exact and ffn.d_ff == D_FF - 2
    assert torch.equal(ffn.gate_up_proj.weight, old.gate_up_proj.weight[kept + [D_FF + unit for unit in kept]])
    assert torch.equal(ffn.down_proj.weight, old.down_proj.weight[:, kept])
    assert 0 < output_drift(layer, result.node, *_arguments(layer)) < math.inf
    # Units whose up projection is zero add nothing, whatever their gate
    with torch.no_grad():
        old.gate_up_proj.weight[D_FF + 5].zero_()
    assert prune_feed_forward(layer, units=[5]).exact


def test_a_layer_without_feed_forward_biases_becomes_a_mixture_exactly() -> None:
    layer = CausalEncoderLayer("layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, ffn_bias=False, norm="rms")

    result = dense_to_moe(layer, num_experts=3)

    mixture = cast(SparseTopKMoELayerNode, cast(CausalEncoderLayer, result.node).ffn_node)
    assert result.exact
    for expert in mixture.expert_nodes:
        assert _stack(expert)[0].bias is None and _stack(expert)[3].bias is None
        assert torch.equal(_stack(expert)[3].weight, cast(torch.nn.Linear, layer.ffn[3]).weight)
    arguments = _arguments(layer)
    assert output_drift(layer, result.node, arguments[0], None, arguments[2]) < EXACT


def test_dense_to_moe_gives_the_layers_of_open_models_gated_experts() -> None:
    layer = _node("open_causal_encoder")

    result = dense_to_moe(layer, num_experts=2)

    mixture = cast(SparseTopKMoELayerNode, cast(CausalEncoderLayer, result.node).ffn_node)
    assert result.exact
    assert all(isinstance(expert.model, GatedFeedForward) for expert in mixture.expert_nodes)
    arguments = _arguments(layer)
    assert output_drift(layer, result.node, arguments[0], None, arguments[2]) < EXACT


@pytest.mark.parametrize("norm_first", [False, True])
def test_a_zero_output_layer_takes_the_options_of_open_models(norm_first: bool) -> None:
    template = cast(CausalEncoderLayer, _node("open_causal_encoder", norm_first=norm_first))

    result = zero_output_layer(template, name="new")

    layer = result.node
    assert result.exact is norm_first
    assert layer.to_persisted_config() == template.to_persisted_config()
    assert torch.equal(cast(GatedFeedForward, layer.ffn).down_proj.weight, torch.zeros(D_MODEL, D_FF))
    arguments = _arguments(template)
    with torch.no_grad():
        output = layer(*arguments)[0]
    if norm_first:
        assert torch.equal(output, arguments[0])
    else:
        torch.testing.assert_close(output, layer.norm2(layer.norm1(arguments[0])))


def test_post_norm_layers_with_rms_norms_become_pre_norm() -> None:
    layers = [cast(CausalEncoderLayer, _node("open_causal_encoder")) for _ in range(2)]

    results = post_norm_to_pre_norm(layers)

    first, second = (cast(CausalEncoderLayer, result.node) for result in results)
    assert isinstance(first.norm1, torch.nn.RMSNorm)
    assert torch.equal(cast(torch.Tensor, first.norm1.weight), torch.ones(D_MODEL))
    assert torch.equal(cast(torch.Tensor, second.norm1.weight), cast(torch.Tensor, layers[0].norm2.weight))
    assert torch.equal(cast(torch.Tensor, second.norm2.weight), cast(torch.Tensor, layers[1].norm1.weight))
    assert 0 < output_drift(layers[0], first, *_arguments(layers[0])) < math.inf
    with pytest.raises(ValueError, match="has norm 'layer', expected 'rms'"):
        post_norm_to_pre_norm([layers[0], cast(CausalEncoderLayer, _node("causal_encoder"))])


def test_a_new_mixture_keeps_counting_routing_statistics() -> None:
    mixture = _moe()
    mixture.statistics_enabled = True

    split = cast(SparseTopKMoELayerNode, split_expert(mixture, expert=0).node)
    widened = cast(SparseTopKMoELayerNode, widen_feed_forward(mixture, d_ff=24).node)

    assert split.statistics_enabled and widened.statistics_enabled
    cast(torch.nn.Module, split.model).train()
    split(_hidden())
    assert len(split.statistics()["expert_tokens"]) == 5


def _count_statistics(node: Node, arguments: tuple[Any, ...]) -> dict[str, Any]:
    # A node counts its statistics in training mode
    cast(torch.nn.Module, node.model).train()
    with torch.no_grad():
        node(*arguments)
    return node.statistics()


@pytest.mark.parametrize("kind", ["feed_forward_block", "causal_encoder", "open_causal_encoder", "decoder"])
def test_counted_unit_activity_stays_with_the_units_when_a_node_widens_and_prunes(kind: str, tmp_path: Path) -> None:
    node = _node(kind)
    node.statistics_enabled = True
    arguments = _arguments(node)
    activity = _count_statistics(node, arguments)["unit_activity"]
    node.save(parts_dir=tmp_path)
    _count_statistics(node, arguments)

    # The same inputs activate the old units as often as before, and the new ones count from zero
    widened = widen_feed_forward(node, d_ff=D_FF + 4).node
    assert widened.statistics()["unit_activity"] == [*activity, 0.0, 0.0, 0.0, 0.0]
    counted = _count_statistics(widened, arguments)
    assert counted["unit_activity"][:D_FF] == activity and len(counted["unit_activity"]) == D_FF + 4
    assert widened.history.statistics["unit_activity"][:D_FF] == activity

    # The kept units keep their counts, also those that a reset set aside for the history
    widened.reset_statistics()
    pruned = prune_feed_forward(widened, units=[0, D_FF]).node
    assert pruned.statistics()["unit_activity"] == [0.0] * (D_FF + 2)
    counted = _count_statistics(pruned, arguments)
    assert counted["unit_activity"][: D_FF - 1] == activity[1:] and len(counted["unit_activity"]) == D_FF + 2
    assert pruned.history.statistics["unit_activity"][: D_FF - 1] == activity[1:]
    # The original keeps its own counts
    assert len(node.statistics()["unit_activity"]) == D_FF


# Experts placed on devices of their own

# A stand-in for another device, as in test_expert_devices.py: the experts recorded on cpu:0 run through
# the code path of experts on another device. The meta device, which holds no data, shows where
# tensors are without running them.
STAND_IN = torch.device("cpu", 0)
META = torch.device("meta")


def test_a_transformed_mixture_keeps_its_experts_placed() -> None:
    mixture = _moe()
    mixture.expert_devices = (STAND_IN, None, STAND_IN, None)
    x = _hidden()

    widened = cast(SparseTopKMoELayerNode, widen_feed_forward(mixture, d_ff=2 * D_FF).node)
    pruned = cast(SparseTopKMoELayerNode, prune_feed_forward(widened, units=list(range(D_FF, 2 * D_FF))).node)
    split = cast(SparseTopKMoELayerNode, split_expert(mixture, expert=0).node)

    assert widened.expert_devices == pruned.expert_devices == (STAND_IN, None, STAND_IN, None)
    # The new expert is placed on no device of its own, so it runs with the router
    assert split.expert_devices == (STAND_IN, None, STAND_IN, None, None)
    assert output_drift(mixture, widened, x) <= EXACT and output_drift(mixture, pruned, x) <= EXACT
    assert 0 < output_drift(mixture, split, x) < math.inf


def test_layers_made_from_a_layer_with_placed_experts_leave_them_on_their_devices() -> None:
    cpu = torch.device("cpu")
    layer = cast(CausalEncoderLayer, _node("causal_encoder_with_moe"))
    mixture = cast(SparseTopKMoELayerNode, layer.ffn_node)
    mixture.place_experts([META, None, None, None])

    # A layer with more heads holds the same mixture, which stays where it is
    grown = add_attention_heads(layer, num_heads=2 * HEADS).node
    assert grown.ffn_node is mixture and mixture.expert_devices == (META, None, None, None)
    assert [expert.device for expert in mixture.expert_nodes] == [META, cpu, cpu, cpu]

    # New mixtures place their experts as the old one did, by index, and a split's new expert with the router
    widened = widen_feed_forward(layer, d_ff=2 * D_FF, init_std=0.02).node
    fresh = zero_output_layer(layer, name="new").node
    split = split_expert(layer, expert=1).node
    for new_layer in (widened, fresh, split):
        new_mixture = cast(SparseTopKMoELayerNode, new_layer.ffn_node)
        assert new_mixture is not mixture
        devices = [expert.device for expert in new_mixture.expert_nodes]
        assert devices == [META, cpu, cpu, cpu, *[cpu] * (new_layer is split)]
        assert new_mixture.expert_devices == (META, None, None, None, *[None] * (new_layer is split))
        assert new_mixture.gating_node.device == cpu


# Learned to rotary positions


def _positions(encoding: str = "learned") -> PositionalEncodingNode:
    return PositionalEncodingNode("positions", d_model=D_MODEL, max_len=16, dropout_p=0.1, encoding=cast(Any, encoding))


@pytest.mark.parametrize("kind", ["encoder", "causal_encoder", "causal_encoder_with_moe", "open_dense_encoder"])
def test_rotary_layers_keep_the_attention_weights_and_the_outputs_at_position_0(kind: str) -> None:
    layer = cast(EncoderLayer, _node(kind, norm_first=True))
    if kind == "open_dense_encoder":
        layer = EncoderLayer("open_dense", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, num_kv_heads=1, qk_norm=True)

    position_result, (result,) = learned_to_rotary(_positions(), [layer], rotary_base=500.0)

    converted = result.node
    assert not result.exact and not position_result.exact
    assert converted.rotary and converted.rotary_base == 500.0 and converted.name == layer.name
    assert converted.to_persisted_config() == {**layer.to_persisted_config(), "rotary": True, "rotary_base": 500.0}
    assert converted.ffn_node is layer.ffn_node
    for name, value in layer.self_attn.state_dict().items():
        assert torch.equal(converted.self_attn.state_dict()[name], value)
    arguments = list(_arguments(layer))
    # At position 0 the rotation is the identity
    single = [arguments[0][:, :1], arguments[1][:, :1], *([make_causal_mask(1)] if len(arguments) == 3 else [])]
    assert output_drift(layer, converted, *single) < EXACT
    assert 0 < output_drift(layer, converted, *arguments) < math.inf


def test_the_positional_encoding_adds_no_positions_and_keeps_its_dropout() -> None:
    positions = _positions("sinusoidal")

    result, _ = learned_to_rotary(positions, [_node("causal_encoder")])

    assert isinstance(result.node, PositionalEncodingNode) and result.node.name == "positions"
    assert result.node.to_persisted_config() == {**positions.to_persisted_config(), "encoding": "none"}
    x = _hidden()
    dropout = cast(torch.nn.Dropout, result.node.model).eval()
    assert dropout.p == 0.1 and torch.equal(result.node(x)[0], x)
    assert output_drift(result.node, result.node.clone(), x) == 0


def test_rotary_layers_learn() -> None:
    layer = cast(CausalEncoderLayer, _node("causal_encoder", norm_first=True))
    converted = learned_to_rotary(_positions(), [layer])[1][0].node
    before, after = _distil(layer, converted, _arguments(layer))
    assert after < before
    assert converted.self_attn.in_proj_weight.grad is not None


@pytest.mark.parametrize(
    ("positions", "layers", "options", "message"),
    [
        (lambda: _positions("none"), lambda: [_node("encoder")], {}, "with encoding 'none'"),
        (lambda: _node("feed_forward_block"), lambda: [_node("encoder")], {}, "takes a PositionalEncodingNode"),
        (_positions, lambda: [], {}, "at least one layer"),
        (_positions, lambda: [_node("causal_population")], {}, "takes encoder and causal encoder layers"),
        (_positions, lambda: [_node("decoder")], {}, "takes encoder and causal encoder layers"),
        (_positions, lambda: [_node("open_causal_encoder")], {}, "already uses rotary positions"),
        (
            lambda: PositionalEncodingNode("positions", d_model=6, encoding="learned"),
            lambda: [EncoderLayer("odd", d_model=6, num_heads=2, d_ff=8)],
            {},
            "even head_dim, but layer 'odd' has 3",
        ),
        (
            _positions,
            lambda: [EncoderLayer("wide", d_model=12, num_heads=2, d_ff=8)],
            {},
            "has d_model 12, expected 8",
        ),
        (_positions, lambda: [_node("encoder")], {"rotary_base": 0.0}, "rotary_base must be"),
    ],
)
def test_learned_to_rotary_rejects_invalid_requests(
    positions: Callable[[], Any], layers: Callable[[], list[Any]], options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        learned_to_rotary(positions(), layers(), **options)


def test_learned_to_rotary_rejects_a_repeated_layer() -> None:
    layer = _node("encoder")
    with pytest.raises(ValueError, match="every layer of the stack once"):
        learned_to_rotary(_positions(), [layer, layer])  # type: ignore[list-item]


def _quantised(node: Node) -> Node:
    """Return ``node`` with its linear layers quantised to 8 bits, in a network of its own."""

    arguments = _arguments(node)
    nodes: dict[str, Node] = {
        f"input_{index}": InputNode(f"input_{index}", schema=list(argument.shape[1:]))
        for index, argument in enumerate(arguments)
    }
    network = Network("quantised", nodes={**nodes, node.name: node, "output": OutputNode("output")})
    for index in range(len(arguments)):
        network.link(f"input_{index}", node.name, input_index=index)
    network.link(node.name, "output")
    quantize(network, bits=8)
    return node


@pytest.mark.parametrize(
    ("kind", "transform", "operation"),
    [
        ("open_causal_encoder", lambda node: widen_feed_forward(node, d_ff=2 * D_FF), "widen_feed_forward"),
        ("open_causal_encoder", lambda node: prune_feed_forward(node, d_ff=D_FF // 2), "prune_feed_forward"),
        ("causal_encoder", lambda node: widen_feed_forward(node, d_ff=2 * D_FF), "widen_feed_forward"),
        ("causal_encoder", lambda node: prune_feed_forward(node, units=[0]), "prune_feed_forward"),
        ("feed_forward_block", lambda node: dense_to_moe(node, num_experts=2), "dense_to_moe"),
        ("dense_moe", lambda node: split_expert(node, expert=0), "split_expert"),
        ("causal_encoder", lambda node: zero_output_layer(node, name="new"), "zero_output_layer"),
        ("causal_encoder", lambda node: learned_to_rotary(_positions(), [node]), "learned_to_rotary"),
    ],
)
def test_transformations_refuse_quantised_layers(kind: str, transform: Callable[[Node], Any], operation: str) -> None:
    # Resizing a quantised layer's weights would leave its scales behind, so nothing is changed
    node = _quantised(_node(kind))
    with pytest.raises(ValueError, match=f"{operation} cannot change quantised layers"):
        transform(node)


def _rotary_nodes(make: Callable[[str], Any]) -> list[Node]:
    position_result, results = learned_to_rotary(make("positions"), [make("causal_encoder")])
    return [position_result.node, *(result.node for result in results)]


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda make: [widen_feed_forward(make("feed_forward_block"), d_ff=2 * D_FF).node], id="widen"),
        pytest.param(
            lambda make: [widen_feed_forward(make("causal_encoder_with_moe"), d_ff=2 * D_FF).node], id="widen_ffn_node"
        ),
        pytest.param(lambda make: [prune_feed_forward(make("causal_population"), units=[0]).node], id="prune_pool"),
        pytest.param(lambda make: [add_attention_heads(make("causal_encoder"), num_heads=2 * HEADS).node], id="heads"),
        pytest.param(lambda make: [dense_to_moe(make("feed_forward_block"), num_experts=2).node], id="to_moe"),
        pytest.param(lambda make: [dense_to_moe(make("causal_encoder"), num_experts=2).node], id="layer_to_moe"),
        pytest.param(
            lambda make: [
                result.node
                for result in dense_to_shared_moe([make("causal_encoder"), make("causal_encoder")], experts_per_layer=1)
            ],
            id="shared_moe",
        ),
        pytest.param(lambda make: [split_expert(make("sparse_moe"), expert=0).node], id="split"),
        pytest.param(lambda make: [split_expert(make("causal_encoder_with_moe"), expert=0).node], id="split_in_layer"),
        pytest.param(lambda make: [zero_output_layer(make("causal_encoder"), name="new").node], id="zero_output"),
        pytest.param(lambda make: [post_norm_to_pre_norm([make("causal_encoder")])[0].node], id="pre_norm"),
        pytest.param(_rotary_nodes, id="rotary"),
    ],
)
def test_a_transformed_node_is_in_the_training_mode_of_the_original(
    transform: Callable[[Callable[[str], Any]], list[Node]], training: bool
) -> None:
    def make(kind: str) -> Any:
        node = _positions() if kind == "positions" else _node(kind)
        for visit in walk_child_nodes([node]):
            cast(torch.nn.Module, visit.node.model).train(training)
        return node

    for node in transform(make):
        modes = {
            f"{visit.node.name}.{name}": module.training
            for visit in walk_child_nodes([node])
            if visit.node.model is not None
            for name, module in visit.node.model.named_modules()
        }
        assert modes == dict.fromkeys(modes, training)


# Shared expert pools


def test_layers_share_a_pool_of_copies_of_their_feed_forward_layers() -> None:
    layers = [cast(CausalEncoderLayer, _node("causal_encoder")) for _ in range(3)]

    results = dense_to_shared_moe(layers, experts_per_layer=2, top_k=2)

    pool = cast(SparseTopKMoELayerNode, results[0].node.ffn_node)
    assert all(result.node.ffn_node is pool for result in results)
    assert not any(result.exact for result in results) and "repair by training" in results[0].note
    assert pool.name == "causal_shared_moe" and pool.gating_node.name == "causal_shared_moe_gate"
    assert pool.num_experts == 6 and pool.top_k == 2 and pool.capacity_factor == 0.0
    for index, expert in enumerate(pool.expert_nodes):
        assert expert.name == f"causal_shared_moe_expert_{index}"
        assert torch.equal(_stack(expert)[0].weight, _stack(layers[index // 2])[0].weight)
        assert torch.equal(_stack(expert)[3].bias, _stack(layers[index // 2])[3].bias)
    for layer, result in zip(layers, results, strict=True):
        assert layer.ffn_node is None and result.node is not layer
        assert torch.equal(result.node.self_attn.in_proj_weight, layer.self_attn.in_proj_weight)
    arguments = _arguments(layers[0])
    assert 0 < output_drift(layers[0], results[0].node, *arguments) < math.inf


def test_a_single_layer_becomes_a_pool_of_its_own_exactly() -> None:
    layer = _node("causal_encoder")
    arguments = _arguments(layer)

    result = dense_to_shared_moe([cast(CausalEncoderLayer, layer)], experts_per_layer=3, top_k=2)[0]
    noisy = dense_to_shared_moe([cast(CausalEncoderLayer, layer)], experts_per_layer=2, noise_std=0.1)[0]
    limited = dense_to_shared_moe(
        [cast(CausalEncoderLayer, layer)], experts_per_layer=2, capacity_factor=1.0, name="limited"
    )[0]

    assert result.exact and cast(SparseTopKMoELayerNode, result.node.ffn_node).num_experts == 3
    # Without a pad mask, as the mixture gives zero output at padding
    assert output_drift(layer, result.node, arguments[0], None, arguments[2]) < EXACT
    assert not noisy.exact and "noise" in noisy.note
    assert not limited.exact and "capacity limit" in limited.note
    assert cast(SparseTopKMoELayerNode, limited.node.ffn_node).name == "limited"


def test_gated_layers_share_a_pool_of_gated_experts_without_biases() -> None:
    layers = [cast(CausalEncoderLayer, _node("open_causal_encoder")) for _ in range(2)]

    results = dense_to_shared_moe(layers, experts_per_layer=1, top_k=1)

    pool = cast(SparseTopKMoELayerNode, results[1].node.ffn_node)
    expert = cast(FFNExpertNode, pool.expert_nodes[1])
    assert expert.gated_ffn and not expert.ffn_bias
    stack = cast(GatedFeedForward, expert.model)
    assert torch.equal(stack.gate_up_proj.weight, cast(GatedFeedForward, layers[1].ffn).gate_up_proj.weight)
    assert torch.isfinite(results[1].node(*_arguments(layers[1]))[0]).all()


@pytest.mark.parametrize(
    ("layers", "options", "message"),
    [
        (lambda: [], {}, "at least one layer"),
        (lambda: [_node("decoder")], {}, "cannot give the DecoderLayer"),
        (lambda: [_node("causal_encoder_with_moe")], {}, "needs a layer with feed-forward layers of its own"),
        (lambda: [_node("causal_population")], {}, "needs a layer with feed-forward layers of its own"),
        (
            lambda: [_node("causal_encoder"), CausalEncoderLayer("wide", d_model=D_MODEL, num_heads=HEADS, d_ff=24)],
            {},
            "Layer 'wide' has d_ff 24, expected 16",
        ),
        (
            lambda: [_node("causal_encoder"), _node("open_causal_encoder")],
            {},
            "Layer 'open' has activation 'silu', expected 'relu'",
        ),
        (lambda: [_node("causal_encoder")], {"top_k": 3, "experts_per_layer": 2}, "at most the pool's 2 experts"),
        (lambda: [_node("causal_encoder")], {"experts_per_layer": 0}, "experts_per_layer must be an integer >= 1"),
        (lambda: [_node("causal_encoder")], {"name": ""}, "name must be a non-empty string"),
        (lambda: [_node("causal_encoder")], {"noise_std": -1.0}, "noise_std must be a finite number >= 0"),
        (lambda: [_node("causal_encoder")], {"capacity_factor": "1"}, "capacity_factor must be a finite number"),
        (lambda: [_node("causal_encoder")], {"capacity_factor": math.nan}, "capacity_factor must be a finite number"),
    ],
)
def test_dense_to_shared_moe_rejects_invalid_requests(
    layers: Callable[[], list[Any]], options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        dense_to_shared_moe(layers(), **{"experts_per_layer": 2, **options})


def test_dense_to_shared_moe_rejects_a_repeated_or_quantised_layer() -> None:
    layer = _node("causal_encoder")
    with pytest.raises(ValueError, match="every layer once"):
        dense_to_shared_moe([layer, layer], experts_per_layer=2)  # type: ignore[list-item]
    quantized = quantize(Network("quantised", nodes={"layer": layer}), copy=True).nodes["layer"]
    with pytest.raises(ValueError, match="cannot change quantised layers"):
        dense_to_shared_moe([layer, cast(CausalEncoderLayer, quantized)], experts_per_layer=2)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="cannot change quantised layers"):
        dense_to_shared_moe([cast(CausalEncoderLayer, quantized)], experts_per_layer=2)


def test_expert_copies_of_frozen_feed_forward_weights_stay_frozen() -> None:
    torch.manual_seed(0)
    layer = CausalEncoderLayer("layer", d_model=16, num_heads=4, d_ff=32, norm_first=True)
    layer.ffn.requires_grad_(False)

    mixture = dense_to_moe(layer, num_experts=2).node.ffn_node

    for expert in mixture.expert_nodes:
        assert not any(parameter.requires_grad for parameter in expert.model.parameters())
    # The new router trains
    assert all(parameter.requires_grad for parameter in mixture.gating_node.model.parameters())


@pytest.mark.parametrize("kind", ["feed_forward_block", "ffn_expert"])
def test_a_mixture_made_from_a_feed_forward_node_keeps_its_description_and_history(kind: str, tmp_path: Path) -> None:
    node = _node(kind)
    node.description, node.metadata = "trained", {"source": "test"}
    node.record_training(1000, sources="web")
    node.save(parts_dir=tmp_path)
    node.record_training(50, sources="code")

    mixture = dense_to_moe(node, num_experts=2).node

    assert (mixture.description, mixture.metadata) == ("trained", {"source": "test"})
    assert mixture.metadata is not node.metadata
    assert mixture.history.parent == node.history.parent is not None
    assert mixture.history.training == node.history.training
    assert mixture.history.total_tokens == 1050


@pytest.mark.parametrize("frozen", ["self_attn.out_proj.weight", "self_attn.in_proj_weight"])
def test_rotary_attention_keeps_each_frozen_weight_of_the_learned_one_frozen(frozen: str) -> None:
    torch.manual_seed(0)
    layer = CausalEncoderLayer("layer", d_model=16, num_heads=4, d_ff=32, norm_first=True)
    layer.model.get_parameter(frozen).requires_grad_(False)
    positions = PositionalEncodingNode("pos", d_model=16, encoding="learned")

    _, (result,) = learned_to_rotary(positions, [layer])

    assert {name for name, parameter in result.node.model.named_parameters() if not parameter.requires_grad} == {frozen}


def test_pre_norm_copies_keep_the_flags_of_the_norm_weights_they_take() -> None:
    torch.manual_seed(0)
    layers = [CausalEncoderLayer(f"layer_{index}", d_model=16, num_heads=4, d_ff=32) for index in range(2)]
    for layer in layers:
        layer.norm1.weight.requires_grad_(False)
    layers[0].norm2.bias.requires_grad_(False)

    first, second = (result.node for result in post_norm_to_pre_norm(layers))

    frozen = {
        index: {name for name, parameter in copy.model.named_parameters() if not parameter.requires_grad}
        for index, copy in enumerate((first, second))
    }
    # norm1 moves to norm2; the previous layer's norm2 to norm1; the first norm1 keeps its own flags
    assert frozen == {0: {"norm1.weight", "norm2.weight"}, 1: {"norm1.bias", "norm2.weight"}}
