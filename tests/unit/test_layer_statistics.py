from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any, cast

import pytest
import torch
from torch import Tensor

import neubau.node_types.layer_statistics as layer_statistics
from neubau import Network
from neubau.builders.seq2seq_model import build_seq2seq_transformer_network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.node_types import (
    CausalEncoderLayer,
    CrossAttentionNode,
    DecoderLayer,
    EncoderLayer,
    FeedForwardBlock,
    FullyConnectedNode,
    MultiHeadAttentionNode,
    SelfAttentionNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.node_types.layer_modules import GatedFeedForward, GroupedQueryAttention, SplitProjectionAttention
from neubau.utils import make_causal_mask

D_MODEL, BATCH, SEQ_LEN = 8, 3, 6


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _pad_mask(right_only: bool) -> Tensor:
    mask = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    mask[1, 4:] = True
    if not right_only:
        mask[2, :2] = True
    return mask


def _window(size: int | None) -> Tensor:
    """Return the ``(T, T)`` mask that blocks the keys a causal query outside a window of ``size`` does not see."""

    distance = torch.arange(SEQ_LEN)[:, None] - torch.arange(SEQ_LEN)
    return ~((distance >= 0) & (distance < (size or SEQ_LEN)))


def _split(layer: EncoderLayer) -> EncoderLayer:
    """Give ``layer`` the attention with a module per projection that holds its weights, as quantisation does."""

    attention = SplitProjectionAttention.from_multihead_attention(layer.self_attn)
    layer.self_attn = attention
    layer.model["self_attn"] = attention  # type: ignore[index]
    return layer


# Each kind: the layer's options, whether it is causal, and whether its padding is on the right only
KINDS: dict[str, tuple[dict[str, Any], bool, bool]] = {
    "encoder_post_norm": ({}, False, False),
    "encoder_pre_norm": ({"norm_first": True}, False, False),
    "causal_any_padding": ({"norm_first": True}, True, False),
    "causal_right_padding": ({"norm_first": True, "padding_side": "right"}, True, True),
    "causal_window": ({"norm_first": True, "sliding_window": 3}, True, False),
    "causal_right_padding_window": ({"norm_first": True, "padding_side": "right", "sliding_window": 2}, True, True),
    "grouped_rotary_right_padding": (
        {"norm_first": True, "num_kv_heads": 2, "rotary": True, "qk_norm": True, "padding_side": "right"},
        True,
        True,
    ),
    "grouped_rotary_window": (
        {"norm_first": True, "num_kv_heads": 1, "rotary": True, "sliding_window": 3},
        True,
        False,
    ),
    "split_projections": ({"norm_first": True}, True, False),
    "gated_post_norm": ({"gated_ffn": True, "activation": "silu", "ffn_bias": False}, False, False),
}


def _layer(kind: str) -> EncoderLayer:
    options, causal, _ = KINDS[kind]
    torch.manual_seed(0)
    layer_type = CausalEncoderLayer if causal else EncoderLayer
    layer = layer_type(name="layer", d_model=D_MODEL, num_heads=4, d_ff=16, **options)
    if kind == "split_projections":
        _split(layer)
    assert layer.model is not None
    layer.model.train()
    return layer


def _call(layer: EncoderLayer, kind: str, x: Tensor) -> Tensor:
    _, causal, right_only = KINDS[kind]
    pad_mask = _pad_mask(right_only)
    args = (x, pad_mask, make_causal_mask(SEQ_LEN)) if causal else (x, pad_mask)
    return layer(*args)[0]


def _attention_weights(layer: EncoderLayer, x: Tensor, pad_mask: Tensor, blocked: Tensor | None) -> Tensor:
    """Return the attention weights of ``layer`` for its input ``x``, ``(B, heads, T, T)``, worked out apart from the layer."""

    attention = layer.self_attn
    if isinstance(attention, GroupedQueryAttention):
        query, key, _ = attention.project_qkv(x)
        key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
        visible = ~pad_mask[:, None, None, :]
        if blocked is not None:
            visible = visible & ~blocked
        # Attending to the rows of an identity matrix gives the weights themselves
        values = torch.eye(SEQ_LEN).expand(query.shape[0], query.shape[1], SEQ_LEN, SEQ_LEN)
        return torch.nn.functional.scaled_dot_product_attention(query, key, values, attn_mask=visible)
    if isinstance(attention, SplitProjectionAttention):
        attention = torch.nn.MultiheadAttention(D_MODEL, attention.num_heads, batch_first=True)
        split = layer.self_attn
        with torch.no_grad():
            attention.in_proj_weight.copy_(torch.cat([split.q_proj.weight, split.k_proj.weight, split.v_proj.weight]))
            attention.in_proj_bias.copy_(torch.cat([split.q_proj.bias, split.k_proj.bias, split.v_proj.bias]))
    _, weights = attention(
        x, x, x, key_padding_mask=pad_mask, attn_mask=blocked, need_weights=True, average_attn_weights=False
    )
    return weights


def _expected(layer: EncoderLayer, kind: str, x: Tensor) -> dict[str, Any]:
    """Return the statistics of one call of ``layer`` on ``x``, worked out apart from its counting."""

    options, causal, right_only = KINDS[kind]
    pad_mask = _pad_mask(right_only)
    real = ~pad_mask
    blocked = _window(options.get("sliding_window")) if causal else None
    with torch.no_grad():
        attention_input = layer.norm1(x) if layer.norm_first else x
        weights = _attention_weights(layer, attention_input, pad_mask, blocked)
        entropy = torch.special.entr(weights).sum(dim=-1)  # (B, heads, T)
        mean_entropy = entropy.transpose(0, 1)[:, real].mean(dim=-1)
        attended = layer._self_attention(attention_input, pad_mask, blocked)
        ffn_input = layer.norm2(x + attended) if layer.norm_first else layer.norm1(x + attended)
        fed = layer._feed_forward(ffn_input, pad_mask)
    return {
        "tokens": int(real.sum()),
        "attention_entropy": mean_entropy.tolist(),
        "attention_rms": float(attended[real].square().mean().sqrt()),
        "feed_forward_rms": float(fed[real].square().mean().sqrt()),
        "unit_activity": _activity(layer.ffn, ffn_input, real),
    }


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_layer_counts_the_attention_entropy_and_the_updates_of_its_real_tokens(kind: str) -> None:
    layer = _layer(kind)
    layer.statistics_enabled = True
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    expected = _expected(layer, kind, x)
    _call(layer, kind, x)
    _call(layer, kind, x)

    statistics = layer.statistics()
    assert set(statistics) == {"tokens", "attention_entropy", "attention_rms", "feed_forward_rms", "unit_activity"}
    assert statistics["tokens"] == 2 * expected["tokens"]
    assert statistics["attention_entropy"] == pytest.approx(expected["attention_entropy"], rel=1e-5, abs=1e-6)
    assert statistics["attention_rms"] == pytest.approx(expected["attention_rms"], rel=1e-5)
    assert statistics["feed_forward_rms"] == pytest.approx(expected["feed_forward_rms"], rel=1e-5)
    assert statistics["unit_activity"] == pytest.approx(expected["unit_activity"], abs=1e-6)
    assert len(statistics["unit_activity"]) == 16 and 0 < sum(statistics["unit_activity"]) < 16
    # Real tokens see at most every position, and most of them more than one
    assert all(0.0 < entropy < math.log(SEQ_LEN) for entropy in statistics["attention_entropy"])


def test_the_entropy_is_the_same_in_chunks_of_any_size(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    counted = []
    for chunk_scores in (1 << 24, 4 * SEQ_LEN * BATCH, 1):
        monkeypatch.setattr(layer_statistics, "ENTROPY_CHUNK_SCORES", chunk_scores)
        layer = _layer("causal_window")
        layer.statistics_enabled = True
        _call(layer, "causal_window", x)
        counted.append(layer.statistics())
    for statistics in counted[1:]:
        assert statistics["attention_entropy"] == pytest.approx(counted[0]["attention_entropy"], rel=1e-6)


def test_a_layer_counts_in_training_mode_only_and_once_with_activation_checkpointing() -> None:
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    layer = _layer("causal_any_padding")
    _call(layer, "causal_any_padding", x)
    assert layer.statistics() == {
        "tokens": 0,
        "attention_entropy": [0.0] * 4,
        "attention_rms": 0.0,
        "feed_forward_rms": 0.0,
        "unit_activity": [0.0] * 16,
    }
    layer.statistics_enabled = True
    assert layer.model is not None
    layer.model.eval()
    _call(layer, "causal_any_padding", x)
    assert layer.statistics()["tokens"] == 0

    # Recomputed in backward, the sub-layers count nothing more
    checkpointed = _layer("causal_any_padding")
    checkpointed.activation_checkpointing = True
    checkpointed.statistics_enabled = True
    _call(checkpointed, "causal_any_padding", x.clone().requires_grad_(True)).sum().backward()
    layer.model.train()
    layer.reset_statistics()
    _call(layer, "causal_any_padding", x)
    assert checkpointed.statistics() == pytest.approx(layer.statistics())
    assert checkpointed.statistics()["tokens"] == int((~_pad_mask(False)).sum())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's MPS device")
def test_statistics_keep_their_counts_between_the_cpu_and_mps() -> None:
    # MPS holds the sums in float32, the CPU in float64
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    layer = _layer("causal_any_padding")
    layer.statistics_enabled = True
    _call(layer, "causal_any_padding", x)
    once = layer.statistics()
    layer.to("mps")
    pad_mask, causal_mask = _pad_mask(False).to("mps"), make_causal_mask(SEQ_LEN, device="mps")
    layer(x.to("mps"), pad_mask, causal_mask)
    twice = layer.statistics()
    layer.to("cpu")
    _call(layer, "causal_any_padding", x)
    for counted, calls in ((twice, 2), (layer.statistics(), 3)):
        assert counted["tokens"] == calls * once["tokens"]
        assert counted["attention_rms"] == pytest.approx(once["attention_rms"], rel=1e-5)
        assert counted["attention_entropy"] == pytest.approx(once["attention_entropy"], rel=1e-5)
        assert counted["unit_activity"] == pytest.approx(once["unit_activity"])


def test_the_history_records_the_layer_statistics() -> None:
    layer = _layer("encoder_pre_norm")
    layer.statistics_enabled = True
    _call(layer, "encoder_pre_norm", torch.randn(BATCH, SEQ_LEN, D_MODEL))
    assert layer.history.statistics == pytest.approx(layer.statistics())
    layer.reset_statistics()
    assert layer.history.statistics["tokens"] == int((~_pad_mask(False)).sum())


def _lm_inputs(spec: ModelFactorySpec) -> dict[str, Tensor]:
    torch.manual_seed(1)
    pad_mask = torch.zeros(2, spec.max_seq_len, dtype=torch.bool)
    pad_mask[1, -3:] = True
    return {
        "input_ids": torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }


def _lm(builder: Callable[[], Network]) -> Network:
    torch.manual_seed(0)
    return builder().train()


@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_a_compiled_network_counts_the_layer_statistics_of_eager_mode(padding_side: Any) -> None:
    # Without dropout, whose masks differ between eager and compiled code
    spec = ModelFactorySpec(num_encoder_layers=2, attention_dropout_p=0.0, ffn_dropout_p=0.0, padding_side=padding_side)
    eager_lm, compiled_lm = (_lm(lambda: build_default_lm(spec)) for _ in range(2))
    for network in (eager_lm, compiled_lm):
        network.enable_statistics()
    inputs = _lm_inputs(spec)
    compiled = torch.compile(compiled_lm, backend="aot_eager", fullgraph=True)
    for _ in range(2):
        eager_lm(**inputs)["logits"].sum().backward()
        compiled(**inputs)["logits"].sum().backward()

    statistics, expected = compiled_lm.statistics(), eager_lm.statistics()
    assert len(statistics) == 2
    assert statistics.keys() == expected.keys()
    for name, entry in statistics.items():
        assert entry == pytest.approx(expected[name], rel=1e-5), name
    # Two calls of the 13 real tokens of the batch
    assert all(entry["tokens"] == 26 for entry in statistics.values())


def test_a_network_enables_the_statistics_of_the_types_it_is_given() -> None:
    spec = ModelFactorySpec(num_encoder_layers=2)
    lm = _lm(lambda: build_moe_lm(MoeFactorySpec(base=spec)))
    lm.enable_statistics(types=SparseTopKMoELayerNode)
    lm(**_lm_inputs(spec))
    statistics = lm.statistics()
    assert statistics
    assert all(set(entry) == {"tokens", "expert_tokens", "dropped_tokens"} for entry in statistics.values())

    lm.enable_statistics(types=(EncoderLayer,))
    lm(**_lm_inputs(spec))
    layers = {name: entry for name, entry in lm.statistics().items() if "attention_entropy" in entry}
    assert len(layers) == sum(isinstance(node, EncoderLayer) for node in lm.nodes.values())
    assert len(layers) >= 2
    assert all(entry["tokens"] == 13 for entry in layers.values())
    # The mixtures do the layers' feed-forward work
    assert all(entry["unit_activity"] == [] for entry in layers.values())

    with pytest.raises(ValueError, match="FullyConnectedNode counts no statistics"):
        lm.enable_statistics(types=FullyConnectedNode)
    with pytest.raises(ValueError, match="types must be node types, got 'layer'"):
        lm.enable_statistics(types=("layer",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="enabled must be True or False"):
        lm.enable_statistics(1)  # type: ignore[arg-type]


def test_a_causal_population_layer_counts_the_layer_statistics_and_its_mixture_the_routing() -> None:
    spec = ModelFactorySpec(num_encoder_layers=1)
    lm = _lm(lambda: build_population_lm(PopulationFactorySpec(base=spec)))
    lm.enable_statistics()
    lm(**_lm_inputs(spec))
    population = next(
        node for node in lm.nodes.values() if isinstance(node, SparseTopKCausalEncoderPopulationLayerNode)
    )
    statistics = lm.statistics()
    assert statistics[population.name]["tokens"] == 13
    assert statistics[population.name]["feed_forward_rms"] > 0.0
    assert statistics[population.moe_node.name]["tokens"] == 13


# Feed-forward blocks, decoder layers and attention nodes


def _activity(stack: torch.nn.Module, h: Tensor, real: Tensor | None) -> list[float]:
    """Return the share of the tokens ``real`` marks for which each unit of ``stack`` is active, apart from counting."""

    with torch.no_grad():
        if isinstance(stack, GatedFeedForward):
            pre = stack.gate_up_proj(h)[..., : stack.d_ff]
            active = stack.activation(pre) > 0
        else:
            active = stack[1](stack[0](h)) > 0
    if real is None:
        real = torch.ones(active.shape[:-1], dtype=torch.bool)
    return (active[real].float().mean(dim=0)).tolist()


def _weights(attention: torch.nn.MultiheadAttention, query: Tensor, key: Tensor, **masks: Tensor | None) -> Tensor:
    """Return each head's attention weights, ``(B, heads, T, S)``, worked out by ``MultiheadAttention``."""

    _, weights = attention(query, key, key, need_weights=True, average_attn_weights=False, **masks)
    return weights


def _mean_entropy(weights: Tensor, real: Tensor) -> list[float]:
    entropy = torch.special.entr(weights).sum(dim=-1)  # (B, heads, T)
    return entropy.transpose(0, 1)[:, real].mean(dim=-1).tolist()


def test_a_feed_forward_block_counts_every_token_and_its_active_units() -> None:
    torch.manual_seed(0)
    block = FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=16, activation="gelu")
    assert block.model is not None
    with torch.no_grad():
        first = cast(torch.nn.Linear, block.model[0])
        first.bias[0], first.bias[1] = -1e3, 1e3
    block.model.train()
    block.statistics_enabled = True
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    output = block(x)[0].detach()
    block(x)

    statistics = block.statistics()
    assert set(statistics) == {"tokens", "output_rms", "unit_activity"}
    assert statistics["tokens"] == 2 * BATCH * SEQ_LEN
    assert statistics["output_rms"] == pytest.approx(float(output.square().mean().sqrt()), rel=1e-5)
    assert statistics["unit_activity"] == pytest.approx(_activity(block.model, x, None), abs=1e-6)
    # A unit that is never active can go, and one always active stays
    assert statistics["unit_activity"][:2] == [0.0, 1.0]
    torch.testing.assert_close(output, block.model(x), rtol=0, atol=0)
    block.model.eval()
    block(x)
    assert block.statistics()["tokens"] == 2 * BATCH * SEQ_LEN


def _decoder(**options: Any) -> DecoderLayer:
    torch.manual_seed(0)
    layer = DecoderLayer("decoder", d_model=D_MODEL, num_heads=2, d_ff=16, **options)
    assert layer.model is not None
    layer.model.train()
    return layer


def _decoder_inputs() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    torch.manual_seed(1)
    memory_len = SEQ_LEN + 2
    memory_pad_mask = torch.zeros(BATCH, memory_len, dtype=torch.bool)
    memory_pad_mask[0, -3:] = True
    return (
        torch.randn(BATCH, SEQ_LEN, D_MODEL),
        _pad_mask(True),
        torch.randn(BATCH, memory_len, D_MODEL),
        memory_pad_mask,
        make_causal_mask(SEQ_LEN),
    )


def test_a_decoder_layer_counts_both_attentions_its_updates_and_its_active_units() -> None:
    layer = _decoder()
    layer.statistics_enabled = True
    x, tgt_pad_mask, memory, memory_pad_mask, causal_mask = _decoder_inputs()
    real = ~tgt_pad_mask
    # Worked out apart from counting, without dropout
    with torch.no_grad():
        self_weights = _weights(layer.self_attn, x, x, key_padding_mask=tgt_pad_mask, attn_mask=causal_mask)
        attended = layer.self_attn(x, x, x, key_padding_mask=tgt_pad_mask, attn_mask=causal_mask)[0]
        h = layer.norm1(x + attended)
        cross_weights = _weights(layer.cross_attn, h, memory, key_padding_mask=memory_pad_mask)
        crossed = layer.cross_attn(h, memory, memory, key_padding_mask=memory_pad_mask)[0]
        h = layer.norm2(h + crossed)
        fed = layer.ffn(h)

    layer(x, tgt_pad_mask, memory, memory_pad_mask, causal_mask)

    statistics = layer.statistics()
    assert set(statistics) == {
        "tokens",
        "attention_entropy",
        "cross_attention_entropy",
        "attention_rms",
        "cross_attention_rms",
        "feed_forward_rms",
        "unit_activity",
    }
    assert statistics["tokens"] == int(real.sum())
    assert statistics["attention_entropy"] == pytest.approx(_mean_entropy(self_weights, real), rel=1e-5)
    assert statistics["cross_attention_entropy"] == pytest.approx(_mean_entropy(cross_weights, real), rel=1e-5)
    for name, update in (("attention_rms", attended), ("cross_attention_rms", crossed), ("feed_forward_rms", fed)):
        assert statistics[name] == pytest.approx(float(update[real].square().mean().sqrt()), rel=1e-5), name
    assert statistics["unit_activity"] == pytest.approx(_activity(layer.ffn, h, real), abs=1e-6)
    # The causal mask narrows the self-attention, and the memory is longer
    assert statistics["attention_entropy"][0] < statistics["cross_attention_entropy"][0]


FEED_FORWARD_KINDS = ["encoder", "gated_encoder", "decoder", "block"]


def _with_feed_forward(
    kind: str, dropout_p: float
) -> tuple[EncoderLayer | DecoderLayer | FeedForwardBlock, Callable[[], Tensor], torch.nn.Module, Tensor]:
    """Return a node with its own feed-forward stack in training mode, a call of it, the stack and the tokens it counts."""

    torch.manual_seed(0)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    node: EncoderLayer | DecoderLayer | FeedForwardBlock
    if kind == "block":
        node = FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=16, dropout_p=dropout_p)
        assert node.model is not None
        node.model.train()
        block = node
        return node, lambda: block(x)[0], node.model, torch.ones(BATCH, SEQ_LEN, dtype=torch.bool)
    if kind == "decoder":
        node = _decoder(attention_dropout_p=dropout_p, ffn_dropout_p=dropout_p)
        decoder, inputs = node, _decoder_inputs()
        return node, lambda: decoder(*inputs)[0], node.ffn, ~inputs[1]
    options: dict[str, Any] = {"gated_ffn": True, "activation": "silu"} if kind == "gated_encoder" else {}
    node = EncoderLayer(
        "layer",
        d_model=D_MODEL,
        num_heads=4,
        d_ff=16,
        attention_dropout_p=dropout_p,
        ffn_dropout_p=dropout_p,
        **options,
    )
    assert node.model is not None
    node.model.train()
    encoder, pad_mask = node, _pad_mask(False)
    return node, lambda: encoder(x, pad_mask)[0], node.ffn, ~pad_mask


def _activation(stack: torch.nn.Module) -> torch.nn.Module:
    return stack.activation if isinstance(stack, GatedFeedForward) else cast(torch.nn.Module, stack[1])


@pytest.mark.parametrize("hooked", [False, True])
@pytest.mark.parametrize("kind", FEED_FORWARD_KINDS)
def test_counting_leaves_the_output_and_the_random_state_as_they_are(kind: str, hooked: bool) -> None:
    node, call, stack, _ = _with_feed_forward(kind, dropout_p=0.2)
    calls: list[int] = []
    if hooked:
        stack.register_forward_hook(lambda module, args, output: calls.append(1) or output * 0.5)
    results = []
    for enabled in (False, True):
        node.statistics_enabled = enabled
        torch.manual_seed(1)
        results.append((call(), torch.rand(4)))

    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert len(calls) == (2 if hooked else 0)
    assert node.statistics()["tokens"] > 0


@pytest.mark.parametrize("change", ["forward_hook", "forward_pre_hook", "forward", "global_hook"])
@pytest.mark.parametrize("kind", FEED_FORWARD_KINDS)
def test_statistics_count_what_a_hooked_or_wrapped_feed_forward_stack_computes(kind: str, change: str) -> None:
    node, call, stack, real = _with_feed_forward(kind, dropout_p=0.0)
    seen: list[Tensor] = []
    handles = [_activation(stack).register_forward_hook(lambda module, args, output: seen.append(output > 0))]
    if change == "forward_hook":
        handles.append(stack.register_forward_hook(lambda module, args, output: output * 0.0))
    elif change == "forward_pre_hook":
        handles.append(stack.register_forward_pre_hook(lambda module, args: (-args[0],)))
    elif change == "forward":
        original = stack.forward
        stack.forward = lambda x: original(-x)  # type: ignore[method-assign]
    else:
        handles.append(
            torch.nn.modules.module.register_module_forward_hook(
                lambda module, args, output: output * 0.0 if module is stack else None
            )
        )
    try:
        expected = call()
        handles.pop(0).remove()
        node.statistics_enabled = True
        output = call()
    finally:
        for handle in handles:
            handle.remove()

    assert torch.equal(output, expected)
    statistics = node.statistics()
    (active,) = seen
    assert statistics["unit_activity"] == pytest.approx(active[real].float().mean(dim=0).tolist(), abs=1e-6)
    rms = statistics["output_rms" if kind == "block" else "feed_forward_rms"]
    assert (rms == 0.0) == (change in ("forward_hook", "global_hook"))


def test_statistics_need_a_feed_forward_stack_whose_activation_runs_once() -> None:
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    with pytest.raises(ValueError, match="got a feed-forward stack of type Linear"):
        layer_statistics.feed_forward_with_activity(torch.nn.Linear(D_MODEL, D_MODEL), x)
    stack = torch.nn.Sequential(
        torch.nn.Linear(D_MODEL, 16), torch.nn.ReLU(), torch.nn.Dropout(0.0), torch.nn.Linear(16, D_MODEL)
    )
    stack.forward = lambda x: stack[3](torch.relu(stack[0](x)))  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="runs its activation module once, but the Sequential ran its ReLU 0 times"):
        layer_statistics.feed_forward_with_activity(stack, x)
    assert not stack[1]._forward_hooks


def test_a_quantised_decoder_layer_counts_as_one_with_split_projections() -> None:
    inputs = _decoder_inputs()
    plain, split = _decoder(), _decoder()
    for name in ("self_attn", "cross_attn"):
        attention = SplitProjectionAttention.from_multihead_attention(getattr(split, name))
        setattr(split, name, attention)
        split.model[name] = attention  # type: ignore[index]
    for layer in (plain, split):
        layer.statistics_enabled = True
        layer(*inputs)
    expected = plain.statistics()
    # pytest.approx compares the lists of a mapping exactly, so each statistic on its own
    for name, value in split.statistics().items():
        assert value == pytest.approx(expected[name], rel=1e-5), name


def test_attention_nodes_count_the_entropy_and_the_output_of_their_queries() -> None:
    torch.manual_seed(0)
    x, tgt_pad_mask, memory, memory_pad_mask, causal_mask = _decoder_inputs()
    nodes = {
        "self": SelfAttentionNode("self", d_model=D_MODEL, num_heads=2),
        "cross": CrossAttentionNode("cross", d_model=D_MODEL, num_heads=2),
        "multi_head": MultiHeadAttentionNode("multi_head", d_model=D_MODEL, num_heads=2),
    }
    # Each query sees the keys up to two positions after its own
    blocked = torch.ones(SEQ_LEN, SEQ_LEN + 2, dtype=torch.bool).triu(3)
    calls: dict[str, tuple[tuple[Tensor, ...], Tensor, Tensor, dict[str, Tensor | None]]] = {
        "self": ((x, tgt_pad_mask), x, ~tgt_pad_mask, {"key_padding_mask": tgt_pad_mask}),
        "cross": (
            (x, memory, memory_pad_mask),
            memory,
            torch.ones_like(tgt_pad_mask),
            {"key_padding_mask": memory_pad_mask},
        ),
        "multi_head": (
            (x, memory, memory, memory_pad_mask, blocked),
            memory,
            torch.ones_like(tgt_pad_mask),
            {"key_padding_mask": memory_pad_mask, "attn_mask": blocked},
        ),
    }
    for name, node in nodes.items():
        arguments, key, real, masks = calls[name]
        attention = cast(torch.nn.MultiheadAttention, node.model)
        attention.train()
        node.statistics_enabled = True
        with torch.no_grad():
            weights = _weights(attention, x, key, **masks)
            output = attention(x, key, key, **masks)[0]

        node(*arguments)

        statistics = node.statistics()
        assert set(statistics) == {"tokens", "attention_entropy", "output_rms"}
        assert statistics["tokens"] == int(real.sum()), name
        assert statistics["attention_entropy"] == pytest.approx(_mean_entropy(weights, real), rel=1e-5), name
        assert statistics["output_rms"] == pytest.approx(float(output[real].square().mean().sqrt()), rel=1e-5), name


def test_a_compiled_sequence_to_sequence_network_counts_the_statistics_of_eager_mode() -> None:
    networks = []
    for _ in range(2):
        torch.manual_seed(0)
        networks.append(
            build_seq2seq_transformer_network(
                name="s2s", src_vocab_size=40, tgt_vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_len=6
            ).train()
        )
    eager, compiled_network = networks
    for network in networks:
        network.enable_statistics()
    generator = torch.Generator().manual_seed(1)
    padding = torch.tensor([[False] * 6, [False] * 4 + [True] * 2])
    inputs = {
        "src_ids": torch.randint(0, 40, (2, 6), generator=generator),
        "tgt_in_ids": torch.randint(0, 40, (2, 6), generator=generator),
        "src_pad_mask": padding,
        "tgt_pad_mask": padding,
        "causal_mask": make_causal_mask(6),
    }
    compiled = torch.compile(compiled_network, backend="aot_eager", fullgraph=True)
    eager(**inputs)["logits"].sum().backward()
    compiled(**inputs)["logits"].sum().backward()

    statistics, expected = compiled_network.statistics(), eager.statistics()
    assert {type(compiled_network.nodes[name]).__name__ for name in statistics} >= {"DecoderLayer", "EncoderLayer"}
    assert statistics.keys() == expected.keys()
    for name, entry in statistics.items():
        for statistic, value in entry.items():
            assert value == pytest.approx(expected[name][statistic], rel=1e-5), (name, statistic)
    decoder = next(entry for name, entry in statistics.items() if "cross_attention_entropy" in entry)
    assert decoder["tokens"] == 10 and len(decoder["unit_activity"]) == 32
