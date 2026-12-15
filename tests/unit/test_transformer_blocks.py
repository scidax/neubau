from __future__ import annotations

from typing import Any

import pytest
import torch

from neubau.node_types import (
    CausalEncoderLayer,
    CrossAttentionNode,
    DecoderLayer,
    EncoderLayer,
    MultiHeadAttentionNode,
    SelfAttentionNode,
    SparseTopKCausalEncoderPopulationLayerNode,
)
from neubau.utils import make_causal_mask, prepare_for_inference, prepare_for_training

from helpers import causal_mask

BATCH, SEQ_LEN, D_MODEL = 2, 5, 8


def _layer(causal: bool, **options: Any) -> EncoderLayer:
    torch.manual_seed(0)
    layer_cls = CausalEncoderLayer if causal else EncoderLayer
    return layer_cls(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16, **options)


def _right_padded_mask() -> torch.Tensor:
    # The second sequence ends in two padding tokens; every query still sees a key.
    mask = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    mask[1, -2:] = True
    return mask


def _run(layer: EncoderLayer, x: torch.Tensor, pad: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    if attn_mask is None:
        return layer(x, pad)[0]
    return layer(x, pad, attn_mask)[0]


def _reference_attention(
    layer: EncoderLayer, x: torch.Tensor, pad: torch.Tensor, attn_mask: torch.Tensor | None
) -> torch.Tensor:
    out, _ = layer.self_attn(x, x, x, key_padding_mask=pad, attn_mask=attn_mask, need_weights=False)
    return out


def test_encoder_layers_default_to_post_norm_with_ffn_residual_dropout() -> None:
    for causal in (False, True):
        layer = _layer(causal, attention_dropout_p=0.1, ffn_dropout_p=0.2)
        assert layer.norm_first is False
        assert layer.residual_dropout_p is None
        assert layer.dropout.p == pytest.approx(0.2)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_post_norm_layer_matches_hand_written_reference(causal: bool, grad_enabled: bool) -> None:
    layer = _layer(causal, attention_dropout_p=0.1, ffn_dropout_p=0.1)
    prepare_for_inference([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = _right_padded_mask()
    attn_mask = causal_mask(SEQ_LEN) if causal else None

    with torch.set_grad_enabled(grad_enabled):
        actual = _run(layer, x, pad, attn_mask)
        expected = layer.norm1(x + _reference_attention(layer, x, pad, attn_mask))
        expected = layer.norm2(expected + layer.ffn(expected))

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_pre_norm_layer_matches_hand_written_reference(causal: bool, grad_enabled: bool) -> None:
    layer = _layer(causal, attention_dropout_p=0.1, ffn_dropout_p=0.1, norm_first=True)
    prepare_for_inference([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = _right_padded_mask()
    attn_mask = causal_mask(SEQ_LEN) if causal else None

    with torch.set_grad_enabled(grad_enabled):
        actual = _run(layer, x, pad, attn_mask)
        expected = x + _reference_attention(layer, layer.norm1(x), pad, attn_mask)
        expected = expected + layer.ffn(layer.norm2(expected))

    assert torch.equal(actual, expected)


def test_pre_norm_causal_population_layer_matches_hand_written_reference() -> None:
    torch.manual_seed(0)
    layer = SparseTopKCausalEncoderPopulationLayerNode(
        name="pop",
        d_model=D_MODEL,
        num_heads=2,
        d_ff=16,
        num_experts=3,
        top_k=2,
        dropout_p=0.1,
        norm_first=True,
    )
    prepare_for_inference([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = _right_padded_mask()
    causal = causal_mask(SEQ_LEN)

    with torch.no_grad():
        actual = layer(x, pad, causal)[0]
        hidden = x + _reference_attention(layer, layer.norm1(x), pad, causal)
        expected = hidden + layer.moe_node(layer.norm2(hidden), pad)[0]
        expected = expected.masked_fill(pad.unsqueeze(-1), 0.0)

    assert layer.norm_first is True
    assert torch.equal(actual, expected)


def test_dropout_sites_follow_their_options() -> None:
    layer = _layer(True, attention_dropout_p=0.1, ffn_dropout_p=0.2, residual_dropout_p=0.3)
    assert layer.self_attn.dropout == pytest.approx(0.1)
    assert layer.ffn[2].p == pytest.approx(0.2)
    assert layer.dropout.p == pytest.approx(0.3)

    population = SparseTopKCausalEncoderPopulationLayerNode(
        name="pop", d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=3, dropout_p=0.2, residual_dropout_p=0.05
    )
    assert population.self_attn.dropout == pytest.approx(0.2)
    assert population.dropout.p == pytest.approx(0.05)


@pytest.mark.parametrize("norm_first", [False, True])
def test_residual_dropout_drops_both_sublayer_outputs_in_training(norm_first: bool) -> None:
    # Full residual dropout removes the attention and FFN outputs; nothing else is random.
    layer = _layer(True, residual_dropout_p=1.0, norm_first=norm_first)
    prepare_for_training([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    actual = layer(x, _right_padded_mask(), causal_mask(SEQ_LEN))[0]

    expected = x if norm_first else layer.norm2(layer.norm1(x))
    assert torch.equal(actual, expected)


def test_layers_rebuilt_from_old_payload_are_post_norm() -> None:
    # Configuration as saved by NEUBAU 0.1.0, before norm_first and residual_dropout_p existed.
    payload = {
        "d_model": D_MODEL,
        "num_heads": 2,
        "d_ff": 16,
        "attention_dropout_p": 0.1,
        "ffn_dropout_p": 0.2,
        "activation": "gelu",
    }
    for layer_cls in (EncoderLayer, CausalEncoderLayer):
        layer = layer_cls.from_persisted_config(name="old", payload=payload)
        assert layer.norm_first is False
        assert layer.residual_dropout_p is None
        assert layer.dropout.p == pytest.approx(0.2)


def test_norm_and_residual_options_are_persisted_config() -> None:
    layer = _layer(True, norm_first=True, residual_dropout_p=0.25)
    config = layer.to_persisted_config()
    assert config["norm_first"] is True
    assert config["residual_dropout_p"] == pytest.approx(0.25)

    rebuilt = CausalEncoderLayer.from_persisted_config(name="layer", payload=config)
    assert rebuilt.norm_first is True
    assert rebuilt.residual_dropout_p == pytest.approx(0.25)
    assert rebuilt.dropout.p == pytest.approx(0.25)

    default_config = _layer(True).to_persisted_config()
    assert default_config["norm_first"] is False
    assert default_config["residual_dropout_p"] is None


def _set_mode(layer: EncoderLayer, training: bool) -> None:
    if training:
        prepare_for_training([layer])
    else:
        prepare_for_inference([layer])


def _run_seeded(
    layer: EncoderLayer, x: torch.Tensor, pad: torch.Tensor, attn_mask: torch.Tensor | None, grad_enabled: bool
) -> torch.Tensor:
    # The same seed gives both runs the same dropout masks in training mode.
    torch.manual_seed(1)
    with torch.set_grad_enabled(grad_enabled):
        return _run(layer, x, pad, attn_mask)


def _assert_unchanged(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Rows a mask change does not touch must keep their values up to rounding.

    The two runs pass different masks, so PyTorch may pick a different
    attention kernel for each, and summation order can then differ in the last
    bits on some CPUs. Exact equality held on one machine and failed in CI.
    """

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_query_row_without_visible_key_is_zero_attention_and_leaves_other_rows_unchanged(
    norm_first: bool, training: bool, grad_enabled: bool
) -> None:
    layer = _layer(True, attention_dropout_p=0.2, ffn_dropout_p=0.2, norm_first=norm_first)
    _set_mode(layer, training)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = _right_padded_mask()
    causal = causal_mask(SEQ_LEN)
    blocked_row = 2
    fully_blocked = causal.clone()
    fully_blocked[blocked_row] = True

    expected = _run_seeded(layer, x, pad, causal, grad_enabled)
    actual = _run_seeded(layer, x, pad, fully_blocked, grad_enabled)

    other_rows = [row for row in range(SEQ_LEN) if row != blocked_row]
    assert torch.isfinite(actual).all()
    _assert_unchanged(actual[:, other_rows], expected[:, other_rows])
    if not training:
        # Without dropout the blocked row only passes the residual stream (and the FFN).
        residual = x[:, blocked_row]
        if norm_first:
            residual_only = residual + layer.ffn(layer.norm2(residual))
        else:
            hidden = layer.norm1(residual)
            residual_only = layer.norm2(hidden + layer.ffn(hidden))
        assert torch.allclose(actual[:, blocked_row], residual_only, atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_fully_padded_sequence_is_finite_and_leaves_other_sequences_unchanged(
    causal: bool, norm_first: bool, training: bool, grad_enabled: bool
) -> None:
    layer = _layer(causal, attention_dropout_p=0.2, ffn_dropout_p=0.2, norm_first=norm_first)
    _set_mode(layer, training)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    attn_mask = causal_mask(SEQ_LEN) if causal else None
    unpadded = _right_padded_mask()
    fully_padded = unpadded.clone()
    fully_padded[0] = True

    expected = _run_seeded(layer, x, unpadded, attn_mask, grad_enabled)
    actual = _run_seeded(layer, x, fully_padded, attn_mask, grad_enabled)

    assert torch.isfinite(actual).all()
    _assert_unchanged(actual[1:], expected[1:])


@pytest.mark.parametrize("norm_first", [False, True])
def test_left_padded_sequence_matches_unpadded_suffix_in_eval_mode(norm_first: bool) -> None:
    layer = _layer(True, attention_dropout_p=0.2, ffn_dropout_p=0.2, norm_first=norm_first)
    prepare_for_inference([layer])
    num_padding = 2
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    pad[0, :num_padding] = True

    with torch.no_grad():
        padded_out = layer(x, pad, causal_mask(SEQ_LEN))[0]
        suffix = x[:1, num_padding:]
        suffix_len = SEQ_LEN - num_padding
        suffix_out = layer(suffix, torch.zeros(1, suffix_len, dtype=torch.bool), causal_mask(suffix_len))[0]

    assert torch.isfinite(padded_out).all()
    assert torch.allclose(padded_out[0, num_padding:], suffix_out[0], atol=1e-6)


@pytest.mark.parametrize("norm_first", [False, True])
def test_fully_masked_rows_give_finite_gradients(norm_first: bool) -> None:
    layer = _layer(True, attention_dropout_p=0.2, ffn_dropout_p=0.2, norm_first=norm_first)
    prepare_for_training([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL, requires_grad=True)
    pad = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    pad[0] = True
    pad[1, :2] = True

    layer(x, pad, causal_mask(SEQ_LEN))[0].square().sum().backward()

    assert layer.model is not None
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in layer.model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("norm_first", [False, True])
def test_query_row_without_visible_key_gets_zero_attention_in_training_mode(norm_first: bool) -> None:
    # NEUBAU 0.1.0 gave such a row the attention output bias in training mode.
    layer = _layer(True, attention_dropout_p=0.0, ffn_dropout_p=0.0, norm_first=norm_first)
    prepare_for_training([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    blocked_row = 2
    fully_blocked = causal_mask(SEQ_LEN)
    fully_blocked[blocked_row] = True

    actual = layer(x, _right_padded_mask(), fully_blocked)[0]

    residual = x[:, blocked_row]
    if norm_first:
        residual_only = residual + layer.ffn(layer.norm2(residual))
    else:
        hidden = layer.norm1(residual)
        residual_only = layer.norm2(hidden + layer.ffn(hidden))
    assert torch.allclose(actual[:, blocked_row], residual_only, atol=1e-6)


@pytest.mark.parametrize("causal", [False, True])
def test_attention_output_keeps_the_memory_layout_of_multihead_attention(causal: bool) -> None:
    # The residual dropout draws its mask in memory order, so the same layout gives the same
    # dropout masks for the same seed as NEUBAU 0.1.0, which returned this output unchanged.
    layer = _layer(causal)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    attn_mask = causal_mask(SEQ_LEN) if causal else None
    direct, _ = layer.self_attn(x, x, x, need_weights=False)

    filled = layer._self_attention(x, _right_padded_mask(), attn_mask)

    assert filled.stride() == direct.stride()


@pytest.mark.parametrize("norm_first", [False, True])
def test_causal_population_layer_query_row_without_visible_key_is_finite(norm_first: bool) -> None:
    torch.manual_seed(0)
    layer = SparseTopKCausalEncoderPopulationLayerNode(
        name="pop", d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=3, top_k=2, norm_first=norm_first
    )
    prepare_for_inference([layer])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    pad = _right_padded_mask()
    causal = causal_mask(SEQ_LEN)
    fully_blocked = causal.clone()
    fully_blocked[0] = True

    with torch.no_grad():
        expected = layer(x, pad, causal)[0]
        actual = layer(x, pad, fully_blocked)[0]

    assert torch.isfinite(actual).all()
    _assert_unchanged(actual[:, 1:], expected[:, 1:])


def test_pad_mask_must_be_boolean_batch_by_sequence() -> None:
    layer = _layer(True)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    with pytest.raises(ValueError, match="pad_mask must be dtype=bool"):
        layer(x, torch.zeros(BATCH, SEQ_LEN), causal_mask(SEQ_LEN))
    with pytest.raises(ValueError, match="pad_mask must have shape"):
        layer(x, torch.zeros(BATCH, SEQ_LEN + 1, dtype=torch.bool), causal_mask(SEQ_LEN))


@pytest.mark.parametrize(
    "kind", ["self_attention", "multi_head_attention", "cross_attention", "decoder_self", "decoder_cross"]
)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_queries_without_visible_keys_get_zero_attention_on_every_attention_path(
    kind: str, training: bool, grad_enabled: bool
) -> None:
    # The fast path of MultiheadAttention (self-attention in eval mode without gradients) gave
    # NaN for such a query, and the other paths the output projection's bias.
    torch.manual_seed(0)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)
    memory = torch.randn(BATCH, SEQ_LEN + 1, D_MODEL)
    no_padding = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    no_memory_padding = torch.zeros(BATCH, SEQ_LEN + 1, dtype=torch.bool)
    node: Any
    if kind == "self_attention":
        node = SelfAttentionNode(name="node", d_model=D_MODEL, num_heads=2)
        run = lambda pad, memory_pad: node(x, pad)[0]  # noqa: E731
    elif kind == "multi_head_attention":
        node = MultiHeadAttentionNode(name="node", d_model=D_MODEL, num_heads=2)
        unmasked = torch.zeros(SEQ_LEN, SEQ_LEN, dtype=torch.bool)
        run = lambda pad, memory_pad: node(x, x, x, pad, unmasked)[0]  # noqa: E731
    elif kind == "cross_attention":
        node = CrossAttentionNode(name="node", d_model=D_MODEL, num_heads=2)
        run = lambda pad, memory_pad: node(x, memory, memory_pad)[0]  # noqa: E731
    else:
        node = DecoderLayer(name="node", d_model=D_MODEL, num_heads=2, d_ff=16)
        causal = make_causal_mask(SEQ_LEN)
        run = lambda pad, memory_pad: node(x, pad, memory, memory_pad, causal)[0]  # noqa: E731
    (prepare_for_training if training else prepare_for_inference)([node])
    fully_padded, fully_padded_memory = no_padding.clone(), no_memory_padding.clone()
    if kind in ("cross_attention", "decoder_cross"):
        fully_padded_memory[0] = True
    else:
        fully_padded[0] = True

    with torch.set_grad_enabled(grad_enabled):
        expected = run(no_padding, no_memory_padding)
        actual = run(fully_padded, fully_padded_memory)

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[1:], expected[1:])
    if not kind.startswith("decoder"):
        assert torch.equal(actual[0], torch.zeros_like(actual[0]))


def test_a_causal_mask_may_have_length_zero() -> None:
    assert make_causal_mask(0).shape == (0, 0)
    with pytest.raises(ValueError, match="tgt_len must be >= 0"):
        make_causal_mask(-1)
