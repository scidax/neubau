from __future__ import annotations

from typing import Any

import pytest
import torch

from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    SparseTopKCausalEncoderPopulationLayerNode,
)
from neubau.utils import prepare_for_inference, prepare_for_training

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
