from __future__ import annotations

from typing import Any

import pytest

from neubau.builders.transformer_parts import build_sparse_topk_encoder_population_nodes
from neubau.node_types import (
    CausalEncoderLayer,
    EmbeddingNode,
    EncoderLayer,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
)

SIZES = {"d_model": 8, "num_heads": 2, "d_ff": 16}


@pytest.mark.parametrize("layer_type", [EncoderLayer, CausalEncoderLayer])
@pytest.mark.parametrize(
    "option",
    [
        {"norm_first": "false"},
        {"norm_first": 1},
        {"activation_checkpointing": "no"},
        {"residual_dropout_p": True},
        {"residual_dropout_p": 1.5},
        {"residual_dropout_p": -0.1},
        {"residual_dropout_p": "0.1"},
    ],
)
def test_encoder_layers_refuse_invalid_options(layer_type: type[EncoderLayer], option: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(option))):
        layer_type(name="layer", **SIZES, **option)


def test_encoder_layers_keep_valid_options() -> None:
    layer = EncoderLayer(name="layer", **SIZES, norm_first=True, residual_dropout_p=0, activation_checkpointing=True)
    assert layer.norm_first is True
    assert layer.activation_checkpointing is True
    assert layer.residual_dropout_p == 0.0
    assert isinstance(layer.residual_dropout_p, float)


@pytest.mark.parametrize("value", [True, 1.5, -0.5])
def test_causal_population_layer_refuses_invalid_attention_dropout(value: Any) -> None:
    with pytest.raises(ValueError, match="attention_dropout_p"):
        SparseTopKCausalEncoderPopulationLayerNode(name="layer", **SIZES, num_experts=2, attention_dropout_p=value)


@pytest.mark.parametrize("padding_idx", [True, 10, -11, 2.0, "1"])
def test_embedding_refuses_invalid_padding_idx(padding_idx: Any) -> None:
    with pytest.raises(ValueError, match="padding_idx"):
        EmbeddingNode(name="emb", vocab_size=10, d_model=4, padding_idx=padding_idx)


def test_embedding_takes_a_negative_padding_idx_as_pytorch_does() -> None:
    node = EmbeddingNode(name="emb", vocab_size=10, d_model=4, padding_idx=-1)
    assert node.padding_idx == -1
    assert node.model.padding_idx == 9
    assert float(node.model.weight[9].detach().abs().sum()) == 0.0


def _encoder_population(**options: Any) -> list[SparseTopKEncoderPopulationLayerNode]:
    body_nodes, _ = build_sparse_topk_encoder_population_nodes(
        prefix="p_", num_layers=2, num_experts=3, **SIZES, **options
    )
    layers = [node for node in body_nodes if isinstance(node, SparseTopKEncoderPopulationLayerNode)]
    assert len(layers) == 2
    return layers


def test_encoder_population_layer_reports_the_options_of_its_experts() -> None:
    for layer in _encoder_population(norm_first=True, residual_dropout_p=0.2, activation_checkpointing=True):
        assert layer.norm_first is True
        assert layer.residual_dropout_p == 0.2
        assert layer.activation_checkpointing is True
    layer = _encoder_population()[0]
    assert (layer.norm_first, layer.residual_dropout_p, layer.activation_checkpointing) == (False, None, False)


@pytest.mark.parametrize("option", ["norm_first", "residual_dropout_p", "activation_checkpointing"])
def test_encoder_population_layer_refuses_setting_the_options_of_its_experts(option: str) -> None:
    layer = _encoder_population()[0]
    with pytest.raises(AttributeError, match="set it on them"):
        setattr(layer, option, True)


def test_encoder_population_layer_reports_experts_that_differ() -> None:
    layer = _encoder_population()[0]
    layer.expert_nodes[0].norm_first = True
    with pytest.raises(ValueError, match="differ in norm_first"):
        _ = layer.norm_first
