"""Attention heads added to trained layers: the new heads start at zero output and learn."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from neubau import Network, quantize
from neubau.factories import ModelFactorySpec, PopulationFactorySpec, build_default_lm, build_population_lm
from neubau.growing import widen_network
from neubau.node_types import CausalEncoderLayer, EncoderLayer
from neubau.node_types.layer_modules import GroupedQueryAttention
from neubau.transformations import add_attention_heads
from neubau.utils import make_causal_mask

SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=16,
    num_heads=4,
    d_ff=32,
    max_seq_len=12,
    num_encoder_layers=2,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)


def _lm(**options: Any) -> Network:
    torch.manual_seed(0)
    lm = build_default_lm(dataclasses.replace(SPEC, **options)).eval()
    with torch.no_grad():
        # Biases of zero and norm scales of one would hide new biases that are not zero and scales left behind
        for parameter in lm.parameters():
            if parameter.ndim == 1:
                parameter.add_(torch.randn_like(parameter), alpha=0.1)
    return lm


def _inputs() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(3, SPEC.max_seq_len, dtype=torch.bool)
    pad_mask[1, -4:] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (3, SPEC.max_seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }


def _layer_inputs(layer: EncoderLayer) -> tuple[Tensor, Tensor, Tensor]:
    x = torch.randn(3, SPEC.max_seq_len, layer.d_model, generator=torch.Generator().manual_seed(2))
    return x, _inputs()["pad_mask"], make_causal_mask(SPEC.max_seq_len)


def _run(layer: EncoderLayer, inputs: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    with torch.no_grad():
        return cast(Tensor, layer(*inputs)[0])


LAYOUTS = {
    "multihead": ({}, 6, None, 6),
    "grouped_rotary_qk_norm": ({"num_kv_heads": 2, "positional_encoding": "rotary", "qk_norm": True}, 6, None, 2),
    "more_kv_heads": ({"num_kv_heads": 2, "positional_encoding": "rotary"}, 8, 4, 4),
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_new_heads_keep_the_layer_and_the_network_as_they_were(layout: str) -> None:
    options, num_heads, num_kv_heads, expected_kv_heads = LAYOUTS[layout]
    lm = _lm(**options)
    inputs = _inputs()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"])

    transformation = add_attention_heads(
        layer, num_heads=num_heads, num_kv_heads=num_kv_heads, generator=torch.Generator().manual_seed(3)
    )

    grown = transformation.node
    assert transformation.exact and type(grown) is CausalEncoderLayer and grown.name == layer.name
    assert (grown.num_heads, grown.num_kv_heads, grown.head_dim) == (num_heads, expected_kv_heads, 4)
    assert isinstance(grown.self_attn, GroupedQueryAttention)
    torch.testing.assert_close(_run(grown, _layer_inputs(layer)), _run(layer, _layer_inputs(layer)))
    widened = widen_network(lm, num_heads=num_heads, num_kv_heads=num_kv_heads)
    assert widened.exact and widened.layers == ("text_encoder_0", "text_encoder_1")
    assert widened.parameters[1] > widened.parameters[0]
    with torch.no_grad():
        torch.testing.assert_close(lm(**inputs)["logits"], expected)


def test_old_heads_keep_their_key_and_value_heads_among_the_new_ones() -> None:
    lm = _lm(num_kv_heads=2, positional_encoding="rotary")
    layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"])
    layer.activation_checkpointing = True
    old = layer.self_attn

    grown_layer = add_attention_heads(layer, num_heads=6).node
    grown = grown_layer.self_attn

    # The copy keeps the layer's run settings and mode
    assert grown_layer.activation_checkpointing and grown_layer.padding_side == layer.padding_side
    assert not any(module.training for module in cast(torch.nn.Module, grown_layer.model).modules())

    # Two groups of two query heads become two of three: heads 0 1 _ | 2 3 _, with new heads at 2 and 5
    query = grown.in_proj_weight[:24].reshape(6, 4, 16)
    old_query = old.in_proj_weight[:16].reshape(4, 4, 16)
    for position, source in [(0, 0), (1, 1), (3, 2), (4, 3)]:
        assert torch.equal(query[position], old_query[source])
    torch.testing.assert_close(grown.in_proj_weight[24:], old.in_proj_weight[16:], rtol=0.0, atol=0.0)
    columns = grown.out_proj.weight.reshape(16, 6, 4)
    assert torch.equal(columns[:, [2, 5]], torch.zeros(16, 2, 4))
    assert torch.equal(columns[:, [0, 1, 3, 4]], old.out_proj.weight.reshape(16, 4, 4))
    assert torch.equal(grown.in_proj_bias[[8, 9, 10, 11, 20, 21, 22, 23]], torch.zeros(8))
    # The new heads' weights are drawn with the standard deviation of the trained ones
    drawn = query[[2, 5]]
    assert 0.5 < float(drawn.detach().std()) / float(old.in_proj_weight.detach().std()) < 2.0

    # Four key and value heads for eight query heads: the old groups stay, two new ones follow
    more = add_attention_heads(layer, num_heads=8, num_kv_heads=4).node.self_attn
    torch.testing.assert_close(more.in_proj_weight[:16], old.in_proj_weight[:16], rtol=0.0, atol=0.0)
    keys = more.in_proj_weight[32:48].reshape(4, 4, 16)
    assert torch.equal(keys[:2], old.in_proj_weight[16:24].reshape(2, 4, 16))
    assert not torch.equal(keys[2:], torch.zeros(2, 4, 16))


def test_new_heads_learn_through_their_output_columns_unless_drawn_at_zero() -> None:
    lm = _lm()
    layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"])
    for init_std, learns in [(None, True), (0.0, False)]:
        grown = add_attention_heads(layer, num_heads=6, init_std=init_std).node
        cast(torch.nn.Module, grown.model).train()
        cast(Tensor, grown(*_layer_inputs(layer))[0]).square().sum().backward()
        attention = grown.self_attn
        new_columns = cast(Tensor, attention.out_proj.weight.grad).reshape(16, 6, 4)[:, 4:]
        new_queries = cast(Tensor, attention.in_proj_weight.grad)[16:24]
        assert bool(new_columns.abs().sum() > 0) is learns
        assert float(new_queries.abs().sum()) == 0.0  # their output columns are still zero


def test_a_network_with_new_heads_saves_and_loads(tmp_path: Path) -> None:
    lm = _lm()
    widen_network(lm, num_heads=6, d_ff=40, generator=torch.Generator().manual_seed(4))
    inputs = _inputs()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    lm.save(parts_dir=tmp_path)
    loaded = Network.load(lm.object_id, parts_dir=tmp_path).eval()
    layer = cast(CausalEncoderLayer, loaded.nodes["text_encoder_1"])
    assert (layer.num_heads, layer.head_dim, layer.d_ff) == (6, 4, 40)
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0.0, atol=0.0)


def test_new_heads_keep_the_layers_description_metadata_history_frozen_weights_and_statistics(
    tmp_path: Path,
) -> None:
    layer = cast(CausalEncoderLayer, _lm().nodes["text_encoder_0"])
    layer.description, layer.metadata = "first layer", {"source": "test"}
    layer.statistics_enabled = True
    inputs = _layer_inputs(layer)

    def count(counted: CausalEncoderLayer) -> dict[str, Any]:
        cast(torch.nn.Module, counted.model).train()
        _run(counted, inputs)
        return counted.statistics()

    counted = count(layer)
    layer.save(parts_dir=tmp_path)
    layer.record_training(100, sources="web")
    layer.self_attn.out_proj.requires_grad_(False)
    layer.norm1.requires_grad_(False)

    grown = add_attention_heads(layer, num_heads=6).node

    assert (grown.description, grown.metadata) == ("first layer", {"source": "test"})
    assert grown.metadata is not layer.metadata
    assert grown.history.parent == layer.history.parent is not None
    assert grown.history.training == layer.history.training and grown.history.training
    required = {name: parameter.requires_grad for name, parameter in layer.model.named_parameters()}
    assert {name: parameter.requires_grad for name, parameter in grown.model.named_parameters()} == required
    assert not all(required.values())
    # The old heads keep their counts, and the new ones count from zero
    assert grown.statistics() == {**counted, "attention_entropy": [*counted["attention_entropy"], 0.0, 0.0]}
    again = count(grown)
    assert again["tokens"] == 2 * counted["tokens"]
    assert again["attention_entropy"][:4] == pytest.approx(counted["attention_entropy"], rel=1e-5)
    assert all(entropy > 0 for entropy in again["attention_entropy"][4:])


def test_heads_that_cannot_be_added_are_refused_before_anything_changes() -> None:
    lm = _lm(num_kv_heads=2, positional_encoding="rotary")
    layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"])
    with pytest.raises(ValueError, match="num_heads must be larger than the 4 heads of 'text_encoder_0', got 4"):
        add_attention_heads(layer, num_heads=4)
    with pytest.raises(ValueError, match="num_kv_heads=1 must be at least the 2 key and value heads"):
        add_attention_heads(layer, num_heads=6, num_kv_heads=1)
    with pytest.raises(ValueError, match="into groups of at least its 2 query heads each"):
        add_attention_heads(layer, num_heads=6, num_kv_heads=6)
    with pytest.raises(ValueError, match="num_kv_heads=4 must be at least"):
        add_attention_heads(layer, num_heads=6, num_kv_heads=4)
    with pytest.raises(ValueError, match="num_heads must be an integer"):
        add_attention_heads(layer, num_heads=0)

    torch.manual_seed(0)
    population = build_population_lm(PopulationFactorySpec(base=SPEC)).eval()
    before = {name: parameter.clone() for name, parameter in population.named_parameters()}
    with pytest.raises(ValueError, match="add_attention_heads takes an EncoderLayer or a CausalEncoderLayer"):
        widen_network(population, num_heads=6, d_ff=40)
    after = dict(population.named_parameters())
    assert set(after) == set(before) and all(torch.equal(after[name], before[name]) for name in before)
    with pytest.raises(ValueError, match="widen_network needs d_ff, num_heads or both"):
        widen_network(lm)
    with pytest.raises(ValueError, match="widen_network takes num_kv_heads only with num_heads, got num_kv_heads=4"):
        widen_network(lm, d_ff=40, num_kv_heads=4)

    quantized = quantize(_lm(), copy=True)
    with pytest.raises(ValueError, match="add_attention_heads"):
        add_attention_heads(cast(CausalEncoderLayer, quantized.nodes["text_encoder_0"]), num_heads=6)
