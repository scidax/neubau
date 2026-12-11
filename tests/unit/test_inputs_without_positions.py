from __future__ import annotations

from collections.abc import Callable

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
    SparseTopKEncoderPopulationLayerNode,
)

from helpers import causal_mask

D_MODEL = 8
# (batch, sequence length): an empty batch, and sequences without positions
SHAPES = [(0, 5), (2, 0)]


def _no_padding(batch: int, seq: int) -> torch.Tensor:
    return torch.zeros(batch, seq, dtype=torch.bool)


def _encoder_layer(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    layer = EncoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16)
    return layer(x, _no_padding(batch, seq))


def _encoder_layer_without_mask(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return EncoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16)(x)


def _causal_layer(padding_side: str) -> Callable[[int, int, torch.Tensor], tuple[torch.Tensor, ...]]:
    def run(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        layer = CausalEncoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16, padding_side=padding_side)
        return layer(x, _no_padding(batch, seq), causal_mask(seq))

    return run


def _causal_population_layer(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    layer = SparseTopKCausalEncoderPopulationLayerNode(
        name="layer", d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=3
    )
    return layer(x, _no_padding(batch, seq), causal_mask(seq))


def _encoder_population_layer(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    layer = SparseTopKEncoderPopulationLayerNode(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=3)
    return layer(x, _no_padding(batch, seq))


def _decoder_layer(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    layer = DecoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16)
    memory = torch.randn(batch, 3, D_MODEL)
    return layer(x, _no_padding(batch, seq), memory, _no_padding(batch, 3), causal_mask(seq))


def _multi_head_attention(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    node = MultiHeadAttentionNode(name="attention", d_model=D_MODEL, num_heads=2)
    return node(x, x, x, _no_padding(batch, seq), causal_mask(seq))


def _self_attention(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return SelfAttentionNode(name="attention", d_model=D_MODEL, num_heads=2)(x, _no_padding(batch, seq))


def _cross_attention(batch: int, seq: int, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    node = CrossAttentionNode(name="attention", d_model=D_MODEL, num_heads=2)
    return node(x, torch.randn(batch, 3, D_MODEL), _no_padding(batch, 3))


RUNS = {
    "encoder_layer": _encoder_layer,
    "encoder_layer_without_mask": _encoder_layer_without_mask,
    "causal_layer_any": _causal_layer("any"),
    "causal_layer_right": _causal_layer("right"),
    "causal_population_layer": _causal_population_layer,
    "encoder_population_layer": _encoder_population_layer,
    "decoder_layer": _decoder_layer,
    "multi_head_attention": _multi_head_attention,
    "self_attention": _self_attention,
    "cross_attention": _cross_attention,
}


@pytest.mark.parametrize("shape", SHAPES, ids=["empty_batch", "no_positions"])
@pytest.mark.parametrize("run", list(RUNS.values()), ids=list(RUNS))
@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
def test_attention_takes_inputs_without_positions(
    run: Callable[[int, int, torch.Tensor], tuple[torch.Tensor, ...]], shape: tuple[int, int], training: bool
) -> None:
    batch, seq = shape
    x = torch.randn(batch, seq, D_MODEL, requires_grad=True)
    with torch.set_grad_enabled(training):
        result = run(batch, seq, x)

    assert result[0].shape == x.shape
    # The sequence-routed population layer still routes sequences without positions, as it
    # routes fully padded ones; layers that route tokens have none to route.
    routes_sequences = run is _encoder_population_layer and batch > 0
    for value in result[1:]:
        assert torch.isfinite(value).all()
        assert routes_sequences or torch.count_nonzero(value) == 0
    if training:
        sum(value.sum() for value in result).backward()


@pytest.mark.parametrize(
    "attention",
    [
        lambda x, memory, mask: CrossAttentionNode(name="attention", d_model=D_MODEL, num_heads=2)(x, memory, mask),
        lambda x, memory, mask: MultiHeadAttentionNode(name="attention", d_model=D_MODEL, num_heads=2)(
            x, memory, memory, mask, torch.zeros(x.shape[1], 0, dtype=torch.bool)
        ),
    ],
    ids=["cross_attention", "multi_head_attention"],
)
def test_attention_without_keys_gives_zeros(attention: Callable[..., tuple[torch.Tensor, ...]]) -> None:
    x = torch.randn(2, 4, D_MODEL, requires_grad=True)
    memory = torch.randn(2, 0, D_MODEL)
    out = attention(x, memory, torch.zeros(2, 0, dtype=torch.bool))[0]

    assert torch.equal(out, torch.zeros(2, 4, D_MODEL))
    out.sum().backward()


def test_decoder_layer_takes_memory_without_positions() -> None:
    layer = DecoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16)
    x = torch.randn(2, 4, D_MODEL)
    out = layer(x, _no_padding(2, 4), torch.randn(2, 0, D_MODEL), _no_padding(2, 0), causal_mask(4))[0]

    assert out.shape == x.shape
    assert torch.isfinite(out).all()
