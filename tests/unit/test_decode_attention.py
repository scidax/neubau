"""Tests for the flex attention decoding of compiled cached steps."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest import mock

import pytest
import torch

from neubau import KVCache, generate
from neubau.decode_attention import BLOCK_SIZE, decode_block_mask, flex_decode_attention, use_flex_decoding
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import transformer_blocks

# Positions on both sides of the block boundaries, for buffers of one, two and three blocks
POSITIONS = [0, 1, 63, 126, 127, 128, 129, 200, 254, 255, 256, 299]


def _visible_through_blocks(positions: torch.Tensor, max_len: int, window: int | None = None) -> torch.Tensor:
    """Return, ``(batch, max_len)``, the positions the block mask of ``positions`` lets each row see."""

    block_mask = decode_block_mask(positions, max_len, window)
    assert block_mask.full_kv_num_blocks is not None and block_mask.full_kv_indices is not None
    batch = int(positions.shape[0])
    kv = torch.arange(max_len)
    visible = torch.zeros(batch, max_len, dtype=torch.bool)
    for row in range(batch):
        full_count = int(block_mask.full_kv_num_blocks[row, 0, 0])
        for block in block_mask.full_kv_indices[row, 0, 0, :full_count].tolist():
            visible[row, block * BLOCK_SIZE : (block + 1) * BLOCK_SIZE] = True
        partial_count = int(block_mask.kv_num_blocks[row, 0, 0])
        for block in block_mask.kv_indices[row, 0, 0, :partial_count].tolist():
            span = kv[block * BLOCK_SIZE : (block + 1) * BLOCK_SIZE]
            b, h, q = torch.tensor(row), torch.tensor(0), torch.tensor(0)
            visible[row, span] = torch.stack([block_mask.mask_mod(b, h, q, k) for k in span])
    return visible


@pytest.mark.parametrize("max_len", [100, 256, 300])
def test_the_block_mask_shows_each_row_its_positions_up_to_its_own(max_len: int) -> None:
    positions = torch.tensor([p for p in POSITIONS if p < max_len])
    block_mask = decode_block_mask(positions, max_len)

    expected = torch.arange(max_len)[None, :] <= positions[:, None]
    assert torch.equal(_visible_through_blocks(positions, max_len), expected)
    assert block_mask.full_kv_num_blocks is not None
    # Every block a row reads in full is wholly visible, and it reads at most one block with the mask
    assert torch.equal(block_mask.full_kv_num_blocks[:, 0, 0], (positions + 1) // BLOCK_SIZE)
    assert int(block_mask.kv_num_blocks.max()) <= 1


# Windows of one position, within a block, of a block, across a block boundary and wider than the buffer
WINDOWS = [1, 5, 128, 129, 200, 400]


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("max_len", [100, 256, 300])
def test_the_block_mask_of_a_sliding_window_shows_each_row_the_positions_within_it(max_len: int, window: int) -> None:
    positions = torch.tensor([p for p in POSITIONS if p < max_len])
    block_mask = decode_block_mask(positions, max_len, window)

    kv = torch.arange(max_len)[None, :]
    expected = (kv <= positions[:, None]) & (kv > positions[:, None] - window)
    assert torch.equal(_visible_through_blocks(positions, max_len, window), expected)
    assert block_mask.full_kv_num_blocks is not None
    # The window's blocks are read in full where they lie wholly inside it, and at most two with the mask
    lowest = (positions - window + 1).clamp(min=0)
    whole = ((positions + 1) // BLOCK_SIZE - (lowest + BLOCK_SIZE - 1) // BLOCK_SIZE).clamp(min=0)
    assert torch.equal(block_mask.full_kv_num_blocks[:, 0, 0], whole)
    assert int(block_mask.kv_num_blocks.max()) <= 2


@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
@pytest.mark.parametrize("window", [None, 5, 129])
@pytest.mark.parametrize("heads, kv_heads", [(4, 4), (4, 2)])
def test_flex_decoding_attends_as_a_masked_scaled_dot_product_attention(
    heads: int, kv_heads: int, window: int | None
) -> None:
    torch.manual_seed(0)
    max_len = 300
    positions = torch.tensor(POSITIONS)
    batch = int(positions.shape[0])
    query = torch.randn(batch, heads, 1, 16)
    keys = torch.randn(batch, kv_heads, max_len, 16)
    values = torch.randn(batch, kv_heads, max_len, 16)
    kv = torch.arange(max_len)[None, None, None, :]
    visible = kv <= positions[:, None, None, None]
    if window is not None:
        visible = visible & (kv > positions[:, None, None, None] - window)

    attended = flex_decode_attention(query, keys, values, positions, window=window)

    expected = torch.nn.functional.scaled_dot_product_attention(
        query, keys, values, attn_mask=visible, enable_gqa=heads != kv_heads
    )
    torch.testing.assert_close(attended, expected, rtol=1e-5, atol=1e-5)


def test_flex_decoding_is_only_for_compiled_one_token_steps_on_cuda() -> None:
    query = torch.zeros(2, 4, 1, 16)

    # Neither eagerly nor on the CPU
    assert not use_flex_decoding(query, dropout_p=0.0)
    with mock.patch.object(torch.compiler, "is_dynamo_compiling", return_value=True):
        assert not use_flex_decoding(query, dropout_p=0.0)


def test_compile_validates_the_decode_attention() -> None:
    torch.manual_seed(0)
    lm = build_default_lm(ModelFactorySpec(vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_seq_len=12)).eval()
    cache = KVCache(lm, batch_size=2, max_len=9)
    assert cache.decode_attention == "flex"

    with pytest.raises(ValueError, match='decode_attention must be "flex" or "sdpa"'):
        cache.compile(decode_attention="flash")
    cache.compile(decode_attention="sdpa", backend="eager")
    assert cache.decode_attention == "sdpa"


CUDA_SPEC = ModelFactorySpec(vocab_size=40, d_model=64, num_heads=4, d_ff=128, max_seq_len=160, num_encoder_layers=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads, kv_heads", [(4, 4), (8, 2)])
def test_compiled_flex_decoding_attends_as_sdpa_on_cuda(dtype: torch.dtype, heads: int, kv_heads: int) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    max_len = 300
    positions = torch.tensor(POSITIONS, device=device)
    batch = int(positions.shape[0])
    query = torch.randn(batch, heads, 1, 64, device=device, dtype=dtype)
    keys = torch.randn(batch, kv_heads, max_len, 64, device=device, dtype=dtype)
    values = torch.randn(batch, kv_heads, max_len, 64, device=device, dtype=dtype)
    visible = torch.arange(max_len, device=device)[None, None, None, :] <= positions[:, None, None, None]

    attended = torch.compile(flex_decode_attention, fullgraph=True, dynamic=False)(query, keys, values, positions)
    torch._dynamo.reset()

    expected = torch.nn.functional.scaled_dot_product_attention(
        query.float(), keys.float(), values.float(), attn_mask=visible, enable_gqa=heads != kv_heads
    )
    tolerance = 2e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(attended.float(), expected, rtol=tolerance, atol=tolerance)


# GPT-2's layout, and Llama's with Qwen3's QK-norm: grouped-query attention with heads of their own size
CUDA_LAYOUTS = {
    "learned": replace(CUDA_SPEC, positional_encoding="learned"),
    "rotary_grouped": replace(
        CUDA_SPEC,
        positional_encoding="rotary",
        num_kv_heads=2,
        head_dim=32,
        qk_norm=True,
        norm="rms",
        norm_first=True,
        gated_ffn=True,
        activation="silu",
    ),
}


# Mistral's sliding window, narrower than the prompts and crossing the first block boundary, whose
# other blocks the decoding kernel skips
CUDA_LAYOUTS["rotary_grouped_window"] = replace(CUDA_LAYOUTS["rotary_grouped"], sliding_window=48)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("layout", list(CUDA_LAYOUTS))
@pytest.mark.parametrize("mode", [None, "reduce-overhead"])
def test_a_compiled_cache_steps_with_flex_decoding_on_cuda(layout: str, mode: str | None) -> None:
    from torch._dynamo.utils import counters

    device = torch.device("cuda")
    torch.manual_seed(0)
    lm = build_default_lm(CUDA_LAYOUTS[layout]).eval().to(device)
    # Rows of different lengths, right-padded, whose steps cross the first block boundary at
    # different times
    lengths = (120, 126, 131)
    prompts = torch.randint(0, 40, (3, max(lengths)), device=device)
    pad_mask = torch.arange(max(lengths), device=device)[None, :] >= torch.tensor(lengths, device=device)[:, None]
    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": 16}
    expected, _ = generate(lm, prompts, cache=KVCache(lm, batch_size=3, max_len=150), **options)

    torch._dynamo.reset()
    counters.clear()
    calls: list[int] = []
    original = transformer_blocks.flex_decode_attention

    def counted(*args: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        calls.append(1)
        return original(*args, **kwargs)

    with mock.patch.object(transformer_blocks, "flex_decode_attention", counted):
        cache = KVCache(lm, batch_size=3, max_len=150)
        cache.compile(mode=mode)
        tokens, _ = generate(lm, prompts, cache=cache, **options)
        again, _ = generate(lm, prompts, cache=cache, **options)
    torch._dynamo.reset()

    # Traced for each layer while torch.compile traced the step
    assert calls
    assert counters["inductor"]["cudagraph_skips"] == 0
    assert torch.equal(tokens, expected) and torch.equal(again, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", [None, "reduce-overhead"])
def test_compiled_steps_with_rolling_buffers_generate_the_tokens_of_a_full_cache_on_cuda(mode: str | None) -> None:
    from torch._dynamo.utils import counters

    device = torch.device("cuda")
    torch.manual_seed(0)
    lm = build_default_lm(CUDA_LAYOUTS["rotary_grouped_window"]).eval().to(device)
    # Prompts shorter and longer than the window of 48 positions
    lengths = (40, 120, 131)
    prompts = torch.randint(0, 40, (3, max(lengths)), device=device)
    pad_mask = torch.arange(max(lengths), device=device)[None, :] >= torch.tensor(lengths, device=device)[:, None]
    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": 16}
    expected, _ = generate(lm, prompts, cache=KVCache(lm, batch_size=3, max_len=150), **options)

    torch._dynamo.reset()
    counters.clear()
    cache = KVCache(lm, batch_size=3, max_len=150, rolling_windows=True)
    assert all(cache.rolls(layer) for layer in cache._layers)
    cache.compile(mode=mode)
    tokens, _ = generate(lm, prompts, cache=cache, **options)
    again, _ = generate(lm, prompts, cache=cache, **options)
    torch._dynamo.reset()

    assert counters["inductor"]["cudagraph_skips"] == 0
    assert torch.equal(tokens, expected) and torch.equal(again, expected)
