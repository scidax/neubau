"""Paged key-value caches: blocks handed out as sequences grow, shared by sequences of different lengths."""

from __future__ import annotations

import dataclasses
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

from neubau import KVCache, Network, generate
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_default_lm, build_moe_lm
from neubau.utils import make_causal_mask

SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=16,
    num_heads=4,
    d_ff=32,
    max_seq_len=24,
    num_encoder_layers=2,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
LAYOUTS: dict[str, dict[str, Any]] = {
    "sinusoidal": {},
    "grouped_rotary_window": {"num_kv_heads": 2, "positional_encoding": "rotary", "sliding_window": 5},
    # The second layer keeps a rolling buffer of its window, the first a pool of blocks
    "rolling": {"sliding_window": 3, "sliding_window_layers": (1,)},
}


def _lm(layout: str) -> Network:
    torch.manual_seed(0)
    if layout == "mixture":
        return build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3)).eval()
    return build_default_lm(dataclasses.replace(SPEC, **LAYOUTS[layout])).eval()


def _prompts() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(1)
    prompts = torch.randint(0, SPEC.vocab_size, (3, 7), generator=generator)
    pad_mask = torch.zeros(3, 7, dtype=torch.bool)
    pad_mask[1, -4:] = True
    pad_mask[2, -6:] = True
    return prompts, pad_mask


def _held(cache: KVCache) -> list[int]:
    return (cache.block_table != cache.num_blocks).sum(dim=1).tolist()


@pytest.mark.parametrize("layout", [*sorted(LAYOUTS), "mixture"])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_paged_cache_generates_the_tokens_of_an_unpaged_one_in_the_blocks_its_sequences_need(
    layout: str, compiled: bool
) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    expected, expected_pad_mask = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=KVCache(lm, batch_size=3, max_len=24)
    )
    # Unpaged, the three sequences would take 3 * 24 positions, 18 blocks of 4
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=12, rolling_windows=layout == "rolling")
    if compiled:
        torch._dynamo.reset()
        cache.compile(backend="aot_eager", prompts=True)

    tokens, new_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=cache)
    torch._dynamo.reset()

    assert torch.equal(tokens, expected) and torch.equal(new_pad_mask, expected_pad_mask)
    # The 7, 3 and 1 prompt tokens and 8 fed back: each sequence holds the blocks of what it wrote
    assert cache.lengths.tolist() == [15, 11, 9]
    assert _held(cache) == [4, 3, 3] and cache.free_blocks == 2
    held = cache.block_table[cache.block_table != cache.num_blocks]
    assert sorted(held.tolist()) == list(range(2, 12))  # each block in one place only
    # The blocks of a sequence come first in its row, those it has not reached yet stay empty
    assert all(row[:count].lt(cache.num_blocks).all() for row, count in zip(cache.block_table, _held(cache)))


def _cached_logits(cache: KVCache, steps: int) -> list[Tensor]:
    """Return the logits of a prompt and of ``steps`` one-token calls of ``cache.network``."""

    prompts, pad_mask = _prompts()
    generator = torch.Generator().manual_seed(3)
    calls = [(prompts, pad_mask)] + [
        (torch.randint(0, SPEC.vocab_size, (3, 1), generator=generator), torch.zeros(3, 1, dtype=torch.bool))
        for _ in range(steps)
    ]
    with torch.no_grad():
        return [
            cache.network(input_ids=ids, pad_mask=mask, causal_mask=make_causal_mask(int(ids.shape[1])))["logits"]
            for ids, mask in calls
        ]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_every_call_of_a_paged_cache_gives_the_outputs_of_an_unpaged_one(layout: str) -> None:
    lm = _lm(layout)
    rolling = layout == "rolling"
    expected = _cached_logits(KVCache(lm, batch_size=3, max_len=24, rolling_windows=rolling), steps=12)

    logits = _cached_logits(
        KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=13, rolling_windows=rolling), steps=12
    )

    # The prompts' padding takes no blocks, so its outputs differ; those of the real tokens do not
    real = ~_prompts()[1]
    torch.testing.assert_close(logits[0][real], expected[0][real], msg="call 0")
    for index, (actual, wanted) in enumerate(zip(logits[1:], expected[1:], strict=True), start=1):
        torch.testing.assert_close(actual, wanted, msg=f"call {index}")


def test_layers_with_rolling_buffers_keep_them_in_a_paged_cache() -> None:
    lm = _lm("rolling")
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=12, rolling_windows=True)
    layers = cache._layers

    assert [cache.rolls(layer) for layer in layers] == [False, True]
    assert tuple(cache._keys[0].shape) == (13, 4, 4, 4)  # a pool, with the block that no sequence holds
    assert tuple(cache._keys[1].shape) == (3, 4, 4, 4)  # the window of 3 positions and one more


def _steps(cache: KVCache, count: int) -> None:
    """Run ``count`` one-token calls of real tokens for every sequence of ``cache``."""

    with torch.no_grad():
        for _ in range(count):
            ids = torch.zeros(cache.batch_size, 1, dtype=torch.long)
            cache.network(
                input_ids=ids, pad_mask=torch.zeros_like(ids, dtype=torch.bool), causal_mask=make_causal_mask(1)
            )


def test_a_paged_cache_refuses_a_call_with_too_few_free_blocks_and_gets_them_back_on_reset() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=8)
    assert cache.free_blocks == 8 and _held(cache) == [0, 0, 0]

    # The prompts of 7, 3 and 1 tokens take 2, 1 and 1 blocks, their padding none
    with torch.no_grad():
        cache.network(input_ids=prompts, pad_mask=pad_mask, causal_mask=make_causal_mask(7))
    assert _held(cache) == [2, 1, 1] and cache.free_blocks == 4
    # Growing to 12, 8 and 6 positions they take 1, 1 and 1 more, after which the next call would
    # need 2: for positions 12 and 8
    _steps(cache, 5)
    assert cache.lengths.tolist() == [12, 8, 6] and _held(cache) == [3, 2, 2] and cache.free_blocks == 1
    with pytest.raises(ValueError, match="KVCache has 1 of 8 blocks free, too few for the 2 that the call needs"):
        _steps(cache, 1)

    assert cache.lengths.tolist() == [12, 8, 6] and _held(cache) == [3, 2, 2] and cache.free_blocks == 1
    cache.reset()
    assert cache.free_blocks == 8 and _held(cache) == [0, 0, 0] and cache.lengths.tolist() == [0, 0, 0]
    # The blocks serve new sequences: 3, 2 and 1 of them for 4 new tokens each
    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4, cache=cache)
    assert torch.equal(tokens, generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4)[0])
    assert _held(cache) == [3, 2, 1] and cache.free_blocks == 2
    # Without a num_blocks, there are blocks for every position of every sequence
    full = KVCache(lm, batch_size=3, max_len=22, block_size=4)
    assert full.num_blocks == 18 and tuple(full.block_table.shape) == (3, 6)
    assert "block_size=4, num_blocks=18" in repr(full)
    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=full)
    assert torch.equal(tokens, generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9)[0])


@pytest.mark.parametrize("compiled", [False, True])
def test_generate_preempts_the_sequence_that_started_last_where_the_free_blocks_run_out(compiled: bool) -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    expected, expected_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9)
    # At their longest, 15, 11 and 9 positions, the sequences take 4, 3 and 3 blocks, 10 in all
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=8)
    if compiled:
        torch._dynamo.reset()
        cache.compile(backend="aot_eager", fullgraph=True)
    calls: list[tuple[int, int]] = []
    free: list[int] = []
    call = type(cache.network).__call__

    def recording(network: Network, **inputs: Tensor) -> object:
        calls.append((int(inputs["input_ids"].shape[0]), int((~inputs["pad_mask"]).sum())))
        free.append(cache.free_blocks)
        return call(network, **inputs)

    with mock.patch.object(type(cache.network), "__call__", recording):
        tokens, new_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=cache)
    torch._dynamo.reset()

    assert torch.equal(tokens, expected) and torch.equal(new_pad_mask, expected_pad_mask)
    # The three prompts start at once, in 2, 1 and 1 blocks, and grow until the first two need
    # more blocks than are free: the third sequence, which started last, gives its 2 blocks back,
    # and once the others stopped it starts again with its prompt and its 6 tokens, in a call for
    # its row alone, and takes its last 2 steps. Without preemption the third prompt would have
    # waited for the first sequence's 4 blocks and taken 8 steps after it
    assert calls[0] == (3, 11)
    assert calls[1:6] == [(3, 3)] * 5 and calls[6:9] == [(3, 2)] * 3
    assert calls[9:] == [(1, 7), (3, 1), (3, 1)]
    assert min(free) >= 0 and cache.free_blocks == 8


def test_a_sequence_that_alone_outgrows_the_blocks_raises_when_it_needs_them() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    # The first sequence reaches 15 positions, 4 blocks, at its longest
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=3)
    with pytest.raises(
        ValueError, match="needs a KVCache of at least 4 blocks, as the sequence of prompt 0 reaches 13 positions"
    ):
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=cache)
    # A prompt that alone takes more blocks than the cache has raises before any call
    small = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=1)
    with pytest.raises(ValueError, match="needs a KVCache of at least 2 blocks, as a prompt of 7 tokens takes"):
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, cache=small)
    assert small.free_blocks == 1


def test_a_sequence_that_could_outgrow_the_blocks_runs_where_it_stops_before() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()

    def stop(index: int, segment: list[int]) -> bool:
        return index == 0 and len(segment) == 5

    expected, expected_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, stop=stop)
    # At its longest the first sequence would hold 15 positions in 4 blocks, but it stops after 5
    # tokens, holding 11 positions in 3
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=3)
    tokens, new_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=9, stop=stop, cache=cache)
    assert torch.equal(tokens, expected) and torch.equal(new_pad_mask, expected_pad_mask)
    assert cache.free_blocks == 3


def test_compiled_calls_that_run_out_of_blocks_are_caught_by_the_next_eager_call() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=8)
    torch._dynamo.reset()
    cache.compile(backend="aot_eager", fullgraph=True)

    # The eager prompts take 4 blocks; the compiled steps hand out 6 more without a check, as the
    # sequences reach 15, 11 and 9 positions, and so write over each other's blocks
    with torch.no_grad():
        cache.network(input_ids=prompts, pad_mask=pad_mask, causal_mask=make_causal_mask(7))
    _steps(cache, 8)
    assert cache.free_blocks == -2
    # The next eager call raises before any layer writes
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="ran out of blocks in a compiled call: its sequences took 10"),
    ):
        cache.network(input_ids=prompts, pad_mask=pad_mask, causal_mask=make_causal_mask(7))
    assert cache.lengths.tolist() == [15, 11, 9] and cache.free_blocks == -2
    # generate resets the cache and counts the blocks, so that its compiled steps stay within them
    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4, cache=cache)
    torch._dynamo.reset()

    assert torch.equal(tokens, generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4)[0])
    assert cache.free_blocks == 2


def test_a_call_refused_for_too_few_free_blocks_leaves_rolling_buffers_as_they_were() -> None:
    # The first layer keeps a rolling buffer and runs before the second, which takes blocks
    torch.manual_seed(0)
    lm = build_default_lm(dataclasses.replace(SPEC, sliding_window=3, sliding_window_layers=(0,))).eval()
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, SPEC.vocab_size, (1, 5), generator=generator)
    refused = torch.randint(0, SPEC.vocab_size, (1, 5), generator=generator)

    def call(cache: KVCache, chunk: Tensor) -> Tensor:
        with torch.no_grad():
            return cache.network(
                input_ids=chunk,
                pad_mask=torch.zeros_like(chunk, dtype=torch.bool),
                causal_mask=make_causal_mask(int(chunk.shape[1])),
            )["logits"]

    reference = KVCache(lm, batch_size=1, max_len=24, rolling_windows=True)
    cache = KVCache(lm, batch_size=1, max_len=24, rolling_windows=True, block_size=4, num_blocks=2)
    assert [cache.rolls(layer) for layer in cache._layers] == [True, False]
    call(reference, tokens[:, :4])
    call(cache, tokens[:, :4])
    rolling_keys, rolling_values = cache._keys[0].clone(), cache._values[0].clone()

    # Positions 4 to 8 need the second and third blocks, and only one is free
    with pytest.raises(ValueError, match="KVCache has 1 of 2 blocks free, too few for the 2 that the call needs"):
        call(cache, refused)

    assert cache.lengths.tolist() == [4] and cache.free_blocks == 1
    assert torch.equal(cache._keys[0], rolling_keys) and torch.equal(cache._values[0], rolling_values)
    torch.testing.assert_close(call(cache, tokens[:, 4:5]), call(reference, tokens[:, 4:5]))


def test_paging_options_are_checked() -> None:
    lm = _lm("sinusoidal")
    with pytest.raises(ValueError, match="KVCache num_blocks needs a block_size"):
        KVCache(lm, batch_size=1, max_len=8, num_blocks=4)
    with pytest.raises(ValueError, match="block_size must be an integer >= 1, got 0"):
        KVCache(lm, batch_size=1, max_len=8, block_size=0)
    with pytest.raises(ValueError, match="num_blocks must be an integer >= 1, got 0"):
        KVCache(lm, batch_size=1, max_len=8, block_size=4, num_blocks=0)
    unpaged = KVCache(lm, batch_size=1, max_len=8)
    assert unpaged.block_size is None and tuple(unpaged.block_table.shape) == (1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("mode", [None, "reduce-overhead"])
def test_a_paged_cache_compiled_on_cuda_generates_the_tokens_of_an_unpaged_one(layout: str, mode: str | None) -> None:
    from torch._dynamo.utils import counters

    lm = _lm(layout).cuda()
    prompts, pad_mask = (tensor.cuda() for tensor in _prompts())
    rolling = layout == "rolling"
    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": 9}
    expected, _ = generate(lm, prompts, cache=KVCache(lm, batch_size=3, max_len=24, rolling_windows=rolling), **options)

    torch._dynamo.reset()
    counters.clear()
    cache = KVCache(lm, batch_size=3, max_len=24, block_size=4, num_blocks=12, rolling_windows=rolling)
    cache.compile(mode=mode)
    tokens, _ = generate(lm, prompts, cache=cache, **options)
    again, _ = generate(lm, prompts, cache=cache, **options)
    torch._dynamo.reset()

    assert counters["inductor"]["cudagraph_skips"] == 0
    assert torch.equal(tokens, expected) and torch.equal(again, expected)
    assert cache.lengths.tolist() == [15, 11, 9] and _held(cache) == [4, 3, 3]
