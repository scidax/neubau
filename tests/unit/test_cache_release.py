"""A key-value cache gives its buffers back when it is released, and ``generate`` releases the caches it makes."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch import Tensor

import neubau.generation as generation
from neubau import KVCache, Network, generate
from neubau.factories import ModelFactorySpec, build_default_lm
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


def _lm() -> Network:
    torch.manual_seed(0)
    return build_default_lm(SPEC).eval()


def _prompts() -> tuple[Tensor, Tensor]:
    tokens = torch.randint(0, SPEC.vocab_size, (3, 4), generator=torch.Generator().manual_seed(1))
    return tokens, torch.zeros(3, 4, dtype=torch.bool)


def _buffers(cache: KVCache) -> list[weakref.ref[Tensor]]:
    """Return weak references to the cache's keys and values, which die when the buffers are freed."""

    return [weakref.ref(buffer) for buffer in (*cache._keys, *cache._values)]


@pytest.fixture
def no_cycle_collection() -> object:
    """Switch Python's cycle collector off, so that only reference counts free a tensor."""

    gc.collect()
    gc.disable()
    try:
        yield None
    finally:
        gc.enable()


def test_a_dropped_cache_keeps_its_buffers_until_the_cycle_collector_runs(no_cycle_collection: object) -> None:
    # What release is for: the cache and its network refer to each other
    cache = KVCache(_lm(), batch_size=3, max_len=12)
    buffers = _buffers(cache)

    del cache

    assert all(buffer() is not None for buffer in buffers)
    gc.collect()
    assert all(buffer() is None for buffer in buffers)


@pytest.mark.parametrize(
    "options",
    [{}, {"dtype": torch.int8}, {"block_size": 4}, {"documents": True}],
    ids=["plain", "8-bit", "paged", "documents"],
)
def test_release_frees_the_buffers_at_once(no_cycle_collection: object, options: dict[str, object]) -> None:
    cache = KVCache(_lm(), batch_size=3, max_len=12, **options)  # type: ignore[arg-type]
    buffers = _buffers(cache)
    assert cache.nbytes > 0 and not cache.released

    cache.release()

    assert cache.released
    assert all(buffer() is None for buffer in buffers)
    assert cache.nbytes == 0
    assert cache._document_ids.numel() == 0 and cache._document_starts.numel() == 0
    # The lengths and the block table stay, for whoever still reads them
    assert cache.lengths.shape == (3,)
    cache.release()


def test_a_released_cache_refuses_calls() -> None:
    lm = _lm()
    cache = KVCache(lm, batch_size=3, max_len=12)
    tokens, pad_mask = _prompts()
    cache.release()

    with pytest.raises(ValueError, match="was called after its cache was released"):
        cache.network(input_ids=tokens, pad_mask=pad_mask, causal_mask=make_causal_mask(4))
    with pytest.raises(ValueError, match="was called after its cache was released"):
        generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=2, cache=cache)


def test_a_cache_releases_at_the_end_of_its_with_block(no_cycle_collection: object) -> None:
    lm = _lm()
    tokens, pad_mask = _prompts()
    with KVCache(lm, batch_size=3, max_len=12) as cache:
        buffers = _buffers(cache)
        generated, _ = generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=3, cache=cache)
        assert not cache.released

    assert cache.released
    assert all(buffer() is None for buffer in buffers)
    expected, _ = generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=3)
    assert torch.equal(generated, expected)


@pytest.mark.parametrize("path", ["batched", "continuous", "draft", "failing"])
def test_generate_releases_the_caches_it_makes(
    no_cycle_collection: object, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    lm = _lm()
    tokens, pad_mask = _prompts()
    made: list[KVCache] = []
    buffers: list[weakref.ref[Tensor]] = []

    class Recorded(KVCache):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            made.append(self)
            buffers.extend(_buffers(self))

    monkeypatch.setattr(generation, "KVCache", Recorded)
    options: dict[str, object] = {
        "batched": {},
        # Fewer rows than prompts: rows take the next prompt as sequences end
        "continuous": {"max_batch_size": 2},
        "draft": {"draft": _lm(), "draft_tokens": 2},
        "failing": {"output_name": "no_such_output"},
    }[path]

    if path == "failing":
        with pytest.raises(Exception, match="no_such_output"):
            generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=3, **options)  # type: ignore[call-overload]
    else:
        generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=3, **options)  # type: ignore[call-overload]

    assert len(made) == (2 if path == "draft" else 1)
    assert all(cache.released for cache in made)
    made.clear()
    assert all(buffer() is None for buffer in buffers)


def test_generate_leaves_a_cache_it_was_given(no_cycle_collection: object) -> None:
    lm = _lm()
    tokens, pad_mask = _prompts()
    cache = KVCache(lm, batch_size=3, max_len=12)
    draft_cache = KVCache(lm, batch_size=3, max_len=12)

    first, _ = generate(lm, tokens, pad_mask=pad_mask, max_new_tokens=3, cache=cache)
    second, _ = generate(
        lm, tokens, pad_mask=pad_mask, max_new_tokens=3, cache=cache, draft=lm, draft_cache=draft_cache
    )

    assert not cache.released and not draft_cache.released
    assert cache.nbytes > 0 and draft_cache.nbytes > 0
    assert torch.equal(first, second)
