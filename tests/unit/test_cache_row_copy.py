"""Rows of a key-value cache copied to other rows, so that several continuations share one context's pass."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

import pytest
import torch
from torch import Tensor

from neubau import KVCache, Network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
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
LAYOUTS: dict[str, Callable[[], Network]] = {
    "sinusoidal": lambda: build_default_lm(SPEC),
    "grouped_rotary_window": lambda: build_default_lm(
        dataclasses.replace(SPEC, num_kv_heads=2, positional_encoding="rotary", sliding_window=5)
    ),
    # The second layer keeps a rolling buffer of its window when the cache rolls windows
    "rolling": lambda: build_default_lm(dataclasses.replace(SPEC, sliding_window=3, sliding_window_layers=(1,))),
    "mixture": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=SPEC, num_experts=3, top_k=2)),
}
# Two contexts, in rows 0 and 3, with three and two continuations: the rows a multiple-choice
# benchmark fills for two questions
CONTEXT_ROWS = [0, 3]
CONTEXT_LENGTHS = [5, 3]
SOURCES, TARGETS = [0, 0, 3], [1, 2, 4]
CONTINUATION_LENGTHS = [4, 2, 3, 1, 4]
# What the targets hold before the copy, one of them longer than its context
EARLIER_LENGTHS = [7, 2, 6]
MAX_LEN = 10
BLOCK_SIZE = 4


def _lm(layout: str = "sinusoidal", **changes: Any) -> Network:
    torch.manual_seed(0)
    if changes:
        return build_default_lm(dataclasses.replace(SPEC, **changes)).eval()
    return LAYOUTS[layout]().eval()


def _tokens(lengths: Sequence[int], seed: int) -> tuple[Tensor, Tensor]:
    """Return random tokens for rows of ``lengths`` real tokens, right-padded, and their pad mask."""

    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, SPEC.vocab_size, (len(lengths), max(lengths)), generator=generator)
    return tokens, torch.arange(max(lengths))[None, :] >= torch.tensor(lengths)[:, None]


def _call(
    cache: KVCache,
    tokens: Tensor,
    pad_mask: Tensor,
    rows: Sequence[int] | None = None,
    documents: Tensor | None = None,
) -> Tensor:
    """Run the next tokens through the cache's network, for ``rows`` only if given; return the logits."""

    inputs = {"input_ids": tokens, "pad_mask": pad_mask, "causal_mask": make_causal_mask(int(tokens.shape[1]))}
    if documents is not None:
        inputs["documents"] = documents
    with torch.no_grad():
        if rows is None:
            return cache.network(**inputs)["logits"]
        with cache.for_rows(rows):
            return cache.network(**inputs)["logits"]


def _cache(lm: Network, layout: str = "sinusoidal", *, paged: bool = False, **options: Any) -> KVCache:
    if paged:
        options.setdefault("block_size", BLOCK_SIZE)
    options.setdefault("batch_size", 5)
    return KVCache(lm, max_len=MAX_LEN, rolling_windows=layout == "rolling", **options)


def _shared_context_logits(cache: KVCache) -> tuple[Tensor, Tensor]:
    """Run the contexts in their rows, copy them to the other rows and run every continuation.

    Returns the logits of the continuations, ``(5, 4, vocab)``, and their pad mask.
    """

    earlier, earlier_mask = _tokens(EARLIER_LENGTHS, seed=1)
    _call(cache, earlier, earlier_mask, rows=TARGETS)
    contexts, context_mask = _tokens(CONTEXT_LENGTHS, seed=2)
    _call(cache, contexts, context_mask, rows=CONTEXT_ROWS)
    cache.copy_rows(SOURCES, TARGETS)
    continuations, continuation_mask = _tokens(CONTINUATION_LENGTHS, seed=3)
    return _call(cache, continuations, continuation_mask), continuation_mask


def _own_context_logits(cache: KVCache) -> Tensor:
    """Run each row's context in the row itself, then every continuation; return the continuations' logits."""

    contexts, context_mask = _tokens(CONTEXT_LENGTHS, seed=2)
    context_of = torch.tensor([0, 0, 0, 1, 1])
    _call(cache, contexts[context_of], context_mask[context_of])
    return _call(cache, *_tokens(CONTINUATION_LENGTHS, seed=3))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_continuations_of_a_copied_context_match_rows_that_ran_it_themselves(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    cache = _cache(lm, layout, paged=paged)

    logits, pad_mask = _shared_context_logits(cache)

    expected = _own_context_logits(_cache(lm, layout, paged=paged))
    assert torch.allclose(logits[~pad_mask], expected[~pad_mask], atol=1e-5, rtol=1e-5)
    context_of_row = [5, 5, 5, 3, 3]
    assert cache.lengths.tolist() == [held + new for held, new in zip(context_of_row, CONTINUATION_LENGTHS)]


@pytest.mark.parametrize("layout", ["sinusoidal", "grouped_rotary_window", "rolling"])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_continuations_of_a_copied_context_match_the_whole_sequences_without_a_cache(layout: str, paged: bool) -> None:
    lm = _lm(layout)

    logits, pad_mask = _shared_context_logits(_cache(lm, layout, paged=paged))

    contexts, _ = _tokens(CONTEXT_LENGTHS, seed=2)
    continuations, _ = _tokens(CONTINUATION_LENGTHS, seed=3)
    for row, context in enumerate([0, 0, 0, 1, 1]):
        held, new = CONTEXT_LENGTHS[context], CONTINUATION_LENGTHS[row]
        whole = torch.zeros((1, SPEC.max_seq_len), dtype=torch.long)
        whole[0, :held] = contexts[context, :held]
        whole[0, held : held + new] = continuations[row, :new]
        with torch.no_grad():
            expected = lm(
                input_ids=whole,
                pad_mask=torch.arange(SPEC.max_seq_len)[None, :] >= held + new,
                causal_mask=make_causal_mask(SPEC.max_seq_len),
            )["logits"][0, held : held + new]
        assert torch.allclose(logits[row, :new], expected, atol=1e-5, rtol=1e-5)
        assert not bool(pad_mask[row, :new].any())


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_a_cache_in_8_bits_copies_the_scales_with_the_keys_and_values(paged: bool) -> None:
    lm = _lm()
    cache = _cache(lm, paged=paged, batch_size=3, dtype=torch.int8)
    earlier, earlier_mask = _tokens([7, 2], seed=1)
    _call(cache, earlier, earlier_mask, rows=[1, 2])
    context, context_mask = _tokens([5], seed=2)
    _call(cache, context, context_mask, rows=[0])

    cache.copy_rows([0, 0], [1, 2])

    # The same continuation in every row: the copies compute what their source computes
    continuation, continuation_mask = _tokens([4], seed=3)
    logits = _call(cache, continuation.expand(3, -1), continuation_mask.expand(3, -1))
    assert torch.allclose(logits[1], logits[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(logits[2], logits[0], atol=1e-6, rtol=1e-6)
    # And what 8 bits leave of a cache in the weights' dtype
    exact = _cache(lm, paged=paged, batch_size=1)
    _call(exact, context, context_mask)
    expected = _call(exact, continuation, continuation_mask)[0]
    assert float((logits[1] - expected).abs().max()) < 0.01 * float(expected.max() - expected.min())


@pytest.mark.parametrize("layout", ["sinusoidal", "rolling"])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_every_row_is_read_before_any_is_written(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    prompts, prompt_mask = _tokens([4, 2, 6], seed=4)
    steps, step_mask = _tokens([1, 1, 1], seed=5)
    cache = _cache(lm, layout, paged=paged, batch_size=3)
    _call(cache, prompts, prompt_mask)

    # Each row takes the sequence of the row after it, as a reordering of beams does
    parents = [1, 2, 0]
    cache.copy_rows(parents, range(3))

    assert cache.lengths.tolist() == [2, 6, 4]
    if paged:
        # 1, 2 and 1 blocks of 4 positions for 2, 6 and 4 positions, as before the copy
        assert cache.free_blocks == cache.num_blocks - 4
    logits = _call(cache, steps, step_mask)
    reference = _cache(lm, layout, paged=paged, batch_size=3)
    _call(reference, prompts, prompt_mask)
    # Row parents[row] of the untouched cache takes the token that row takes after the copy
    expected = _call(reference, steps[[2, 0, 1]], step_mask)
    assert torch.allclose(logits, expected[parents], atol=1e-5, rtol=1e-5)


def test_a_paged_cache_gives_each_copy_blocks_of_its_own_and_takes_back_the_targets() -> None:
    lm = _lm()
    cache = _cache(lm, paged=True, batch_size=3)
    prompts, prompt_mask = _tokens([6, 9], seed=4)
    _call(cache, prompts, prompt_mask, rows=[0, 1])
    # 2 and 3 of the 9 blocks of 4 positions
    assert cache.free_blocks == 4

    cache.copy_rows([0], [1])

    # Row 1 gave back its 3 blocks and took 2 for the 6 positions of row 0
    assert cache.free_blocks == 5
    table = cache.block_table
    held = [set(row[row < cache.num_blocks].tolist()) for row in table]
    assert [len(blocks) for blocks in held] == [2, 2, 0] and not held[0] & held[1]
    cache.reset([0, 1])
    assert cache.free_blocks == 9


def test_too_few_free_blocks_leave_a_paged_cache_as_it_was() -> None:
    lm = _lm()
    cache = _cache(lm, paged=True, batch_size=3, num_blocks=4)
    prompts, prompt_mask = _tokens([9, 2], seed=4)
    _call(cache, prompts, prompt_mask, rows=[0, 1])
    lengths, table = cache.lengths.clone(), cache.block_table.clone()

    # Rows 1 and 2 would need 3 blocks each, and only the block of row 1 comes back
    with pytest.raises(ValueError, match="copies need 6 blocks, and 1 of 4 are free once the targets give theirs"):
        cache.copy_rows([0, 0], [1, 2])

    assert torch.equal(cache.lengths, lengths) and torch.equal(cache.block_table, table)
    assert cache.free_blocks == 0


def test_a_truncated_source_copies_the_blocks_of_its_length_only() -> None:
    lm = _lm()
    cache = _cache(lm, paged=True, batch_size=2)
    prompt, prompt_mask = _tokens([9], seed=4)
    _call(cache, prompt, prompt_mask, rows=[0])
    # The sequence keeps its 3 blocks for the positions it writes again
    cache.truncate(torch.tensor([3, 0]))
    assert cache.free_blocks == 3

    cache.copy_rows([0], [1])

    assert cache.lengths.tolist() == [3, 3] and cache.free_blocks == 2
    step, step_mask = _tokens([1], seed=5)
    logits = _call(cache, step.expand(2, -1), step_mask.expand(2, -1))
    assert torch.allclose(logits[1], logits[0], atol=1e-6, rtol=1e-6)


def test_a_copy_of_an_empty_row_empties_its_target() -> None:
    lm = _lm()
    cache = _cache(lm, paged=True, batch_size=2)
    prompt, prompt_mask = _tokens([6], seed=4)
    _call(cache, prompt, prompt_mask, rows=[1])

    cache.copy_rows([0], [1])

    assert cache.lengths.tolist() == [0, 0] and cache.free_blocks == cache.num_blocks


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_documents_go_with_their_rows(paged: bool) -> None:
    lm = _lm(documents=True)
    context, context_mask = _tokens([5], seed=2)
    context_documents = torch.tensor([[0, 0, 0, 1, 1]])
    continuations, continuation_mask = _tokens([4, 4], seed=3)
    # The first continuation goes on with the context's second document, the second starts a new one
    documents = torch.tensor([[1, 1, 2, 2], [2, 2, 2, 2]])
    cache = _cache(lm, paged=paged, batch_size=2, documents=True)
    _call(cache, context, context_mask, rows=[0], documents=context_documents)

    cache.copy_rows([0], [1])

    logits = _call(cache, continuations, continuation_mask, documents=documents)
    reference = _cache(lm, paged=paged, batch_size=2, documents=True)
    _call(reference, context.expand(2, -1), context_mask.expand(2, -1), documents=context_documents.expand(2, -1))
    expected = _call(reference, continuations, continuation_mask, documents=documents)
    assert torch.allclose(logits, expected, atol=1e-5, rtol=1e-5)
    # The rows differ in where their documents start, so the copy took the starts as well
    assert not torch.allclose(logits[0, 0], logits[1, 0], atol=1e-3)


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_compiled_steps_go_on_from_copied_rows(paged: bool) -> None:
    lm = _lm()
    prompts, prompt_mask = _tokens([5, 3, 6], seed=4)
    steps, step_mask = _tokens([1, 1, 1], seed=5)

    def logits_after_a_copy(compiled: bool) -> tuple[Tensor, Tensor]:
        cache = _cache(lm, paged=paged, batch_size=3)
        if compiled:
            cache.compile(backend="aot_eager", fullgraph=True)
        _call(cache, prompts, prompt_mask)
        before = _call(cache, steps, step_mask)
        cache.copy_rows([0, 0], [1, 2])
        return before, _call(cache, steps, step_mask)

    torch._dynamo.reset()
    before, after = logits_after_a_copy(compiled=True)
    torch._dynamo.reset()

    expected_before, expected_after = logits_after_a_copy(compiled=False)
    assert torch.allclose(before, expected_before, atol=1e-5, rtol=1e-5)
    assert torch.allclose(after, expected_after, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("sources", "targets", "message"),
    [
        ([0], [1, 2], "one source for each target, got 1 sources and 2 targets"),
        ([0, 0], [1, 1], "distinct targets"),
        ([3], [0], r"sources as integers in \[0, 3\)"),
        ([0], [-1], r"targets as integers in \[0, 3\)"),
        ([], [], "sources as integers"),
        ([0.0], [1], "sources as integers"),
        ("0", [1], "sources as a sequence of integers"),
        (torch.tensor([[0]]), [1], "sources as a 1-D tensor of integers"),
    ],
)
def test_copy_rows_refuses_rows_it_cannot_copy(sources: Any, targets: Any, message: str) -> None:
    cache = _cache(_lm(), batch_size=3)

    with pytest.raises(ValueError, match=message):
        cache.copy_rows(sources, targets)
