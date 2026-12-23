"""Continuous batching: rows of a key-value cache take the next prompt as soon as their sequence stops."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

from neubau import KVCache, Network, generate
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
PROMPT_LENGTHS = [6, 2, 4, 1, 5, 3, 6, 2, 1, 4]
MAX_NEW_TOKENS = 8


def _lm(layout: str) -> Network:
    torch.manual_seed(0)
    lm = LAYOUTS[layout]().eval()
    # Weights three times as large as at initialisation, whose greedy tokens repeat less, so
    # that the sequences stop at different lengths
    with torch.no_grad():
        for parameter in lm.parameters():
            if parameter.dim() > 1:
                parameter.mul_(3.0)
    return lm


def _prompts() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(3)
    prompts = torch.randint(0, SPEC.vocab_size, (len(PROMPT_LENGTHS), max(PROMPT_LENGTHS)), generator=generator)
    pad_mask = torch.arange(prompts.shape[1])[None, :] >= torch.tensor(PROMPT_LENGTHS)[:, None]
    return prompts, pad_mask


def _stop_token(lm: Network) -> int:
    """Return the token after which the sequences of the prompts stop at the most different lengths."""

    prompts, pad_mask = _prompts()
    free, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)

    def lengths(token: int) -> set[int]:
        hits = free == token
        return {int(row.nonzero()[0]) + 1 if row.any() else MAX_NEW_TOKENS for row in hits}

    return max(range(SPEC.vocab_size), key=lambda token: len(lengths(token)))


def _cache(lm: Network, layout: str, **options: Any) -> KVCache:
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS - 1
    return KVCache(lm, max_len=max_len, rolling_windows=layout == "rolling", **options)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_each_prompt_gets_the_tokens_it_gets_alone(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )
    # Blocks of 2 positions: 7 for a sequence of 13, 21 for the 3 rows at once
    paging = {"block_size": 2, "num_blocks": 21} if paged else {}
    cache = _cache(lm, layout, batch_size=3, **paging)

    tokens, stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token, cache=cache
    )

    assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    counts = (~stopped).sum(dim=1)
    assert len(set(counts.tolist())) >= 3  # the sequences stop at different lengths
    for row, length in enumerate(PROMPT_LENGTHS):
        alone, _ = generate(lm, prompts[row : row + 1, :length], max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token)
        assert torch.equal(tokens[row, : int(counts[row])], alone[0])
    if paged:
        # Every sequence gave its blocks back once it stopped; the last ones hold theirs
        assert cache.free_blocks + int((cache.block_table != cache.num_blocks).sum()) == 21


@pytest.mark.parametrize("rows", [1, 3, 10, 13])
def test_any_number_of_rows_extends_the_prompts_alike(rows: int) -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )

    by_batch_size = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token, max_batch_size=rows
    )
    # A cache with more rows than prompts leaves the others idle
    by_cache = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        stop_token=stop_token,
        cache=_cache(lm, "sinusoidal", batch_size=rows),
    )

    for tokens, stopped in (by_batch_size, by_cache):
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)


def test_without_a_stop_token_every_sequence_takes_max_new_tokens() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=5)

    tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=5, max_batch_size=4)

    assert torch.equal(tokens, expected) and not stopped.any()


def test_sampling_is_reproducible_with_a_generator() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()

    def sample(seed: int) -> Tensor:
        generator = torch.Generator().manual_seed(seed)
        tokens, _ = generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=2.0,
            top_k=10,
            generator=generator,
            max_batch_size=3,
        )
        return tokens

    assert torch.equal(sample(0), sample(0))
    assert not torch.equal(sample(0), sample(1))
    assert int(sample(2).min()) >= 0 and int(sample(2).max()) < SPEC.vocab_size


def _counting_backend(graphs: list[str], name: str) -> Callable[..., object]:
    def backend(graph: torch.fx.GraphModule, example_inputs: list[Tensor]) -> Callable[..., object]:
        graphs.append(name)
        return graph.forward

    return backend


@pytest.mark.parametrize("layout", ["sinusoidal", "mixture"])
@pytest.mark.parametrize("compile_prompts", [False, True], ids=["eager_prompts", "compiled_prompts"])
def test_new_prompts_leave_the_compiled_step_as_it_is(layout: str, compile_prompts: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )
    graphs: list[str] = []
    torch._dynamo.reset()
    cache = _cache(lm, layout, batch_size=3, block_size=2, num_blocks=21)
    cache.compile(
        backend=_counting_backend(graphs, "step"),
        prompts={"backend": _counting_backend(graphs, "prompt")} if compile_prompts else False,
    )

    runs = [
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token, cache=cache)
        for _ in range(2)
    ]
    after_first = len(graphs)
    generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token, cache=cache)
    torch._dynamo.reset()

    for tokens, stopped in runs:
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    # The step compiles once; prompts for all rows, for several and for one compile once each,
    # in a mixture once for each piece between the dispatch's breaks
    assert graphs.count("step") == 1 and len(graphs) == after_first
    if not compile_prompts:
        assert graphs == ["step"]
    elif layout == "sinusoidal":
        assert graphs.count("prompt") == 3


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_rows_share_the_free_blocks_and_preempt_sequences_where_they_run_out(compiled: bool, sampled: bool) -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)

    def generators() -> list[torch.Generator] | None:
        return [torch.Generator().manual_seed(20 + index) for index in range(len(PROMPT_LENGTHS))] if sampled else None

    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": MAX_NEW_TOKENS, "stop_token": stop_token}
    if sampled:
        options |= {"temperature": 1.5, "top_k": 20}
    expected, expected_stopped, expected_log_probs = generate(
        lm, prompts, generator=generators(), return_log_probs=True, **options
    )
    taken_in: dict[int, int] = {}
    for num_blocks in (21, 9):
        # 21 blocks of 2 positions hold 3 sequences of 13 positions; 9 blocks fewer than 2
        cache = _cache(lm, "sinusoidal", batch_size=3, block_size=2, num_blocks=num_blocks)
        if compiled:
            torch._dynamo.reset()
            cache.compile(backend="aot_eager", fullgraph=True)
        counted: list[int] = []
        call = type(cache.network).__call__

        def counting(network: Network, **inputs: Tensor) -> object:
            counted.append(int((~inputs["pad_mask"]).sum()))
            return call(network, **inputs)

        with mock.patch.object(type(cache.network), "__call__", counting):
            tokens, stopped, log_probs = generate(
                lm, prompts, generator=generators(), cache=cache, return_log_probs=True, **options
            )
        torch._dynamo.reset()
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
        # A preempted sequence keeps the log-probabilities of its tokens, each once
        torch.testing.assert_close(log_probs, expected_log_probs, atol=1e-5, rtol=1e-5)
        assert cache.free_blocks == num_blocks
        taken_in[num_blocks] = sum(counted)
    # With blocks for 3 sequences at their longest every token goes through the network once, but
    # each sequence's last; with fewer, preempted sequences take their tokens in again, and their
    # tokens and log-probabilities are those they get alone
    assert taken_in[21] == sum(PROMPT_LENGTHS) + int((~expected_stopped).sum()) - len(PROMPT_LENGTHS)
    assert taken_in[9] > taken_in[21]


def _logits(cache: KVCache, ids: Tensor, pad_mask: Tensor | None = None) -> Tensor:
    if pad_mask is None:
        pad_mask = torch.zeros_like(ids, dtype=torch.bool)
    with torch.no_grad():
        return cache.network(input_ids=ids, pad_mask=pad_mask, causal_mask=make_causal_mask(int(ids.shape[1])))[
            "logits"
        ]


@pytest.mark.parametrize("layout", ["sinusoidal", "grouped_rotary_window", "rolling"])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_a_call_for_some_rows_continues_those_rows_only(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    prompts, pad_mask = prompts[:3], pad_mask[:3]
    steps = torch.randint(0, SPEC.vocab_size, (3, 2), generator=torch.Generator().manual_seed(5))
    paging = {"block_size": 2, "num_blocks": 21} if paged else {}
    whole = _cache(lm, layout, batch_size=3, **paging)
    expected = [_logits(whole, prompts, pad_mask)] + [_logits(whole, steps[:, i : i + 1]) for i in range(2)]

    cache = _cache(lm, layout, batch_size=3, **paging)
    _logits(cache, prompts, pad_mask)
    # Row 1 starts again and takes the steps of rows 0 and 2 meanwhile
    cache.reset(rows=[1])
    assert cache.lengths.tolist() == [6, 0, 4]
    with cache.for_rows(torch.tensor([2, 0])):
        both = _logits(cache, steps[[2, 0], :1])
    with cache.for_rows([1]):
        prompt = _logits(cache, prompts[1:2, :2])
    # Rows 0 and 2 take their second step, row 1 its first
    last = _logits(cache, torch.stack((steps[0, 1], steps[1, 0], steps[2, 1]))[:, None])

    # Calls of other rows sum in another order, which moves logits near 4 by up to 1.5e-5 on some CPUs
    close = {"atol": 1e-5, "rtol": 1e-5}
    torch.testing.assert_close(both[:, -1], expected[1][[2, 0], -1], **close)
    torch.testing.assert_close(prompt[0, -1], expected[0][1, 1], **close)
    torch.testing.assert_close(last[[0, 2]], expected[2][[0, 2]], **close)
    torch.testing.assert_close(last[1], expected[1][1], **close)
    assert cache.lengths.tolist() == [8, 3, 6]
    if paged:
        held = (cache.block_table != cache.num_blocks).sum(dim=1).tolist()
        assert held == [4, 2, 3] and cache.free_blocks == 21 - 9
        taken = cache.block_table[cache.block_table != cache.num_blocks]
        assert len(set(taken.tolist())) == 9  # each block in one place only


def test_reset_of_some_rows_gives_their_blocks_back() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    cache = _cache(lm, "sinusoidal", batch_size=3, block_size=2, num_blocks=12)
    # Each row takes the blocks of its real tokens, 6, 2 and 4, and none for its padding
    _logits(cache, prompts[:3], pad_mask[:3])
    assert (cache.block_table != cache.num_blocks).sum(dim=1).tolist() == [3, 1, 2] and cache.free_blocks == 6
    given_back = cache.block_table[0, :3].tolist()

    cache.reset(rows=torch.tensor([0]))

    assert cache.free_blocks == 9 and cache.lengths.tolist() == [0, 2, 4]
    assert (cache.block_table[0] == cache.num_blocks).all()
    # The next call takes the blocks given back first
    with cache.for_rows([0]):
        _logits(cache, prompts[:1, :6])
    assert sorted(cache.block_table[0, :3].tolist()) == sorted(given_back)
    cache.reset()
    assert cache.free_blocks == 12 and cache.lengths.tolist() == [0, 0, 0]


def test_calls_for_some_rows_are_checked() -> None:
    lm = _lm("sinusoidal")
    cache = _cache(lm, "sinusoidal", batch_size=3)
    with pytest.raises(ValueError, match=r"needs rows as integers in \[0, 3\), at least one, got \[3\]"):
        cache.reset(rows=[3])
    with pytest.raises(ValueError, match=r"needs rows as integers in \[0, 3\), at least one, got \[\]"):
        with cache.for_rows([]):
            pass
    with pytest.raises(ValueError, match=r"needs distinct rows, got \[1, 1\]"):
        with cache.for_rows(torch.tensor([1, 1])):
            pass
    with pytest.raises(ValueError, match="needs rows as a 1-D tensor of integers, got a torch.bool tensor"):
        cache.reset(rows=torch.tensor([True, False, True]))
    with pytest.raises(ValueError, match="needs rows as a sequence of integers, got int"):
        cache.reset(rows=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"runs this call for 2 rows \(see for_rows\), got a batch of 3"):
        with cache.for_rows([0, 2]):
            _logits(cache, torch.zeros(3, 2, dtype=torch.long))
    assert cache._call_rows is None and cache.lengths.tolist() == [0, 0, 0]


def test_generate_checks_max_batch_size() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    with pytest.raises(ValueError, match="max_batch_size must be an integer >= 1, got 0"):
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=2, max_batch_size=0)
    with pytest.raises(ValueError, match="got max_batch_size=4 and a KVCache of batch_size=3; give one of them"):
        generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=2,
            max_batch_size=4,
            cache=_cache(lm, "sinusoidal", batch_size=3),
        )
