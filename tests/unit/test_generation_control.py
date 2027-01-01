"""Control over each sequence: a generator per prompt, nucleus sampling, budgets, stops, and sequences that go on."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

from neubau import KVCache, Network, generate
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_default_lm, build_moe_lm
from neubau.generation import _probabilities, _Sampling, _tokens_at

SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=16,
    num_heads=4,
    d_ff=32,
    max_seq_len=32,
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
}
PROMPT_LENGTHS = [6, 2, 4, 1, 5, 3, 6, 2, 1, 4]
MAX_NEW_TOKENS = 8
# Sampling with a generator per prompt
SAMPLING: dict[str, Any] = {"temperature": 1.5, "top_k": 20, "top_p": 0.95}


def _lm(layout: str = "sinusoidal") -> Network:
    torch.manual_seed(0)
    lm = LAYOUTS[layout]().eval()
    # Weights three times as large as at initialisation, whose greedy tokens repeat less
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


def _generators(seeds: Sequence[int] | None = None) -> list[torch.Generator]:
    seeds = range(100, 100 + len(PROMPT_LENGTHS)) if seeds is None else seeds
    return [torch.Generator().manual_seed(seed) for seed in seeds]


def _common_token(tokens: Tensor) -> int:
    """Return the token that the most rows of ``tokens`` hold, a stop token that ends them at different lengths."""

    return max(range(SPEC.vocab_size), key=lambda token: int((tokens == token).any(dim=1).sum()))


def _real_tokens(cache: KVCache, counted: list[int]) -> Any:
    """Patch the cache's network to add up the real tokens of its calls in ``counted``."""

    call = type(cache.network).__call__

    def counting(network: Network, **inputs: Tensor) -> object:
        counted.append(int((~inputs["pad_mask"]).sum()))
        return call(network, **inputs)

    return mock.patch.object(type(cache.network), "__call__", counting)


def _nucleus(logits: Tensor, temperature: float, top_p: float) -> Tensor:
    """Return the nucleus distribution of each row, worked out token by token."""

    probabilities = torch.softmax(logits.double() / temperature, dim=-1)
    result = torch.zeros_like(probabilities)
    for row in range(int(logits.shape[0])):
        total = 0.0
        for token in probabilities[row].argsort(descending=True).tolist():
            result[row, token] = probabilities[row, token]
            total += float(probabilities[row, token])
            if total >= top_p:
                break
    return result / result.sum(dim=-1, keepdim=True)


def test_top_p_keeps_the_most_likely_tokens_whose_probabilities_reach_it() -> None:
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()

    def probabilities(**options: Any) -> list[float]:
        options = {"temperature": 1.0, "top_k": None, **options}
        return [round(value, 4) for value in _probabilities(logits, **options)[0].tolist()]

    assert probabilities(top_p=0.7) == [0.625, 0.375, 0.0, 0.0]
    assert probabilities(top_p=0.8) == [0.625, 0.375, 0.0, 0.0]
    assert probabilities(top_p=0.81) == [0.5263, 0.3158, 0.1579, 0.0]
    # The most likely token stays, however small top_p is
    assert probabilities(top_p=0.5) == [1.0, 0.0, 0.0, 0.0]
    assert probabilities(top_p=1e-9) == [1.0, 0.0, 0.0, 0.0]
    assert probabilities(top_p=1.0) == probabilities() == [0.5, 0.3, 0.15, 0.05]
    # After top_k, and on the logits divided by the temperature
    assert probabilities(top_k=3, top_p=0.9) == [0.5263, 0.3158, 0.1579, 0.0]
    assert probabilities(top_k=1, top_p=0.9) == [1.0, 0.0, 0.0, 0.0]
    assert probabilities(temperature=100.0, top_p=0.5)[2:] == [0.0, 0.0]
    torch.manual_seed(0)
    logits = 3 * torch.randn(16, 11)
    for temperature, top_p in ((1.0, 0.3), (0.5, 0.9), (2.0, 0.6)):
        nucleus = _probabilities(logits, temperature=temperature, top_k=None, top_p=top_p)
        assert torch.allclose(nucleus.double(), _nucleus(logits, temperature, top_p), atol=1e-6)


def test_a_tiny_top_p_samples_the_most_likely_token() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    greedy, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)

    for options in (
        {"generator": torch.Generator().manual_seed(0)},
        {"generator": torch.Generator().manual_seed(0), "max_batch_size": 3},
        {"generator": _generators()},
    ):
        tokens, _ = generate(
            lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, temperature=2.0, top_p=1e-6, **options
        )
        assert torch.equal(tokens, greedy)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_generator_per_prompt_gives_each_sequence_the_tokens_it_gets_alone(layout: str) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    free, _ = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, generator=_generators(), **SAMPLING
    )
    stop_token = _common_token(free)
    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": MAX_NEW_TOKENS, "stop_token": stop_token}
    expected, expected_stopped = generate(lm, prompts, generator=_generators(), **options, **SAMPLING)
    counts = (~expected_stopped).sum(dim=1)
    assert len(set(counts.tolist())) >= 3  # the sequences stop at different lengths
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS - 1
    rolling = layout == "rolling"

    # Whatever the rows, and with the rows of a paged cache waiting for blocks
    caches = [KVCache(lm, batch_size=rows, max_len=max_len, rolling_windows=rolling) for rows in (1, 3, 10, 13)]
    caches.append(KVCache(lm, batch_size=4, max_len=max_len, block_size=2, num_blocks=15, rolling_windows=rolling))
    for cache in caches:
        tokens, stopped = generate(lm, prompts, generator=_generators(), cache=cache, **options, **SAMPLING)
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    # Alone, and in another order
    for index, length in enumerate(PROMPT_LENGTHS):
        alone, _ = generate(
            lm,
            prompts[index : index + 1, :length],
            generator=_generators([100 + index]),
            max_new_tokens=MAX_NEW_TOKENS,
            stop_token=stop_token,
            **SAMPLING,
        )
        assert torch.equal(alone[0], expected[index, : int(counts[index])])
    order = torch.tensor([3, 9, 0, 5, 1, 8, 2, 7, 4, 6])
    tokens, stopped = generate(
        lm,
        prompts[order],
        generator=_generators([100 + int(index) for index in order]),
        **{**options, "pad_mask": pad_mask[order]},
        max_batch_size=4,
        **SAMPLING,
    )
    width = int(tokens.shape[1])
    assert torch.equal(tokens, expected[order, :width]) and torch.equal(stopped, expected_stopped[order, :width])
    # Other seeds draw other tokens
    other, _ = generate(lm, prompts, generator=_generators(range(10)), **options, **SAMPLING)
    assert not torch.equal(other, expected)


def test_a_compiled_paged_cache_samples_with_a_generator_per_prompt_as_an_eager_one() -> None:
    lm = _lm("mixture")
    prompts, pad_mask = _prompts()
    options: dict[str, Any] = {"pad_mask": pad_mask, "max_new_tokens": MAX_NEW_TOKENS}
    expected, expected_stopped = generate(lm, prompts, generator=_generators(), **options, **SAMPLING)

    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=3, max_len=max(PROMPT_LENGTHS) + MAX_NEW_TOKENS - 1, block_size=2, num_blocks=21)
    cache.compile(backend="aot_eager", prompts={"backend": "aot_eager", "dynamic": True})
    tokens, stopped = generate(lm, prompts, generator=_generators(), cache=cache, **options, **SAMPLING)
    torch._dynamo.reset()

    assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)


def test_a_token_is_the_one_at_which_the_cumulative_weights_pass_a_share_of_their_sum() -> None:
    weights = torch.tensor([[0.0, 0.25, 0.0, 0.75, 0.0]])
    for number, token in [(0.0, 1), (0.2499, 1), (0.25, 3), (0.9999, 3), (1.0, 3)]:
        assert _tokens_at(weights, torch.tensor([number], dtype=torch.float64)).tolist() == [token]
    # Weights that do not add up to 1 count by their share of the sum, each row by its own
    weights = torch.tensor([[2.0, 0.0, 6.0], [0.0, 3.0, 1.0]])
    assert _tokens_at(weights, torch.tensor([0.24, 0.74], dtype=torch.float64)).tolist() == [0, 1]
    assert _tokens_at(weights, torch.tensor([0.26, 0.76], dtype=torch.float64)).tolist() == [2, 2]
    # A weight far below float32's resolution of the sum still has its share
    weights = torch.tensor([[0.5, 1e-12, 0.5]])
    number = torch.tensor([(0.5 + 5e-13) / (1.0 + 1e-12)], dtype=torch.float64)
    assert _tokens_at(weights, number).tolist() == [1]


def test_a_token_of_weight_zero_gives_way_to_the_most_likely_one() -> None:
    # As where a device's sums rise by a rounding error at a weight of zero
    weights = torch.tensor([[0.0, 0.25, 0.0, 0.75, 0.0]])
    with mock.patch.object(torch, "searchsorted", return_value=torch.tensor([[2]])):
        assert _tokens_at(weights, torch.tensor([0.1], dtype=torch.float64)).tolist() == [3]


def test_tokens_drawn_by_their_share_follow_the_weights() -> None:
    generator = torch.Generator().manual_seed(0)
    weights = torch.tensor([0.05, 0.0, 0.4, 0.25, 0.0, 0.3])
    draws = 200_000
    numbers = torch.rand(draws, generator=generator, dtype=torch.float64)
    tokens = _tokens_at(weights.expand(draws, -1), numbers)
    shares = torch.bincount(tokens, minlength=6) / draws
    assert shares[1] == 0 and shares[4] == 0
    assert torch.allclose(shares, weights, atol=0.005)


def test_a_generator_per_prompt_gives_each_row_one_number_and_idle_rows_none() -> None:
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(4, SPEC.vocab_size, generator=generator)
    sampling = _Sampling.of(1.5, 20, 0.95, _generators(range(3)), 3)
    # Rows 0, 1 and 3 hold the sequences of prompts 2, 0 and 1, and row 2 is idle
    tokens = sampling.choose(logits, [2, 0, None, 1])

    numbers = [torch.rand(1, generator=each, dtype=torch.float64) for each in _generators(range(3))]
    probabilities = _probabilities(logits, temperature=1.5, top_k=20, top_p=0.95)
    expected = _tokens_at(probabilities[[0, 1, 3]], torch.cat([numbers[2], numbers[0], numbers[1]]))
    assert tokens.tolist() == [*expected[:2].tolist(), 0, expected[2].item()]
    assert (probabilities[[0, 1, 3], expected] > 0).all()
    # Each generator gave one number, so that its next is the second of its seed
    for seed, used in enumerate(sampling.generators or ()):
        fresh = torch.Generator().manual_seed(seed)
        torch.rand(1, generator=fresh, dtype=torch.float64)
        assert torch.equal(torch.rand(1, generator=used), torch.rand(1, generator=fresh))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_generator_per_prompt_on_the_host_draws_on_cuda_as_on_the_host() -> None:
    generator = torch.Generator().manual_seed(2)
    logits = 3.0 * torch.randn(64, 50257, generator=generator)
    prompts: list[int | None] = list(range(64))
    for options in ({"top_k": None, "top_p": None}, {"top_k": 50, "top_p": None}, {"top_k": None, "top_p": 0.9}):
        expected = _Sampling.of(0.8, options["top_k"], options["top_p"], _generators(range(64)), 64).choose(
            logits, prompts
        )
        sampling = _Sampling.of(0.8, options["top_k"], options["top_p"], _generators(range(64)), 64)
        tokens = sampling.choose(logits.cuda(), prompts)
        assert tokens.device.type == "cuda"
        probabilities = sampling.probabilities(logits.cuda())
        assert (probabilities.gather(-1, tokens[:, None]) > 0).all()
        # The logits' softmax rounds otherwise on the device, which moves a row's token in rare cases
        assert (tokens.cpu() == expected).float().mean() > 0.95


@pytest.mark.parametrize("rows", [None, 3], ids=["one_batch", "continuous"])
def test_each_prompt_takes_its_own_max_new_tokens(rows: int | None) -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    budgets = [1, 8, 3, 5, 2, 7, 4, 6, 1, 8]
    full, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    stop_token = _common_token(full)
    stopping, stopping_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )

    tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=budgets, max_batch_size=rows)
    assert (~stopped).sum(dim=1).tolist() == budgets
    for index, budget in enumerate(budgets):
        assert torch.equal(tokens[index, :budget], full[index, :budget])
    tokens, stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=budgets, max_batch_size=rows, stop_token=stop_token
    )
    counts = [min(budget, int(count)) for budget, count in zip(budgets, (~stopping_stopped).sum(dim=1), strict=True)]
    assert (~stopped).sum(dim=1).tolist() == counts
    assert len(set(counts)) >= 4
    for index, count in enumerate(counts):
        assert torch.equal(tokens[index, :count], stopping[index, :count])
    # One number per prompt in a sequence of any kind, and a tuple of one number for one prompt
    one, _ = generate(lm, prompts[:1], max_new_tokens=(3,))
    assert torch.equal(one, full[:1, :3])


def test_a_cache_needs_the_positions_of_the_longest_sequence() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    # Prompts of 6 and 2 tokens with 2 and 6 new tokens: 7 positions each, where one prompt length
    # and one number of tokens for all would take 6 + 6 - 1
    pair, pair_mask, budgets = prompts[[0, 1]], pad_mask[[0, 1]], [2, 6]
    expected, _ = generate(lm, pair, pad_mask=pair_mask, max_new_tokens=budgets)
    for rows in (2, 1):
        tokens, _ = generate(
            lm, pair, pad_mask=pair_mask, max_new_tokens=budgets, cache=KVCache(lm, batch_size=rows, max_len=7)
        )
        assert torch.equal(tokens, expected)
    with pytest.raises(ValueError, match="needs a KVCache of at least 7 positions"):
        generate(lm, pair, pad_mask=pair_mask, max_new_tokens=budgets, cache=KVCache(lm, batch_size=2, max_len=6))
    # Padding after the longest prompt takes no positions but in the prompts' call
    padded = torch.cat((pair, pair[:, :2]), dim=1)
    padded_mask = torch.cat((pair_mask, torch.ones_like(pair_mask[:, :2])), dim=1)
    tokens, _ = generate(lm, padded, pad_mask=padded_mask, max_new_tokens=2, cache=KVCache(lm, batch_size=2, max_len=8))
    assert torch.equal(tokens, generate(lm, pair, pad_mask=pair_mask, max_new_tokens=2)[0])


@pytest.mark.parametrize("rows", [None, 3, 1])
def test_stop_ends_a_sequence_after_the_token_it_sees(rows: int | None) -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    full, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    limits = [2, 8, 5, 3, 8, 1, 6, 4, 8, 7]
    ending = set(full[:, 1:4].flatten().tolist()[:4])
    seen: dict[int, list[list[int]]] = {index: [] for index in range(len(PROMPT_LENGTHS))}

    def stop(index: int, segment: list[int]) -> bool:
        seen[index].append(list(segment))
        return len(segment) >= limits[index] or segment[-1] in ending

    tokens, stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop=stop, max_batch_size=rows
    )

    for index, row in enumerate(full.tolist()):
        ends = [step + 1 for step, token in enumerate(row) if step + 1 >= limits[index] or token in ending]
        count = min([*ends, MAX_NEW_TOKENS])
        assert int((~stopped[index]).sum()) == count
        assert tokens[index, :count].tolist() == row[:count]
        # Called with each segment in turn, but not for the last token of max_new_tokens
        called = count if count < MAX_NEW_TOKENS or MAX_NEW_TOKENS in ends else MAX_NEW_TOKENS - 1
        assert seen[index] == [row[: step + 1] for step in range(called)]
    assert len(set((~stopped).sum(dim=1).tolist())) >= 4


TURNS = 3


def _turn_length(index: int) -> int:
    return 1 + index % 3


def _observation(index: int, turn: int) -> list[int]:
    """Return the tokens fed to the sequence of prompt ``index`` after its turn ``turn``, none for some."""

    return [(7 * index + 3 * turn + offset) % SPEC.vocab_size for offset in range((index + turn) % 3)]


def _episodes(
    lm: Network, prompts: Tensor, pad_mask: Tensor, **options: Any
) -> tuple[Tensor, Tensor, list[list[list[int]]]]:
    """Run each prompt for up to TURNS turns in one call, with observations fed after each turn but the last."""

    turns = [0] * len(PROMPT_LENGTHS)
    spent = [0] * len(PROMPT_LENGTHS)
    segments: list[list[list[int]]] = [[] for _ in PROMPT_LENGTHS]

    def stop(index: int, segment: list[int]) -> bool:
        return len(segment) >= _turn_length(index)

    def continuation(index: int, segment: list[int]) -> list[int] | None:
        segments[index].append(segment)
        turns[index] += 1
        spent[index] += len(segment)
        if turns[index] == TURNS or spent[index] >= MAX_NEW_TOKENS:
            return None
        return _observation(index, turns[index])

    tokens, stopped = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        stop=stop,
        continuation=continuation,
        **options,
    )
    return tokens, stopped, segments


def _episodes_by_recomputation(
    lm: Network, prompts: Tensor, generators: list[torch.Generator] | None, **options: Any
) -> list[list[int]]:
    """Run the episodes of :func:`_episodes` one turn at a time, each turn a call with the whole context."""

    results = []
    for index, length in enumerate(PROMPT_LENGTHS):
        context, result, spent = prompts[index, :length].tolist(), [], 0
        for turn in range(TURNS):
            reply, _ = generate(
                lm,
                torch.tensor([context]),
                max_new_tokens=min(_turn_length(index), MAX_NEW_TOKENS - spent),
                generator=None if generators is None else [generators[index]],
                **options,
            )
            result += reply[0].tolist()
            spent += int(reply.shape[1])
            if turn + 1 == TURNS or spent >= MAX_NEW_TOKENS:
                break
            observation = _observation(index, turn + 1)
            result += observation
            context += reply[0].tolist() + observation
        results.append(result)
    return results


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_continuation_carries_sequences_on_in_their_rows(layout: str, paged: bool, sampled: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    options = SAMPLING if sampled else {}
    expected = _episodes_by_recomputation(lm, prompts, _generators() if sampled else None, **options)
    assert any(len(sequence) > MAX_NEW_TOKENS for sequence in expected)  # fed tokens come back too
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 2 * (TURNS - 1)
    # 3 rows; blocks of 2 positions, up to 9 for each sequence, so that the 10 blocks of a paged
    # cache cannot hold two sequences at their longest and preempt some
    paging: dict[str, Any] = {"block_size": 2, "num_blocks": 10} if paged else {}

    for rows in (len(PROMPT_LENGTHS), 3):
        cache = KVCache(lm, batch_size=rows, max_len=max_len, rolling_windows=layout == "rolling", **paging)
        counted: list[int] = []
        with _real_tokens(cache, counted):
            tokens, stopped, segments = _episodes(
                lm,
                prompts,
                pad_mask,
                cache=cache,
                generator=_generators() if sampled else None,
                **options,
            )
        for index, sequence in enumerate(expected):
            assert tokens[index, : len(sequence)].tolist() == sequence
            assert int((~stopped[index]).sum()) == len(sequence)
            assert sum(map(len, segments[index])) + sum(
                len(_observation(index, turn + 1)) for turn in range(len(segments[index]) - 1)
            ) == len(sequence)
        # Every token went through the network once, but each sequence's last; in a paged cache
        # preempted sequences take theirs in again
        once = sum(PROMPT_LENGTHS) + sum(len(sequence) - 1 for sequence in expected)
        assert sum(counted) > once if paged else sum(counted) == once
        if paged:
            assert cache.free_blocks == 10


def test_a_compiled_cache_carries_sequences_on_in_one_step_graph() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    expected, expected_stopped, _ = _episodes(
        lm, prompts, pad_mask, cache=KVCache(lm, batch_size=3, max_len=20), generator=_generators(), **SAMPLING
    )
    graphs: list[str] = []

    def counting(name: str) -> Callable[..., object]:
        def backend(graph: torch.fx.GraphModule, example_inputs: list[Tensor]) -> Callable[..., object]:
            graphs.append(name)
            return graph.forward

        return backend

    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=3, max_len=20, block_size=2, num_blocks=30)
    cache.compile(backend=counting("step"), prompts={"backend": counting("prompt"), "dynamic": True})
    tokens, stopped, _ = _episodes(lm, prompts, pad_mask, cache=cache, generator=_generators(), **SAMPLING)
    torch._dynamo.reset()

    assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    assert graphs.count("step") == 1


def test_a_sequence_goes_on_after_its_stop_token_where_continuation_says() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    full, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    stop_token = _common_token(full)
    seen: list[tuple[int, list[int]]] = []

    def continuation(index: int, segment: list[int]) -> list[int] | None:
        seen.append((index, segment))
        # Once, after the first segment that ends with the stop token before max_new_tokens, with nothing fed
        first = sum(1 for each, _ in seen if each == index) == 1
        if first and segment[-1] == stop_token and len(segment) < MAX_NEW_TOKENS:
            return []
        return None

    tokens, stopped = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        stop_token=stop_token,
        continuation=continuation,
        cache=KVCache(lm, batch_size=4, max_len=max(PROMPT_LENGTHS) + MAX_NEW_TOKENS),
    )

    for index, row in enumerate(full.tolist()):
        # Up to the second stop token, as if the first were none
        stops = [step + 1 for step, token in enumerate(row) if token == stop_token]
        count = ([*stops[1:2], MAX_NEW_TOKENS] if stops and stops[0] < MAX_NEW_TOKENS else [*stops, MAX_NEW_TOKENS])[0]
        assert tokens[index, :count].tolist() == row[:count] and int((~stopped[index]).sum()) == count
        segments = [segment for each, segment in seen if each == index]
        assert sum(map(len, segments)) == count and segments[0] == row[: len(segments[0])]
    assert any(len([1 for each, _ in seen if each == index]) == 2 for index in range(len(PROMPT_LENGTHS)))


def test_a_sequence_stops_once_its_row_is_full() -> None:
    lm = _lm()
    prompt = torch.tensor([[5, 9, 2]])
    full, _ = generate(lm, prompt, max_new_tokens=10)
    seen: list[list[int]] = []

    def ending(index: int, segment: list[int]) -> None:
        seen.append(segment)

    # 8 positions: the prompt and 5 tokens fed after it, so 6 tokens
    tokens, stopped = generate(
        lm, prompt, max_new_tokens=10, continuation=ending, cache=KVCache(lm, batch_size=1, max_len=8)
    )
    assert tokens.tolist() == full[:, :6].tolist() and not stopped.any()
    assert seen == [full[0, :6].tolist()]

    def feeding(index: int, segment: list[int]) -> list[int]:
        return [1]

    with pytest.raises(
        ValueError, match="holds 8 positions, so its last token and the 1 tokens continuation returned do not fit"
    ):
        generate(lm, prompt, max_new_tokens=10, continuation=feeding, cache=KVCache(lm, batch_size=1, max_len=8))


def test_generate_checks_the_options_for_each_sequence() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    cache = KVCache(lm, batch_size=2, max_len=20)

    def run(**options: Any) -> None:
        generate(lm, prompts, pad_mask=pad_mask, **{"max_new_tokens": 4, **options})

    for top_p in (0, 1.5, -0.1, True, "high"):
        with pytest.raises(ValueError, match=r"top_p must be a number in \(0, 1\]"):
            run(top_p=top_p)
    with pytest.raises(ValueError, match="one max_new_tokens per prompt, 10, or one number for all, got 3"):
        run(max_new_tokens=[4, 4, 4])
    with pytest.raises(ValueError, match="each of max_new_tokens must be an integer >= 1, got 0"):
        run(max_new_tokens=[4] * 9 + [0])
    with pytest.raises(ValueError, match="one generator per prompt, 10, or one for all, got 2"):
        run(temperature=1.0, generator=_generators()[:2])
    with pytest.raises(ValueError, match="generator as a torch.Generator or a sequence of them, got list"):
        run(temperature=1.0, generator=[*_generators()[:9], 3])
    for name in ("stop", "continuation"):
        with pytest.raises(ValueError, match=f"needs {name} as a callable, got int"):
            run(**{name: 3, "cache": cache})
    with pytest.raises(ValueError, match="carries sequences on .continuation. only in a given cache"):
        run(continuation=lambda index, segment: None)
    with pytest.raises(ValueError, match="needs a KVCache of at least 6 positions"):
        run(continuation=lambda index, segment: None, cache=KVCache(lm, batch_size=2, max_len=5))
    with pytest.raises(ValueError, match="a draft without stop or continuation"):
        run(draft=lm, stop=lambda index, segment: False)
    with pytest.raises(ValueError, match="a draft without stop or continuation"):
        run(draft=lm, continuation=lambda index, segment: None, cache=cache)
    with pytest.raises(ValueError, match="generated all its max_new_tokens=4 tokens; return None"):
        run(continuation=lambda index, segment: [1], cache=cache)
    for returned, message in (
        ("ab", "None or a sequence of token ids, got str"),
        (3, "None or a sequence of token ids, got int"),
        ([1.5], r"token ids >= 0, got \[1.5\]"),
        ([2, -1], r"token ids >= 0, got \[2, -1\]"),
    ):
        with pytest.raises(ValueError, match=message):
            run(continuation=lambda index, segment, returned=returned: returned, cache=cache)
