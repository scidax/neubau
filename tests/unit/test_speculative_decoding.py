"""Speculative decoding: a draft network proposes tokens that the network checks in one call."""

from __future__ import annotations

from collections.abc import Callable
import copy
import dataclasses
import itertools
import math
from unittest import mock

import pytest
import torch
from torch import Tensor

from neubau import DraftStatistics, KVCache, Network, generate
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.generation import _check_proposals, _probabilities, _run_prompts, _Sampling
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
    "mixture": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=SPEC, num_experts=3, top_k=2)),
}
PROMPT_LENGTHS = [6, 2, 4, 1, 5, 3]
MAX_NEW_TOKENS = 8


def _sharpened(network: Network, scale: float = 3.0) -> Network:
    """Return ``network`` with its weight matrices scaled, whose greedy tokens repeat less than at initialisation."""

    with torch.no_grad():
        for parameter in network.parameters():
            if parameter.dim() > 1:
                parameter.mul_(scale)
    return network.eval()


def _lm(layout: str) -> Network:
    torch.manual_seed(0)
    return _sharpened(LAYOUTS[layout]())


def _drafts(lm: Network) -> dict[str, Network]:
    """Return a draft close to ``lm``, whose proposals ``lm`` often keeps, and an unrelated one of one layer."""

    near = copy.deepcopy(lm)
    torch.manual_seed(5)
    with torch.no_grad():
        for parameter in near.parameters():
            parameter.add_(0.02 * parameter.std() * torch.randn_like(parameter))
    torch.manual_seed(1)
    far = _sharpened(build_default_lm(dataclasses.replace(SPEC, num_encoder_layers=1)))
    return {"near": near, "far": far}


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
        return {int(row.nonzero()[0]) + 1 if row.any() else MAX_NEW_TOKENS for row in free == token}

    return max(range(SPEC.vocab_size), key=lambda token: len(lengths(token)))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("stops", [False, True], ids=["no_stop_token", "stop_token"])
def test_greedy_tokens_with_a_draft_are_those_without(layout: str, stops: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm) if stops else None
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )
    kept: list[Tensor] = []

    def recording(*args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
        result = _check_proposals(*args, **kwargs)  # type: ignore[arg-type]
        kept.append(result[0])
        return result

    for draft in _drafts(lm).values():
        for draft_tokens in (1, 3):
            with mock.patch("neubau.generation._check_proposals", recording):
                tokens, stopped = generate(
                    lm,
                    prompts,
                    pad_mask=pad_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    stop_token=stop_token,
                    draft=draft,
                    draft_tokens=draft_tokens,
                )
            assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    # The sequences of a round kept different numbers of proposals, from none to all of them
    assert any(len(set(round_kept.tolist())) > 1 for round_kept in kept)
    assert any(bool((round_kept == 0).any()) for round_kept in kept)
    assert any(bool((round_kept == 3).any()) for round_kept in kept)


@pytest.mark.parametrize("layout", ["sinusoidal", "grouped_rotary_window", "mixture"])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_a_draft_batches_continuously_with_fewer_rows_than_prompts(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, stop_token=stop_token
    )
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 3 - 1
    # Blocks of 2 positions: 8 for a sequence of 16, 16 for 2 rows of the network and of the draft
    paging = {"block_size": 2, "num_blocks": 16} if paged else {}
    rows_used: list[int] = []

    def recording(*args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
        rows_used.append(int(args[0].shape[0]))  # type: ignore[attr-defined]
        return _check_proposals(*args, **kwargs)  # type: ignore[arg-type]

    for draft in _drafts(lm).values():
        for rows in (1, 2):
            with mock.patch("neubau.generation._check_proposals", recording):
                tokens, stopped = generate(
                    lm,
                    prompts,
                    pad_mask=pad_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    stop_token=stop_token,
                    cache=KVCache(lm, batch_size=rows, max_len=max_len, **paging),
                    draft=draft,
                    draft_tokens=3,
                    draft_cache=KVCache(draft, batch_size=rows, max_len=max_len, **paging),
                )
            assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
        # max_batch_size makes both caches of that many rows
        with mock.patch("neubau.generation._check_proposals", recording):
            tokens, stopped = generate(
                lm,
                prompts,
                pad_mask=pad_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                stop_token=stop_token,
                max_batch_size=4,
                draft=draft,
            )
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    assert set(rows_used) == {1, 2, 4}


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
def test_a_draft_preempts_the_sequence_that_started_last_where_the_free_blocks_run_out(
    compiled: bool, sampled: bool
) -> None:
    lm = _lm("sinusoidal")
    draft = _drafts(lm)["near"]
    prompts, pad_mask = _prompts()

    def generators() -> list[torch.Generator] | None:
        return [torch.Generator().manual_seed(50 + index) for index in range(len(PROMPT_LENGTHS))] if sampled else None

    options: dict[str, object] = {
        "pad_mask": pad_mask,
        "max_new_tokens": MAX_NEW_TOKENS,
        "draft": draft,
        "draft_tokens": 3,
    }
    if sampled:
        options |= {"temperature": 1.5, "top_k": 30}
    # Unpaged, the tokens of each sequence depend only on its prompt and generator
    expected, expected_stopped, expected_log_probs = generate(
        lm,
        prompts,
        generator=generators(),
        return_log_probs=True,
        **options,  # type: ignore[arg-type]
    )
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 3 - 1
    # Up to 16 positions, 8 blocks of 2, for a sequence: 9 blocks hold the first rounds of two
    # sequences, but not their later ones
    caches = [KVCache(network, batch_size=3, max_len=max_len, block_size=2, num_blocks=9) for network in (lm, draft)]
    if compiled:
        torch._dynamo.reset()
        for cache in caches:
            cache.compile(backend="aot_eager", fullgraph=True)
    taken_in: list[int] = []

    def recording(cache: KVCache, rows: list[int], tokens: list[list[int]], *args: object, **kwargs: object) -> Tensor:
        if cache is caches[0]:
            taken_in.extend(map(len, tokens))
        return _run_prompts(cache, rows, tokens, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch("neubau.generation._run_prompts", recording):
        tokens, stopped, log_probs = generate(
            lm,
            prompts,
            generator=generators(),
            cache=caches[0],
            draft_cache=caches[1],
            return_log_probs=True,
            **options,  # type: ignore[arg-type]
        )
    torch._dynamo.reset()

    assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    torch.testing.assert_close(log_probs, expected_log_probs, atol=1e-5, rtol=1e-5)
    assert [cache.free_blocks for cache in caches] == [9, 9]
    # Preempted sequences started again with their prompt and their tokens but the pending one
    assert len(taken_in) > len(PROMPT_LENGTHS) and sum(taken_in) > sum(PROMPT_LENGTHS)


def test_a_draft_that_is_the_network_has_all_its_proposals_kept() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    calls: list[int] = []

    def counting(proposed: Tensor, *args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
        calls.append(int(proposed.shape[1]))
        return _check_proposals(proposed, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch("neubau.generation._check_proposals", counting):
        tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, draft=lm, draft_tokens=3)

    assert torch.equal(tokens, expected)
    # The first token comes from the prompts' call, then each round adds 4: two rounds for 8 tokens
    assert calls == [3, 3]


def test_draft_statistics_count_the_proposals_checked_and_kept() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    batch = len(PROMPT_LENGTHS)

    same = DraftStatistics()
    generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, draft=lm, draft_tokens=3, draft_statistics=same
    )
    # Two rounds for all 6 sequences, each keeping all 3 proposals, as above
    assert same == DraftStatistics(rounds=2, proposed=2 * 3 * batch, accepted=2 * 3 * batch)
    assert same.acceptance_rate == 1.0 and DraftStatistics().acceptance_rate == 0.0

    checks: list[int] = []

    def counting(*args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
        checks.append(1)
        return _check_proposals(*args, **kwargs)  # type: ignore[arg-type]

    for rows in (batch, 2):
        once, twice = DraftStatistics(), DraftStatistics()
        checks.clear()
        for statistics in (once, twice, twice):
            with mock.patch("neubau.generation._check_proposals", counting):
                generate(
                    lm,
                    prompts,
                    pad_mask=pad_mask,
                    max_new_tokens=MAX_NEW_TOKENS,
                    max_batch_size=rows,
                    draft=_drafts(lm)["near"],
                    draft_tokens=2,
                    draft_statistics=statistics,
                )
        # The counts add up over calls, and every call of the network after the prompts is a round
        assert twice == DraftStatistics(rounds=2 * once.rounds, proposed=2 * once.proposed, accepted=2 * once.accepted)
        assert len(checks) == 3 * once.rounds
        # 2 proposals for each sequence in each of its rounds; a round adds the proposals kept and one
        # token more, up to the 7 tokens after the first, so some proposals are kept, not all
        sequence_rounds = once.proposed // 2
        assert once.proposed % 2 == 0 and sequence_rounds >= once.rounds
        assert once.accepted + sequence_rounds >= batch * (MAX_NEW_TOKENS - 1)
        assert 0.0 < once.acceptance_rate < 1.0


def test_the_draft_takes_one_call_per_proposal(monkeypatch: pytest.MonkeyPatch) -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    batch, max_len = len(PROMPT_LENGTHS), max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 2
    draft_cache = KVCache(lm, batch_size=batch, max_len=max_len)
    lengths: list[int] = []
    call = type(draft_cache.network).__call__

    def recording(network: Network, **inputs: Tensor) -> object:
        if network is draft_cache.network:
            lengths.append(int(inputs["input_ids"].shape[1]))
        return call(network, **inputs)

    monkeypatch.setattr(type(draft_cache.network), "__call__", recording)
    tokens, _ = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        draft=lm,
        draft_tokens=3,
        draft_cache=draft_cache,
    )

    assert torch.equal(tokens, expected)
    # The prompts, then 3 calls per round: the network kept every proposal, so the second round's first call
    # takes the first round's last proposal, which the draft has not taken in, with the pending token
    assert lengths == [max(PROMPT_LENGTHS), 1, 1, 1, 2, 1, 1]


def _counting_backend(graphs: list[str], name: str) -> Callable[..., object]:
    def backend(graph: torch.fx.GraphModule, example_inputs: list[Tensor]) -> Callable[..., object]:
        graphs.append(name)
        return graph.forward

    return backend


@pytest.mark.parametrize("compile_prompts", [False, True], ids=["eager_prompts", "compiled_prompts"])
@pytest.mark.parametrize("rows", [len(PROMPT_LENGTHS), 4], ids=["one_batch", "continuous"])
def test_compiled_and_paged_caches_give_the_same_tokens(compile_prompts: bool, rows: int) -> None:
    lm = _lm("sinusoidal")
    draft = _drafts(lm)["near"]
    prompts, pad_mask = _prompts()
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    max_len = max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 3 - 1
    graphs: list[str] = []
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=rows, max_len=max_len, block_size=4)
    cache.compile(
        backend=_counting_backend(graphs, "step"),
        prompts={"backend": _counting_backend(graphs, "prompt")} if compile_prompts else False,
    )
    draft_cache = KVCache(draft, batch_size=rows, max_len=max_len, block_size=4)
    draft_cache.compile(backend=_counting_backend(graphs, "draft step"))

    after_first_run: list[str] = []
    for _ in range(2):
        tokens, _ = generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            cache=cache,
            draft=draft,
            draft_tokens=3,
            draft_cache=draft_cache,
        )
        assert torch.equal(tokens, expected)
        after_first_run = after_first_run or list(graphs)
    torch._dynamo.reset()

    # The draft's steps of one and two tokens compile once each, and so do the network's checks of 4 tokens, as
    # steps of that length rather than as prompts, also while rows take new prompts; compiled prompts take one
    # graph for the prompts of all rows, and with fewer rows than prompts more for those of some rows
    assert graphs == after_first_run
    assert graphs.count("draft step") == 2 and graphs.count("step") == 1
    if not compile_prompts:
        assert graphs.count("prompt") == 0
    elif rows == len(PROMPT_LENGTHS):
        assert graphs.count("prompt") == 1


@pytest.mark.parametrize("layout", ["mixture", "population"])
def test_the_checks_of_a_compiled_cache_take_one_graph_with_the_fixed_dispatch(layout: str) -> None:
    lm = _lm(layout)
    draft = _drafts(lm)["near"]
    prompts, pad_mask = _prompts()
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS)
    graphs: list[str] = []
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=len(PROMPT_LENGTHS), max_len=max(PROMPT_LENGTHS) + MAX_NEW_TOKENS + 2)
    # The mixtures' own dispatch reads the number of tokens per expert on the host, which a whole graph cannot
    cache.compile(backend=_counting_backend(graphs, "step"), fullgraph=True)

    tokens, _ = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=MAX_NEW_TOKENS, cache=cache, draft=draft, draft_tokens=3
    )
    torch._dynamo.reset()

    assert torch.equal(tokens, expected)
    assert graphs == ["step"]
    # Outside generate, calls of 4 tokens are prompts again
    assert cache._step_lengths == (1,)


def _exact_distribution(
    network: Network,
    prompt: Tensor,
    new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None = None,
    vocab: int = 5,
) -> Tensor:
    """Return the probability of every continuation of ``prompt`` by ``new_tokens`` tokens, in lexicographic order."""

    continuations = torch.tensor(list(itertools.product(range(vocab), repeat=new_tokens)))
    sequences = torch.cat((prompt.expand(len(continuations), -1), continuations), dim=1)
    cache = KVCache(network, batch_size=len(continuations), max_len=int(sequences.shape[1]))
    with torch.no_grad():
        logits = cache.network(
            input_ids=sequences,
            pad_mask=torch.zeros_like(sequences, dtype=torch.bool),
            causal_mask=make_causal_mask(int(sequences.shape[1])),
        )["logits"]
    start = int(prompt.shape[1]) - 1
    probabilities = _probabilities(
        logits[:, start : start + new_tokens], temperature=temperature, top_k=top_k, top_p=top_p
    )
    return probabilities.gather(-1, continuations[..., None]).squeeze(-1).prod(dim=-1)


def _chi_square(counts: Tensor, probabilities: Tensor) -> tuple[float, int]:
    """Return Pearson's statistic and its degrees of freedom, with cells expected fewer than 5 times pooled."""

    expected = probabilities.double() * counts.sum()
    large = expected >= 5
    observed = torch.cat((counts[large], counts[~large].sum()[None]))
    pooled = torch.cat((expected[large], expected[~large].sum()[None]))
    if float(pooled[-1]) == 0.0:
        # No pooled cell where top_p leaves the small probabilities out, unless something was drawn there
        if float(observed[-1]) > 0:
            return float("inf"), int(large.sum())
        observed, pooled = observed[:-1], pooled[:-1]
    return float(((observed - pooled) ** 2 / pooled).sum()), int(large.sum())


@pytest.mark.parametrize(("temperature", "top_k", "top_p"), [(1.0, None, None), (0.7, 3, None), (1.2, None, 0.8)])
@pytest.mark.parametrize("rows", [None, 3000], ids=["one_batch", "continuous"])
def test_sampled_tokens_with_a_draft_follow_the_networks_distribution(
    temperature: float, top_k: int | None, top_p: float | None, rows: int | None
) -> None:
    spec = dataclasses.replace(SPEC, vocab_size=5, max_seq_len=16)
    torch.manual_seed(0)
    lm = _sharpened(build_default_lm(spec), 2.0)
    torch.manual_seed(1)
    far = _sharpened(build_default_lm(spec), 2.0)
    near = copy.deepcopy(lm)
    with torch.no_grad():
        for parameter in near.parameters():
            parameter.add_(0.2 * parameter.std() * torch.randn_like(parameter))
    prompt, new_tokens, samples = torch.tensor([[1, 3, 0, 2]]), 3, 20000
    wanted = _exact_distribution(lm, prompt, new_tokens, temperature, top_k, top_p)
    if top_p is not None:
        assert int((wanted == 0).sum()) > 10  # the nucleus leaves continuations out
    place = torch.tensor([25, 5, 1])

    for draft in (near, far):
        tokens, _ = generate(
            lm,
            prompt.expand(samples, -1).contiguous(),
            max_new_tokens=new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=torch.Generator().manual_seed(0),
            max_batch_size=rows,
            draft=draft,
            draft_tokens=2,
        )
        counts = torch.bincount((tokens * place).sum(dim=1), minlength=125).double()
        statistic, freedom = _chi_square(counts, wanted)
        # Five standard deviations above the mean of the chi-square distribution
        assert statistic < freedom + 5 * (2 * freedom) ** 0.5
        # The draft's own distribution is far from what was drawn
        drafted = _exact_distribution(draft, prompt, new_tokens, temperature, top_k, top_p)
        assert _chi_square(counts, drafted)[0] > 10 * freedom


@pytest.mark.parametrize("per_prompt", [False, True], ids=["one_generator", "generator_per_prompt"])
def test_proposals_are_kept_with_probability_p_over_q_under_another_default_dtype(per_prompt: bool) -> None:
    # The draft gives the proposed token 0.5 and the network 0.499, so it stays with probability
    # 0.998, which uniform numbers in bfloat16, at most 1 - 2**-8 below 1, would always exceed
    rows = 20000
    proposed = torch.zeros(rows, 1, dtype=torch.long)
    proposal_logits = torch.zeros(rows, 1, 2)
    logits = torch.tensor([math.log(0.499), math.log(0.501)]).expand(rows, 2, 2)
    generators = [torch.Generator().manual_seed(index) for index in range(rows)]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        sampling = _Sampling.of(1.0, None, None, generators if per_prompt else generators[0], rows)
        kept, _ = _check_proposals(proposed, proposal_logits, logits, sampling=sampling, prompts=range(rows))
    finally:
        torch.set_default_dtype(previous)
    assert abs(kept.double().mean().item() - 0.998) < 0.001


def test_sampling_with_a_draft_is_reproducible_with_a_generator() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    draft = _drafts(lm)["near"]

    def sample(seed: int) -> Tensor:
        tokens, _ = generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=1.5,
            generator=torch.Generator().manual_seed(seed),
            draft=draft,
        )
        return tokens

    assert torch.equal(sample(0), sample(0)) and not torch.equal(sample(0), sample(1))


def test_a_draft_samples_with_a_generator_per_prompt_alike_for_any_rows() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    draft = _drafts(lm)["near"]
    budgets = [8, 3, 6, 1, 8, 5]

    def generators(indices: range | list[int] = range(len(PROMPT_LENGTHS))) -> list[torch.Generator]:
        return [torch.Generator().manual_seed(50 + index) for index in indices]

    options = {"temperature": 1.5, "top_k": 30, "top_p": 0.9, "draft": draft, "draft_tokens": 3}
    expected, expected_stopped = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=budgets, generator=generators(), **options
    )
    assert (~expected_stopped).sum(dim=1).tolist() == budgets
    for rows in (4, 1):
        tokens, stopped = generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=budgets,
            generator=generators(),
            max_batch_size=rows,
            **options,
        )
        assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)
    for index, length in enumerate(PROMPT_LENGTHS):
        alone, _ = generate(
            lm,
            prompts[index : index + 1, :length],
            max_new_tokens=budgets[index],
            generator=generators([index]),
            **options,
        )
        assert torch.equal(alone[0], expected[index, : budgets[index]])
    other, _ = generate(
        lm, prompts, pad_mask=pad_mask, max_new_tokens=budgets, generator=generators(range(6, 12)), **options
    )
    assert not torch.equal(other, expected)


@pytest.mark.parametrize("rows", [None, 2], ids=["one_batch", "continuous"])
def test_a_draft_keeps_the_max_new_tokens_of_each_prompt(rows: int | None) -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    stop_token = _stop_token(lm)
    budgets = [1, 8, 2, 5, 3, 7]
    for stops in (None, stop_token):
        expected, expected_stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=budgets, stop_token=stops)
        for draft in _drafts(lm).values():
            tokens, stopped = generate(
                lm,
                prompts,
                pad_mask=pad_mask,
                max_new_tokens=budgets,
                stop_token=stops,
                max_batch_size=rows,
                draft=draft,
                draft_tokens=3,
            )
            assert torch.equal(tokens, expected) and torch.equal(stopped, expected_stopped)


def _calls(cache: KVCache, calls: list[Tensor]) -> list[Tensor]:
    with torch.no_grad():
        return [
            cache.network(
                input_ids=ids,
                pad_mask=torch.zeros_like(ids, dtype=torch.bool),
                causal_mask=make_causal_mask(int(ids.shape[1])),
            )["logits"]
            for ids in calls
        ]


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_a_truncated_cache_continues_as_if_the_dropped_tokens_never_came(paged: bool) -> None:
    lm = _lm("grouped_rotary_window")
    generator = torch.Generator().manual_seed(2)
    prompt, steps, dropped = (torch.randint(0, SPEC.vocab_size, (2, n), generator=generator) for n in (5, 2, 3))
    paging = {"block_size": 2} if paged else {}
    expected = _calls(KVCache(lm, batch_size=2, max_len=12, **paging), [prompt, steps])[1]

    cache = KVCache(lm, batch_size=2, max_len=12, **paging)
    _calls(cache, [prompt, dropped])
    free = cache.free_blocks if paged else 0
    cache.truncate(torch.tensor([5, 6]))
    # The second sequence keeps the first dropped token, so it continues from that one
    logits = _calls(cache, [steps])[0]

    torch.testing.assert_close(logits[0], expected[0])
    with_first = _calls(KVCache(lm, batch_size=2, max_len=12), [prompt, dropped[:, :1], steps])[2]
    torch.testing.assert_close(logits[1], with_first[1])
    assert cache.lengths.tolist() == [7, 8]
    if paged:
        # The blocks stay with their sequences for the positions they write again
        assert cache.free_blocks == free


def test_truncate_checks_its_lengths() -> None:
    lm = _lm("sinusoidal")
    cache = KVCache(lm, batch_size=2, max_len=12)
    _calls(cache, [torch.zeros(2, 3, dtype=torch.long)])
    with pytest.raises(ValueError, match=r"needs lengths from 0 to those the sequences hold, \[3, 3\], got \[4, 1\]"):
        cache.truncate(torch.tensor([4, 1]))
    with pytest.raises(ValueError, match=r"needs lengths as a \(2,\) tensor of integers, got a torch.float32 tensor"):
        cache.truncate(torch.tensor([1.0, 1.0]))
    with pytest.raises(ValueError, match="got list"):
        cache.truncate([1, 1])  # type: ignore[arg-type]
    rolling_lm = build_default_lm(dataclasses.replace(SPEC, sliding_window=3))
    rolling = KVCache(rolling_lm, batch_size=2, max_len=12, rolling_windows=True)
    with pytest.raises(ValueError, match="make the cache with rolling_windows=False"):
        rolling.truncate(torch.tensor([0, 0]))
    assert cache.lengths.tolist() == [3, 3]


def test_generate_checks_its_draft_arguments() -> None:
    lm = _lm("sinusoidal")
    draft = _drafts(lm)["far"]
    prompts, pad_mask = _prompts()

    def run(**options: object) -> None:
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4, **options)  # type: ignore[arg-type]

    batch = len(PROMPT_LENGTHS)
    with pytest.raises(ValueError, match="got a draft_cache without a draft network"):
        run(draft_cache=KVCache(draft, batch_size=batch, max_len=20))
    with pytest.raises(ValueError, match="needs draft as a Network, got str"):
        run(draft="small")
    with pytest.raises(ValueError, match="draft_tokens must be an integer >= 1, got 0"):
        run(draft=draft, draft_tokens=0)
    # 6 prompt positions, 4 new tokens and 4 proposals past the last one kept: 13 positions
    with pytest.raises(ValueError, match="generate needs a KVCache of at least 13 positions"):
        run(draft=draft, cache=KVCache(lm, batch_size=batch, max_len=12))
    with pytest.raises(ValueError, match="needs a draft_cache of the cache's 6 rows and 13 positions"):
        run(draft=draft, draft_cache=KVCache(draft, batch_size=batch, max_len=12))
    with pytest.raises(ValueError, match="needs a draft_cache of the cache's 2 rows and 13 positions"):
        run(draft=draft, max_batch_size=2, draft_cache=KVCache(draft, batch_size=batch, max_len=13))
    with pytest.raises(ValueError, match="got draft_statistics without a draft network"):
        run(draft_statistics=DraftStatistics())
    with pytest.raises(ValueError, match="needs draft_statistics as a DraftStatistics, got dict"):
        run(draft=draft, draft_statistics={})
    with pytest.raises(ValueError, match="got a draft_cache made from another network than draft"):
        run(draft=draft, draft_cache=KVCache(lm, batch_size=batch, max_len=13))
    # A network may draft for itself, but each needs a cache of its own
    both = KVCache(lm, batch_size=batch, max_len=13)
    with pytest.raises(ValueError, match="needs a draft_cache of its own, and got the cache as draft_cache"):
        run(draft=lm, cache=both, draft_cache=both)
    with pytest.raises(ValueError, match="only with caches without rolling buffers"):
        windowed = build_default_lm(dataclasses.replace(SPEC, sliding_window=3)).eval()
        generate(
            windowed,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=4,
            cache=KVCache(windowed, batch_size=batch, max_len=13, rolling_windows=True),
            draft=draft,
        )
    other_vocabulary = build_default_lm(dataclasses.replace(SPEC, vocab_size=41)).eval()
    with pytest.raises(ValueError, match="needs a draft with the network's vocabulary of 40 tokens, got logits of 41"):
        run(draft=other_vocabulary)
