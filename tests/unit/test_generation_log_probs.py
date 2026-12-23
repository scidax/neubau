"""The log-probability of each new token that ``generate`` returns with ``return_log_probs=True``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import copy
import dataclasses
import math
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

from neubau import DraftStatistics, KVCache, Network, generate
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_default_lm, build_moe_lm
from neubau.node_types.moe import SparseTopKMoELayerNode
from neubau.utils import make_causal_mask, walk_child_nodes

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
    "mixture": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3)),
}
PROMPT_LENGTHS = [6, 2, 4, 1, 5, 3, 6, 2]
MAX_NEW_TOKENS = 8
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


@contextlib.contextmanager
def _without_capacity_limit(network: Network) -> Iterator[None]:
    """Run the mixtures of ``network`` without a capacity limit, as a cache does."""

    layers = [
        visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]
    factors = [layer.capacity_factor for layer in layers]
    for layer in layers:
        layer.capacity_factor = 0.0
    try:
        yield
    finally:
        for layer, factor in zip(layers, factors, strict=True):
            layer.capacity_factor = factor


def _expected_log_probs(
    lm: Network, contexts: list[list[int]], starts: list[int], tokens: Tensor, stopped: Tensor, temperature: float
) -> Tensor:
    """Return the log-probability of each new token from one pass of ``lm`` over its whole context.

    ``contexts[i]`` is the prompt of sequence ``i`` followed by all its new tokens, and
    ``starts[i]`` the prompt's length; 0 where ``stopped`` is True.
    """

    width = SPEC.max_seq_len
    input_ids = torch.zeros((len(contexts), width), dtype=torch.long)
    pad_mask = torch.ones((len(contexts), width), dtype=torch.bool)
    for row, context in enumerate(contexts):
        input_ids[row, : len(context)] = torch.tensor(context)
        pad_mask[row, : len(context)] = False
    with torch.no_grad(), _without_capacity_limit(lm):
        logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(width))["logits"]
    scores = torch.log_softmax(logits.float() / (temperature or 1.0), dim=-1)
    expected = torch.zeros(tokens.shape)
    for row, start in enumerate(starts):
        for step in range(int((~stopped[row]).sum())):
            expected[row, step] = scores[row, start + step - 1, int(tokens[row, step])]
    return expected


def _contexts(prompts: Tensor, tokens: Tensor, stopped: Tensor) -> list[list[int]]:
    return [
        prompts[row, :length].tolist() + tokens[row, : int((~stopped[row]).sum())].tolist()
        for row, length in enumerate(PROMPT_LENGTHS)
    ]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"stop_token": 7},
        {"max_batch_size": 3},
        {"temperature": 1.5, "top_k": 20, "generator": "one"},
        {**SAMPLING, "generator": "per_prompt"},
        {**SAMPLING, "generator": "per_prompt", "max_new_tokens": [1, 8, 3, 5, 2, 7, 4, 6], "max_batch_size": 3},
        {"cache": "paged"},
    ],
    ids=["greedy", "stop_token", "continuous", "sampled", "per_prompt", "budgets", "paged"],
)
def test_log_probs_are_those_of_the_whole_context_at_each_new_token(layout: str, options: dict[str, Any]) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    options = {"max_new_tokens": MAX_NEW_TOKENS, **options}
    if options.get("generator") == "one":
        options["generator"] = torch.Generator().manual_seed(0)
    elif options.get("generator") == "per_prompt":
        options["generator"] = _generators()
    if options.get("cache") == "paged":
        # Blocks for a few sequences at a time, which holds prompts back
        options["cache"] = KVCache(
            lm, batch_size=4, max_len=max(PROMPT_LENGTHS) + MAX_NEW_TOKENS, block_size=2, num_blocks=20
        )
    generated = dict(options)
    if isinstance(options.get("generator"), torch.Generator):
        generated["generator"] = torch.Generator().manual_seed(0)
    elif isinstance(options.get("generator"), list):
        generated["generator"] = _generators()

    tokens, stopped, log_probs = generate(lm, prompts, pad_mask=pad_mask, return_log_probs=True, **options)

    # The same tokens as without log-probabilities
    plain_tokens, plain_stopped = generate(lm, prompts, pad_mask=pad_mask, **generated)
    assert torch.equal(tokens, plain_tokens) and torch.equal(stopped, plain_stopped)
    assert log_probs.dtype == torch.float32 and log_probs.shape == tokens.shape
    expected = _expected_log_probs(
        lm, _contexts(prompts, tokens, stopped), PROMPT_LENGTHS, tokens, stopped, options.get("temperature", 0.0)
    )
    torch.testing.assert_close(log_probs, expected, atol=1e-4, rtol=1e-4)
    assert bool((log_probs[stopped] == 0).all()) and bool((log_probs[~stopped] < 0).all())


@pytest.mark.parametrize("sampled", [False, True], ids=["greedy", "sampled"])
@pytest.mark.parametrize("rows", [None, 3], ids=["one_batch", "continuous"])
def test_log_probs_with_a_draft_are_the_networks(sampled: bool, rows: int | None) -> None:
    lm = _lm()
    draft = copy.deepcopy(lm)
    torch.manual_seed(5)
    with torch.no_grad():
        for parameter in draft.parameters():
            parameter.add_(0.05 * parameter.std() * torch.randn_like(parameter))
    prompts, pad_mask = _prompts()
    options: dict[str, Any] = {"max_new_tokens": MAX_NEW_TOKENS, "max_batch_size": rows, "stop_token": 7}
    if sampled:
        options.update(SAMPLING, generator=_generators())
    statistics = DraftStatistics()

    tokens, stopped, log_probs = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        draft=draft,
        draft_tokens=3,
        draft_statistics=statistics,
        return_log_probs=True,
        **options,
    )

    # The draft's proposals were kept and dropped alike
    assert 0.0 < statistics.acceptance_rate < 1.0
    expected = _expected_log_probs(
        lm,
        _contexts(prompts, tokens, stopped),
        PROMPT_LENGTHS,
        tokens,
        stopped,
        SAMPLING["temperature"] if sampled else 0.0,
    )
    torch.testing.assert_close(log_probs, expected, atol=1e-4, rtol=1e-4)
    assert bool((log_probs[stopped] == 0).all())


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_tokens_fed_by_a_continuation_have_no_log_probability(paged: bool) -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    fed = {index: [(5 * index + offset) % SPEC.vocab_size for offset in range(1 + index % 3)] for index in range(8)}
    turns = [0] * len(PROMPT_LENGTHS)

    def stop(index: int, segment: list[int]) -> bool:
        return len(segment) >= 2 + index % 2

    def continuation(index: int, segment: list[int]) -> list[int] | None:
        turns[index] += 1
        return fed[index] if turns[index] == 1 else None

    # 3 rows; blocks of 2 positions, of which 9 hold fewer than three of the longest sequences, so
    # that some are preempted, after the tokens fed to them too, and start again with all of them
    cache = KVCache(lm, batch_size=3, max_len=20, **({"block_size": 2, "num_blocks": 9} if paged else {}))
    taken_in: list[int] = []
    call = type(cache.network).__call__

    def counting(network: Network, **inputs: Tensor) -> object:
        taken_in.append(int((~inputs["pad_mask"]).sum()))
        return call(network, **inputs)

    with mock.patch.object(type(cache.network), "__call__", counting):
        tokens, stopped, log_probs = generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            stop=stop,
            continuation=continuation,
            cache=cache,
            return_log_probs=True,
            **SAMPLING,
            generator=_generators(),
        )
    # Every token went through the network once, but each sequence's last, unless preempted
    once = sum(PROMPT_LENGTHS) + int((~stopped).sum()) - len(PROMPT_LENGTHS)
    assert sum(taken_in) > once if paged else sum(taken_in) == once

    for index in range(len(PROMPT_LENGTHS)):
        turn = 2 + index % 2
        count = int((~stopped[index]).sum())
        assert count == 2 * turn + len(fed[index])
        assert tokens[index, turn : turn + len(fed[index])].tolist() == fed[index]
        is_fed = torch.zeros(count, dtype=torch.bool)
        is_fed[turn : turn + len(fed[index])] = True
        assert bool(log_probs[index, :count][is_fed].isnan().all())
        assert bool((log_probs[index, :count][~is_fed] < 0).all())
    expected = _expected_log_probs(
        lm, _contexts(prompts, tokens, stopped), PROMPT_LENGTHS, tokens, stopped, SAMPLING["temperature"]
    )
    generated = ~log_probs.isnan()
    torch.testing.assert_close(log_probs[generated], expected[generated], atol=1e-4, rtol=1e-4)


def test_generate_returns_log_probs_only_when_asked() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()
    assert len(generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=2)) == 2
    tokens, stopped, log_probs = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=0, return_log_probs=True)
    assert tokens.shape == stopped.shape == log_probs.shape == (len(PROMPT_LENGTHS), 0)
    assert log_probs.dtype == torch.float32
    with pytest.raises(ValueError, match="return_log_probs as True or False, got 1"):
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=2, return_log_probs=1)  # type: ignore[call-overload]
    # A greedy token is the most likely, with the largest log-probability
    _, _, log_probs = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=3, return_log_probs=True)
    assert bool((log_probs <= 0).all()) and not math.isnan(float(log_probs.sum()))


@pytest.mark.parametrize(
    "options",
    [
        {"max_new_tokens": 3},
        {"max_new_tokens": [3, 2]},
        {"max_new_tokens": 0},
        {"max_new_tokens": 3, "draft": "draft"},
    ],
    ids=["one-batch", "continuous", "none", "draft"],
)
def test_log_probs_are_float32_under_another_default_dtype(options: dict[str, Any]) -> None:
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        spec = ModelFactorySpec(vocab_size=20, d_model=16, num_heads=4, d_ff=32, max_seq_len=16)
        lm = build_default_lm(spec).eval()
        if options.get("draft") == "draft":
            options = {**options, "draft": build_default_lm(spec).eval()}
        prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])

        _, _, log_probs = generate(lm, prompts, return_log_probs=True, **options)
    finally:
        torch.set_default_dtype(previous)

    assert log_probs.dtype == torch.float32
