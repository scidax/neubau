"""Generation without a cache (``use_cache=False``): each step computes every context again."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import threading
from typing import Any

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
from neubau.generation import _any_length_network
from neubau.node_types.base_node import applying_no_capacity_limits
from neubau.node_types.moe import SparseTopKMoELayerNode
from neubau.utils import make_causal_mask, walk_child_nodes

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
    # A capacity limit, which generation lifts with a cache and without one
    "mixture": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3, capacity_factor=1.0)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=SPEC, num_experts=3, top_k=2)),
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


def _prompts(lengths: Sequence[int] = PROMPT_LENGTHS) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(3)
    prompts = torch.randint(0, SPEC.vocab_size, (len(lengths), max(lengths)), generator=generator)
    pad_mask = torch.arange(prompts.shape[1])[None, :] >= torch.tensor(lengths)[:, None]
    return prompts, pad_mask


def _generators(seeds: Sequence[int] | None = None) -> list[torch.Generator]:
    seeds = range(100, 100 + len(PROMPT_LENGTHS)) if seeds is None else seeds
    return [torch.Generator().manual_seed(seed) for seed in seeds]


def _capacity_factors(lm: Network) -> list[float]:
    return [
        visit.node.capacity_factor
        for visit in walk_child_nodes(lm.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]


OPTIONS: dict[str, dict[str, Any]] = {
    "greedy": {},
    "stop_token": {"stop_token": 7},
    "per_prompt": {**SAMPLING, "generator": "per_prompt"},
    "budgets": {**SAMPLING, "generator": "per_prompt", "max_new_tokens": [1, 8, 3, 5, 2, 7, 4, 6], "max_batch_size": 3},
    "stop": {"stop": "every_third", "max_batch_size": 3},
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_without_a_cache_the_tokens_are_those_of_a_cache(layout: str, name: str) -> None:
    lm = _lm(layout)
    prompts, pad_mask = _prompts()
    factors = _capacity_factors(lm)

    def options() -> dict[str, Any]:
        result = {"max_new_tokens": MAX_NEW_TOKENS, **OPTIONS[name]}
        if result.get("generator") == "per_prompt":
            result["generator"] = _generators()
        if result.get("stop") == "every_third":
            result["stop"] = lambda index, segment: len(segment) >= 2 and segment[-1] % 3 == 0
        return result

    expected = generate(lm, prompts, pad_mask=pad_mask, return_log_probs=True, **options())
    tokens, stopped, log_probs = generate(
        lm, prompts, pad_mask=pad_mask, use_cache=False, return_log_probs=True, **options()
    )

    assert torch.equal(tokens, expected[0]) and torch.equal(stopped, expected[1])
    torch.testing.assert_close(log_probs, expected[2], atol=1e-4, rtol=1e-4)
    if name in ("budgets", "stop"):
        assert len(set((~stopped).sum(dim=1).tolist())) >= 2
    # The capacity limit comes back
    assert _capacity_factors(lm) == factors


def test_without_a_cache_a_continuation_carries_sequences_on() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()

    def run(**options: Any) -> tuple[Tensor, Tensor, Tensor]:
        turns = [0] * len(PROMPT_LENGTHS)

        def stop(index: int, segment: list[int]) -> bool:
            return len(segment) >= 1 + index % 3

        def continuation(index: int, segment: list[int]) -> list[int] | None:
            turns[index] += 1
            if turns[index] == 3:
                return None
            return [(7 * index + 3 * turns[index] + offset) % SPEC.vocab_size for offset in range(index % 3)]

        return generate(
            lm,
            prompts,
            pad_mask=pad_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            stop=stop,
            continuation=continuation,
            generator=_generators(),
            return_log_probs=True,
            **SAMPLING,
            **options,
        )

    expected = run(cache=KVCache(lm, batch_size=3, max_len=20))
    for rows in (None, 3):
        tokens, stopped, log_probs = run(use_cache=False, max_batch_size=rows)
        assert torch.equal(tokens, expected[0]) and torch.equal(stopped, expected[1])
        torch.testing.assert_close(log_probs, expected[2], atol=1e-4, rtol=1e-4, equal_nan=True)
    assert bool(expected[2].isnan().any())


def _recomputed(lm: Network, prompt: list[int], steps: int, window: int, width: int | None) -> list[int]:
    """Return the greedy tokens after ``prompt``, each from a call of ``lm`` over the last ``window`` tokens."""

    context = list(prompt)
    for _ in range(steps):
        tokens = context[-window:]
        call_width = len(tokens) if width is None else width
        input_ids = torch.tensor([tokens + [0] * (call_width - len(tokens))])
        pad_mask = torch.arange(call_width)[None, :] >= len(tokens)
        with torch.no_grad():
            logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(call_width))["logits"]
        context.append(int(logits[0, len(tokens) - 1].argmax()))
    return context[len(prompt) :]


@pytest.mark.parametrize("layout", ["sinusoidal", "grouped_rotary_window"])
def test_contexts_longer_than_the_window_keep_their_most_recent_tokens(layout: str) -> None:
    lm = _lm(layout)
    lengths = [30, 3, 24, 10]
    prompts, pad_mask = _prompts(lengths)
    new_tokens = 20
    # A cache would need more positions than the network takes
    with pytest.raises(ValueError, match="use_cache=False. decodes without a cache"):
        generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=new_tokens)

    # The network's input of fixed length, 24 positions, or a window of 9 tokens
    for window in (None, 9):
        tokens, stopped = generate(
            lm, prompts, pad_mask=pad_mask, max_new_tokens=new_tokens, use_cache=False, window=window, max_batch_size=3
        )
        assert not stopped.any()
        for row, length in enumerate(lengths):
            expected = _recomputed(lm, prompts[row, :length].tolist(), new_tokens, window or SPEC.max_seq_len, 24)
            assert tokens[row].tolist() == expected
    # Inputs of any length run as long as the longest context in a call, up to the positional encoding's 24 positions
    any_length = _any_length_network(lm)
    tokens, _ = generate(any_length, prompts, pad_mask=pad_mask, max_new_tokens=new_tokens, use_cache=False)
    for row, length in enumerate(lengths):
        expected = _recomputed(any_length, prompts[row, :length].tolist(), new_tokens, SPEC.max_seq_len, None)
        assert tokens[row].tolist() == expected


def _full_length_logits(lm: Network) -> Tensor:
    ids = torch.randint(0, SPEC.vocab_size, (3, SPEC.max_seq_len), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        outputs = lm(
            input_ids=ids,
            pad_mask=torch.zeros_like(ids, dtype=torch.bool),
            causal_mask=make_causal_mask(SPEC.max_seq_len),
        )
    return next(iter(outputs.values()))


def test_other_threads_keep_the_capacity_limit_while_generating_without_a_cache() -> None:
    lm = _lm("mixture")
    prompts, pad_mask = _prompts()
    factors = _capacity_factors(lm)
    limited = _full_length_logits(lm)
    with applying_no_capacity_limits():
        # The limit drops tokens of these inputs
        assert not torch.allclose(_full_length_logits(lm), limited)
    inside, release = threading.Event(), threading.Event()
    in_callback: list[Tensor] = []
    errors: list[BaseException] = []

    def stop(index: int, segment: list[int]) -> bool:
        """Run the network in the callback, between calls, then hold generation until the main thread has run it."""

        in_callback.append(_full_length_logits(lm))
        inside.set()
        release.wait(30)
        return True

    def run() -> None:
        """Generate without a cache, keeping any error for the main thread."""

        try:
            generate(lm, prompts[:1], pad_mask=pad_mask[:1], max_new_tokens=2, use_cache=False, stop=stop)
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert inside.wait(30)
        during = _full_length_logits(lm)
        assert _capacity_factors(lm) == factors
    finally:
        release.set()
        thread.join(30)
    assert not errors
    assert torch.equal(during, limited)
    assert torch.equal(in_callback[0], limited)
    assert torch.equal(_full_length_logits(lm), limited)


def test_the_capacity_limit_comes_back_after_an_error() -> None:
    lm = _lm("mixture")
    prompts, pad_mask = _prompts()
    factors = _capacity_factors(lm)
    assert factors and all(factor > 0 for factor in factors)
    limited = _full_length_logits(lm)

    def fail(module: torch.nn.Module, args: Any, kwargs: Any) -> None:
        """Raise in the network's call, inside the block that lifts the limits."""

        raise RuntimeError("call")

    handle = lm.register_forward_pre_hook(fail, with_kwargs=True)
    try:
        with pytest.raises(RuntimeError, match="call"):
            generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=4, use_cache=False)
    finally:
        handle.remove()
    assert _capacity_factors(lm) == factors
    assert torch.equal(_full_length_logits(lm), limited)


def test_generate_checks_its_options_without_a_cache() -> None:
    lm = _lm()
    prompts, pad_mask = _prompts()

    def run(**options: Any) -> None:
        generate(lm, prompts, pad_mask=pad_mask, **{"max_new_tokens": 4, **options})

    with pytest.raises(ValueError, match="use_cache as True or False, got 0"):
        run(use_cache=0)
    with pytest.raises(ValueError, match="takes a window only to decode without a cache"):
        run(window=8)
    with pytest.raises(ValueError, match="with neither a cache nor a draft"):
        run(use_cache=False, cache=KVCache(lm, batch_size=2, max_len=12))
    with pytest.raises(ValueError, match="with neither a cache nor a draft"):
        run(use_cache=False, draft=lm)
    with pytest.raises(ValueError, match="window must be an integer >= 1, got 0"):
        run(use_cache=False, window=0)
    with pytest.raises(ValueError, match="got window=25, more tokens than network .* takes, 24"):
        run(use_cache=False, window=25)
    # One token per prompt
    tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=1, use_cache=False)
    assert tokens.shape == stopped.shape == (len(PROMPT_LENGTHS), 1)
