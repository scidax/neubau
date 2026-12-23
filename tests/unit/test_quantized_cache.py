"""Key-value caches that keep keys and values in 8 bits, with a scale per position and head."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses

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
from neubau.generation import _quantize_vectors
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
PROMPT_LENGTHS = [6, 2, 4, 1, 5]
STEPS = 6


def _lm(layout: str) -> Network:
    torch.manual_seed(0)
    return LAYOUTS[layout]().eval()


def _prompts() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(3)
    prompts = torch.randint(0, SPEC.vocab_size, (len(PROMPT_LENGTHS), max(PROMPT_LENGTHS)), generator=generator)
    pad_mask = torch.arange(prompts.shape[1])[None, :] >= torch.tensor(PROMPT_LENGTHS)[:, None]
    return prompts, pad_mask


def _cache(lm: Network, layout: str, paged: bool, dtype: torch.dtype | None = None) -> KVCache:
    return KVCache(
        lm,
        batch_size=len(PROMPT_LENGTHS),
        max_len=max(PROMPT_LENGTHS) + STEPS,
        dtype=dtype,
        rolling_windows=layout == "rolling",
        block_size=4 if paged else None,
    )


def _logits(cache: KVCache) -> Tensor:
    """Return the logits of the prompts' tokens and of ``STEPS`` given tokens after them, one step at a time."""

    prompts, pad_mask = _prompts()
    steps = torch.randint(0, SPEC.vocab_size, (len(PROMPT_LENGTHS), STEPS), generator=torch.Generator().manual_seed(4))
    no_padding = torch.zeros(len(PROMPT_LENGTHS), 1, dtype=torch.bool)
    with torch.no_grad():
        logits = cache.network(
            input_ids=prompts, pad_mask=pad_mask, causal_mask=make_causal_mask(int(prompts.shape[1]))
        )["logits"]
        outputs = [logits[~pad_mask]]
        for step in steps.unbind(dim=1):
            logits = cache.network(input_ids=step[:, None], pad_mask=no_padding, causal_mask=make_causal_mask(1))
            outputs.append(logits["logits"][:, 0])
    return torch.cat(outputs)


def test_quantize_vectors_keeps_each_vector_within_half_a_step() -> None:
    vectors = torch.randn(3, 2, 5, 8) * torch.tensor([0.01, 1.0, 100.0])[:, None, None, None]
    vectors[0, 0, 0] = 0.0
    quantized, scale = _quantize_vectors(vectors)

    assert quantized.dtype == torch.int8
    assert tuple(scale.shape) == (3, 2, 5, 1)
    assert torch.equal(quantized.abs().amax(dim=-1)[scale[..., 0] > 0], torch.full((3 * 2 * 5 - 1,), 127))
    assert torch.equal(quantized[0, 0, 0], torch.zeros(8, dtype=torch.int8))
    assert bool(((quantized * scale - vectors).abs() <= scale / 2 * (1 + 1e-5)).all())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_vectors_keeps_the_half_step_of_a_scale_kept_in_a_half_precision_dtype(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    # Magnitudes from 1e-7, where float16 scales are subnormal, to 400.
    vectors = (torch.randn(4000, 64) * torch.logspace(-7, 2, 4000)[:, None]).to(dtype=dtype).float()
    quantized, scale = _quantize_vectors(vectors, dtype)

    assert scale.dtype == dtype and bool((quantized.abs() <= 127).all())
    steps = (quantized.float() * scale.float() - vectors).abs() / scale.float().clamp(min=1e-30)
    assert float(steps.max()) <= 0.5 + 1e-6


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compiled_code_quantizes_vectors_as_eager_code_does(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    vectors = (torch.randn(4000, 64) * torch.logspace(-7, 2, 4000)[:, None]).to(dtype=dtype).float()

    # Inductor leaves out the rounding of an intermediate cast unless told to emulate it
    compiled = torch.compile(_quantize_vectors, backend="inductor", dynamic=False, fullgraph=True)

    eager_quantized, eager_scale = _quantize_vectors(vectors, dtype)
    quantized, scale = compiled(vectors, dtype)
    assert torch.equal(quantized, eager_quantized) and torch.equal(scale, eager_scale)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_8_bit_cache_gives_the_float_logits_within_a_tolerance(layout: str, paged: bool) -> None:
    lm = _lm(layout)
    cache = _cache(lm, layout, paged, dtype=torch.int8)
    expected = _logits(_cache(lm, layout, paged))
    logits = _logits(cache)

    assert cache.quantized
    assert {buffer.dtype for buffer in (*cache._keys, *cache._values)} == {torch.int8}
    # Keys and values within half a step of 1/127 of their largest magnitude move the logits by
    # about a thousandth of their range
    error = float((logits - expected).abs().max() / expected.abs().max())
    assert 0.0 < error < 1e-2
    assert torch.equal(logits.argmax(dim=-1), expected.argmax(dim=-1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_8_bit_cache_takes_a_byte_per_key_and_value_and_a_scale_per_vector(dtype: torch.dtype, paged: bool) -> None:
    spec = dataclasses.replace(SPEC, d_model=64, d_ff=64)
    lm = build_default_lm(spec).to(dtype=dtype).eval()
    options = {"batch_size": 3, "max_len": 20, "block_size": 4 if paged else None}
    full = KVCache(lm, **options)
    quantized = KVCache(lm, dtype=torch.int8, **options)

    head_dim, element = 64 // 4, torch.empty((), dtype=dtype).element_size()
    # Each vector of head_dim keys or values takes head_dim bytes and one scale in the weights' dtype
    assert quantized.nbytes * head_dim * element == full.nbytes * (head_dim + element)
    assert full.nbytes == 2 * spec.num_encoder_layers * full._keys[0].numel() * element
    assert "dtype=torch.int8" in repr(quantized)
    assert "dtype" not in repr(full)


def test_8_bit_caches_batch_continuously_and_decode_with_a_draft() -> None:
    lm = _lm("sinusoidal")
    prompts, pad_mask = _prompts()
    max_len = max(PROMPT_LENGTHS) + STEPS + 2
    one_batch = KVCache(lm, batch_size=len(PROMPT_LENGTHS), max_len=max_len, dtype=torch.int8)
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=STEPS, cache=one_batch)

    two_rows = KVCache(lm, batch_size=2, max_len=max_len, dtype=torch.int8, block_size=2, num_blocks=12)
    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=STEPS, cache=two_rows)
    assert torch.equal(tokens, expected)

    torch.manual_seed(1)
    draft = build_default_lm(dataclasses.replace(SPEC, num_encoder_layers=1)).eval()
    draft_cache = KVCache(draft, batch_size=len(PROMPT_LENGTHS), max_len=max_len, dtype=torch.int8)
    tokens, _ = generate(
        lm,
        prompts,
        pad_mask=pad_mask,
        max_new_tokens=STEPS,
        cache=one_batch,
        draft=draft,
        draft_tokens=3,
        draft_cache=draft_cache,
    )
    assert torch.equal(tokens, expected)


def _counting_backend(graphs: list[str]) -> Callable[..., object]:
    def backend(graph: torch.fx.GraphModule, example_inputs: list[Tensor]) -> Callable[..., object]:
        graphs.append("step")
        return graph.forward

    return backend


@pytest.mark.parametrize("paged", [False, True], ids=["unpaged", "paged"])
def test_compiled_8_bit_steps_give_the_eager_logits(paged: bool) -> None:
    lm = _lm("grouped_rotary_window")
    expected = _logits(_cache(lm, "grouped_rotary_window", paged, dtype=torch.int8))
    graphs: list[str] = []
    torch._dynamo.reset()
    cache = _cache(lm, "grouped_rotary_window", paged, dtype=torch.int8)
    cache.compile(backend=_counting_backend(graphs), fullgraph=True)

    logits = _logits(cache)
    torch._dynamo.reset()

    assert graphs == ["step"]
    assert torch.allclose(logits, expected, atol=1e-6, rtol=1e-5)


def test_cache_dtype_is_floating_or_8_bit() -> None:
    lm = _lm("sinusoidal")
    with pytest.raises(ValueError, match="dtype must be a floating dtype, or torch.int8 .* got torch.int16"):
        KVCache(lm, batch_size=1, max_len=4, dtype=torch.int16)
    with pytest.raises(ValueError, match="got torch.uint8"):
        KVCache(lm, batch_size=1, max_len=4, dtype=torch.uint8)
    assert not KVCache(lm, batch_size=1, max_len=4, dtype=torch.float16).quantized
