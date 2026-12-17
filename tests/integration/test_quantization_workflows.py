"""Quantised language models: their logits, cached and compiled generation, and saving and loading."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from neubau import KVCache, Network, QuantizedLinear, generate, load_network, quantize, save_network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_default_multi_token_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.persistence.nodes import compute_node_state_id
from neubau.utils import make_causal_mask

VOCAB = 40
SPEC = ModelFactorySpec(vocab_size=VOCAB, d_model=16, num_heads=4, d_ff=32, max_seq_len=12, num_encoder_layers=2)
# Llama's and Qwen3's options: rotary positions, grouped-query attention, QK-norm, RMS norms,
# a gated feed-forward layer without biases and an untied output head
LLAMA_SPEC = replace(
    SPEC,
    norm_first=True,
    positional_encoding="rotary",
    num_kv_heads=2,
    qk_norm=True,
    norm="rms",
    activation="silu",
    gated_ffn=True,
    ffn_bias=False,
    attention_bias=False,
    tie_embeddings=False,
)
# GPT-2's layout attends on the path for right-padded batches. Mixtures without a capacity limit
# compute the same for a sequence at once and token by token.
LAYOUTS: dict[str, Callable[[], Network]] = {
    "gpt2": lambda: build_default_lm(
        replace(SPEC, norm_first=True, positional_encoding="learned", padding_side="right")
    ),
    "llama": lambda: build_default_lm(LLAMA_SPEC),
    "moe": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=4, capacity_factor=0.0)),
    "population": lambda: build_population_lm(
        PopulationFactorySpec(base=SPEC, num_experts=4, top_k=2, capacity_factor=0.0)
    ),
}
SCHEMES: dict[str, dict[str, Any]] = {"int8": {"bits": 8}, "int4": {"bits": 4, "group_size": 8}}


def _lm(layout: str, dtype: torch.dtype = torch.float32) -> Network:
    torch.manual_seed(0)
    return LAYOUTS[layout]().to(dtype=dtype).eval()


def _quantized(layout: str, scheme: str, dtype: torch.dtype = torch.float32) -> Network:
    return quantize(_lm(layout, dtype), tied_heads=True, **SCHEMES[scheme])


def _logits(lm: Network, input_ids: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Logits of right-padded sequences, padded further to the network's length for the call."""

    batch_size, length = input_ids.shape
    padded_ids = torch.zeros(batch_size, SPEC.max_seq_len, dtype=torch.long)
    padded_ids[:, :length] = input_ids
    padded_mask = torch.ones(batch_size, SPEC.max_seq_len, dtype=torch.bool)
    padded_mask[:, :length] = False if pad_mask is None else pad_mask
    with torch.no_grad():
        output = lm(input_ids=padded_ids, pad_mask=padded_mask, causal_mask=make_causal_mask(SPEC.max_seq_len))
    return output["logits"][:, :length]


def _greedy_tokens(lm: Network, prompts: torch.Tensor, count: int) -> torch.Tensor:
    """The most likely next tokens, each from the logits of the whole sequence so far, without a cache."""

    sequences = prompts
    for _ in range(count):
        next_tokens = _logits(lm, sequences)[:, -1].argmax(dim=-1, keepdim=True)
        sequences = torch.cat((sequences, next_tokens), dim=1)
    return sequences[:, prompts.shape[1] :]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("scheme", "error_bound", "agreement_bound"), [("int8", 0.03, 0.95), ("int4", 0.1, 0.75)])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_quantised_language_models_compute_close_to_their_float_models(
    layout: str, scheme: str, error_bound: float, agreement_bound: float, dtype: torch.dtype
) -> None:
    lm = _lm(layout, dtype)
    input_ids = torch.randint(0, VOCAB, (8, SPEC.max_seq_len), generator=torch.Generator().manual_seed(1))
    expected = _logits(lm, input_ids).float()

    quantized = quantize(lm, tied_heads=True, copy=True, **SCHEMES[scheme])
    logits = _logits(quantized, input_ids)
    assert logits.dtype == dtype
    error = ((logits.float() - expected).norm() / expected.norm()).item()
    agreement = (logits.argmax(dim=-1) == expected.argmax(dim=-1)).float().mean().item()
    assert error < error_bound and agreement >= agreement_bound


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_quantised_language_models_generate_with_a_cache_what_their_forward_pass_gives(
    layout: str, scheme: str
) -> None:
    lm = _quantized(layout, scheme)
    prompts = torch.randint(0, VOCAB, (3, 4), generator=torch.Generator().manual_seed(1))

    tokens, _ = generate(lm, prompts, max_new_tokens=6)
    assert torch.equal(tokens, _greedy_tokens(lm, prompts, 6))
    # The cached logits of every position are those of the whole sequence
    sequences = torch.cat((prompts, tokens), dim=1)
    cache = KVCache(lm, batch_size=3, max_len=SPEC.max_seq_len)
    with torch.no_grad():
        prompt_logits = cache.network(
            input_ids=prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), causal_mask=make_causal_mask(4)
        )["logits"]
        step_logits = [
            cache.network(
                input_ids=sequences[:, [position]],
                pad_mask=torch.zeros(3, 1, dtype=torch.bool),
                causal_mask=make_causal_mask(1),
            )["logits"]
            for position in range(4, sequences.shape[1])
        ]
    torch.testing.assert_close(torch.cat((prompt_logits, *step_logits), dim=1), _logits(lm, sequences))


@pytest.mark.parametrize(
    ("layout", "scheme"), [("gpt2", "int8"), ("llama", "int4"), ("moe", "int4"), ("population", "int8")]
)
def test_quantised_language_models_generate_with_a_compiled_cache(layout: str, scheme: str) -> None:
    lm = _quantized(layout, scheme)
    prompts = torch.randint(0, VOCAB, (2, 5), generator=torch.Generator().manual_seed(1))
    pad_mask = torch.tensor([[False] * 5, [False, False, True, True, True]])
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6)

    cache = KVCache(lm, batch_size=2, max_len=SPEC.max_seq_len)
    torch._dynamo.reset()
    cache.compile(backend="aot_eager", fullgraph=True)
    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6, cache=cache)
    assert torch.equal(tokens, expected)
    with torch.compiler.set_stance("fail_on_recompile"):
        tokens, _ = generate(lm, prompts[:, :3], pad_mask=pad_mask[:, :3], max_new_tokens=8, cache=cache)
    assert torch.equal(tokens, generate(lm, prompts[:, :3], pad_mask=pad_mask[:, :3], max_new_tokens=8)[0])


@pytest.mark.parametrize(("layout", "scheme"), [("gpt2", "int8"), ("llama", "int4")])
def test_quantised_language_models_compile_to_one_graph(layout: str, scheme: str) -> None:
    lm = _quantized(layout, scheme)
    input_ids = torch.randint(0, VOCAB, (2, SPEC.max_seq_len), generator=torch.Generator().manual_seed(1))
    pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    pad_mask[1, -4:] = True
    causal_mask = make_causal_mask(SPEC.max_seq_len)

    torch._dynamo.reset()
    # fullgraph=True raises on any graph break
    compiled = torch.compile(lm, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        logits = compiled(input_ids=input_ids, pad_mask=pad_mask, causal_mask=causal_mask)["logits"]
    torch.testing.assert_close(logits, _logits(lm, input_ids, pad_mask))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_quantised_language_models_load_as_they_were_saved(
    layout: str, scheme: str, dtype: torch.dtype, tmp_path: Path
) -> None:
    lm = _quantized(layout, scheme, dtype)
    input_ids = torch.randint(0, VOCAB, (2, SPEC.max_seq_len), generator=torch.Generator().manual_seed(1))
    state_ids = {key: compute_node_state_id(node) for key, node in lm.nodes.items()}

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(loaded, input_ids), _logits(lm, input_ids))
    assert {key: compute_node_state_id(node) for key, node in loaded.nodes.items()} == state_ids
    assert loaded.state_id == lm.state_id
    layers = [module for module in loaded.modules() if isinstance(module, QuantizedLinear)]
    assert len(layers) == len([module for module in lm.modules() if isinstance(module, QuantizedLinear)])
    assert all(layer.scales.dtype == dtype for layer in layers)
    assert not [module for module in loaded.modules() if type(module) is torch.nn.Linear and module.out_features > 4]
    tokens, _ = generate(loaded, input_ids[:, :4], max_new_tokens=4)
    assert torch.equal(tokens, generate(lm, input_ids[:, :4], max_new_tokens=4)[0])


def test_quantisation_changes_the_state_ids_of_the_quantised_nodes_only(tmp_path: Path) -> None:
    lm = _lm("gpt2")
    state_ids = {key: compute_node_state_id(node) for key, node in lm.nodes.items()}
    save_network(lm, parts_dir=tmp_path)

    quantize(lm, nodes="text_encoder_1", bits=4, group_size=8)
    changed = {key for key, node in lm.nodes.items() if compute_node_state_id(node) != state_ids[key]}
    assert changed == {"text_encoder_1"}
    # The same weights quantised in the same way have the same state ID
    again = quantize(_lm("gpt2"), nodes="text_encoder_1", bits=4, group_size=8)
    assert compute_node_state_id(again.nodes["text_encoder_1"]) == compute_node_state_id(lm.nodes["text_encoder_1"])
    assert compute_node_state_id(quantize(_lm("gpt2"), nodes="text_encoder_1").nodes["text_encoder_1"]) not in {
        state_ids["text_encoder_1"],
        compute_node_state_id(lm.nodes["text_encoder_1"]),
    }
    # A saved float network loads as it was saved
    loaded = load_network(lm.object_id, parts_dir=tmp_path)
    assert not [module for module in loaded.modules() if isinstance(module, QuantizedLinear)]


def test_quantised_multi_token_language_models_load_as_they_were_saved(tmp_path: Path) -> None:
    torch.manual_seed(0)
    lm = build_default_multi_token_lm(SPEC).eval()
    input_ids = torch.randint(0, VOCAB, (2, SPEC.max_seq_len), generator=torch.Generator().manual_seed(1))
    inputs = {
        "input_ids": input_ids,
        "pad_mask": torch.zeros_like(input_ids, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    with torch.no_grad():
        expected = lm(**inputs)

    quantize(lm, bits=4, group_size=8)
    # The adapter of the second head is quantised; the first head and the second's projection are tied
    adapters = [
        module
        for key, node in lm.nodes.items()
        if key.startswith("mtp_head") and node.model is not None
        for module in node.model.modules()
        if isinstance(module, QuantizedLinear)
    ]
    assert len(adapters) == 2
    with torch.no_grad():
        outputs = lm(**inputs)
    for name, logits in outputs.items():
        assert ((logits - expected[name]).norm() / expected[name].norm()).item() < 0.1

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    with torch.no_grad():
        reloaded = loaded(**inputs)
    assert all(torch.equal(reloaded[name], outputs[name]) for name in outputs)
