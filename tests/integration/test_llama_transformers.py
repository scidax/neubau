"""Llama, Mistral, Qwen2, Qwen3 and Phi-3 from Hugging Face Transformers, loaded into NEUBAU's layers."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

from neubau import KVCache, Network, generate
from neubau.factories import (
    build_llama_lm,
    build_mistral_lm,
    build_phi3_lm,
    build_qwen2_lm,
    build_qwen3_lm,
    llama_state_dict,
    phi3_state_dict,
)
from neubau.node_types import CausalEncoderLayer, GroupedQueryAttention
from neubau.utils import make_causal_mask

# Hugging Face Transformers is no dependency of NEUBAU; CI installs it in a job of its own
transformers = pytest.importorskip("transformers")

# Small models built from configs with random weights (no download): 4 query heads share 2 key
# and value heads in Llama and 1 in Qwen3, whose heads are wider than hidden_size / heads
LLAMA: dict[str, Any] = {
    "vocab_size": 101,
    "hidden_size": 32,
    "intermediate_size": 56,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 32,
    "rms_norm_eps": 1e-6,
}
QWEN3: dict[str, Any] = {**LLAMA, "num_key_value_heads": 1, "head_dim": 16}
# Llama 3.1's scaling, with the context it was trained on shortened so that the heads'
# frequencies fall into all three of its ranges
LLAMA3_SCALING = {
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,
}
# Phi3Config's padding token, 32000, would lie past the small vocabulary
PHI3_TOKENS = {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
MODELS: dict[str, dict[str, Any]] = {
    "llama": {"config": LLAMA, "rope_theta": 500000.0},
    "llama_tied_with_biases": {
        "config": {**LLAMA, "tie_word_embeddings": True, "attention_bias": True, "mlp_bias": True},
        "rope_theta": 10000.0,
    },
    "llama31": {"config": LLAMA, "rope_theta": 10000.0, "rope_type": "llama3", "scaling": LLAMA3_SCALING},
    "llama_linear": {"config": LLAMA, "rope_theta": 10000.0, "rope_type": "linear", "scaling": {"factor": 4.0}},
    "qwen2": {"config": {**LLAMA, "tie_word_embeddings": True}, "rope_theta": 1000000.0},
    "qwen3": {"config": {**QWEN3, "tie_word_embeddings": True}, "rope_theta": 1000000.0},
    # Windows shorter than the sequences, in every layer, from max_window_layers on, and as layer_types say
    "mistral": {"config": {**LLAMA, "sliding_window": 4}, "rope_theta": 10000.0},
    "qwen2_windowed": {
        "config": {**LLAMA, "use_sliding_window": True, "sliding_window": 4, "max_window_layers": 1},
        "rope_theta": 1000000.0,
    },
    # YaRN with Transformers' defaults, and with its other values set
    "llama_yarn": {
        "config": LLAMA,
        "rope_theta": 10000.0,
        "rope_type": "yarn",
        "scaling": {"factor": 4.0, "original_max_position_embeddings": 8},
    },
    "qwen3_yarn": {
        "config": {**QWEN3, "tie_word_embeddings": True},
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
        "scaling": {
            "factor": 4.0,
            "original_max_position_embeddings": 8,
            "beta_fast": 16.0,
            "beta_slow": 2.0,
            "mscale": 0.5,
            "mscale_all_dim": 1.0,
            "truncate": False,
        },
    },
    # Scalings that choose their frequencies by the largest position of a call, here past the
    # original context of 6 positions; NEUBAU's model takes longer inputs with max_seq_len
    "llama_dynamic": {
        "config": {**LLAMA, "max_position_embeddings": 6},
        "rope_theta": 10000.0,
        "rope_type": "dynamic",
        "scaling": {"factor": 2.0},
        "neubau": {"max_seq_len": 32},
    },
    "llama_longrope": {
        "config": LLAMA,
        "rope_theta": 10000.0,
        "rope_type": "longrope",
        "scaling": {
            "short_factor": [1.0, 1.2, 1.5, 2.0],
            "long_factor": [1.5, 3.0, 6.0, 12.0],
            "original_max_position_embeddings": 6,
        },
    },
    "qwen3_windowed": {
        "config": {
            **QWEN3,
            "use_sliding_window": True,
            "sliding_window": 3,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        "rope_theta": 1000000.0,
    },
    # Phi-3 fuses its projections under names of its own; Phi-4-mini turns three quarters of each
    # head and ties its head; LongRoPE here with Phi-3's original context beside the rotary
    # parameters, and half of each head turned
    "phi3": {"config": LLAMA, "rope_theta": 10000.0, "transformers": PHI3_TOKENS},
    "phi4_mini": {
        "config": {**LLAMA, "tie_word_embeddings": True},
        "rope_theta": 10000.0,
        "rope_type": "default",
        "scaling": {"partial_rotary_factor": 0.75},
        "transformers": PHI3_TOKENS,
    },
    "phi3_longrope": {
        "config": {**LLAMA, "original_max_position_embeddings": 6},
        "rope_theta": 10000.0,
        "rope_type": "longrope",
        "scaling": {"partial_rotary_factor": 0.5, "short_factor": [1.0, 1.5], "long_factor": [2.0, 6.0]},
        "transformers": PHI3_TOKENS,
    },
    "phi3_windowed": {"config": {**LLAMA, "sliding_window": 4}, "rope_theta": 10000.0, "transformers": PHI3_TOKENS},
}
# Transformers' configuration and model classes, and NEUBAU's builder and export, of each family;
# Phi-4-mini is a Phi3ForCausalLM
FAMILIES: dict[str, tuple[str, str, Any, Any]] = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", build_llama_lm, llama_state_dict),
    "mistral": ("MistralConfig", "MistralForCausalLM", build_mistral_lm, llama_state_dict),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", build_qwen2_lm, llama_state_dict),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", build_qwen3_lm, llama_state_dict),
    "phi3": ("Phi3Config", "Phi3ForCausalLM", build_phi3_lm, phi3_state_dict),
    "phi4": ("Phi3Config", "Phi3ForCausalLM", build_phi3_lm, phi3_state_dict),
}
# The models whose frequencies change with the largest position of a call
CALL_DEPENDENT = ["llama_dynamic", "llama_longrope", "phi3_longrope"]
# Phi3ForCausalLM.generate computes the whole sequence again once it outgrows LongRoPE's original
# context, where NEUBAU's cache keeps the keys of the earlier calls
RECOMPUTED_IN_GENERATE = ["phi3_longrope"]
SEQ_LEN = 10


def _family(name: str) -> tuple[str, str, Any, Any]:
    return FAMILIES[name.split("_")[0].removesuffix("31")]


def _rope_parameters(name: str) -> dict[str, Any]:
    model = MODELS[name]
    return {
        "rope_type": model.get("rope_type", "default"),
        "rope_theta": model["rope_theta"],
        **model.get("scaling", {}),
    }


def _transformers_model(name: str, attn_implementation: str = "eager") -> Any:
    """A randomly initialised model of Transformers' family of ``name``, with random norms and biases."""

    torch.manual_seed(0)
    config_name, model_name, _, _ = _family(name)
    model = MODELS[name]
    config = getattr(transformers, config_name)(
        **model["config"], **model.get("transformers", {}), rope_parameters=_rope_parameters(name)
    )
    config._attn_implementation = attn_implementation
    reference = getattr(transformers, model_name)(config)
    # Transformers starts norms at 1 and biases at 0, which would hide a misplaced one
    with torch.no_grad():
        for parameter_name, parameter in reference.named_parameters():
            if "norm" in parameter_name:
                parameter.uniform_(0.5, 1.5)
            elif parameter_name.endswith(".bias"):
                parameter.normal_(std=0.1)
    return reference.eval()


def _neubau_model(name: str, state_dict: dict[str, torch.Tensor] | None) -> Network:
    model = MODELS[name]
    build = _family(name)[2]
    options = {**model["config"], **model.get("neubau", {})}
    if "rope_type" in model:
        return build(state_dict, **options, rope_parameters=_rope_parameters(name)).eval()
    return build(state_dict, **options, rope_theta=model["rope_theta"]).eval()


def _attention_mask(padding: str) -> torch.Tensor:
    """Transformers' attention mask (1 at tokens) for three sequences of ``SEQ_LEN``."""

    mask = torch.ones(3, SEQ_LEN, dtype=torch.long)
    if padding == "right":
        mask[1, 7:] = 0
        mask[2, 3:] = 0
    elif padding == "left":
        mask[1, :3] = 0
        mask[2, :7] = 0
    return mask


def _logits(network: Network, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """NEUBAU's logits for Transformers' inputs: the pad mask is True where the attention mask is 0."""

    causal_mask = make_causal_mask(input_ids.shape[1])
    with torch.no_grad():
        return network(input_ids=input_ids, pad_mask=attention_mask == 0, causal_mask=causal_mask)["logits"]


@pytest.mark.parametrize("padding", ["none", "right", "left"])
@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("name", list(MODELS))
def test_models_loaded_from_transformers_give_their_logits(name: str, attn_implementation: str, padding: str) -> None:
    reference = _transformers_model(name, attn_implementation)
    lm = _neubau_model(name, reference.state_dict())

    input_ids = torch.randint(0, LLAMA["vocab_size"], (3, SEQ_LEN))
    attention_mask = _attention_mask(padding)
    # Transformers counts positions from the start of the input, as NEUBAU does
    position_ids = torch.arange(SEQ_LEN).expand(3, -1)
    with torch.no_grad():
        expected = reference(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits
    logits = _logits(lm, input_ids, attention_mask)
    # Only token positions are compared: each library gives padded positions values of its own
    tokens = attention_mask.bool()
    assert logits.shape == expected.shape
    torch.testing.assert_close(logits[tokens], expected[tokens], atol=1e-5, rtol=1e-5)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rms_norms_round_as_transformers_in_lower_precision(dtype: torch.dtype) -> None:
    reference = _transformers_model("qwen3")
    lm = _neubau_model("qwen3", reference.state_dict()).to(dtype)
    reference = reference.to(dtype)
    layer, reference_layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"]), reference.model.layers[0]
    attention = cast(GroupedQueryAttention, layer.self_attn)
    hidden = (torch.randn(3, SEQ_LEN, QWEN3["hidden_size"]) * 3).to(dtype)
    heads = (torch.randn(3, SEQ_LEN, QWEN3["num_attention_heads"], QWEN3["head_dim"]) * 3).to(dtype)

    # The layers' norms, QK-norm and the final norm
    with torch.no_grad():
        assert torch.equal(layer.norm1(hidden), reference_layer.input_layernorm(hidden))
        assert torch.equal(cast(torch.nn.Module, attention.q_norm)(heads), reference_layer.self_attn.q_norm(heads))
        assert torch.equal(lm.nodes["text_encoder_ln"](hidden)[0], reference.model.norm(hidden))


@pytest.mark.parametrize("name", [name for name in MODELS if name not in CALL_DEPENDENT])
def test_cached_logits_equal_transformers_full_forward(name: str) -> None:
    reference = _transformers_model(name)
    lm = _neubau_model(name, reference.state_dict())
    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, SEQ_LEN))
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits

    # A prompt of 4 tokens, then one token per call: rotary positions continue from the cache
    cache = KVCache(lm, batch_size=2, max_len=SEQ_LEN)
    no_padding = torch.zeros(2, SEQ_LEN, dtype=torch.bool)
    with torch.no_grad():
        logits = [
            cache.network(input_ids=input_ids[:, :4], pad_mask=no_padding[:, :4], causal_mask=make_causal_mask(4))[
                "logits"
            ]
        ]
        for position in range(4, SEQ_LEN):
            step = slice(position, position + 1)
            outputs = cache.network(
                input_ids=input_ids[:, step], pad_mask=no_padding[:, step], causal_mask=make_causal_mask(1)
            )
            logits.append(outputs["logits"])

    torch.testing.assert_close(torch.cat(logits, dim=1), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", CALL_DEPENDENT)
def test_cached_logits_follow_transformers_cache_as_the_frequencies_change(name: str) -> None:
    reference = _transformers_model(name)
    lm = _neubau_model(name, reference.state_dict())
    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, SEQ_LEN))

    # A prompt of 4 tokens, within the original context, then one token per call past it
    cache = KVCache(lm, batch_size=2, max_len=SEQ_LEN)
    no_padding = torch.zeros(2, SEQ_LEN, dtype=torch.bool)
    expected, logits = [], []
    transformers_cache = None
    with torch.no_grad():
        for start, end in [(0, 4), *((position, position + 1) for position in range(4, SEQ_LEN))]:
            outputs = reference(input_ids=input_ids[:, start:end], cache=transformers_cache, use_cache=True)
            transformers_cache = outputs.cache
            expected.append(outputs.logits)
            logits.append(
                cache.network(
                    input_ids=input_ids[:, start:end],
                    pad_mask=no_padding[:, start:end],
                    causal_mask=make_causal_mask(end - start),
                )["logits"]
            )
        whole = reference(input_ids=input_ids).logits

    torch.testing.assert_close(torch.cat(logits, dim=1), torch.cat(expected, dim=1), atol=1e-5, rtol=1e-5)
    # The cached keys keep the frequencies of their own calls, so the whole sequence at once
    # differs, by more than the comparison allows
    assert not torch.allclose(whole, torch.cat(expected, dim=1), atol=1e-5, rtol=1e-5)


def test_dynamic_scaling_depends_on_the_current_call_alone() -> None:
    reference = _transformers_model("llama_dynamic")
    lm = _neubau_model("llama_dynamic", reference.state_dict())
    longer = torch.randint(0, LLAMA["vocab_size"], (1, 2 * SEQ_LEN))
    shorter = torch.randint(0, LLAMA["vocab_size"], (1, SEQ_LEN))
    with torch.no_grad():
        fresh = reference(input_ids=shorter).logits
        reference(input_ids=longer)
        after_longer = reference(input_ids=shorter).logits
    _logits(lm, longer, torch.ones_like(longer))

    # Both calls pass the original context of 6 positions: Transformers' model keeps the
    # frequencies of its longest call, where NEUBAU's computes them from each call
    torch.testing.assert_close(_logits(lm, shorter, torch.ones_like(shorter)), fresh, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(after_longer, fresh, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("name", [name for name in MODELS if name not in RECOMPUTED_IN_GENERATE])
def test_greedy_generation_gives_transformers_tokens(name: str, compiled: bool) -> None:
    reference = _transformers_model(name)
    lm = _neubau_model(name, reference.state_dict())
    # The longest prompt decides the frequencies of a whole batch of the call-dependent models,
    # as in Transformers, so one sequence grows past their original context instead
    lengths = [4] if name in CALL_DEPENDENT else [7, 3, 5]
    input_ids = torch.randint(1, LLAMA["vocab_size"], (len(lengths), max(lengths)))
    pad_mask = torch.arange(max(lengths))[None, :] >= torch.tensor(lengths)[:, None]
    cache = KVCache(lm, batch_size=len(lengths), max_len=max(lengths) + 8)
    if compiled:
        torch.compiler.reset()
        cache.compile(backend="aot_eager", fullgraph=True)

    tokens, _ = generate(lm, input_ids, pad_mask=pad_mask, max_new_tokens=8, cache=cache)
    if compiled:
        torch.compiler.reset()

    # Llama's configuration ends generation at token 2; NEUBAU's generate has no end token here
    reference.generation_config.eos_token_id = None
    for row, length in enumerate(lengths):
        prompt = input_ids[row : row + 1, :length]
        expected = reference.generate(prompt, max_new_tokens=8, do_sample=False, pad_token_id=0)[0, length:]
        assert tokens[row].tolist() == expected.tolist()


@pytest.mark.parametrize("name", list(MODELS))
def test_exported_state_dicts_load_into_transformers_and_give_neubaus_logits(name: str) -> None:
    torch.manual_seed(1)
    lm = _neubau_model(name, None)
    reference = _transformers_model(name)
    reference.load_state_dict(_family(name)[3](lm), strict=True)

    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, SEQ_LEN))
    attention_mask = _attention_mask("none")[:2]
    with torch.no_grad():
        expected = reference(input_ids=input_ids).logits
    torch.testing.assert_close(_logits(lm, input_ids, attention_mask), expected, atol=1e-5, rtol=1e-5)
