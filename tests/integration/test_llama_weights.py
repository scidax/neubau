"""Llama's, Qwen2's, Qwen3's and Phi-3's weights in NEUBAU's layers, checked against a plain PyTorch Llama."""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from neubau import (
    CausalEncoderLayer,
    GroupedQueryAttention,
    InputNode,
    Network,
    RotaryScaling,
    generate,
    load_network,
    insert_node,
    quantize,
    save_network,
)
from neubau.factories import (
    ModelFactorySpec,
    build_default_lm,
    build_gpt2_lm,
    build_llama_lm,
    build_mistral_lm,
    build_phi3_lm,
    build_qwen2_lm,
    build_qwen3_lm,
    gpt2_state_dict,
    llama_state_dict,
    phi3_state_dict,
)
from neubau.growing import deepen_network
from neubau.node_types import WILDCARD_DIM
from neubau.utils import make_causal_mask

# A small Llama with grouped-query attention: 4 query heads share 2 key and value heads
LLAMA: dict[str, Any] = {
    "vocab_size": 61,
    "hidden_size": 32,
    "intermediate_size": 40,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-6,
    "rope_theta": 500.0,
}
# A small Qwen3: one key and value head, and heads wider than hidden_size / heads
QWEN3: dict[str, Any] = {**LLAMA, "num_key_value_heads": 1, "head_dim": 12, "rope_theta": 1e6}
# Llama 3.1's scaling, with the context it was trained on shortened so that the heads'
# frequencies fall into all three of its ranges
LLAMA31: dict[str, Any] = {
    **LLAMA,
    "rope_scaling": {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 64,
    },
}
SEQ_LEN = 9


def _random_weights(
    config: dict[str, Any], *, qk_norm: bool = False, biases: bool = False, qkv_biases: bool = False
) -> dict[str, Tensor]:
    """Random weights under Llama's names, norms included, for ``config``; the head is untied.

    ``biases`` gives every projection a bias, ``qkv_biases`` the query, key and value projections only.
    """

    generator = torch.Generator().manual_seed(0)

    def normal(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator) * 0.2

    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    head_dim = config.get("head_dim") or hidden // heads
    kv_heads = config.get("num_key_value_heads") or heads
    sizes = {"q_proj": heads * head_dim, "k_proj": kv_heads * head_dim, "v_proj": kv_heads * head_dim}
    weights = {"model.embed_tokens.weight": normal(config["vocab_size"], hidden)}
    for index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{index}."
        for name, size in sizes.items():
            weights[f"{prefix}self_attn.{name}.weight"] = normal(size, hidden)
            if biases or qkv_biases:
                weights[f"{prefix}self_attn.{name}.bias"] = normal(size)
        weights[f"{prefix}self_attn.o_proj.weight"] = normal(hidden, heads * head_dim)
        if biases:
            weights[f"{prefix}self_attn.o_proj.bias"] = normal(hidden)
        if qk_norm:
            weights[f"{prefix}self_attn.q_norm.weight"] = 1 + normal(head_dim)
            weights[f"{prefix}self_attn.k_norm.weight"] = 1 + normal(head_dim)
        for name, shape in (
            ("gate_proj", (config["intermediate_size"], hidden)),
            ("up_proj", (config["intermediate_size"], hidden)),
            ("down_proj", (hidden, config["intermediate_size"])),
        ):
            weights[f"{prefix}mlp.{name}.weight"] = normal(*shape)
            if biases:
                weights[f"{prefix}mlp.{name}.bias"] = normal(shape[0])
        weights[f"{prefix}input_layernorm.weight"] = 1 + normal(hidden)
        weights[f"{prefix}post_attention_layernorm.weight"] = 1 + normal(hidden)
    weights["model.norm.weight"] = 1 + normal(hidden)
    weights["lm_head.weight"] = normal(config["vocab_size"], hidden)
    return weights


def _phi3_weights(weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """Llama-named weights under Phi-3's names, with the query, key and value and the gate and up projections fused."""

    fused: dict[str, Tensor] = {}
    for name, tensor in weights.items():
        if name.endswith(("self_attn.q_proj.weight", "mlp.gate_proj.weight")):
            module, projection, _ = name.rsplit(".", 2)
            parts = ("q_proj", "k_proj", "v_proj") if projection == "q_proj" else ("gate_proj", "up_proj")
            joined = "qkv_proj" if projection == "q_proj" else "gate_up_proj"
            fused[f"{module}.{joined}.weight"] = torch.cat([weights[f"{module}.{part}.weight"] for part in parts])
        elif not name.endswith(("k_proj.weight", "v_proj.weight", "up_proj.weight")) or "gate_up" in name:
            fused[name] = tensor
    return fused


def _rotary_dim(config: dict[str, Any], head_dim: int) -> int:
    """The features of each head that turn, as Phi-3 works them out; all of them for the other families."""

    parameters = config.get("rope_scaling") or config.get("rope_parameters") or {}
    return int(head_dim * parameters.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)))


def _rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    return weight * (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps))


def _linear(x: Tensor, weights: dict[str, Tensor], name: str) -> Tensor:
    output = x @ weights[f"{name}.weight"].T
    bias = weights.get(f"{name}.bias")
    return output if bias is None else output + bias


def _scaled_frequencies(
    frequencies: Tensor, scaling: dict[str, Any] | None, config: dict[str, Any], seq_len: int
) -> tuple[Tensor, float]:
    """Scale rotary frequencies, one at a time, as the rotary parameters of ``config`` say, and give the attention factor.

    Dynamic scaling and LongRoPE take the length of the whole sequence, ``seq_len``.
    """

    kind = None if scaling is None else scaling.get("rope_type", scaling.get("type", "default"))
    if scaling is None or kind == "default":
        return frequencies, 1.0
    head_dim = 2 * len(frequencies)
    base, factor = scaling.get("rope_theta", config["rope_theta"]), scaling.get("factor")
    max_positions = config["max_position_embeddings"]
    original = scaling.get("original_max_position_embeddings", max_positions)
    if kind == "dynamic":
        if seq_len <= max_positions:
            return frequencies, 1.0
        base = base * (factor * seq_len / max_positions - (factor - 1)) ** (head_dim / (head_dim - 2))
        return torch.tensor([base ** (-2 * index / head_dim) for index in range(head_dim // 2)]), 1.0
    if kind == "longrope":
        # Phi-3 keeps its original context beside its rotary parameters
        original = config.get("original_max_position_embeddings", original)
        factors = scaling["long_factor"] if seq_len > original else scaling["short_factor"]
        factor = factor or max_positions / original
        attention = math.sqrt(1 + math.log(factor) / math.log(original)) if factor > 1 else 1.0
        return frequencies / torch.tensor(factors), scaling.get("attention_factor") or attention
    if kind == "yarn":
        factor = factor or max_positions / original

        def pair_turning(rotations: float) -> float:
            return head_dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low, high = pair_turning(scaling.get("beta_fast", 32)), pair_turning(scaling.get("beta_slow", 1))
        if scaling.get("truncate", True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, head_dim - 1)
        high += 0.001 if low == high else 0
        divided = [min(max((index - low) / (high - low), 0.0), 1.0) for index in range(head_dim // 2)]
        scaled = [f / factor * d + f * (1 - d) for f, d in zip(frequencies.tolist(), divided, strict=True)]

        def mscale(value: float) -> float:
            return 0.1 * value * math.log(factor) + 1.0

        attention = scaling.get("attention_factor") or (
            mscale(scaling["mscale"]) / mscale(scaling["mscale_all_dim"])
            if scaling.get("mscale") and scaling.get("mscale_all_dim")
            else mscale(1.0)
        )
        return torch.tensor(scaled), attention
    if kind == "linear":
        return frequencies / factor, 1.0
    original, low, high = (
        scaling[name] for name in ("original_max_position_embeddings", "low_freq_factor", "high_freq_factor")
    )
    scaled = []
    for frequency in frequencies.tolist():
        wavelength = 2 * math.pi / frequency
        if wavelength < original / high:
            scaled.append(frequency)
        elif wavelength > original / low:
            scaled.append(frequency / factor)
        else:
            smooth = (original / wavelength - low) / (high - low)
            scaled.append((1 - smooth) * frequency / factor + smooth * frequency)
    return torch.tensor(scaled), 1.0


def _sliding_window(config: dict[str, Any]) -> tuple[int | None, set[int]]:
    """Return the sliding window of ``config`` and the layers that attend within it, as Mistral and Qwen2 decide."""

    layers = range(config["num_hidden_layers"])
    if "use_sliding_window" not in config:
        return config.get("sliding_window"), set(layers)
    if not config["use_sliding_window"]:
        return None, set()
    if config.get("layer_types") is not None:
        return config["sliding_window"], {i for i in layers if config["layer_types"][i] == "sliding_attention"}
    return config["sliding_window"], {i for i in layers if i >= config["max_window_layers"]}


def _reference_logits(weights: dict[str, Tensor], config: dict[str, Any], input_ids: Tensor) -> Tensor:
    """Llama's forward pass in plain PyTorch: no padding, positions from 0, QK-norm, scaled rotary positions, partly turned heads and sliding windows where given."""

    batch_size, seq_len = input_ids.shape
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    head_dim = config.get("head_dim") or hidden // heads
    kv_heads = config.get("num_key_value_heads") or heads
    eps = config["rms_norm_eps"]
    turning = _rotary_dim(config, head_dim)
    inverse_frequencies, attention = _scaled_frequencies(
        1.0 / (config["rope_theta"] ** (torch.arange(0, turning, 2).float() / turning)),
        config.get("rope_scaling") or config.get("rope_parameters"),
        config,
        seq_len,
    )
    angles = torch.arange(seq_len).float()[:, None] * inverse_frequencies
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos() * attention, angles.sin() * attention

    def rotate(x: Tensor) -> Tensor:
        half, rest = turning // 2, x[..., turning:]
        x = x[..., :turning]
        return torch.cat((x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin, rest), dim=-1)

    distance = torch.arange(seq_len)[:, None] - torch.arange(seq_len)[None, :]
    window, windowed = _sliding_window(config)
    x = weights["model.embed_tokens.weight"][input_ids]
    for index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{index}."
        blocked = (distance < 0) | (distance >= window) if window is not None and index in windowed else distance < 0
        h = _rms_norm(x, weights[f"{prefix}input_layernorm.weight"], eps)
        query = _linear(h, weights, f"{prefix}self_attn.q_proj").view(batch_size, seq_len, heads, head_dim)
        key = _linear(h, weights, f"{prefix}self_attn.k_proj").view(batch_size, seq_len, kv_heads, head_dim)
        value = _linear(h, weights, f"{prefix}self_attn.v_proj").view(batch_size, seq_len, kv_heads, head_dim)
        if f"{prefix}self_attn.q_norm.weight" in weights:
            query = _rms_norm(query, weights[f"{prefix}self_attn.q_norm.weight"], eps)
            key = _rms_norm(key, weights[f"{prefix}self_attn.k_norm.weight"], eps)
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        query, key = rotate(query), rotate(key)
        key = key.repeat_interleave(heads // kv_heads, dim=1)
        value = value.repeat_interleave(heads // kv_heads, dim=1)
        scores = (query @ key.transpose(-1, -2) / math.sqrt(head_dim)).masked_fill(blocked, float("-inf"))
        attended = (scores.softmax(dim=-1) @ value).transpose(1, 2).reshape(batch_size, seq_len, heads * head_dim)
        x = x + _linear(attended, weights, f"{prefix}self_attn.o_proj")
        h = _rms_norm(x, weights[f"{prefix}post_attention_layernorm.weight"], eps)
        gated = torch.nn.functional.silu(_linear(h, weights, f"{prefix}mlp.gate_proj"))
        x = x + _linear(gated * _linear(h, weights, f"{prefix}mlp.up_proj"), weights, f"{prefix}mlp.down_proj")
    x = _rms_norm(x, weights["model.norm.weight"], eps)
    return x @ weights.get("lm_head.weight", weights["model.embed_tokens.weight"]).T


def _logits(network: Network, input_ids: Tensor, pad_mask: Tensor | None = None) -> Tensor:
    if pad_mask is None:
        pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    with torch.no_grad():
        return network(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(input_ids.shape[1]))[
            "logits"
        ]


MODELS: dict[str, tuple[Callable[..., Network], dict[str, Any], dict[str, Any]]] = {
    "llama": (build_llama_lm, LLAMA, {}),
    "llama_tied": (build_llama_lm, {**LLAMA, "tie_word_embeddings": True}, {}),
    "llama_biases": (build_llama_lm, {**LLAMA, "attention_bias": True, "mlp_bias": True}, {"biases": True}),
    "qwen3": (build_qwen3_lm, QWEN3, {"qk_norm": True}),
    "qwen2": (build_qwen2_lm, {**LLAMA, "rope_theta": 1e6}, {"qkv_biases": True}),
    "llama31": (build_llama_lm, LLAMA31, {}),
    "llama_linear": (
        build_llama_lm,
        {**LLAMA, "rope_parameters": {"rope_type": "linear", "rope_theta": 500.0, "factor": 4.0}},
        {},
    ),
    # The ramp of YaRN's frequencies spans the head's: kept, mixed and divided
    "llama_yarn": (
        build_llama_lm,
        {
            **LLAMA,
            "max_position_embeddings": 256,
            "rope_scaling": {"type": "yarn", "original_max_position_embeddings": 64},
        },
        {},
    ),
    "qwen3_yarn": (
        build_qwen3_lm,
        {
            **QWEN3,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 1e6,
                "factor": 4.0,
                "original_max_position_embeddings": 4,
                "beta_fast": 16,
                "beta_slow": 2,
                "mscale": 0.5,
                "mscale_all_dim": 1.0,
                "truncate": False,
            },
        },
        {"qk_norm": True},
    ),
    # The sequences pass the original context of the next two, which choose their frequencies by it
    "llama_dynamic": (
        build_llama_lm,
        {
            **LLAMA,
            "max_position_embeddings": 6,
            "max_seq_len": 16,
            "rope_parameters": {"rope_type": "dynamic", "rope_theta": 500.0, "factor": 2.0},
        },
        {},
    ),
    "llama_longrope": (
        build_llama_lm,
        {
            **LLAMA,
            "rope_parameters": {
                "rope_type": "longrope",
                "rope_theta": 500.0,
                "short_factor": [1.0, 1.2, 1.5, 2.0],
                "long_factor": [1.5, 3.0, 6.0, 12.0],
                "original_max_position_embeddings": 6,
            },
        },
        {},
    ),
    "mistral": (build_mistral_lm, {**LLAMA, "sliding_window": 3}, {}),
    "qwen2_windowed": (
        build_qwen2_lm,
        {**LLAMA, "rope_theta": 1e6, "use_sliding_window": True, "sliding_window": 4, "max_window_layers": 1},
        {"qkv_biases": True},
    ),
    "qwen3_layer_types": (
        build_qwen3_lm,
        {
            **QWEN3,
            "use_sliding_window": True,
            "sliding_window": 3,
            "layer_types": ["sliding_attention", "full_attention"],
        },
        {"qk_norm": True},
    ),
    # Phi-3 loads its weights under fused names, and Phi-4-mini turns three quarters of each head and ties its head
    "phi3": (build_phi3_lm, LLAMA, {}),
    "phi4_mini": (build_phi3_lm, {**LLAMA, "partial_rotary_factor": 0.75, "tie_word_embeddings": True}, {}),
    "phi3_longrope": (
        build_phi3_lm,
        {
            **LLAMA,
            "original_max_position_embeddings": 6,
            "rope_parameters": {
                "rope_type": "longrope",
                "partial_rotary_factor": 0.5,
                "short_factor": [1.0, 1.5],
                "long_factor": [2.0, 6.0],
            },
        },
        {},
    ),
    "phi3_windowed": (build_phi3_lm, {**LLAMA, "sliding_window": 3}, {}),
}
# The models whose rotary positions turn only part of each head, which only Phi-3's layout holds
PARTLY_TURNING = ["phi4_mini", "phi3_longrope"]


def _model(name: str) -> tuple[Network, dict[str, Tensor], dict[str, Any]]:
    """A model of ``MODELS`` with random weights, which come back under Llama's names."""

    build, config, weight_options = MODELS[name]
    weights = _random_weights(config, **weight_options)
    if config.get("tie_word_embeddings"):
        del weights["lm_head.weight"]
    loaded = _phi3_weights(weights) if build is build_phi3_lm else weights
    return build(loaded, **config).eval(), weights, config


@pytest.mark.parametrize("name", list(MODELS))
def test_weights_load_and_give_the_logits_of_a_plain_pytorch_llama(name: str) -> None:
    lm, weights, config = _model(name)
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))

    torch.testing.assert_close(_logits(lm, input_ids), _reference_logits(weights, config, input_ids))


def test_older_checkpoints_load_with_their_rotary_buffers_and_tied_heads() -> None:
    config = {**LLAMA, "tie_word_embeddings": True}
    weights = _random_weights(config)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"].clone()
    weights["model.layers.1.self_attn.rotary_emb.inv_freq"] = torch.ones(4)
    lm = build_llama_lm(weights, **config).eval()
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    torch.testing.assert_close(_logits(lm, input_ids), _reference_logits(weights, config, input_ids))


@pytest.mark.parametrize("name", [name for name in MODELS if name not in PARTLY_TURNING])
def test_llama_state_dict_gives_back_the_loaded_weights_as_views_of_the_network(name: str) -> None:
    lm, weights, _ = _model(name)
    exported = llama_state_dict(lm)

    expected_names = set(weights) | {"lm_head.weight"}
    assert set(exported) == expected_names
    for key, tensor in weights.items():
        assert torch.equal(exported[key], tensor), key
    if "lm_head.weight" not in weights:
        assert exported["lm_head.weight"] is exported["model.embed_tokens.weight"]
    # The query, key and value projections are slices of the fused projection
    layer = lm.nodes["text_encoder_0"]
    assert isinstance(layer, CausalEncoderLayer) and isinstance(layer.self_attn, GroupedQueryAttention)
    fused = layer.self_attn.in_proj_weight
    key = exported["model.layers.0.self_attn.k_proj.weight"]
    assert key.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr() and not key.requires_grad


@pytest.mark.parametrize("name", [name for name, (build, _, _) in MODELS.items() if build is build_phi3_lm])
def test_phi3_state_dict_gives_back_the_fused_projections_of_the_network(name: str) -> None:
    lm, weights, _ = _model(name)
    exported = phi3_state_dict(lm)

    fused = _phi3_weights(weights)
    assert set(exported) == set(fused) | {"lm_head.weight"}
    for key, tensor in fused.items():
        assert torch.equal(exported[key], tensor), key
    layer = lm.nodes["text_encoder_1"]
    assert isinstance(layer, CausalEncoderLayer) and isinstance(layer.self_attn, GroupedQueryAttention)
    qkv = exported["model.layers.1.self_attn.qkv_proj.weight"]
    assert qkv.data_ptr() == layer.self_attn.in_proj_weight.data_ptr() and not qkv.requires_grad
    # Phi-3's layers have no biases and no QK-norm
    with pytest.raises(ValueError, match="is not in Phi-3's layout: 'text_encoder_0' has biases or QK-norm"):
        phi3_state_dict(_model("qwen3")[0])


def test_phi3_lm_reads_its_rotary_parameters_and_dropout_as_transformers_does() -> None:
    def layer(lm: Network) -> CausalEncoderLayer:
        node = lm.nodes["text_encoder_0"]
        assert isinstance(node, CausalEncoderLayer)
        return node

    # "su" and "yarn" are LongRoPE, whose original context is the one beside the rotary parameters,
    # and partial_rotary_factor among them wins over the argument
    rope_scaling = {
        "type": "su",
        "short_factor": [1.0, 1.0],
        "long_factor": [2.0, 2.0],
        "partial_rotary_factor": 0.5,
        "original_max_position_embeddings": 99,
    }
    lm = build_phi3_lm(
        **LLAMA, original_max_position_embeddings=8, rope_scaling=rope_scaling, partial_rotary_factor=0.25
    )
    assert layer(lm).rotary_dim == 4
    assert layer(lm).rotary_scaling == RotaryScaling(
        "longrope", 2.0, original_max_position_embeddings=8, short_factor=(1.0, 1.0), long_factor=(2.0, 2.0)
    )
    assert layer(build_phi3_lm(**LLAMA, partial_rotary_factor=1.0)).rotary_dim is None
    # resid_pdrop drops the outputs of attention and the feed-forward layer; Transformers drops no embeddings
    dropped = layer(build_phi3_lm(**LLAMA, resid_pdrop=0.1, embd_pdrop=0.2, attention_dropout=0.05))
    assert (dropped.residual_dropout_p, dropped.attention_dropout_p, dropped.ffn_dropout_p) == (0.1, 0.05, 0.0)


def test_phi3_lm_refuses_state_dicts_under_llama_names() -> None:
    weights = _random_weights(LLAMA)
    with pytest.raises(
        ValueError,
        match=r"Phi-3 state dict does not fit .*missing model\.layers\.0\.self_attn\.qkv_proj\.weight, model\.layers\.0\.mlp",
    ):
        build_phi3_lm(weights, **LLAMA)
    fused = _phi3_weights(weights)
    fused["model.layers.1.self_attn.qkv_proj.weight"] = torch.zeros(16, 32)
    with pytest.raises(ValueError, match=r"qkv_proj\.weight \(16, 32\), expected \(64, 32\)"):
        build_phi3_lm(fused, **LLAMA)


def test_llama_lm_takes_any_length_up_to_its_positions_and_right_padding() -> None:
    lm, weights, config = _model("llama")
    input_ids = torch.randint(0, config["vocab_size"], (2, 5))
    torch.testing.assert_close(_logits(lm, input_ids), _reference_logits(weights, config, input_ids))
    # A right-padded sequence computes at its tokens what it computes alone
    padded = torch.cat((input_ids, torch.zeros(2, 3, dtype=torch.long)), dim=1)
    pad_mask = torch.arange(8)[None, :] >= torch.tensor([[5], [3]])
    logits = _logits(lm, padded, pad_mask)
    torch.testing.assert_close(logits[0, :5], _logits(lm, input_ids)[0])
    torch.testing.assert_close(logits[1, :3], _logits(lm, input_ids[1:, :3])[0])
    with pytest.raises(ValueError, match="encodes at most max_len=16 positions"):
        _logits(lm, torch.zeros(1, 17, dtype=torch.long))


def test_llama_generates_with_a_cache_of_its_key_and_value_heads() -> None:
    lm, weights, config = _model("qwen3")
    prompts = torch.randint(0, config["vocab_size"], (2, 4))
    pad_mask = torch.tensor([[False] * 4, [False, False, True, True]])

    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=5)

    for row, length in enumerate([4, 2]):
        sequence = prompts[row : row + 1, :length]
        for _ in range(5):
            next_token = _reference_logits(weights, config, sequence)[:, -1].argmax(dim=-1, keepdim=True)
            sequence = torch.cat((sequence, next_token), dim=1)
        assert tokens[row].tolist() == sequence[0, length:].tolist()


def test_llama_lm_is_the_default_lm_in_llama_layout() -> None:
    weights = _random_weights(LLAMA)
    lm = build_llama_lm(weights, **{**LLAMA, "attention_dropout": 0.1})
    spec = ModelFactorySpec(
        vocab_size=61,
        d_model=32,
        num_heads=4,
        d_ff=40,
        num_encoder_layers=2,
        max_seq_len=16,
        norm_first=True,
        activation="silu",
        positional_encoding="rotary",
        rotary_base=500.0,
        embedding_scale=False,
        attention_dropout_p=0.1,
        ffn_dropout_p=0.0,
        residual_dropout_p=0.0,
        num_kv_heads=2,
        attention_bias=False,
        norm="rms",
        norm_eps=1e-6,
        gated_ffn=True,
        ffn_bias=False,
        tie_embeddings=False,
    )
    default = build_default_lm(spec)
    assert lm.name == "llama" and set(lm.nodes) == set(default.nodes)
    # The same nodes, except that the inputs take any length
    for key, node in default.nodes.items():
        if not isinstance(node, InputNode):
            assert node.to_persisted_config() == lm.nodes[key].to_persisted_config(), key
    default.load_state_dict(lm.state_dict())
    assert llama_state_dict(default).keys() == llama_state_dict(lm).keys()

    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, LLAMA["max_position_embeddings"]))
    assert torch.equal(_logits(default.eval(), input_ids), _logits(lm.eval(), input_ids))
    # The same dropout too: in training mode both draw the same masks from the same seed
    default.train()
    lm.train()
    torch.manual_seed(3)
    default_logits = _logits(default, input_ids)
    torch.manual_seed(3)
    assert torch.equal(_logits(lm, input_ids), default_logits)


def test_loaded_llama_survives_save_and_load(tmp_path: Path) -> None:
    lm, weights, config = _model("qwen3")
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    torch.testing.assert_close(_logits(loaded, input_ids), _logits(lm, input_ids))
    assert set(llama_state_dict(loaded)) == set(weights) | {"lm_head.weight"}


def _drop(name: str) -> Callable[[dict[str, Tensor]], None]:
    def drop(weights: dict[str, Tensor]) -> None:
        del weights[name]

    return drop


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop("model.layers.1.mlp.up_proj.weight"), r"missing model\.layers\.1\.mlp\.up_proj\.weight"),
        (_drop("lm_head.weight"), r"missing lm_head\.weight"),
        (lambda weights: weights.update(extra=torch.zeros(1)), "unexpected extra"),
        (
            lambda weights: weights.update({"model.layers.0.self_attn.k_proj.weight": torch.zeros(32, 32)}),
            r"model\.layers\.0\.self_attn\.k_proj\.weight \(32, 32\), expected \(16, 32\)",
        ),
        (
            lambda weights: weights.update({"model.norm.weight": torch.ones(32, dtype=torch.long)}),
            "must be floating point",
        ),
        (lambda weights: weights.update({"model.norm.weight": [1.0] * 32}), "must be a tensor, got list"),
    ],
)
def test_llama_lm_refuses_state_dicts_that_do_not_fit(change: Callable[[dict[str, Any]], None], message: str) -> None:
    weights: dict[str, Any] = _random_weights(LLAMA)
    change(weights)
    with pytest.raises(ValueError, match=message):
        build_llama_lm(weights, **LLAMA)


def test_llama_lm_names_the_configuration_a_state_dict_does_not_fit() -> None:
    weights = _random_weights(LLAMA)
    with pytest.raises(ValueError, match="num_key_value_heads=4, head_dim=8, tie_word_embeddings=False"):
        build_llama_lm(weights, **{**LLAMA, "num_key_value_heads": 4})
    with pytest.raises(ValueError, match="differs from 'model.embed_tokens.weight'.*tie_word_embeddings=False"):
        build_llama_lm(weights, **{**LLAMA, "tie_word_embeddings": True})


@pytest.mark.parametrize(
    ("build", "options", "message"),
    [
        (build_llama_lm, {"hidden_act": "tanh"}, "hidden_act must be one of"),
        (build_llama_lm, {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, "llama3 rotary_scaling needs"),
        (build_llama_lm, {"rope_scaling": {"rope_type": "linear"}}, "factor must be a finite number > 0, got None"),
        (build_llama_lm, {"rope_parameters": {"rope_type": "proportional"}}, "got 'proportional'"),
        (build_llama_lm, {"rope_parameters": {"rope_type": "dynamic"}}, "factor must be a finite number > 0, got None"),
        (
            build_llama_lm,
            {"rope_parameters": {"rope_type": "longrope", "short_factor": [1.0], "long_factor": [1.0]}},
            "head_dim // 2 = 4; got 1",
        ),
        (build_llama_lm, {"rope_parameters": {"partial_rotary_factor": 0.5}}, "got partial_rotary_factor=0.5"),
        (build_phi3_lm, {"rope_parameters": {"rope_type": "dynamic", "factor": 2.0}}, "or not at all; got 'dynamic'"),
        (build_phi3_lm, {"partial_rotary_factor": 0.4}, "turns 3 of the 8 features of each head"),
        (build_phi3_lm, {"partial_rotary_factor": 0.1}, "turns 0 of the 8 features of each head"),
        (
            build_phi3_lm,
            {
                "rope_parameters": {
                    "rope_type": "longrope",
                    "partial_rotary_factor": 0.5,
                    "short_factor": [1.0] * 4,
                    "long_factor": [1.0] * 4,
                }
            },
            "rotary_dim // 2 = 2; got 4",
        ),
        (build_qwen2_lm, {"layer_types": ["full_attention", "chunked_attention"]}, "build_qwen2_lm: layer_types"),
        (build_qwen3_lm, {"layer_types": ["full_attention"]}, "for each of the 2 layers"),
        (build_mistral_lm, {"sliding_window": 0}, "sliding_window must be an integer >= 1"),
        (build_llama_lm, {"num_key_value_heads": 3}, "num_kv_heads must divide num_heads"),
    ],
)
def test_llama_lm_refuses_configurations_it_cannot_build(
    build: Callable[..., Network], options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build(**{**LLAMA, **options})


def test_rotary_parameters_give_the_rotary_base_and_scaling() -> None:
    lm = build_llama_lm(**{**LLAMA, "rope_parameters": {"rope_type": "default", "rope_theta": 123.0}})
    layer = lm.nodes["text_encoder_0"]
    assert isinstance(layer, CausalEncoderLayer) and layer.rotary_base == 123.0 and layer.rotary_scaling is None
    lm = build_qwen3_lm(**{**QWEN3, "rope_parameters": {"rope_type": "linear", "rope_theta": 7.0, "factor": 2}})
    layer = lm.nodes["text_encoder_1"]
    assert isinstance(layer, CausalEncoderLayer) and layer.rotary_base == 7.0
    assert layer.rotary_scaling == RotaryScaling("linear", 2.0)


def test_sliding_windows_reach_the_layers_that_attend_within_them() -> None:
    def windows(lm: Network) -> list[int | None]:
        return [getattr(lm.nodes[f"text_encoder_{index}"], "sliding_window") for index in range(2)]

    assert windows(build_mistral_lm(**LLAMA)) == [4096, 4096]
    assert windows(build_mistral_lm(**{**LLAMA, "sliding_window": None})) == [None, None]
    # Qwen's window needs use_sliding_window, and then covers the layers from max_window_layers on
    assert windows(build_qwen2_lm(**{**LLAMA, "sliding_window": 5, "max_window_layers": 1})) == [None, None]
    qwen2 = build_qwen2_lm(**{**LLAMA, "use_sliding_window": True, "sliding_window": 5, "max_window_layers": 1})
    assert windows(qwen2) == [None, 5]
    assert windows(build_qwen3_lm(**{**QWEN3, "use_sliding_window": True, "max_window_layers": 0})) == [4096, 4096]


def test_rotary_scalings_take_transformers_defaults_and_inputs_may_outgrow_the_original_context() -> None:
    def scaling(lm: Network) -> RotaryScaling | None:
        layer = lm.nodes["text_encoder_0"]
        assert isinstance(layer, CausalEncoderLayer)
        return layer.rotary_scaling

    # The original context defaults to max_position_embeddings, and YaRN's and LongRoPE's factor
    # to the ratio of the two
    yarn = build_llama_lm(**{**LLAMA, "rope_parameters": {"rope_type": "yarn", "original_max_position_embeddings": 4}})
    assert scaling(yarn) == RotaryScaling("yarn", 4.0, original_max_position_embeddings=4)
    assert scaling(build_llama_lm(**{**LLAMA, "rope_scaling": {"type": "yarn", "factor": 2.0}})) == RotaryScaling(
        "yarn", 2.0, original_max_position_embeddings=16
    )
    # Dynamic scaling's original context is max_position_embeddings, whatever else is given
    dynamic = {**LLAMA, "max_position_embeddings": 6}
    rope_scaling = {"type": "dynamic", "factor": 2.0, "original_max_position_embeddings": 99}
    lm = build_llama_lm(**dynamic, rope_scaling=rope_scaling)
    assert scaling(lm) == RotaryScaling("dynamic", 2.0, original_max_position_embeddings=6)
    # Inputs reach max_seq_len, by default max_position_embeddings
    with pytest.raises(ValueError, match="encodes at most max_len=6 positions"):
        _logits(lm, torch.zeros(1, 7, dtype=torch.long))
    longer = build_llama_lm(**dynamic, rope_scaling=rope_scaling, max_seq_len=12)
    assert _logits(longer, torch.zeros(1, 12, dtype=torch.long)).shape == (1, 12, LLAMA["vocab_size"])


@pytest.mark.parametrize("name", PARTLY_TURNING)
def test_llama_state_dict_refuses_heads_that_turn_in_part(name: str) -> None:
    lm = _model(name)[0]
    with pytest.raises(ValueError, match=r"is not in Llama's layout: 'text_encoder_0' turns \d of the 8 features"):
        llama_state_dict(lm)
    assert "model.layers.0.self_attn.qkv_proj.weight" in phi3_state_dict(lm)


@pytest.mark.parametrize(
    ("build", "export", "family"),
    [(build_llama_lm, llama_state_dict, "Llama"), (build_phi3_lm, phi3_state_dict, "Phi-3")],
)
def test_state_dicts_refuse_quantised_networks(
    build: Callable[..., Network], export: Callable[[Network], dict[str, Tensor]], family: str
) -> None:
    for nodes in ("text_encoder_1", "lm_head"):
        lm = quantize(build(**LLAMA), nodes=nodes)
        with pytest.raises(ValueError, match=f"is not in {family}'s layout: '{nodes}' is quantised"):
            export(lm)
    # A tied head's quantised copy is not in the state dict, which holds the embedding it was made from
    tied = build(**LLAMA, tie_word_embeddings=True)
    embedding = cast(torch.nn.Embedding, tied.nodes["text_embed"].model).weight.clone()
    quantize(tied, nodes="lm_head", tied_heads=True)
    assert torch.equal(export(tied)["lm_head.weight"], embedding)


@pytest.mark.parametrize(
    ("build", "export", "family"),
    [(build_llama_lm, llama_state_dict, "Llama"), (build_phi3_lm, phi3_state_dict, "Phi-3")],
)
def test_state_dicts_hold_the_layers_growing_inserted_in_the_order_they_run(
    build: Callable[..., Network], export: Callable[[Network], dict[str, Tensor]], family: str
) -> None:
    torch.manual_seed(0)
    lm = build(**LLAMA).eval()
    # A copy of the first layer runs second, under the key 'text_encoder_0_grown'
    deepen_network(lm, after="text_encoder_0", init="copy")

    deeper = build(export(lm), **{**LLAMA, "num_hidden_layers": 3}).eval()

    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, SEQ_LEN))
    assert torch.equal(_logits(deeper, input_ids), _logits(lm, input_ids))
    # A layer of another kind is refused rather than left out
    extra = CausalEncoderLayer("extra", d_model=LLAMA["hidden_size"], num_heads=4, d_ff=8)
    insert_node(lm, "extra", extra, after="text_encoder_1")
    with pytest.raises(ValueError, match=f"is not in {family}'s layout: 'extra' must be a pre-norm CausalEncoderLayer"):
        export(lm)


@pytest.mark.parametrize("family", ["llama", "gpt2"])
def test_open_model_networks_take_a_documents_input_linked_later(family: str) -> None:
    torch.manual_seed(0)
    vocab_size = LLAMA["vocab_size"]
    if family == "llama":
        lm = build_llama_lm(**LLAMA).eval()
    else:
        lm = build_gpt2_lm(n_layer=2, n_head=2, n_embd=8, n_positions=16, vocab_size=vocab_size).eval()
    # The network is its nodes' only network, so they take the interface of their new links
    lm.add_node("documents", InputNode(name="documents", schema=[WILDCARD_DIM], optional=True))
    lm.link("documents", "text_pos", input_index=1)
    for key in ("text_encoder_0", "text_encoder_1"):
        lm.link("documents", key, input_index=3)

    first, second = torch.randint(0, vocab_size, (1, 4)), torch.randint(0, vocab_size, (1, 5))
    packed = torch.cat((first, second), dim=1)
    with torch.no_grad():
        logits = lm(
            input_ids=packed,
            pad_mask=torch.zeros_like(packed, dtype=torch.bool),
            causal_mask=make_causal_mask(9),
            documents=torch.tensor([[0] * 4 + [1] * 5]),
        )["logits"]

    # Each document gets the logits it gets alone, up to float32 rounding: a row of 9 positions and
    # a row of 4 take different paths through a CPU's vectorised products, and on an AMD Ryzen 9
    # 9950X GPT-2's logits of up to 3.8 lay 1.2e-6 apart
    assert torch.allclose(logits[:, :4], _logits(lm, first), atol=1e-5)
    assert torch.allclose(logits[:, 4:], _logits(lm, second), atol=1e-5)


def test_llama_state_dict_and_gpt2_state_dict_refuse_each_others_networks() -> None:
    gpt2 = build_gpt2_lm(n_layer=1, n_head=2, n_embd=8, n_positions=8, vocab_size=11)
    with pytest.raises(ValueError, match="is not in Llama's layout: 'text_pos' must be a PositionalEncodingNode"):
        llama_state_dict(gpt2)
    llama = build_llama_lm(**LLAMA)
    with pytest.raises(ValueError, match="is not in GPT-2's layout"):
        gpt2_state_dict(llama)
