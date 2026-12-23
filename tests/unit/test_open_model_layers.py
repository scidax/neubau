"""Layer options of open models: rotary positions, SwiGLU, QK-norm, grouped-query attention and RMSNorm."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import math
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from neubau import KVCache, Network, generate, load_network, load_node, save_network, save_node
from neubau.builders import build_causal_encoder_nodes, build_norm_node, build_shared_encoder_nodes
from neubau.factories import (
    FactoryState,
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_default_multi_token_lm,
    build_default_networks,
    build_moe_lm,
    gpt2_state_dict,
)
from neubau.factories.specs import spec_fingerprint
from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    FullyConnectedNode,
    GatedFeedForward,
    GroupedQueryAttention,
    LayerNormNode,
    PositionalEncodingNode,
    RMSNormNode,
    RotaryScaling,
    SparseTopKMoELayerNode,
    TiedTokenProjectionNode,
)
from neubau.node_types.layer_modules import LlamaRMSNorm, apply_rotary, rotary_angles
from neubau.utils import make_causal_mask

D_MODEL, HEADS, D_FF = 16, 4, 24
# The configuration keys of an encoder layer before the options of open models existed
PREVIOUS_CONFIG_KEYS = {
    "d_model",
    "num_heads",
    "d_ff",
    "attention_dropout_p",
    "ffn_dropout_p",
    "activation",
    "norm_first",
    "residual_dropout_p",
}
OPTIONS: dict[str, dict[str, Any]] = {
    "grouped_query": {"num_kv_heads": 2},
    "multi_query_head_dim": {"num_kv_heads": 1, "head_dim": 6},
    "qk_norm": {"qk_norm": True},
    "rotary": {"rotary": True, "rotary_base": 500.0},
    "no_attention_bias": {"attention_bias": False},
    "rms_norm": {"norm": "rms", "norm_eps": 1e-6},
    "swiglu": {"gated_ffn": True, "activation": "silu", "ffn_bias": False},
    "llama": {
        "num_kv_heads": 2,
        "rotary": True,
        "attention_bias": False,
        "norm": "rms",
        "gated_ffn": True,
        "activation": "silu",
        "ffn_bias": False,
    },
    "qwen3": {
        "num_kv_heads": 1,
        "head_dim": 6,
        "qk_norm": True,
        "rotary": True,
        "rotary_base": 1e6,
        "attention_bias": False,
        "norm": "rms",
        "norm_eps": 1e-6,
        "gated_ffn": True,
        "activation": "silu",
        "ffn_bias": False,
    },
    "scaled_rotary": {
        "rotary": True,
        "rotary_base": 5e5,
        "rotary_scaling": {
            "kind": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 64,
        },
    },
    "yarn_rotary": {
        "rotary": True,
        "rotary_scaling": {"kind": "yarn", "factor": 4.0, "original_max_position_embeddings": 8},
    },
    "no_output_bias": {"attention_out_bias": False},
    "sliding_window": {"sliding_window": 3},
    # Half of each head turns, as in Phi-4-mini, here with heads wider than d_model / num_heads
    "partial_rotary": {"rotary": True, "head_dim": 6, "rotary_dim": 4},
    "mistral": {
        "num_kv_heads": 2,
        "rotary": True,
        "attention_bias": False,
        "norm": "rms",
        "gated_ffn": True,
        "activation": "silu",
        "ffn_bias": False,
        "sliding_window": 3,
    },
    "qwen2": {
        "num_kv_heads": 2,
        "rotary": True,
        "rotary_base": 1e6,
        "attention_out_bias": False,
        "norm": "rms",
        "norm_eps": 1e-6,
        "gated_ffn": True,
        "activation": "silu",
        "ffn_bias": False,
    },
}
# Llama 3.1's scaling, with the context it was trained on shortened so that a small head's
# frequencies fall into all three of its ranges
LLAMA3_SCALING = RotaryScaling(
    "llama3", 8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=64
)
VOCAB = 40
LLAMA_SPEC = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=D_MODEL,
    num_heads=HEADS,
    d_ff=D_FF,
    num_encoder_layers=2,
    max_seq_len=12,
    norm_first=True,
    activation="silu",
    positional_encoding="rotary",
    embedding_scale=False,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
    num_kv_heads=2,
    attention_bias=False,
    norm="rms",
    norm_eps=1e-6,
    gated_ffn=True,
    ffn_bias=False,
    tie_embeddings=False,
)
QWEN3_SPEC = replace(LLAMA_SPEC, num_kv_heads=1, head_dim=6, qk_norm=True, rotary_base=1e6, tie_embeddings=True)
LLAMA31_SPEC = replace(LLAMA_SPEC, rotary_base=5e5, rotary_scaling=LLAMA3_SCALING)
QWEN2_SPEC = replace(LLAMA_SPEC, attention_bias=True, attention_out_bias=False, rotary_base=1e6, tie_embeddings=True)
MISTRAL_SPEC = replace(LLAMA_SPEC, sliding_window=3)
QWEN2_WINDOWED_SPEC = replace(QWEN2_SPEC, sliding_window=3, sliding_window_layers=(1,))
# Phi-4-mini's layout: Llama's with a tied head and part of each head turned (three quarters in
# Phi-4-mini, half of these heads of 4 features)
PHI4_MINI_SPEC = replace(LLAMA_SPEC, rotary_dim=2, tie_embeddings=True)
SPECS = {
    "llama": LLAMA_SPEC,
    "qwen3": QWEN3_SPEC,
    "llama31": LLAMA31_SPEC,
    "qwen2": QWEN2_SPEC,
    "mistral": MISTRAL_SPEC,
    "qwen2_windowed": QWEN2_WINDOWED_SPEC,
    "phi4_mini": PHI4_MINI_SPEC,
}


def _layer(layer_type: type[EncoderLayer], **options: Any) -> EncoderLayer:
    torch.manual_seed(0)
    layer = layer_type(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, norm_first=True, **options)
    assert layer.model is not None
    layer.model.eval()
    return layer


def _right_padded(lengths: list[int], seq_len: int) -> torch.Tensor:
    return torch.arange(seq_len)[None, :] >= torch.tensor(lengths)[:, None]


def _lm(spec: ModelFactorySpec, **changes: Any) -> Network:
    torch.manual_seed(0)
    return build_default_lm(replace(spec, **changes)).eval()


def _lm_inputs(spec: ModelFactorySpec, lengths: list[int]) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    return {
        "input_ids": torch.randint(0, spec.vocab_size, (len(lengths), spec.max_seq_len)),
        "pad_mask": _right_padded(lengths, spec.max_seq_len),
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }


# Layers


@pytest.mark.parametrize("layer_type", [EncoderLayer, CausalEncoderLayer])
def test_layers_keep_their_modules_and_configuration_by_default(layer_type: type[EncoderLayer]) -> None:
    layer = _layer(layer_type)

    assert isinstance(layer.self_attn, torch.nn.MultiheadAttention)
    assert isinstance(layer.ffn, torch.nn.Sequential)
    assert isinstance(layer.norm1, torch.nn.LayerNorm) and layer.norm1.eps == 1e-5
    # The same configuration, and so the same state ID, as before the options existed
    assert set(layer.to_persisted_config()) == PREVIOUS_CONFIG_KEYS
    assert layer.model is not None
    assert list(layer.model.state_dict()) == [
        "self_attn.in_proj_weight",
        "self_attn.in_proj_bias",
        "self_attn.out_proj.weight",
        "self_attn.out_proj.bias",
        "norm1.weight",
        "norm1.bias",
        "norm2.weight",
        "norm2.bias",
        "ffn.0.weight",
        "ffn.0.bias",
        "ffn.3.weight",
        "ffn.3.bias",
    ]
    assert (layer.num_kv_heads, layer.head_dim) == (HEADS, D_MODEL // HEADS)


@pytest.mark.parametrize("name", list(OPTIONS))
def test_options_build_the_modules_of_open_models_and_are_saved_where_set(name: str) -> None:
    options = OPTIONS[name]
    layer = _layer(CausalEncoderLayer, **options)

    grouped = any(key in options for key in ("num_kv_heads", "head_dim", "qk_norm", "rotary", "attention_out_bias"))
    assert isinstance(layer.self_attn, GroupedQueryAttention if grouped else torch.nn.MultiheadAttention)
    assert isinstance(layer.ffn, GatedFeedForward if options.get("gated_ffn") else torch.nn.Sequential)
    rms = options.get("norm") == "rms"
    assert isinstance(layer.norm1, LlamaRMSNorm if rms else torch.nn.LayerNorm)
    assert (layer.self_attn.in_proj_bias is None) == (options.get("attention_bias") is False)
    out_bias = options.get("attention_out_bias", options.get("attention_bias", True))
    assert (layer.self_attn.out_proj.bias is None) == (out_bias is False)
    if isinstance(layer.self_attn, GroupedQueryAttention):
        head_dim = options.get("head_dim", D_MODEL // HEADS)
        kv_heads = options.get("num_kv_heads", HEADS)
        assert layer.self_attn.in_proj_weight.shape == ((HEADS + 2 * kv_heads) * head_dim, D_MODEL)
        assert (layer.self_attn.q_norm is not None) == bool(options.get("qk_norm"))

    config = layer.to_persisted_config()
    expected = {key: value for key, value in options.items() if key != "activation"}
    if options.get("rotary"):
        expected.setdefault("rotary_base", 10000.0)
    assert {key: config[key] for key in set(config) - PREVIOUS_CONFIG_KEYS} == expected
    loaded = CausalEncoderLayer.from_persisted_config(name="loaded", payload=config)
    assert loaded.to_persisted_config() == config


def test_layers_saved_before_the_options_existed_load_with_their_defaults() -> None:
    payload = {key: value for key, value in _layer(CausalEncoderLayer).to_persisted_config().items()}
    loaded = CausalEncoderLayer.from_persisted_config(name="old", payload=payload)

    assert isinstance(loaded.self_attn, torch.nn.MultiheadAttention)
    assert (loaded.rotary, loaded.norm, loaded.gated_ffn, loaded.attention_bias, loaded.ffn_bias) == (
        False,
        "layer",
        False,
        True,
        True,
    )


def _reference_attention(attention: GroupedQueryAttention, x: torch.Tensor, blocked: torch.Tensor) -> torch.Tensor:
    """Attention with key and value heads repeated per query head, rotations as complex numbers."""

    batch_size, seq_len, _ = x.shape
    heads, kv_heads, head_dim = attention.num_heads, attention.num_kv_heads, attention.head_dim
    packed = x @ attention.in_proj_weight.T
    if attention.in_proj_bias is not None:
        packed = packed + attention.in_proj_bias
    query, key, value = packed.split((heads * head_dim, kv_heads * head_dim, kv_heads * head_dim), dim=-1)
    query = query.view(batch_size, seq_len, heads, head_dim)
    key = key.view(batch_size, seq_len, kv_heads, head_dim)
    value = value.view(batch_size, seq_len, kv_heads, head_dim)
    if attention.q_norm is not None and attention.k_norm is not None:
        query, key = attention.q_norm(query), attention.k_norm(key)
    if attention.rotary:
        # The first rotary_dim features of each head turn, in pairs half of them apart
        turning = attention.rotary_dim
        half = turning // 2
        frequencies = attention.rotary_base ** (-torch.arange(half, dtype=torch.float64) * 2 / turning)
        turns = torch.polar(
            torch.ones(seq_len, half, dtype=torch.float64), torch.arange(seq_len)[:, None] * frequencies
        )

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            pairs = torch.complex(tensor[..., :half].double(), tensor[..., half:turning].double()) * turns[:, None, :]
            return torch.cat((pairs.real.float(), pairs.imag.float(), tensor[..., turning:]), dim=-1)

        query, key = rotate(query), rotate(key)
    group = heads // kv_heads
    key, value = key.repeat_interleave(group, dim=2), value.repeat_interleave(group, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", query, key) / math.sqrt(head_dim)
    scores = scores.masked_fill(blocked[:, None], float("-inf"))
    attended = torch.einsum("bhts,bshd->bthd", scores.softmax(dim=-1), value)
    return attention.out_proj(attended.reshape(batch_size, seq_len, heads * head_dim))


@pytest.mark.parametrize(
    "name", ["grouped_query", "multi_query_head_dim", "qk_norm", "rotary", "qwen3", "partial_rotary"]
)
def test_grouped_query_attention_computes_attention_with_shared_key_and_value_heads(name: str) -> None:
    names = ("num_kv_heads", "head_dim", "qk_norm", "rotary_dim")
    options = {key: value for key, value in OPTIONS[name].items() if key in names}
    torch.manual_seed(0)
    attention = GroupedQueryAttention(
        D_MODEL,
        HEADS,
        rotary=bool(OPTIONS[name].get("rotary")),
        rotary_base=OPTIONS[name].get("rotary_base", 10000.0),
        **options,
    ).eval()
    if attention.q_norm is not None and attention.k_norm is not None:
        with torch.no_grad():
            attention.q_norm.weight.uniform_(0.5, 1.5)
            attention.k_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 6, D_MODEL)
    pad_mask = _right_padded([6, 4], 6)
    causal_mask = make_causal_mask(6)

    with torch.no_grad():
        output = attention(x, key_padding_mask=pad_mask, attn_mask=causal_mask)
        expected = _reference_attention(attention, x, causal_mask[None] | pad_mask[:, None, :])

    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)


def _llama3_frequency(frequency: float, scaling: RotaryScaling) -> float:
    """Llama 3.1's scaled frequency, written out per frequency in double precision."""

    assert scaling.low_freq_factor and scaling.high_freq_factor and scaling.original_max_position_embeddings
    wavelength = 2 * math.pi / frequency
    if wavelength < scaling.original_max_position_embeddings / scaling.high_freq_factor:
        return frequency
    if wavelength > scaling.original_max_position_embeddings / scaling.low_freq_factor:
        return frequency / scaling.factor
    smooth = (scaling.original_max_position_embeddings / wavelength - scaling.low_freq_factor) / (
        scaling.high_freq_factor - scaling.low_freq_factor
    )
    return (1 - smooth) * frequency / scaling.factor + smooth * frequency


def test_scaled_rotary_positions_lower_the_frequencies_as_llama_3_1_and_linear_scaling_do() -> None:
    head_dim, base = 16, 10000.0
    frequencies = [base ** (-2 * index / head_dim) for index in range(head_dim // 2)]
    position = torch.tensor([3])
    linear = RotaryScaling("linear", 4.0)
    for scaling, scale in ((LLAMA3_SCALING, _llama3_frequency), (linear, lambda f, s: f / s.factor)):
        cos, sin = rotary_angles(position, head_dim=head_dim, base=base, dtype=torch.float64, scaling=scaling)
        angles = torch.tensor([3 * scale(frequency, scaling) for frequency in frequencies], dtype=torch.float64)
        torch.testing.assert_close(cos[0], torch.cat((angles, angles)).cos(), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(sin[0], torch.cat((angles, angles)).sin(), rtol=1e-6, atol=1e-6)
    # The head's frequencies fall into all three ranges of Llama 3.1's scaling: kept, divided by
    # the factor, and moved between the two
    ratios = [_llama3_frequency(frequency, LLAMA3_SCALING) / frequency for frequency in frequencies]
    assert ratios[0] == 1.0 and ratios[-1] == 1 / 8 and any(1 / 8 < ratio < 1 for ratio in ratios)


def _yarn_frequency(index: int, head_dim: int, base: float, scaling: RotaryScaling) -> float:
    """YaRN's frequency of the feature pair ``index``: divided below its ramp, kept above it, mixed along it."""

    original = scaling.original_max_position_embeddings
    assert original is not None

    def pair_turning(rotations: float) -> float:
        return head_dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

    low, high = pair_turning(scaling.beta_fast or 32), pair_turning(scaling.beta_slow or 1)
    if scaling.truncate is not False:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    divided = min(max((index - low) / (high - low), 0.0), 1.0)
    frequency = base ** (-2 * index / head_dim)
    return frequency / scaling.factor * divided + frequency * (1 - divided)


def test_dynamic_yarn_and_longrope_scaling_give_their_frequencies_and_attention_factors() -> None:
    head_dim, base = 16, 10000.0
    pairs = range(head_dim // 2)
    frequencies = [base ** (-2 * index / head_dim) for index in pairs]

    def check(
        scaling: RotaryScaling, positions: list[Any], row: int, expected: list[float], attention: float = 1.0
    ) -> None:
        # The angles of the last position of ``row`` against the expected frequencies
        cos, sin = rotary_angles(
            torch.tensor(positions), head_dim=head_dim, base=base, dtype=torch.float64, scaling=scaling
        )
        if cos.dim() == 3:
            cos, sin, position = cos[row], sin[row], positions[row][-1]
        else:
            position = positions[-1]
        angles = torch.tensor([position * frequency for frequency in expected], dtype=torch.float64)
        angles = torch.cat((angles, angles))
        torch.testing.assert_close(cos[-1], attention * angles.cos(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sin[-1], attention * angles.sin(), rtol=1e-5, atol=1e-5)

    # YaRN keeps the fast frequencies, divides the slow ones and moves those between
    yarn = RotaryScaling("yarn", 4.0, original_max_position_embeddings=64)
    expected = [_yarn_frequency(index, head_dim, base, yarn) for index in pairs]
    check(yarn, [5], 0, expected, 0.1 * math.log(4.0) + 1)
    ratios = [scaled / frequency for scaled, frequency in zip(expected, frequencies, strict=True)]
    assert ratios[0] == 1.0 and ratios[-1] == pytest.approx(0.25) and any(0.25 < ratio < 1 for ratio in ratios[1:-1])
    tuned = RotaryScaling(
        "yarn",
        4.0,
        original_max_position_embeddings=64,
        beta_fast=8.0,
        beta_slow=2.0,
        mscale=0.5,
        mscale_all_dim=1.0,
        truncate=False,
    )
    expected = [_yarn_frequency(index, head_dim, base, tuned) for index in pairs]
    check(tuned, [5], 0, expected, (0.05 * math.log(4.0) + 1) / (0.1 * math.log(4.0) + 1))
    check(replace(tuned, attention_factor=1.5), [5], 0, expected, 1.5)

    # Dynamic scaling raises the base once a call's positions pass the original context, and the
    # call's largest position counts for every sequence in it
    dynamic = RotaryScaling("dynamic", 2.0, original_max_position_embeddings=8)
    check(dynamic, list(range(8)), 0, frequencies)
    scaled_base = base * (2.0 * 12 / 8 - 1) ** (head_dim / (head_dim - 2))
    scaled = [scaled_base ** (-2 * index / head_dim) for index in pairs]
    check(dynamic, list(range(12)), 0, scaled)
    check(dynamic, [[0, 1, 2], [9, 10, 11]], 0, scaled)

    # LongRoPE divides each frequency by a factor of its own, short or long
    short = tuple(1.0 + index / 10 for index in pairs)
    long = tuple(2.0 + index for index in pairs)
    longrope = RotaryScaling("longrope", 4.0, original_max_position_embeddings=8, short_factor=short, long_factor=long)
    attention = math.sqrt(1 + math.log(4.0) / math.log(8))
    check(longrope, list(range(8)), 0, [f / s for f, s in zip(frequencies, short, strict=True)], attention)
    check(longrope, list(range(9)), 0, [f / s for f, s in zip(frequencies, long, strict=True)], attention)
    check(replace(longrope, factor=1.0), list(range(8)), 0, [f / s for f, s in zip(frequencies, short, strict=True)])


@pytest.mark.parametrize("default_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["dynamic", "llama3", "linear", "yarn", "longrope"])
def test_scaled_rotary_frequencies_are_float32_under_another_default_dtype(
    kind: str, default_dtype: torch.dtype
) -> None:
    # Dynamic scaling at 300 positions raises the base past float16's largest number
    head_dim, positions = 64, torch.arange(300)
    fields: dict[str, Any] = {"kind": kind, "factor": 4.0}
    if kind != "linear":
        fields["original_max_position_embeddings"] = 64
    if kind == "llama3":
        fields |= {"low_freq_factor": 1.0, "high_freq_factor": 4.0}
    if kind == "longrope":
        fields |= {"short_factor": [1.0] * (head_dim // 2), "long_factor": [4.0] * (head_dim // 2)}
    scaling = RotaryScaling.from_value(fields)
    expected = rotary_angles(positions, head_dim=head_dim, base=10000.0, dtype=torch.float32, scaling=scaling)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        angles = rotary_angles(positions, head_dim=head_dim, base=10000.0, dtype=torch.float32, scaling=scaling)
    finally:
        torch.set_default_dtype(previous)
    for given, wanted in zip(angles, expected, strict=True):
        assert torch.equal(given, wanted)


def test_scalings_with_lists_of_factors_are_saved_as_lists(tmp_path: Path) -> None:
    longrope = RotaryScaling(
        "longrope", 2.0, original_max_position_embeddings=8, short_factor=[1.0, 1.5], long_factor=(2, 3.0)
    )
    assert longrope.short_factor == (1.0, 1.5) and longrope.long_factor == (2.0, 3.0)
    config = longrope.to_config()
    assert config["short_factor"] == [1.0, 1.5] and config["long_factor"] == [2.0, 3.0]
    assert RotaryScaling.from_value(config) == longrope
    node = _layer(CausalEncoderLayer, rotary=True, rotary_scaling=longrope)
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert isinstance(loaded, CausalEncoderLayer) and loaded.rotary_scaling == longrope
    assert loaded.to_persisted_config() == node.to_persisted_config() and loaded.state_id == node.state_id


def test_rotary_scaling_is_saved_as_its_fields_and_changes_only_scaled_layers() -> None:
    assert LLAMA3_SCALING.to_config() == OPTIONS["scaled_rotary"]["rotary_scaling"]
    assert RotaryScaling.from_value(LLAMA3_SCALING.to_config()) == LLAMA3_SCALING
    assert RotaryScaling("linear", 2).to_config() == {"kind": "linear", "factor": 2.0}
    scaled = _layer(CausalEncoderLayer, **OPTIONS["scaled_rotary"])
    plain = _layer(CausalEncoderLayer, rotary=True, rotary_base=5e5)
    x = torch.randn(1, 12, D_MODEL)
    with torch.no_grad():
        scaled_output = scaled(x, None, make_causal_mask(12))[0]
        plain_output = plain(x, None, make_causal_mask(12))[0]
    # The first position turns by no angle, so only later ones differ
    torch.testing.assert_close(scaled_output[:, 0], plain_output[:, 0])
    assert not torch.allclose(scaled_output[:, 1:], plain_output[:, 1:])


def test_rotary_positions_turn_feature_pairs_half_a_head_apart() -> None:
    # Position 1 turns the first pair, features 0 and 2 of a 4-feature head, by 1 radian and the
    # second, features 1 and 3, by base ** -0.5 radians
    cos, sin = rotary_angles(torch.tensor([1]), head_dim=4, base=100.0, dtype=torch.float32)
    turned = apply_rotary(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]), cos, sin)
    torch.testing.assert_close(turned[0], torch.tensor([math.cos(1), 0.0, math.sin(1), 0.0]))
    torch.testing.assert_close(turned[1], torch.tensor([0.0, math.cos(0.1), 0.0, math.sin(0.1)]))


@pytest.mark.parametrize("name", list(OPTIONS))
def test_causal_layers_with_options_compute_the_same_on_both_padding_sides(name: str) -> None:
    layer = _layer(CausalEncoderLayer, **OPTIONS[name])
    x = torch.randn(3, 7, D_MODEL)
    pad_mask = _right_padded([7, 5, 2], 7)
    causal_mask = make_causal_mask(7)

    with torch.no_grad():
        any_side = layer(x, pad_mask, causal_mask)[0]
        layer.padding_side = "right"
        right_side = layer(x, pad_mask, causal_mask)[0]

    torch.testing.assert_close(right_side[~pad_mask], any_side[~pad_mask], rtol=1e-5, atol=1e-6)
    assert torch.isfinite(any_side).all()


@pytest.mark.parametrize("name", [name for name, options in OPTIONS.items() if "sliding_window" not in options])
def test_encoder_layers_with_options_mask_padding_and_empty_rows(name: str) -> None:
    layer = _layer(EncoderLayer, **OPTIONS[name])
    x = torch.randn(3, 5, D_MODEL)
    pad_mask = _right_padded([5, 3, 0], 5)

    with torch.no_grad():
        output = layer(x, pad_mask)[0]
        alone = layer(x[1:2, :3], None)[0]

    assert torch.isfinite(output).all()
    # A sequence's real positions see nothing of its padding
    torch.testing.assert_close(output[1, :3], alone[0], rtol=1e-5, atol=1e-6)


def test_rotary_attention_depends_only_on_distances_so_left_padding_changes_nothing() -> None:
    layer = _layer(CausalEncoderLayer, **OPTIONS["llama"])
    x = torch.randn(1, 4, D_MODEL)
    padded = torch.cat((torch.randn(1, 3, D_MODEL), x), dim=1)
    left_pad_mask = torch.tensor([[True] * 3 + [False] * 4])

    with torch.no_grad():
        unpadded = layer(x, torch.zeros(1, 4, dtype=torch.bool), make_causal_mask(4))[0]
        shifted = layer(padded, left_pad_mask, make_causal_mask(7))[0]

    torch.testing.assert_close(shifted[:, 3:], unpadded, rtol=1e-5, atol=1e-6)


def test_sliding_windows_hide_the_positions_before_them() -> None:
    windowed = _layer(CausalEncoderLayer, **OPTIONS["mistral"])
    full = _layer(
        CausalEncoderLayer, **{key: value for key, value in OPTIONS["mistral"].items() if key != "sliding_window"}
    )
    x = torch.randn(2, 8, D_MODEL)
    pad_mask = _right_padded([8, 6], 8)
    distance = torch.arange(8)[:, None] - torch.arange(8)[None, :]

    with torch.no_grad():
        output = windowed(x, pad_mask, make_causal_mask(8))[0]
        # The same layer without the window, given the window as its mask
        expected = full(x, pad_mask, (distance < 0) | (distance >= 3))[0]
        unwindowed = full(x, pad_mask, make_causal_mask(8))[0]

    torch.testing.assert_close(output, expected)
    # The first three positions see all they would without the window, later ones less
    torch.testing.assert_close(output[:, :3], unwindowed[:, :3])
    assert not torch.allclose(output[:, 3:], unwindowed[:, 3:])
    with pytest.raises(ValueError, match="sliding_window needs causal attention"):
        EncoderLayer(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, sliding_window=3)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_kv_heads": 3}, "num_kv_heads=3 must divide num_heads=4"),
        ({"num_kv_heads": 0}, "num_kv_heads must be None or an integer >= 1"),
        ({"num_kv_heads": True}, "num_kv_heads must be None or an integer >= 1"),
        ({"head_dim": 5, "rotary": True}, "rotary positions need an even head_dim, got 5"),
        ({"rotary_dim": 2}, "rotary_dim needs rotary=True"),
        ({"rotary": True, "rotary_dim": 0}, "rotary_dim must be None or an integer >= 1"),
        ({"rotary": True, "rotary_dim": 3}, "rotary_dim must be even and at most head_dim=4, got 3"),
        ({"rotary": True, "rotary_dim": 6}, "rotary_dim must be even and at most head_dim=4, got 6"),
        ({"head_dim": 2.0}, "head_dim must be None or an integer >= 1"),
        ({"rotary": 1}, "rotary must be True or False"),
        ({"qk_norm": "yes"}, "qk_norm must be True or False"),
        ({"rotary_base": 0}, "rotary_base must be a finite number > 0"),
        ({"rotary_base": float("inf")}, "rotary_base must be a finite number > 0"),
        ({"norm": "batch"}, r"norm must be one of \['layer', 'rms'\]"),
        ({"norm_eps": -1e-6}, "norm_eps must be a finite number > 0"),
        ({"gated_ffn": True, "activation": "swish"}, "activation must be one of"),
        ({"ffn_bias": None}, "ffn_bias must be True or False"),
        ({"attention_out_bias": "no"}, "attention_out_bias must be True or False"),
        ({"sliding_window": 0}, "sliding_window must be None or an integer >= 1"),
        ({"sliding_window": True}, "sliding_window must be None or an integer >= 1"),
        ({"rotary_scaling": {"kind": "linear", "factor": 2.0}}, "rotary_scaling needs rotary=True"),
        (
            {"rotary": True, "rotary_scaling": {"kind": "proportional", "factor": 2.0}},
            "rotary_scaling kind must be one of",
        ),
        (
            {"rotary": True, "rotary_scaling": {"kind": "yarn", "factor": 2.0}},
            "yarn rotary_scaling needs original_max_position_embeddings",
        ),
        (
            {"rotary": True, "rotary_scaling": {"kind": "dynamic", "factor": 2.0, "beta_fast": 4.0}},
            "dynamic rotary_scaling takes no beta_fast",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "yarn",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "beta_slow": 0,
                },
            },
            "beta_slow must be a finite number > 0",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {"kind": "yarn", "factor": 2.0, "original_max_position_embeddings": 8, "truncate": 1},
            },
            "truncate must be True or False",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "short_factor": [1.0, 1.0],
                    "long_factor": [1.0],
                },
            },
            "short_factor and long_factor must be equally long, got 2 and 1",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "short_factor": [],
                    "long_factor": [],
                },
            },
            "short_factor must be a non-empty list",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "short_factor": [1.0, -1.0],
                    "long_factor": [1.0, 1.0],
                },
            },
            "short_factor must be a finite number > 0",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "short_factor": [1.0],
                    "long_factor": [1.0],
                },
            },
            r"one short_factor and long_factor per pair of turning features, head_dim // 2 = 2; got 1",
        ),
        (
            {
                "rotary": True,
                "rotary_dim": 2,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 8,
                    "short_factor": [1.0, 1.0],
                    "long_factor": [1.0, 1.0],
                },
            },
            r"per pair of turning features, rotary_dim // 2 = 1; got 2",
        ),
        (
            {
                "rotary": True,
                "rotary_scaling": {
                    "kind": "longrope",
                    "factor": 2.0,
                    "original_max_position_embeddings": 1,
                    "short_factor": [1.0, 1.0],
                    "long_factor": [1.0, 1.0],
                },
            },
            "needs original_max_position_embeddings > 1 for its default attention_factor",
        ),
        (
            {
                "rotary": True,
                "head_dim": 2,
                "rotary_scaling": {"kind": "dynamic", "factor": 2.0, "original_max_position_embeddings": 8},
            },
            "dynamic rotary_scaling needs head_dim > 2, got 2",
        ),
        ({"rotary": True, "rotary_scaling": {"kind": "linear", "factor": 0}}, "factor must be a finite number > 0"),
        ({"rotary": True, "rotary_scaling": {"kind": "linear"}}, "rotary_scaling needs a kind and a factor"),
        ({"rotary": True, "rotary_scaling": {"kind": "linear", "factor": 2.0, "beta": 1}}, "has no field 'beta'"),
        ({"rotary": True, "rotary_scaling": [2.0]}, "rotary_scaling must be None, a RotaryScaling or a mapping"),
        (
            {"rotary": True, "rotary_scaling": {"kind": "linear", "factor": 2.0, "low_freq_factor": 1.0}},
            "linear rotary_scaling takes no low_freq_factor",
        ),
        (
            {"rotary": True, "rotary_scaling": {"kind": "llama3", "factor": 8.0, "low_freq_factor": 1.0}},
            "llama3 rotary_scaling needs high_freq_factor, original_max_position_embeddings",
        ),
        (
            {"rotary": True, "rotary_scaling": {**LLAMA3_SCALING.to_config(), "high_freq_factor": 1.0}},
            "high_freq_factor must be greater than low_freq_factor",
        ),
        (
            {"rotary": True, "rotary_scaling": {**LLAMA3_SCALING.to_config(), "original_max_position_embeddings": 0.5}},
            "original_max_position_embeddings must be None or an integer >= 1",
        ),
    ],
)
def test_layers_refuse_invalid_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CausalEncoderLayer(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, **options)


def test_heads_of_odd_size_turn_an_even_number_of_their_features() -> None:
    layer = _layer(CausalEncoderLayer, rotary=True, head_dim=5, rotary_dim=4)
    attention = layer.self_attn
    assert isinstance(attention, GroupedQueryAttention) and attention.rotary_dim == 4
    assert "rotary_dim=4" in repr(attention)
    x = torch.randn(2, 6, D_MODEL)
    blocked = make_causal_mask(6)[None].expand(2, -1, -1)
    with torch.no_grad():
        torch.testing.assert_close(
            attention(x, attn_mask=make_causal_mask(6)),
            _reference_attention(attention, x, blocked),
            rtol=1e-4,
            atol=1e-5,
        )
    # A rotary_dim of the whole head is no option
    full = _layer(CausalEncoderLayer, rotary=True, rotary_dim=D_MODEL // HEADS)
    assert full.rotary_dim is None and "rotary_dim" not in full.to_persisted_config()


def test_heads_need_not_divide_d_model_with_a_head_size_of_their_own() -> None:
    with pytest.raises(ValueError, match="d_model=15 must be divisible by num_heads=4 unless head_dim is given"):
        EncoderLayer(name="layer", d_model=15, num_heads=4, d_ff=8, num_kv_heads=2)
    layer = EncoderLayer(name="layer", d_model=15, num_heads=4, d_ff=8, head_dim=8)
    assert layer(torch.randn(2, 3, 15))[0].shape == (2, 3, 15)


def test_norm_nodes_and_positions_without_a_table() -> None:
    rms = RMSNormNode(name="norm", normalized_shape=D_MODEL, eps=1e-6)
    config = rms.to_persisted_config()
    assert config == {"normalized_shape": D_MODEL, "eps": 1e-6}
    assert RMSNormNode.from_persisted_config(name="loaded", payload=config).to_persisted_config() == config
    x = torch.randn(2, 3, D_MODEL)
    torch.testing.assert_close(rms(x)[0], x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6))
    with pytest.raises(ValueError, match="RMSNormNode 'norm' expected last dim 16"):
        rms.configure_from_schema([3, 8])
    with pytest.raises(ValueError, match="eps must be a finite number > 0"):
        RMSNormNode(name="norm", normalized_shape=D_MODEL, eps=0.0)

    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=8, encoding="none")
    assert positions.model is not None and positions.model.state_dict() == {}
    assert torch.equal(positions(x)[0], x)
    assert positions.to_persisted_config()["encoding"] == "none"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rms_norms_cast_back_before_their_weight_as_llama_does(dtype: torch.dtype) -> None:
    layer = _layer(CausalEncoderLayer, norm="rms", norm_eps=1e-6, qk_norm=True)
    norms = {
        "layer": layer.norm1,
        "qk_norm": cast(torch.nn.Module, cast(GroupedQueryAttention, layer.self_attn).q_norm),
        "node": cast(torch.nn.Module, RMSNormNode(name="norm", normalized_shape=D_MODEL, eps=1e-6).model),
    }
    for name, norm in norms.items():
        assert isinstance(norm, LlamaRMSNorm), name
        norm = norm.to(dtype)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        x = (torch.randn(8, 64, norm.normalized_shape[0]) * 3).to(dtype)
        # Transformers' LlamaRMSNorm: normalise in float32, cast back, then multiply by the weight
        upcast = x.float()
        expected = norm.weight * (upcast * torch.rsqrt(upcast.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dtype)
        assert torch.equal(norm(x), expected), name


# Builders and language models


def test_builders_pass_the_options_to_every_layer_and_the_trailing_norm() -> None:
    options = OPTIONS["qwen3"]
    layer_options = {key: value for key, value in options.items() if key != "activation"}
    causal = build_causal_encoder_nodes(
        d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, num_encoder_layers=2, activation="silu", **layer_options
    )
    encoder = build_shared_encoder_nodes(
        d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, num_encoder_layers=2, activation="silu", **layer_options
    )
    for nodes in (causal, encoder):
        layers = [node for node in nodes.values() if isinstance(node, EncoderLayer)]
        assert len(layers) == 2
        assert all(layer.qk_norm and layer.rotary and layer.num_kv_heads == 1 for layer in layers)
        trailing = nodes["encoder_ln"]
        assert isinstance(trailing, RMSNormNode) and trailing.eps == 1e-6

    layer_norm = build_norm_node("norm", d_model=D_MODEL)
    assert isinstance(layer_norm, LayerNormNode) and layer_norm.eps == 1e-5


def test_builders_give_the_sliding_window_to_the_layers_named() -> None:
    sizes: dict[str, Any] = {"d_model": D_MODEL, "num_heads": HEADS, "d_ff": D_FF}
    nodes = build_causal_encoder_nodes(**sizes, num_encoder_layers=3, sliding_window=4, windowed_layers=[0, 2])
    windows = [node.sliding_window for node in nodes.values() if isinstance(node, CausalEncoderLayer)]
    assert windows == [4, None, 4]
    nodes = build_causal_encoder_nodes(**sizes, num_encoder_layers=2, sliding_window=4)
    assert [node.sliding_window for node in nodes.values() if isinstance(node, CausalEncoderLayer)] == [4, 4]
    with pytest.raises(ValueError, match="windowed_layers needs a sliding_window"):
        build_causal_encoder_nodes(**sizes, num_encoder_layers=2, windowed_layers=[0])
    with pytest.raises(ValueError, match=r"windowed_layers must hold layer indices in \[0, 2\); got \[2\]"):
        build_causal_encoder_nodes(**sizes, num_encoder_layers=2, sliding_window=4, windowed_layers=[2])


@pytest.mark.parametrize("spec_name", list(SPECS))
def test_lm_in_the_layout_of_open_models(spec_name: str) -> None:
    spec = SPECS[spec_name]
    lm = _lm(spec)

    positions = lm.nodes["text_pos"]
    assert isinstance(positions, PositionalEncodingNode) and positions.encoding == "none"
    assert isinstance(lm.nodes["text_encoder_ln"], RMSNormNode)
    head = lm.nodes["lm_head"]
    if spec.tie_embeddings:
        assert isinstance(head, TiedTokenProjectionNode)
    else:
        assert isinstance(head, FullyConnectedNode) and head.model is not None
        assert head.model.bias is None and tuple(head.model.weight.shape) == (VOCAB, D_MODEL)
    layer = lm.nodes["text_encoder_0"]
    assert isinstance(layer, CausalEncoderLayer) and layer.rotary and layer.gated_ffn
    with torch.no_grad():
        logits = lm(**_lm_inputs(spec, [12, 7]))["logits"]
    assert logits.shape == (2, 12, VOCAB) and torch.isfinite(logits).all()


@pytest.mark.parametrize("spec_name", list(SPECS))
def test_cached_calls_of_open_models_compute_what_the_whole_sequence_computes(spec_name: str) -> None:
    spec = SPECS[spec_name]
    lm = _lm(spec)
    inputs = _lm_inputs(spec, [9, 9, 9])
    sequences, prompt_lengths = inputs["input_ids"][:, :9], [5, 2, 7]
    cache = KVCache(lm, batch_size=3, max_len=10)
    # The cache holds the key and value heads only
    head_dim = spec.effective_head_dim()
    assert [tuple(keys.shape) for keys in cache._keys] == [(3, spec.num_kv_heads, 10, head_dim)] * 2

    cached = torch.full((3, 9, VOCAB), float("nan"))
    prompts = torch.zeros(3, 7, dtype=torch.long)
    for row, count in enumerate(prompt_lengths):
        prompts[row, :count] = sequences[row, :count]
    with torch.no_grad():
        output = cache.network(
            input_ids=prompts, pad_mask=_right_padded(prompt_lengths, 7), causal_mask=make_causal_mask(7)
        )["logits"]
        for row, count in enumerate(prompt_lengths):
            cached[row, :count] = output[row, :count]
        for step in range(9 - min(prompt_lengths)):
            positions = [count + step for count in prompt_lengths]
            tokens = torch.tensor([[sequences[row, min(position, 8)]] for row, position in enumerate(positions)])
            pad_mask = torch.tensor([[position >= 9] for position in positions])
            output = cache.network(input_ids=tokens, pad_mask=pad_mask, causal_mask=make_causal_mask(1))["logits"]
            for row, position in enumerate(positions):
                if position < 9:
                    cached[row, position] = output[row, 0]
        full = lm(**inputs)["logits"][:, :9]

    torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-5)


def _cached_logits(
    cache: KVCache, sequences: torch.Tensor, prompt_lengths: list[int], calls: list[int]
) -> torch.Tensor:
    """Logits of ``sequences`` from ``cache``: right-padded prompts, then calls of ``calls`` tokens per sequence.

    The last of ``calls`` repeats until every sequence is whole; a sequence that is whole
    already, or that a call would take past its end, gets padding there.
    """

    batch_size, seq_len = sequences.shape
    cached = torch.full((batch_size, seq_len, VOCAB), float("nan"))
    held = [0] * batch_size
    sizes = iter([max(prompt_lengths), *calls])
    with torch.no_grad():
        while min(held) < seq_len:
            size = next(sizes, calls[-1])
            ends = [
                min(seq_len, count + (prompt_lengths[row] if count == 0 else size)) for row, count in enumerate(held)
            ]
            tokens = torch.zeros(batch_size, size, dtype=torch.long)
            for row, (count, end) in enumerate(zip(held, ends, strict=True)):
                tokens[row, : end - count] = sequences[row, count:end]
            pad_mask = _right_padded([end - count for count, end in zip(held, ends, strict=True)], size)
            output = cache.network(input_ids=tokens, pad_mask=pad_mask, causal_mask=make_causal_mask(size))["logits"]
            for row, (count, end) in enumerate(zip(held, ends, strict=True)):
                cached[row, count:end] = output[row, : end - count]
            held = ends
    return cached


@pytest.mark.parametrize("spec_name", ["mistral", "qwen2_windowed"])
def test_rolling_buffers_keep_only_the_window_and_compute_what_the_whole_sequence_computes(spec_name: str) -> None:
    spec = SPECS[spec_name]
    lm = _lm(spec)
    inputs = _lm_inputs(spec, [12, 12, 12])
    # Sequences of 8 positions, so that padded calls of up to 4 tokens fit into the cache
    sequences = inputs["input_ids"][:, :8]
    with torch.no_grad():
        full = lm(**inputs)["logits"][:, :8]
    cache = KVCache(lm, batch_size=3, max_len=12, rolling_windows=True)
    # The windowed layers hold their window of 3 positions and one more, the others every position
    windowed = [layer.sliding_window is not None for layer in cache._layers]
    assert [keys.shape[2] for keys in cache._keys] == [4 if rolls else 12 for rolls in windowed]
    assert [cache.rolls(layer) for layer in cache._layers] == windowed
    assert "rolling_windows=True" in repr(cache)

    # Prompts longer and shorter than the window, calls of several tokens once the buffers have
    # wrapped, single tokens, and padding in every kind of call
    torch.testing.assert_close(_cached_logits(cache, sequences, [7, 2, 5], [3, 1]), full, rtol=1e-4, atol=1e-5)
    # The stale slots of the earlier sequences are hidden after a reset
    cache.reset()
    torch.testing.assert_close(_cached_logits(cache, sequences, [1, 4, 3], [2, 4, 1]), full, rtol=1e-4, atol=1e-5)
    # A window that reaches every position of the cache keeps the buffer of max_len
    short = KVCache(lm, batch_size=3, max_len=3, rolling_windows=True)
    assert [keys.shape[2] for keys in short._keys] == [3, 3] and not any(short.rolls(layer) for layer in short._layers)
    with pytest.raises(ValueError, match="rolling_windows must be True or False, got 1"):
        KVCache(lm, batch_size=3, max_len=12, rolling_windows=1)  # type: ignore[arg-type]


@pytest.mark.usefixtures("_fresh_compiler_caches")
def test_compiled_steps_with_rolling_buffers_generate_the_tokens_of_a_full_cache() -> None:
    lm = _lm(MISTRAL_SPEC)
    inputs = _lm_inputs(MISTRAL_SPEC, [5, 2, 4])
    input_ids, pad_mask = inputs["input_ids"][:, :5], inputs["pad_mask"][:, :5]
    expected, _ = generate(lm, input_ids, pad_mask=pad_mask, max_new_tokens=7)

    cache = KVCache(lm, batch_size=3, max_len=11, rolling_windows=True)
    cache.compile(backend="aot_eager", fullgraph=True)
    tokens, _ = generate(lm, input_ids, pad_mask=pad_mask, max_new_tokens=7, cache=cache)
    assert torch.equal(tokens, expected)


@pytest.mark.parametrize("spec_name", list(SPECS))
def test_generate_greedily_extends_prompts_of_open_models(spec_name: str) -> None:
    spec = SPECS[spec_name]
    lm = _lm(spec)
    inputs = _lm_inputs(spec, [5, 2, 4])
    input_ids, pad_mask = inputs["input_ids"][:, :5], inputs["pad_mask"][:, :5]

    tokens, _ = generate(lm, input_ids, pad_mask=pad_mask, max_new_tokens=5)

    # Recomputed from whole sequences, right-padded to the network's length
    for row, length in enumerate([5, 2, 4]):
        sequence = input_ids[row, :length].tolist()
        for _ in range(5):
            ids = torch.zeros(1, spec.max_seq_len, dtype=torch.long)
            ids[0, : len(sequence)] = torch.tensor(sequence)
            with torch.no_grad():
                logits = lm(
                    input_ids=ids,
                    pad_mask=_right_padded([len(sequence)], spec.max_seq_len),
                    causal_mask=make_causal_mask(spec.max_seq_len),
                )["logits"]
            sequence.append(int(logits[0, len(sequence) - 1].argmax()))
        assert tokens[row].tolist() == sequence[length:]


@pytest.fixture
def _fresh_compiler_caches() -> Any:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _train_step(lm: Network, call: Callable[..., Any], inputs: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    lm.zero_grad(set_to_none=True)
    torch.manual_seed(1)
    logits = call(**inputs)["logits"]
    logits[~inputs["pad_mask"]].square().mean().backward()
    grads = [parameter.grad for _, parameter in lm.named_parameters()]
    assert all(grad is not None for grad in grads)
    return [logits.detach(), *(grad for grad in grads if grad is not None)]


@pytest.mark.usefixtures("_fresh_compiler_caches")
@pytest.mark.parametrize("padding_side", ["any", "right"])
@pytest.mark.parametrize("spec_name", list(SPECS))
def test_open_models_compile_to_one_graph_that_trains_like_eager(spec_name: str, padding_side: str) -> None:
    spec = replace(SPECS[spec_name], attention_dropout_p=0.1, embedding_dropout_p=0.1, padding_side=padding_side)
    eager_lm, compiled_lm = _lm(spec), _lm(spec)
    eager_lm.train()
    compiled_lm.train()
    # fullgraph=True raises on any graph break, so the whole forward pass is one graph.
    compiled = torch.compile(compiled_lm, backend="aot_eager", fullgraph=True)
    inputs = _lm_inputs(spec, [12, 8])

    for actual, expected in zip(
        _train_step(compiled_lm, compiled, inputs), _train_step(eager_lm, eager_lm, inputs), strict=True
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("_fresh_compiler_caches")
@pytest.mark.parametrize("spec_name", list(SPECS))
def test_a_compiled_cache_of_an_open_model_steps_in_one_graph_written_in_place(spec_name: str) -> None:
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func

    targets: list[list[str]] = []

    def record(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., object]:
        targets.append([str(node.target) for node in graph.graph.nodes if node.op == "call_function"])
        return make_boxed_func(graph.forward)

    spec = SPECS[spec_name]
    lm = _lm(spec)
    inputs = _lm_inputs(spec, [4, 2])
    prompts, pad_mask = inputs["input_ids"][:, :4], inputs["pad_mask"][:, :4]
    expected, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6)
    cache = KVCache(lm, batch_size=2, max_len=10)
    cache.compile(backend=aot_autograd(fw_compiler=record), fullgraph=True)

    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6, cache=cache)

    assert torch.equal(tokens, expected)
    # One graph for every step, writing the keys and values of both layers into the buffers
    assert len(targets) == 1
    assert targets[0].count("aten.index_put.default") == 4
    assert not any("scatter" in target for target in targets[0])


def test_open_models_survive_a_save_and_load(tmp_path: Path) -> None:
    lm = _lm(LLAMA_SPEC)
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    inputs = _lm_inputs(LLAMA_SPEC, [12, 6])

    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], lm(**inputs)["logits"])
    layer = loaded.nodes["text_encoder_1"]
    assert isinstance(layer, CausalEncoderLayer) and isinstance(layer.self_attn, GroupedQueryAttention)
    assert isinstance(loaded.nodes["text_encoder_ln"], RMSNormNode)

    node = _layer(CausalEncoderLayer, **OPTIONS["qwen3"])
    save_node(node, parts_dir=tmp_path)
    loaded_node = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded_node.to_persisted_config() == node.to_persisted_config()
    assert loaded_node.state_id == node.state_id


def test_gpt2_export_refuses_networks_with_the_options_of_open_models() -> None:
    gpt2_like = ModelFactorySpec(norm_first=True, positional_encoding="learned", embedding_scale=False)
    gpt2_state_dict(build_default_lm(gpt2_like))
    with pytest.raises(ValueError, match="multi-head attention with biases"):
        gpt2_state_dict(build_default_lm(replace(gpt2_like, num_kv_heads=1)))
    with pytest.raises(ValueError, match="'text_encoder_ln' must be a LayerNormNode"):
        gpt2_state_dict(build_default_lm(replace(gpt2_like, norm="rms")))


# Factory specs


def test_spec_fingerprints_stay_the_same_unless_an_option_is_set() -> None:
    # The fingerprints the specs had in NEUBAU 0.2.0, before the options and the dropout fields existed
    assert spec_fingerprint(ModelFactorySpec()) == "21308788cebffb30ee84b83a4c33a48c2b65c56af5a118d4dccc385bcbed7088"
    assert spec_fingerprint(MoeFactorySpec()) == "47df2c5619101e209f717876cdd4a0f8cf8e354056781b3d78745e5a40115405"
    assert spec_fingerprint(PopulationFactorySpec()) == (
        "9c4aaddf13009da39a8d61afc5ac67205b7f584e829adba9f52dd31bee17d949"
    )
    fingerprints = {spec_fingerprint(ModelFactorySpec())}
    for changes in (
        {"attention_dropout_p": 0.0},
        {"num_kv_heads": 1},
        {"norm": "rms"},
        {"tie_embeddings": False},
        {"positional_encoding": "rotary"},
        {"positional_encoding": "rotary", "rotary_dim": 2},
    ):
        fingerprints.add(spec_fingerprint(ModelFactorySpec(**changes)))
        fingerprints.add(spec_fingerprint(MoeFactorySpec(base=ModelFactorySpec(**changes))))
    assert len(fingerprints) == 13


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"num_kv_heads": 3}, "num_kv_heads must divide num_heads"),
        ({"num_kv_heads": 0}, "num_kv_heads must be an integer >= 1"),
        ({"head_dim": 0}, "head_dim must be an integer >= 1"),
        ({"positional_encoding": "rotary", "head_dim": 3}, "rotary positions need an even head size"),
        ({"rotary_dim": 2}, "rotary_dim needs positional_encoding='rotary'"),
        ({"positional_encoding": "rotary", "rotary_dim": 1}, "rotary_dim must be an integer >= 2"),
        ({"positional_encoding": "rotary", "rotary_dim": 6}, "rotary_dim must be even and at most the head size 4"),
        ({"rotary_base": -1.0}, "rotary_base must be finite and > 0"),
        (
            {"rotary_base": 5e5, "positional_encoding": "learned"},
            "rotary_base needs positional_encoding='rotary'; got rotary_base=500000.0 with positional_encoding='learned'",
        ),
        ({"qk_norm": 1}, "qk_norm must be bool"),
        ({"tie_embeddings": "no"}, "tie_embeddings must be bool"),
        ({"norm": "Layer"}, "ModelFactorySpec.norm must be one of"),
        ({"norm_eps": 0.0}, "norm_eps must be finite and > 0"),
        ({"attention_out_bias": 0}, "attention_out_bias must be bool"),
        ({"rotary_scaling": LLAMA3_SCALING}, "rotary_scaling needs positional_encoding='rotary'"),
        (
            {"positional_encoding": "rotary", "rotary_scaling": {"kind": "linear", "factor": 2.0}},
            "rotary_scaling must be None or a RotaryScaling",
        ),
        (
            {
                "positional_encoding": "rotary",
                "rotary_scaling": RotaryScaling(
                    "longrope", 2.0, original_max_position_embeddings=8, short_factor=(1.0,), long_factor=(1.0,)
                ),
            },
            "ModelFactorySpec: longrope rotary_scaling needs one short_factor and long_factor per pair",
        ),
        ({"sliding_window": 0}, "sliding_window must be an integer >= 1"),
        ({"sliding_window_layers": (0,)}, "sliding_window_layers needs sliding_window"),
        (
            {"sliding_window": 4, "sliding_window_layers": (1,)},
            r"distinct layer indices in \[0, num_encoder_layers=1\)",
        ),
        ({"sliding_window": 4, "sliding_window_layers": [0]}, "must be a tuple of distinct layer indices"),
        ({"num_encoder_layers": 2, "sliding_window": 4, "sliding_window_layers": (0, 0)}, "distinct layer indices"),
    ],
)
def test_specs_refuse_invalid_layer_options(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ModelFactorySpec(**changes)


def test_specs_scale_the_rotary_positions_of_text_layers_and_give_output_biases_apart() -> None:
    # Like the other options, these count in the fingerprint only where they are set
    fingerprints = {
        spec_fingerprint(spec)
        for spec in (LLAMA_SPEC, LLAMA31_SPEC, replace(LLAMA_SPEC, attention_out_bias=True), QWEN2_SPEC)
    }
    assert len(fingerprints) == 4
    networks = build_default_networks(replace(LLAMA31_SPEC, image_size=(8, 8), patch_size=4))
    text_layer = networks["lm"].nodes["text_encoder_0"]
    vision_layer = networks["image_cls"].nodes["image_cls_encoder_0"]
    assert isinstance(text_layer, CausalEncoderLayer) and text_layer.rotary_scaling == LLAMA3_SCALING
    assert isinstance(vision_layer, EncoderLayer) and vision_layer.rotary_scaling is None

    attention = _lm(QWEN2_SPEC).nodes["text_encoder_0"].self_attn  # type: ignore[attr-defined]
    assert attention.in_proj_bias is not None and attention.out_proj.bias is None


def test_specs_give_the_sliding_window_to_the_text_layers_named() -> None:
    fingerprints = {
        spec_fingerprint(spec) for spec in (LLAMA_SPEC, MISTRAL_SPEC, replace(MISTRAL_SPEC, sliding_window_layers=(1,)))
    }
    assert len(fingerprints) == 3
    networks = build_default_networks(replace(QWEN2_WINDOWED_SPEC, image_size=(8, 8), patch_size=4))
    windows = [getattr(networks["lm"].nodes[f"text_encoder_{index}"], "sliding_window") for index in range(2)]
    assert windows == [None, 3]
    # Vision layers attend in both directions, without the window
    assert getattr(networks["image_cls"].nodes["image_cls_encoder_0"], "sliding_window") is None


def test_specs_with_a_head_size_of_their_own_need_not_divide_d_model() -> None:
    spec = ModelFactorySpec(d_model=10, num_heads=4, head_dim=4)
    assert spec.effective_head_dim() == 4
    assert build_default_lm(spec).nodes["text_encoder_0"].head_dim == 4  # type: ignore[attr-defined]


def test_default_networks_take_the_layer_options_and_only_text_layers_turn_by_position() -> None:
    networks = build_default_networks(replace(LLAMA_SPEC, image_size=(8, 8), patch_size=4))
    text_layer = networks["lm"].nodes["text_encoder_0"]
    vision_layer = networks["image_cls"].nodes["image_cls_encoder_0"]
    assert isinstance(text_layer, CausalEncoderLayer) and text_layer.rotary
    assert isinstance(vision_layer, EncoderLayer) and not vision_layer.rotary
    assert vision_layer.num_kv_heads == 2 and vision_layer.gated_ffn and vision_layer.norm == "rms"
    # The multi-token heads keep projecting with the token embedding
    assert isinstance(networks["multi_token_lm"].nodes["mtp_head_0"], TiedTokenProjectionNode)


def test_language_models_of_one_state_share_an_untied_head() -> None:
    state = FactoryState()
    first, second = build_default_lm(LLAMA_SPEC, state), build_default_lm(LLAMA_SPEC, state)
    assert first.nodes["lm_head"] is second.nodes["lm_head"]
    assert build_default_lm(LLAMA_SPEC).nodes["lm_head"] is not first.nodes["lm_head"]
    build_default_multi_token_lm(LLAMA_SPEC, state)


def test_moe_family_takes_the_attention_and_norm_options() -> None:
    base = replace(LLAMA_SPEC, gated_ffn=False, ffn_bias=True, activation="gelu")
    torch.manual_seed(0)
    lm = build_moe_lm(MoeFactorySpec(base=base, num_experts=2, capacity_factor=0.0)).eval()
    layers = [node for node in lm.nodes.values() if isinstance(node, CausalEncoderLayer)]
    assert layers and all(layer.rotary and layer.num_kv_heads == 2 and layer.norm == "rms" for layer in layers)
    assert all(isinstance(node, RMSNormNode) for name, node in lm.nodes.items() if name.endswith("_ln"))
    inputs = _lm_inputs(base, [12, 12])
    prompts = inputs["input_ids"][:, :4]
    tokens, _ = generate(lm, prompts, max_new_tokens=4)
    assert tokens.shape == (2, 4)

    # The experts take the feed-forward options of the layers of open models, SwiGLU included
    swiglu = build_moe_lm(
        MoeFactorySpec(
            base=replace(base, gated_ffn=True, ffn_bias=False, activation="silu"), num_experts=2, capacity_factor=0.0
        )
    ).eval()
    mixtures = [node for node in swiglu.nodes.values() if isinstance(node, CausalEncoderLayer)]
    assert mixtures and all(
        isinstance(expert.model, GatedFeedForward) and expert.model.gate_up_proj.bias is None
        for layer in mixtures
        for expert in cast(SparseTopKMoELayerNode, layer.ffn_node).expert_nodes
    )
    assert generate(swiglu, prompts, max_new_tokens=4)[0].shape == (2, 4)

    # Every text layer of the MoE family takes the sliding window, or none
    windowed = build_moe_lm(MoeFactorySpec(base=replace(base, sliding_window=3), num_experts=2, capacity_factor=0.0))
    windowed_layers = [node for node in windowed.nodes.values() if isinstance(node, CausalEncoderLayer)]
    assert windowed_layers and all(layer.sliding_window == 3 for layer in windowed_layers)
    with pytest.raises(ValueError, match="base.sliding_window_layers must be None"):
        MoeFactorySpec(base=replace(base, sliding_window=3, sliding_window_layers=(0,)))


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"positional_encoding": "rotary"}, "positional_encoding='rotary'"),
        ({"num_kv_heads": 1}, "num_kv_heads"),
        ({"norm": "rms", "norm_eps": 1e-6}, "norm, norm_eps"),
        ({"gated_ffn": True}, "gated_ffn"),
        ({"attention_out_bias": False}, "attention_out_bias"),
        ({"sliding_window": 3}, "sliding_window"),
    ],
)
def test_population_family_refuses_the_layer_options(changes: dict[str, Any], named: str) -> None:
    with pytest.raises(ValueError, match=f"population layers take none of the layer options .* sets {named}"):
        PopulationFactorySpec(base=ModelFactorySpec(**changes))
    # An untied head and dropout change no population layer
    PopulationFactorySpec(base=ModelFactorySpec(tie_embeddings=False, attention_dropout_p=0.0))
