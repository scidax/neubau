"""Layer options of open models: rotary positions, SwiGLU, QK-norm, grouped-query attention and RMSNorm."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    GatedFeedForward,
    GroupedQueryAttention,
    PositionalEncodingNode,
    RMSNormNode,
)
from neubau.node_types.layer_modules import apply_rotary, rotary_angles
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
}


def _layer(layer_type: type[EncoderLayer], **options: Any) -> EncoderLayer:
    torch.manual_seed(0)
    layer = layer_type(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, norm_first=True, **options)
    assert layer.model is not None
    layer.model.eval()
    return layer


def _right_padded(lengths: list[int], seq_len: int) -> torch.Tensor:
    return torch.arange(seq_len)[None, :] >= torch.tensor(lengths)[:, None]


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

    grouped = any(key in options for key in ("num_kv_heads", "head_dim", "qk_norm", "rotary"))
    assert isinstance(layer.self_attn, GroupedQueryAttention if grouped else torch.nn.MultiheadAttention)
    assert isinstance(layer.ffn, GatedFeedForward if options.get("gated_ffn") else torch.nn.Sequential)
    rms = options.get("norm") == "rms"
    assert isinstance(layer.norm1, torch.nn.RMSNorm if rms else torch.nn.LayerNorm)
    assert (layer.self_attn.in_proj_bias is None) == (options.get("attention_bias") is False)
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
        half = head_dim // 2
        frequencies = attention.rotary_base ** (-torch.arange(half, dtype=torch.float64) * 2 / head_dim)
        turns = torch.polar(
            torch.ones(seq_len, half, dtype=torch.float64), torch.arange(seq_len)[:, None] * frequencies
        )

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            pairs = torch.complex(tensor[..., :half].double(), tensor[..., half:].double()) * turns[:, None, :]
            return torch.cat((pairs.real, pairs.imag), dim=-1).float()

        query, key = rotate(query), rotate(key)
    group = heads // kv_heads
    key, value = key.repeat_interleave(group, dim=2), value.repeat_interleave(group, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", query, key) / math.sqrt(head_dim)
    scores = scores.masked_fill(blocked[:, None], float("-inf"))
    attended = torch.einsum("bhts,bshd->bthd", scores.softmax(dim=-1), value)
    return attention.out_proj(attended.reshape(batch_size, seq_len, heads * head_dim))


@pytest.mark.parametrize("name", ["grouped_query", "multi_query_head_dim", "qk_norm", "rotary", "qwen3"])
def test_grouped_query_attention_computes_attention_with_shared_key_and_value_heads(name: str) -> None:
    options = {key: value for key, value in OPTIONS[name].items() if key in ("num_kv_heads", "head_dim", "qk_norm")}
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


@pytest.mark.parametrize("name", list(OPTIONS))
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


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_kv_heads": 3}, "num_kv_heads=3 must divide num_heads=4"),
        ({"num_kv_heads": 0}, "num_kv_heads must be None or an integer >= 1"),
        ({"num_kv_heads": True}, "num_kv_heads must be None or an integer >= 1"),
        ({"head_dim": 5, "rotary": True}, "rotary positions need an even head_dim, got 5"),
        ({"head_dim": 2.0}, "head_dim must be None or an integer >= 1"),
        ({"rotary": 1}, "rotary must be True or False"),
        ({"qk_norm": "yes"}, "qk_norm must be True or False"),
        ({"rotary_base": 0}, "rotary_base must be a finite number > 0"),
        ({"rotary_base": float("inf")}, "rotary_base must be a finite number > 0"),
        ({"norm": "batch"}, r"norm must be one of \['layer', 'rms'\]"),
        ({"norm_eps": -1e-6}, "norm_eps must be a finite number > 0"),
        ({"gated_ffn": True, "activation": "swish"}, "activation must be one of"),
        ({"ffn_bias": None}, "ffn_bias must be True or False"),
    ],
)
def test_layers_refuse_invalid_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CausalEncoderLayer(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, **options)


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
