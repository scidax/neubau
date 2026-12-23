"""Weight-only quantisation: quantised layers, and which modules of a network quantize replaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import torch

from neubau import (
    KVCache,
    Network,
    QuantizedLinear,
    generate,
    load_network,
    quantization,
    quantize,
    save_network,
    shard_network,
)
from neubau.builders.seq2seq_model import build_seq2seq_transformer_network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    build_default_lm,
    build_default_multi_token_lm,
    build_llama_lm,
    build_moe_lm,
)
from neubau.node_types import (
    CompositeNode,
    DecoderLayer,
    EncoderLayer,
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    OutputNode,
    SelfAttentionNode,
    SoftmaxGatingNode,
)
from neubau.node_types.layer_modules import GroupedQueryAttention, SplitProjectionAttention
from neubau.persistence.nodes import compute_node_state_id
from neubau.quantization import _grouped_query_attention, restore_quantization, saved_quantization
from neubau.utils import make_causal_mask, walk_child_nodes

DTYPES = [torch.float32, torch.bfloat16]
SPEC = ModelFactorySpec(vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_seq_len=12, num_encoder_layers=2)


def _lm() -> Network:
    torch.manual_seed(0)
    return build_default_lm(SPEC).eval()


def _weight(out_features: int, in_features: int, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    return (torch.randn(out_features, in_features) / in_features**0.5).to(dtype)


def _modules(network: Network, cls: type[torch.nn.Module]) -> list[torch.nn.Module]:
    return [module for module in network.modules() if type(module) is cls]


@pytest.mark.parametrize("dtype", DTYPES)
def test_8_bit_weights_lie_within_half_a_scale_of_the_weights(dtype: torch.dtype) -> None:
    weight = _weight(48, 96, dtype)
    layer = QuantizedLinear.from_weight(weight)

    assert layer.weight.dtype == torch.int8 and tuple(layer.weight.shape) == (48, 96)
    assert layer.scales.dtype == dtype and tuple(layer.scales.shape) == (48,)
    assert layer.zeros is None and layer.bias is None
    # Symmetric: the largest magnitude of every row is 127
    assert torch.all(layer.weight.abs().amax(dim=1) == 127)
    error = (layer.dequantized_weight(torch.float32) - weight.float()).abs()
    assert torch.all(error <= layer.scales.float()[:, None] / 2 * (1 + 1e-5))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("group_size", [16, 32])
def test_4_bit_weights_lie_within_half_a_scale_of_the_weights(dtype: torch.dtype, group_size: int) -> None:
    weight = _weight(48, 96, dtype)
    layer = QuantizedLinear.from_weight(weight, bits=4, group_size=group_size)

    groups = 96 // group_size
    assert layer.weight.dtype == torch.uint8 and tuple(layer.weight.shape) == (48, 48)
    assert layer.scales.dtype == dtype and tuple(layer.scales.shape) == (48, groups)
    assert layer.zeros is not None and layer.zeros.dtype == dtype and tuple(layer.zeros.shape) == (48, groups)
    scales = layer.scales.float().repeat_interleave(group_size, dim=1)
    error = (layer.dequantized_weight(torch.float32) - weight.float()).abs()
    # Scales and zero points rounded to bfloat16 can leave the ends of a group a little outside
    # the 16 values, by a fraction of the rounding error of the zero point
    slack = 1 + 1e-5 if dtype == torch.float32 else 1.02
    assert torch.all(error <= scales / 2 * slack)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_4_bit_groups_far_from_zero_lie_within_half_a_scale_of_the_weights(dtype: torch.dtype) -> None:
    # Groups far from zero, whose zero points round by more than half a scale: 1.0 and the next
    # bfloat16 value, and weights near 0.5. Rows 4 to 7 are centred on zero.
    torch.manual_seed(0)
    narrow = torch.tensor([1.0, 1.0078125]).repeat(2, 16)
    near_half = 0.5 + torch.randn(2, 32) / 1000
    centred = torch.randn(4, 32) / 4
    weight = torch.cat([narrow, near_half, centred]).to(dtype)
    layer = QuantizedLinear.from_weight(weight, bits=4, group_size=16)

    scales = layer.scales.float().repeat_interleave(16, dim=1)
    error = (layer.dequantized_weight(torch.float32) - weight.float()).abs()
    assert torch.all(error <= scales / 2 * (1 + 1e-5))
    # The scales of groups centred on zero stay a fifteenth of their range
    groups = weight[4:].float().reshape(4, 2, 16)
    expected = ((groups.amax(dim=-1) - groups.amin(dim=-1)) / 15).to(dtype)
    assert torch.equal(layer.scales[4:], expected)


@pytest.mark.parametrize("bits", [8, 4])
def test_small_float16_weights_keep_scales_below_its_smallest_normal_number(bits: int) -> None:
    # The largest weights of a row are near 0.003 and the groups span near 0.0004, so the scales
    # fall below 6.1e-5, float16's smallest normal number
    weight = _weight(48, 96, torch.float16) / (100 if bits == 8 else 1000)
    layer = QuantizedLinear.from_weight(weight, bits=bits, group_size=None if bits == 8 else 16)  # type: ignore[arg-type]

    assert torch.all(layer.scales.float() < torch.finfo(torch.float16).tiny)
    if bits == 8:
        assert torch.all(layer.weight.abs().amax(dim=1) == 127)
        scales = layer.scales.float()[:, None]
    else:
        groups = weight.float().reshape(48, 6, 16)
        expected = ((groups.amax(dim=-1) - groups.amin(dim=-1)) / 15).to(torch.float16)
        assert torch.equal(layer.scales, expected)
        scales = layer.scales.float().repeat_interleave(16, dim=1)
    error = (layer.dequantized_weight(torch.float32) - weight.float()).abs()
    assert torch.all(error <= scales / 2 * (1 + 1e-5))


def test_4_bit_weights_hold_two_values_a_byte_the_even_feature_in_the_high_bits() -> None:
    # Each group of 16 holds 0 to 15, so its scale is 1, its zero point 8 and its values the weights
    weight = torch.arange(16.0).repeat(3, 2)
    layer = QuantizedLinear.from_weight(weight, bits=4, group_size=16)

    assert layer.zeros is not None
    assert torch.equal(layer.scales, torch.ones(3, 2)) and torch.equal(layer.zeros, torch.full((3, 2), 8.0))
    assert layer.weight[0, :8].tolist() == [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]
    assert torch.equal(layer.dequantized_weight(), weight)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("bits", "group_size", "bound"), [(8, None, 0.01), (4, 32, 0.1), (4, 128, 0.12)])
def test_quantised_layers_compute_close_to_their_float_layers(
    dtype: torch.dtype, bits: int, group_size: int | None, bound: float
) -> None:
    torch.manual_seed(0)
    linear = torch.nn.Linear(256, 64).to(dtype)
    x = torch.randn(4, 7, 256, dtype=dtype)
    expected = linear(x)
    layer = QuantizedLinear.from_weight(linear.weight, linear.bias, bits=bits, group_size=group_size)  # type: ignore[arg-type]

    output = layer(x)
    assert output.dtype == dtype and output.shape == expected.shape
    assert layer.bias is linear.bias
    torch.testing.assert_close(
        output, torch.nn.functional.linear(x, layer.dequantized_weight(dtype), linear.bias), rtol=0.02, atol=0.02
    )
    assert ((output - expected).float().norm() / expected.float().norm()).item() < bound


@pytest.mark.parametrize("bias", [False, True])
def test_8_bit_layers_scale_the_output_of_one_row_and_the_weight_for_more(bias: bool) -> None:
    linear = torch.nn.Linear(64, 32, bias=bias)
    layer = QuantizedLinear.from_weight(linear.weight, linear.bias, bits=8)
    one_row = torch.randn(1, 1, 64)
    rows = torch.randn(4, 1, 64)
    weight, scales = layer.weight.to(torch.float32), layer.scales

    scaled_output = torch.nn.functional.linear(one_row, weight) * scales
    expected_one = scaled_output if linear.bias is None else scaled_output + linear.bias
    assert torch.equal(layer(one_row), expected_one)
    assert torch.equal(layer(rows), torch.nn.functional.linear(rows, weight * scales[:, None], linear.bias))
    # Compiled, one row keeps the first form only with Inductor's coordinate-descent tuning
    for tuning, expected in (
        (False, torch.nn.functional.linear(one_row, weight * scales[:, None], linear.bias)),
        (True, expected_one),
    ):
        torch._dynamo.reset()
        with torch._inductor.config.patch(coordinate_descent_tuning=tuning):
            assert torch.equal(torch.compile(layer, backend="eager")(one_row), expected)
    torch._dynamo.reset()


def test_a_cache_of_8_bit_layers_compiles_with_coordinate_descent_tuning() -> None:
    lm = quantize(_lm(), bits=8)
    layer = next(module for module in lm.modules() if isinstance(module, QuantizedLinear))
    tuning: list[bool] = []
    handle = layer.register_forward_pre_hook(
        lambda module, args: tuning.append(bool(torch._inductor.config.coordinate_descent_tuning))
    )
    prompts = torch.randint(0, SPEC.vocab_size, (2, 3))
    try:
        cache = KVCache(lm, batch_size=2, max_len=SPEC.max_seq_len)
        assert not cache.tunes_steps
        cache.compile(mode="reduce-overhead")
        assert cache.tunes_steps
        # Run eagerly, which leaves out the compilation but not the setting around the calls
        with torch.compiler.set_stance("force_eager"):
            generate(lm, prompts, max_new_tokens=2, cache=cache)
    finally:
        handle.remove()
        torch._dynamo.reset()
    # The prompt runs eagerly by itself, which compiles nothing, so without the setting; the step
    # runs with it
    assert tuning == [False, True]
    assert not torch._inductor.config.coordinate_descent_tuning

    # Other backends, Inductor options that set it, and networks without 8-bit layers leave it
    for network, options in (
        (lm, {"backend": "aot_eager"}),
        (lm, {"options": {"coordinate_descent_tuning": False}}),
        (quantize(_lm(), bits=4, group_size=16), {}),
        (_lm(), {}),
    ):
        cache = KVCache(network, batch_size=2, max_len=SPEC.max_seq_len)
        cache.compile(**options)
        assert not cache.tunes_steps
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_8_bit_layers_multiply_several_rows_without_pytorchs_int8_kernel() -> None:
    from torch._inductor.utils import run_and_get_code

    linear = torch.nn.Linear(768, 3072).to(device="cuda", dtype=torch.bfloat16)
    layer = QuantizedLinear.from_weight(linear.weight, linear.bias, bits=8)
    compiled = torch.compile(layer)
    x = torch.randn(16, 1, 768, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        output, code = run_and_get_code(compiled, x)
        assert not any("int8pack" in source for source in code)
        torch.testing.assert_close(output, layer(x), rtol=0.02, atol=0.02)
        # One row, compiled without coordinate-descent tuning
        torch._dynamo.reset()
        with torch._inductor.config.patch(coordinate_descent_tuning=False):
            output, code = run_and_get_code(torch.compile(layer), x[:1])
        assert not any("int8pack" in source for source in code)
        torch.testing.assert_close(output, layer(x[:1]), rtol=0.02, atol=0.02)
    torch._dynamo.reset()


def test_4_bit_layers_lay_out_their_weights_for_pytorchs_int4_kernel() -> None:
    if not hasattr(torch.ops.aten, "_weight_int4pack_mm_for_cpu"):
        pytest.skip("this PyTorch has no int4 kernel for CPUs")
    # 50 output features: the packed weight gains 14 rows of zero weights
    layer = QuantizedLinear.from_weight(_weight(50, 256, torch.bfloat16), bits=4, group_size=64)
    x = torch.randn(5, 256, dtype=torch.bfloat16)

    packed, scales_and_zeros = layer._int4_kernel_operands()
    assert tuple(packed.shape) == (64, 128) and tuple(scales_and_zeros.shape) == (4, 64, 2)
    values = torch.stack((packed >> 4, packed & 15), dim=-1).reshape(64, 256).to(torch.int32)
    cpu_packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(values, 8)
    output = torch.ops.aten._weight_int4pack_mm_for_cpu(x, cpu_packed, 64, scales_and_zeros)
    expected = torch.nn.functional.linear(x.float(), layer.dequantized_weight(torch.float32))
    torch.testing.assert_close(output[:, :50].float(), expected, rtol=0.02, atol=0.05)
    assert torch.equal(output[:, 50:], torch.zeros(5, 14, dtype=torch.bfloat16))
    # On a CPU the layer dequantises instead
    assert layer.int4_packed is None


def test_quantised_layers_change_the_dtype_of_their_scales_only() -> None:
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 32)
    x = torch.randn(3, 64)
    for bits, group_size in [(8, None), (4, 32)]:
        layer = QuantizedLinear.from_weight(linear.weight, linear.bias, bits=bits, group_size=group_size)  # type: ignore[arg-type]
        weight = layer.weight
        for dtype in (torch.bfloat16, torch.float16):
            layer.to(dtype)
            assert layer.weight.dtype == weight.dtype and torch.equal(layer.weight, weight)
            assert layer.scales.dtype == dtype and layer.bias is not None and layer.bias.dtype == dtype
            # 8-bit layers multiply the scales into the weight in float16, whose sums of products
            # with integer weights could overflow
            expected = torch.nn.functional.linear(x, layer.dequantized_weight(torch.float32), layer.bias.float())
            torch.testing.assert_close(layer(x.to(dtype)).float(), expected, rtol=0.02, atol=0.02)


def test_quantised_layers_refuse_bits_and_group_sizes_they_cannot_hold() -> None:
    with pytest.raises(ValueError, match=r"bits must be one of \[8, 4\], got 3"):
        QuantizedLinear(16, 8, bits=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bits must be one of"):
        QuantizedLinear(16, 8, bits=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size applies to bits=4 only"):
        QuantizedLinear(16, 8, group_size=8)
    with pytest.raises(ValueError, match="group_size must be None or an integer >= 1, got 0"):
        QuantizedLinear(16, 8, bits=4, group_size=0)
    with pytest.raises(ValueError, match="in_features=16 is not a multiple of group_size=32"):
        QuantizedLinear(16, 8, bits=4, group_size=32)
    with pytest.raises(ValueError, match="in_features=15 is odd"):
        QuantizedLinear(15, 8, bits=4, group_size=1)
    with pytest.raises(ValueError, match=r"expected a weight of shape \(8, 16\), got \(8, 12\)"):
        QuantizedLinear(16, 8)._quantize_from(torch.zeros(8, 12))


@pytest.mark.parametrize("bias", [True, False])
def test_grouped_query_attention_computes_what_the_multihead_attention_it_replaces_computes(bias: bool) -> None:
    torch.manual_seed(0)
    attention = torch.nn.MultiheadAttention(16, 4, bias=bias, batch_first=True).eval()
    x = torch.randn(2, 5, 16)
    key_padding_mask = torch.tensor([[False] * 5, [False, False, False, True, True]])
    expected, _ = attention(x, x, x, key_padding_mask=key_padding_mask, attn_mask=make_causal_mask(5))

    grouped = _grouped_query_attention(attention)
    output = grouped(x, key_padding_mask=key_padding_mask, attn_mask=make_causal_mask(5))
    torch.testing.assert_close(output, expected)
    assert grouped.in_proj_weight is attention.in_proj_weight and grouped.out_proj is attention.out_proj
    assert grouped.in_proj_bias is attention.in_proj_bias and not grouped.training
    assert grouped.num_kv_heads == grouped.num_heads == 4 and not grouped.rotary


@pytest.mark.parametrize("bias", [True, False])
def test_split_projection_attention_computes_what_the_multihead_attention_it_replaces_computes(bias: bool) -> None:
    torch.manual_seed(0)
    attention = torch.nn.MultiheadAttention(16, 4, bias=bias, batch_first=True).eval()
    x, memory = torch.randn(2, 5, 16), torch.randn(2, 3, 16)
    padding = torch.tensor([[False] * 5, [False, False, False, True, True]])
    memory_padding = torch.tensor([[False] * 3, [False, True, True]])
    # A mask per sequence and head, as _attend merges a pad mask into an attention mask
    per_head = (torch.rand(2 * 4, 5, 5) < 0.4) & ~torch.eye(5, dtype=torch.bool)
    calls = [
        (x, x, x, {"key_padding_mask": padding, "attn_mask": make_causal_mask(5)}),
        (x, memory, memory, {"key_padding_mask": memory_padding}),
        (x, memory, memory, {"attn_mask": torch.randn(5, 3), "key_padding_mask": memory_padding * -1e4}),
        (x, x, x, {"attn_mask": per_head}),
        (x, memory, memory.flip(1), {}),
    ]

    split = SplitProjectionAttention.from_multihead_attention(attention)
    for query, key, value, masks in calls:
        expected, _ = attention(query, key, value, need_weights=False, **masks)
        output, weights = split(query, key, value, **masks)
        torch.testing.assert_close(output, expected)
        assert weights is None
    # The projections hold views of the fused weight and bias, and the output projection itself
    projections = (split.q_proj, split.k_proj, split.v_proj)
    assert torch.equal(torch.cat([projection.weight for projection in projections]), attention.in_proj_weight)
    assert split.q_proj.weight.untyped_storage().data_ptr() == attention.in_proj_weight.untyped_storage().data_ptr()
    if bias:
        assert torch.equal(torch.cat([projection.bias for projection in projections]), attention.in_proj_bias)
    else:
        assert all(projection.bias is None for projection in projections)
    assert split.out_proj is attention.out_proj and not split.training and split.dropout == attention.dropout
    with pytest.raises(ValueError, match="returns no attention weights"):
        split(x, x, x, need_weights=True)


def test_split_projection_attention_takes_batch_first_attention_with_one_fused_projection() -> None:
    refused = {
        "batch-first": torch.nn.MultiheadAttention(16, 4),
        "one fused input projection": torch.nn.MultiheadAttention(16, 4, kdim=8, vdim=8, batch_first=True),
        "no added key or value": torch.nn.MultiheadAttention(16, 4, add_bias_kv=True, batch_first=True),
    }
    for message, attention in refused.items():
        with pytest.raises(ValueError, match=message):
            SplitProjectionAttention.from_multihead_attention(attention)
    with pytest.raises(ValueError, match="must be divisible by num_heads"):
        SplitProjectionAttention(10, 4)
    # A new module starts as a new MultiheadAttention does: zero biases, the fused bound of Xavier
    split = SplitProjectionAttention(16, 4)
    assert all(torch.count_nonzero(cast(torch.Tensor, module.bias)) == 0 for module in split.children())
    assert float(split.q_proj.weight.detach().abs().max()) <= (6 / 64) ** 0.5


def test_quantize_splits_the_attention_of_decoder_layers() -> None:
    torch.manual_seed(0)
    network = build_seq2seq_transformer_network(
        name="s2s", src_vocab_size=40, tgt_vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_len=6
    ).eval()
    inputs = _seq2seq_inputs()
    with torch.no_grad():
        expected = network(**inputs)["logits"]

    quantize(network)
    decoder = network.nodes["dec_0"]
    assert isinstance(decoder, DecoderLayer)
    for name in ("self_attn", "cross_attn"):
        attention = getattr(decoder, name)
        assert isinstance(attention, SplitProjectionAttention) and decoder.model[name] is attention
        assert all(type(module) is QuantizedLinear for module in attention.children())
    assert set(cast(dict, saved_quantization(decoder))) == {
        f"{prefix}.{name}"
        for prefix in ("self_attn", "cross_attn")
        for name in ("q_proj", "k_proj", "v_proj", "out_proj")
    } | {"ffn.0", "ffn.3"}
    assert not [module for module in network.modules() if isinstance(module, torch.nn.MultiheadAttention)]
    with torch.no_grad():
        logits = network(**inputs)["logits"]
    assert ((logits - expected).norm() / expected.norm()).item() < 0.02


def test_quantize_checks_that_it_can_split_the_attention_before_it_changes_any() -> None:
    network = build_seq2seq_transformer_network(
        name="s2s", src_vocab_size=40, tgt_vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_len=6
    )
    decoder = cast(DecoderLayer, network.nodes["dec_0"])
    decoder.cross_attn = decoder.model["cross_attn"] = torch.nn.MultiheadAttention(16, 4)

    with pytest.raises(ValueError, match="'dec_0' module 'cross_attn': only batch-first attention can be split"):
        quantize(network)
    assert not [module for module in network.modules() if isinstance(module, QuantizedLinear)]
    assert isinstance(decoder.self_attn, torch.nn.MultiheadAttention)


def _seq2seq_inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    padding = torch.tensor([[False] * 6, [False] * 4 + [True] * 2])
    return {
        "src_ids": torch.randint(0, 40, (2, 6), generator=generator),
        "tgt_in_ids": torch.randint(0, 40, (2, 6), generator=generator),
        "src_pad_mask": padding,
        "tgt_pad_mask": padding,
        "causal_mask": make_causal_mask(6),
    }


def test_quantize_replaces_the_linear_modules_of_a_network_in_place() -> None:
    lm = _lm()
    layer = lm.nodes["text_encoder_0"]
    assert isinstance(layer, EncoderLayer)
    model = layer.model
    assert isinstance(model, torch.nn.ModuleDict)
    first, second, out_proj = model["ffn"][0], model["ffn"][3], layer.self_attn.out_proj
    in_proj_weight, in_proj_bias = layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias
    float_keys = set(model.state_dict())

    assert quantize(lm) is lm
    assert type(first) is QuantizedLinear and type(second) is QuantizedLinear and type(out_proj) is QuantizedLinear
    assert model["ffn"][0] is first and layer.model is model
    attention = layer.self_attn
    assert isinstance(attention, GroupedQueryAttention) and model["self_attn"] is attention
    assert attention.out_proj is out_proj and attention.in_proj_weight is None and attention.in_proj_bias is None
    assert isinstance(attention.in_proj, QuantizedLinear) and attention.in_proj.bias is in_proj_bias
    assert tuple(attention.in_proj.weight.shape) == tuple(in_proj_weight.shape)
    # Each weight becomes a weight of integers and its scales; the fused projection a module
    keys = set(model.state_dict())
    projections = ("self_attn.in_proj", "self_attn.out_proj", "ffn.0", "ffn.3")
    assert keys - float_keys == {f"{path}.{name}" for path in projections for name in ("scales",)} | {
        "self_attn.in_proj.weight",
        "self_attn.in_proj.bias",
    }
    assert float_keys - keys == {"self_attn.in_proj_weight", "self_attn.in_proj_bias"}
    assert model.state_dict()["ffn.0.weight"].dtype == torch.int8
    # The network holds the quantised modules; embeddings, norms and the tied head stay as they are
    assert len(_modules(lm, QuantizedLinear)) == 8 and not _modules(lm, torch.nn.Linear)
    assert len(_modules(lm, torch.nn.Embedding)) == 1 and len(_modules(lm, torch.nn.LayerNorm)) == 5
    assert lm.nodes["lm_head"].model is None


def test_quantize_leaves_routers_and_unselected_nodes_as_they_are() -> None:
    torch.manual_seed(0)
    lm = build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=4)).eval()
    routers = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if isinstance(visit.node, SoftmaxGatingNode)]

    quantize(lm, nodes=["text_output_processing_encoder_encoder_0"])
    assert routers and all(type(router.model) is torch.nn.Linear for router in routers)
    first = lm.nodes["text_input_processing_encoder_encoder_0"]
    second = lm.nodes["text_output_processing_encoder_encoder_0"]
    assert isinstance(first.self_attn, torch.nn.MultiheadAttention)
    assert isinstance(second.self_attn, GroupedQueryAttention)
    expert_layers = [
        module
        for visit in walk_child_nodes(second.child_nodes())
        if isinstance(visit.node, FFNExpertNode)
        for module in visit.node.model.modules()
        if isinstance(module, (torch.nn.Linear, QuantizedLinear))
    ]
    assert len(expert_layers) == 8 and all(type(module) is QuantizedLinear for module in expert_layers)

    # Quantised modules stay as they are, so a second call quantises the rest in 4 bits
    quantize(lm, bits=4, group_size=8)
    assert all(getattr(module, "bits", None) == 8 for module in expert_layers)
    assert isinstance(first.self_attn, GroupedQueryAttention) and first.self_attn.out_proj.bits == 4
    assert all(type(router.model) is torch.nn.Linear for router in routers)


def test_quantize_with_tied_heads_gives_the_head_a_quantised_copy_of_the_embedding() -> None:
    lm = _lm()
    embedding = lm.nodes["text_embed"].model
    assert isinstance(embedding, torch.nn.Embedding)
    table = embedding.weight.detach().clone()

    # The head in 8 bits, then the layers in 4
    quantize(lm, tied_heads=True, nodes="lm_head")
    quantize(lm, bits=4, group_size=8, tied_heads=True)
    head = lm.nodes["lm_head"].model
    assert isinstance(head, QuantizedLinear) and head.bias is None and head.bits == 8
    assert any(module is head for module in lm.modules())
    assert lm.nodes["lm_head"].include_own_parameters_with_children()
    assert lm.nodes["text_embed"].model is embedding and torch.equal(embedding.weight, table)
    torch.testing.assert_close(head.dequantized_weight(), table, rtol=0, atol=float(head.scales.max()) / 2 + 1e-6)
    assert {module.bits for module in _modules(lm, QuantizedLinear) if module is not head} == {4}
    # The head's scales change dtype with the network
    lm.to(dtype=torch.bfloat16)
    assert head.scales.dtype == torch.bfloat16 and head.weight.dtype == torch.int8


def test_quantize_with_copy_leaves_the_network_and_its_state_ids_as_they_are() -> None:
    lm = _lm()
    state_ids = {key: compute_node_state_id(node) for key, node in lm.nodes.items()}

    quantized = quantize(lm, bits=4, group_size=8, copy=True, tied_heads=True)
    assert quantized is not lm and quantized.object_id != lm.object_id
    assert len(_modules(quantized, QuantizedLinear)) == 9 and len(_modules(lm, torch.nn.Linear)) == 4
    assert {key: compute_node_state_id(node) for key, node in lm.nodes.items()} == state_ids


def _attention_network(name: str, attention: SelfAttentionNode) -> Network:
    network = Network(
        name=name,
        nodes={
            "x": InputNode(name="x", schema=[5, 16]),
            "mask": InputNode(name="mask", schema=[5]),
            "attn": attention,
            "fc": FullyConnectedNode(name="fc", in_features=16, out_features=16),
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "attn", input_index=0)
    network.link("mask", "attn", input_index=1)
    network.link("attn", "fc")
    network.link("fc", "out")
    return network


def test_a_quantised_composite_saves_its_new_modules_and_keeps_its_state_ids(tmp_path: Path) -> None:
    torch.manual_seed(0)
    inner = _attention_network("inner", SelfAttentionNode(name="attn", d_model=16, num_heads=4))
    composite = CompositeNode(name="block", network=inner, input_node_names=["x", "mask"], output_node_names=["out"])
    outer = Network(
        name="outer",
        nodes={
            "x": InputNode(name="x", schema=[5, 16]),
            "mask": InputNode(name="mask", schema=[5]),
            "block": composite,
            "out": OutputNode(name="out"),
        },
    )
    outer.link("x", "block", input_index=0)
    outer.link("mask", "block", input_index=1)
    outer.link("block", "out")
    inputs = {"x": torch.randn(2, 5, 16), "mask": torch.zeros(2, 5, dtype=torch.bool)}

    quantize(outer.eval(), bits=8)

    # The composite holds the split attention, not the replaced MultiheadAttention
    assert composite.model["attn"] is inner.nodes["attn"].model
    assert not any(isinstance(module, torch.nn.MultiheadAttention) for module in outer.modules())
    save_network(outer, parts_dir=tmp_path)
    loaded = load_network(outer.object_id, parts_dir=tmp_path).eval()
    assert compute_node_state_id(loaded.nodes["block"]) == compute_node_state_id(composite)
    assert loaded.state_id == outer.state_id
    with torch.no_grad():
        assert torch.equal(loaded(**inputs)["out"], outer(**inputs)["out"])


def test_another_network_that_shares_a_quantised_node_registers_it_when_quantised_too() -> None:
    torch.manual_seed(0)
    attention = SelfAttentionNode(name="attn", d_model=16, num_heads=4)
    first, second = _attention_network("first", attention), _attention_network("second", attention)

    quantize(first, bits=8)
    quantize(second, bits=8)

    for network in (first, second):
        assert attention.model in list(network.modules())
        assert not any(isinstance(module, torch.nn.MultiheadAttention) for module in network.modules())
    second.to(torch.float64).eval()
    inputs = {"x": torch.randn(2, 5, 16, dtype=torch.float64), "mask": torch.zeros(2, 5, dtype=torch.bool)}
    with torch.no_grad():
        assert second(**inputs)["out"].dtype == torch.float64


def test_quantize_checks_every_module_before_it_changes_any() -> None:
    lm = _lm()
    with pytest.raises(ValueError, match="bits must be one of"):
        quantize(lm, bits=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size applies to bits=4 only"):
        quantize(lm, group_size=32)
    with pytest.raises(ValueError, match="tied_heads must be True or False"):
        quantize(lm, tied_heads="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"has no nodes \['missing'\]"):
        quantize(lm, nodes=["text_encoder_0", "missing"])
    with pytest.raises(ValueError, match="network must be a Network, got Linear"):
        quantize(torch.nn.Linear(4, 4))  # type: ignore[arg-type]
    # Width 16 divides into groups of 16, the feed-forward width 32 too, but not into groups of 32
    with pytest.raises(
        ValueError, match=r"'text_encoder_0' module 'self_attn.in_proj': in_features=16 is not a multiple"
    ):
        quantize(lm, bits=4, group_size=32)
    assert not _modules(lm, QuantizedLinear) and len(_modules(lm, torch.nn.MultiheadAttention)) == 2


def test_quantize_quantises_a_linear_module_that_two_nodes_share_once() -> None:
    torch.manual_seed(0)
    first, second = FullyConnectedNode("first", 8, 8), FullyConnectedNode("second", 8, 8)
    second.model = first.model
    nodes = {"x": InputNode("x", schema=[8]), "a": first, "b": second, "y": OutputNode("y")}
    network = Network("shared", nodes=nodes)
    network.link("x", "a")
    network.link("a", "b")
    network.link("b", "y")
    weight = cast(torch.nn.Linear, first.model).weight.detach().clone()
    inputs = torch.randn(2, 8)
    with torch.no_grad():
        expected = network(x=inputs)["y"]

    quantize(network, bits=4, group_size=8)

    assert first.model is second.model and type(first.model) is QuantizedLinear
    # Quantised from the float weight, not again from its own integers
    once = QuantizedLinear.from_weight(weight, bits=4, group_size=8)
    assert torch.equal(first.model.weight, once.weight) and torch.equal(first.model.scales, once.scales)
    with torch.no_grad():
        torch.testing.assert_close(network(x=inputs)["y"], expected, rtol=0.0, atol=0.05)


def test_quantize_refuses_a_multihead_attention_that_two_nodes_share_before_it_changes_any() -> None:
    lm = _lm()
    first, second = (cast(EncoderLayer, lm.nodes[f"text_encoder_{index}"]) for index in range(2))
    # Quantising would give each layer an attention module of its own
    second.self_attn = first.self_attn
    cast(torch.nn.ModuleDict, second.model)["self_attn"] = first.self_attn

    # Also where only one of them is quantised, which would change the weights the other reads
    for nodes in (None, ["text_encoder_0"], "text_encoder_1"):
        with pytest.raises(
            ValueError,
            match=r"'text_encoder_0' module 'self_attn' and 'text_encoder_1' module 'self_attn' share one "
            "MultiheadAttention",
        ):
            quantize(lm, nodes=nodes)
        assert not _modules(lm, QuantizedLinear) and first.self_attn is second.self_attn


@pytest.mark.skipif(
    not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
    reason="needs torch.distributed with gloo",
)
def test_quantize_refuses_a_sharded_network(tmp_path: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    lm = _lm()
    # One process, as the sharding tests set it up
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        shard_network(lm, init_device_mesh("cpu", (1,)))
        with pytest.raises(ValueError, match="Network 'lm' is sharded, and the modules of a sharded network must not"):
            quantize(lm)
        with pytest.raises(ValueError, match="is sharded"):
            quantize(lm, copy=True)
        assert not _modules(lm, QuantizedLinear)
    finally:
        torch.distributed.destroy_process_group()


def test_saved_quantization_lists_the_modules_and_schemes_that_restore_rebuilds() -> None:
    lm = _lm()
    quantize(lm, nodes="text_encoder_0", bits=4, group_size=8)
    quantize(lm, tied_heads=True)
    layer = lm.nodes["text_encoder_0"]

    assert saved_quantization(lm.nodes["text_embed"]) is None
    assert saved_quantization(lm.nodes["lm_head"]) == {"": {"bits": 8}}
    saved = saved_quantization(layer)
    assert saved == {
        path: {"bits": 4, "group_size": 8} for path in ("self_attn.in_proj", "self_attn.out_proj", "ffn.0", "ffn.3")
    }
    torch.manual_seed(1)
    rebuilt = build_default_lm(SPEC).nodes["text_encoder_0"]
    restore_quantization(rebuilt, saved)
    assert saved_quantization(rebuilt) == saved
    assert set(rebuilt.model.state_dict()) == set(layer.model.state_dict())

    with pytest.raises(ValueError, match="saved quantization must be an object"):
        restore_quantization(rebuilt, [])
    with pytest.raises(ValueError, match="invalid saved quantization entry"):
        restore_quantization(rebuilt, {"ffn.0": {"bits": 8, "scheme": "nf4"}})
    with pytest.raises(ValueError, match="has no group_size"):
        restore_quantization(build_default_lm(SPEC).nodes["text_encoder_0"], {"ffn.0": {"bits": 4}})
    with pytest.raises(ValueError, match="has no module 'ffn.7' to quantise"):
        restore_quantization(build_default_lm(SPEC).nodes["text_encoder_0"], {"ffn.7": {"bits": 8}})
    with pytest.raises(ValueError, match="is a GELU, not a linear layer"):
        restore_quantization(build_default_lm(SPEC).nodes["text_encoder_0"], {"ffn.1": {"bits": 8}})


OUTLIERS = [3, 17]


@pytest.mark.parametrize(("bits", "group_size"), [(8, None), (4, 16)])
def test_outlier_features_keep_their_original_columns(bits: int, group_size: int | None) -> None:
    weight = _weight(8, 32, torch.float32)
    original = weight.clone()
    bias = torch.nn.Parameter(torch.randn(8))
    layer = QuantizedLinear.from_weight(
        weight, bias, bits=bits, group_size=group_size, outlier_indices=torch.tensor(OUTLIERS)
    )
    assert torch.equal(weight, original)
    assert layer.outliers == 2
    assert "outliers=2" in repr(layer)

    dequantized = layer.dequantized_weight()
    torch.testing.assert_close(dequantized[:, OUTLIERS], weight[:, OUTLIERS], rtol=0.0, atol=1e-6)
    # The other columns are those of the weight with zeros in the outliers' place, quantised
    zeroed = weight.clone()
    zeroed[:, OUTLIERS] = 0
    plain = QuantizedLinear.from_weight(zeroed, bits=bits, group_size=group_size).dequantized_weight()
    others = [feature for feature in range(32) if feature not in OUTLIERS]
    torch.testing.assert_close(dequantized[:, others], plain[:, others], rtol=0.0, atol=0.0)

    # Every form of the product multiplies with the same weight, one row as several
    for rows in (1, 5):
        x = torch.randn(rows, 32)
        expected = torch.nn.functional.linear(x, dequantized, bias)
        torch.testing.assert_close(layer(x), expected, rtol=1e-5, atol=1e-5)


def test_outlier_features_take_back_the_error_their_large_inputs_magnify() -> None:
    torch.manual_seed(2)
    weight = _weight(16, 32, torch.float32)
    x = torch.randn(64, 32)
    x[:, OUTLIERS] *= 300
    expected = torch.nn.functional.linear(x, weight)
    errors = {}
    for outliers in (None, torch.tensor(OUTLIERS)):
        layer = QuantizedLinear.from_weight(weight, bits=4, group_size=16, outlier_indices=outliers)
        errors[outliers is not None] = float((layer(x) - expected).abs().max())
    assert errors[True] < errors[False] / 20


def test_outlier_indices_must_name_distinct_features_and_leave_some() -> None:
    weight = _weight(8, 32, torch.float32)
    for indices in ([], [3, 3], [32], [-1], list(range(32))):
        with pytest.raises(ValueError, match="outlier_indices must name between 1 and 31 distinct input features"):
            QuantizedLinear.from_weight(weight, outlier_indices=torch.tensor(indices, dtype=torch.long))
    with pytest.raises(ValueError, match="32 outlier features leave none of its 32 to quantise"):
        QuantizedLinear(32, 8, outliers=32)


def _lm_with_outliers() -> tuple[Network, dict[str, torch.Tensor]]:
    """Return the language model with two large features in the head's input, and inputs."""

    lm = _lm()
    final_norm = cast(torch.nn.LayerNorm, lm.nodes["text_encoder_ln"].model)
    with torch.no_grad():
        final_norm.weight[[2, 5]] *= 50
    torch.manual_seed(3)
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (4, SPEC.max_seq_len)),
        "pad_mask": torch.zeros(4, SPEC.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    return lm, inputs


def test_quantize_keeps_the_features_calibration_finds_largest_unquantised() -> None:
    lm, inputs = _lm_with_outliers()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    embedding = lm.nodes["text_embed"].model.weight.detach().clone()
    errors = {}
    for nodes, outlier_features in [(None, 0), (None, 2), ("lm_head", 0), ("lm_head", 2)]:
        quantized = quantize(
            lm,
            bits=4,
            group_size=8,
            nodes=nodes,
            tied_heads=True,
            copy=True,
            outlier_features=outlier_features,
            calibration=[inputs] if outlier_features else None,
        )
        with torch.no_grad():
            errors[nodes, outlier_features] = float((quantized(**inputs)["logits"] - expected).abs().max())
        layers = [module for module in quantized.modules() if isinstance(module, QuantizedLinear)]
        assert layers
        assert all(layer.outliers == outlier_features for layer in layers)
        if outlier_features:
            head = quantized.nodes["lm_head"].model
            assert cast(QuantizedLinear, head).outlier_indices.tolist() == [2, 5]
            # The token embedding the head was copied from keeps its weights
            torch.testing.assert_close(quantized.nodes["text_embed"].model.weight, embedding, rtol=0.0, atol=0.0)
    # The large features magnify the rounding of the head, whose inputs they are; with every
    # layer in 4 bits the rounding of the others remains
    assert errors["lm_head", 2] < errors["lm_head", 0] / 10
    assert errors[None, 2] < errors[None, 0]


@pytest.mark.parametrize("training", [False, True])
def test_the_modules_quantize_makes_take_the_networks_mode(training: bool) -> None:
    lm = _lm().train(training)

    quantize(lm, tied_heads=True)

    assert {module.training for module in lm.modules()} == {training}


def test_calibration_restores_the_training_mode_of_modules_the_network_does_not_register() -> None:
    torch.manual_seed(0)
    moe = build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)).train()
    _, inputs = _lm_with_outliers()
    quantize(moe, outlier_features=2, calibration=inputs)
    # A mixture's own module, which the network does not register, trains on too
    models = [visit.node.model for visit in walk_child_nodes(moe.nodes.values()) if visit.node.model is not None]
    assert all(module.training for model in models for module in model.modules())


def test_quantize_restores_the_modes_and_saves_the_outlier_features(tmp_path: Path) -> None:
    lm, inputs = _lm_with_outliers()
    lm.train()
    quantize(lm, nodes="lm_head", tied_heads=True, outlier_features=3, calibration=inputs)
    assert all(module.training for module in lm.modules())
    assert saved_quantization(lm.nodes["lm_head"]) == {"": {"bits": 8, "outliers": 3}}
    lm.eval()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]

    lm.save(parts_dir=tmp_path)
    loaded = Network.load(lm.object_id, parts_dir=tmp_path).eval()
    head = cast(QuantizedLinear, loaded.nodes["lm_head"].model)
    assert head.outliers == 3
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0.0, atol=0.0)

    torch.manual_seed(1)
    rebuilt = build_default_lm(SPEC).nodes["text_encoder_0"]
    with pytest.raises(ValueError, match="has outliers=0, which is saved as none"):
        restore_quantization(rebuilt, {"ffn.0": {"bits": 8, "outliers": 0}})
    with pytest.raises(ValueError, match="outliers must be an integer >= 0"):
        restore_quantization(rebuilt, {"ffn.0": {"bits": 8, "outliers": -1}})


def test_quantize_needs_calibration_for_outlier_features_and_no_more() -> None:
    lm, inputs = _lm_with_outliers()
    with pytest.raises(ValueError, match="outlier_features needs calibration"):
        quantize(lm, outlier_features=2)
    with pytest.raises(ValueError, match="calibration applies to outlier_features > 0 and fit_scales=True only"):
        quantize(lm, calibration=inputs)
    with pytest.raises(ValueError, match="outlier_features must be an integer >= 0"):
        quantize(lm, outlier_features=-1, calibration=inputs)
    with pytest.raises(ValueError, match="calibration must be a mapping"):
        quantize(lm, outlier_features=2, calibration=[])
    with pytest.raises(ValueError, match="calibration must be a mapping"):
        quantize(lm, outlier_features=2, calibration=inputs["input_ids"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="16 outlier features leave none of its 16 to quantise"):
        quantize(lm, outlier_features=16, calibration=inputs)
    # Nothing changed
    assert not [module for module in lm.modules() if isinstance(module, QuantizedLinear)]


def _composite_network() -> Network:
    """Return a network whose composite node holds an attention node, which quantising gives a new model."""

    inner = _attention_network("inner", SelfAttentionNode(name="attn", d_model=16, num_heads=4))
    composite = CompositeNode(name="block", network=inner, input_node_names=["x", "mask"], output_node_names=["out"])
    outer = Network(
        name="outer",
        nodes={
            "x": InputNode(name="x", schema=[5, 16]),
            "mask": InputNode(name="mask", schema=[5]),
            "block": composite,
            "out": OutputNode(name="out"),
        },
    )
    outer.link("x", "block", input_index=0)
    outer.link("mask", "block", input_index=1)
    outer.link("block", "out")
    return outer


def _calibration_case(case: str) -> tuple[Network, dict[str, torch.Tensor], str]:
    """Return a network whose quantisation replaces modules of each kind, inputs, and an input name to break."""

    torch.manual_seed(0)
    if case == "seq2seq":
        network = build_seq2seq_transformer_network(
            name="s2s", src_vocab_size=40, tgt_vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_len=6
        )
        return network.eval(), _seq2seq_inputs(), "src_ids"
    if case == "composite":
        inputs = {"x": torch.randn(2, 5, 16), "mask": torch.zeros(2, 5, dtype=torch.bool)}
        return _composite_network().eval(), inputs, "x"
    builders = {
        "lm": lambda: build_default_lm(SPEC),
        "multi_token_lm": lambda: build_default_multi_token_lm(SPEC),
        "moe_lm": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=4)),
        "llama": lambda: build_llama_lm(
            vocab_size=40,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_seq_len=SPEC.max_seq_len,
        ),
    }
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len)),
        "pad_mask": torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    return builders[case]().eval(), inputs, "input_ids"


def _modules_and_weights(network: Network) -> tuple[list[tuple[str, torch.nn.Module, type]], list, dict, str]:
    # The registration's own ModuleDict is built anew whenever the nodes change
    modules = [(name, module, type(module)) for name, module in network.named_modules() if name != "_node_modules"]
    weights = {key: value.clone() for key, value in network.state_dict().items()}
    return modules, list(network.named_parameters()), weights, network.state_id


def _assert_unchanged(network: Network, before: tuple[list, list, dict, str]) -> None:
    modules, parameters, weights, state_id = _modules_and_weights(network)
    assert modules == before[0]
    assert parameters == before[1]
    assert weights.keys() == before[2].keys()
    assert all(torch.equal(weights[key], before[2][key]) for key in weights)
    assert state_id == before[3]


@pytest.mark.parametrize("case", ["lm", "multi_token_lm", "moe_lm", "llama", "seq2seq", "composite"])
def test_a_failed_calibration_leaves_the_network_as_it_was(case: str) -> None:
    network, inputs, broken = _calibration_case(case)
    with torch.no_grad():
        expected = network(**inputs)
    before = _modules_and_weights(network)
    options = {"bits": 4, "group_size": 8, "tied_heads": True, "outlier_features": 1}
    reference = quantize(network, copy=True, calibration=inputs, **options)  # type: ignore[arg-type]
    # The second batch fails in the network, after the first has run through the quantised layers
    wrong = {**inputs, broken: inputs[broken][..., :-1]}

    with pytest.raises(ValueError, match="shape"):
        quantize(network, calibration=[inputs, wrong], **options)  # type: ignore[arg-type]

    _assert_unchanged(network, before)
    assert not _modules(network, QuantizedLinear)
    with torch.no_grad():
        outputs = network(**inputs)
    assert all(torch.equal(outputs[key], value) for key, value in expected.items())
    # A call with good calibration then quantises it as a copy of it was quantised
    quantize(network, calibration=inputs, **options)  # type: ignore[arg-type]
    quantized, copied = network.state_dict(), reference.state_dict()
    assert quantized.keys() == copied.keys() and all(torch.equal(quantized[key], copied[key]) for key in quantized)
    assert all(cast(QuantizedLinear, module).outliers == 1 for module in _modules(network, QuantizedLinear))


def test_a_failure_while_quantising_again_leaves_the_network_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    lm, inputs = _lm_with_outliers()
    lm.train()
    before = _modules_and_weights(lm)
    fitted: list[torch.Tensor] = []
    fit_clip = quantization.fit_clip

    def fail_on_the_third_layer(*args: Any, **kwargs: Any) -> torch.Tensor:
        if len(fitted) == 2:
            raise RuntimeError("out of memory")
        fitted.append(fit_clip(*args, **kwargs))
        return fitted[-1]

    monkeypatch.setattr(quantization, "fit_clip", fail_on_the_third_layer)

    with pytest.raises(RuntimeError, match="out of memory"):
        quantize(lm, bits=4, group_size=8, outlier_features=2, fit_scales=True, calibration=inputs)

    # Two layers had been quantised again, with outlier features and fitted scales
    assert len(fitted) == 2
    _assert_unchanged(lm, before)
    assert all(module.training for module in lm.modules())


def test_outlier_features_and_fitted_scales_need_modules_left_to_quantise() -> None:
    lm, inputs = _lm_with_outliers()
    quantize(lm, bits=4, group_size=8, outlier_features=2, calibration=inputs)
    layers = _modules(lm, QuantizedLinear)

    with pytest.raises(
        ValueError, match="has no unquantised modules, so outlier_features=2 would change none: quantised modules stay"
    ):
        quantize(lm, outlier_features=2, calibration=inputs)
    with pytest.raises(ValueError, match="has no unquantised modules, so fit_scales=True would change none"):
        quantize(lm, fit_scales=True, calibration=inputs)
    with pytest.raises(
        ValueError,
        match=r"no unquantised modules in nodes \['text_encoder_1'\], so outlier_features=1 and fit_scales=True",
    ):
        quantize(lm, nodes="text_encoder_1", outlier_features=1, fit_scales=True, calibration=inputs)

    assert _modules(lm, QuantizedLinear) == layers
    assert all(cast(QuantizedLinear, layer).outliers == 2 for layer in layers)
    # Without calibration a call that finds nothing to quantise registers the modules and returns,
    # and a call that finds the tied head left quantises it with outlier features
    assert quantize(lm) is lm
    quantize(lm, tied_heads=True, outlier_features=2, calibration=inputs)
    assert cast(QuantizedLinear, lm.nodes["lm_head"].model).outlier_indices.tolist() == [2, 5]
