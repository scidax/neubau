"""Flex attention over whole sequences: block masks for padded batches, sliding windows and cached prompts."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch._dynamo.testing
from torch import Tensor

import neubau.node_types.transformer_blocks as transformer_blocks
import neubau.sequence_attention as sequence_attention
from neubau import FlexAttentionFallbackWarning, KVCache, generate, load_network, save_network
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import CausalEncoderLayer
from neubau.sequence_attention import (
    cached_block_mask,
    flex_sequence_attention,
    sequence_block_mask,
    use_flex_attention,
    validate_attention_kernel,
)
from neubau.utils import make_causal_mask, walk_child_nodes

# Heads of 16 dimensions, the smallest that flex attention's kernels take
SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=32,
    num_heads=2,
    d_ff=32,
    max_seq_len=12,
    num_encoder_layers=2,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
LAYOUTS: dict[str, dict[str, Any]] = {
    "left_padded": {},
    "grouped_rotary_window": {"num_kv_heads": 1, "positional_encoding": "rotary", "sliding_window": 3},
    "right_padded_window": {"padding_side": "right", "sliding_window": 3},
}


@pytest.fixture
def flex_on_cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Let flex attention run on the CPU too, and count the layers' calls of it while torch.compile traces them."""

    calls: list[int] = []
    original = transformer_blocks.flex_sequence_attention

    def counted(*args: Any) -> Tensor:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(sequence_attention, "FLEX_ATTENTION_DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setattr(transformer_blocks, "flex_sequence_attention", counted)
    torch._dynamo.reset()
    yield calls
    torch._dynamo.reset()


def _dense_attention(query: Tensor, key: Tensor, value: Tensor, visible: Tensor) -> Tensor:
    """Return scaled dot-product attention under the boolean mask ``visible``, with zeros for rows that see no key."""

    attended = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=visible)
    return torch.where(visible.any(dim=-1, keepdim=True), attended, torch.zeros_like(attended))


def _lm(layout: str, **options: Any) -> Any:
    torch.manual_seed(0)
    lm = build_default_lm(dataclasses.replace(SPEC, **LAYOUTS[layout], **options))
    # New attention layers have zero biases, which would hide what a row that sees no key gets
    with torch.no_grad():
        for name, parameter in lm.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.1)
    return lm


def _inputs(layout: str, seq_len: int = 12) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(3, seq_len, dtype=torch.bool)
    if layout.startswith("right"):
        pad_mask[1, -4:] = True
    else:
        pad_mask[1, :4] = True
        pad_mask[2, :] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (3, seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(seq_len),
    }


# The masks are checked with flex attention's eager form, which computes every score
@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
@pytest.mark.parametrize("window", [None, 100])
def test_a_sequence_block_mask_gives_the_dense_masks_attention_and_skips_the_blocks_no_query_sees(
    window: int | None,
) -> None:
    torch.manual_seed(0)
    batch, seq_len = 2, 384
    query, key, value = (torch.randn(batch, 2, seq_len, 16) for _ in range(3))
    pad_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    pad_mask[1, :200] = True  # left padding over a whole block and part of the next
    causal = make_causal_mask(seq_len)
    positions = torch.arange(seq_len)
    visible = ~causal & ~pad_mask[:, None, None, :]
    if window is not None:
        visible = visible & (positions[:, None] - positions < window)

    block_mask = sequence_block_mask(batch, seq_len, query.device, pad_mask=pad_mask, attn_mask=causal, window=window)

    torch.testing.assert_close(
        flex_sequence_attention(query, key, value, block_mask), _dense_attention(query, key, value, visible)
    )
    # Per block of 128 queries: the key blocks read with the mask, and those read without it
    read = (block_mask.kv_num_blocks + block_mask.full_kv_num_blocks)[:, 0]  # type: ignore[operator]
    if window is None:
        assert read.tolist() == [[1, 2, 3], [0, 1, 2]]  # the first sequence's padding is never read
    else:
        assert read.tolist() == [[1, 2, 2], [0, 1, 2]]  # the window leaves out the first key block
    assert block_mask.full_kv_num_blocks is not None
    assert block_mask.full_kv_num_blocks[0, 0].tolist() == ([0, 1, 2] if window is None else [0, 0, 0])


@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
def test_a_cached_block_mask_sees_the_positions_up_to_each_new_tokens_own() -> None:
    torch.manual_seed(0)
    lengths, seq_len, max_len = torch.tensor([0, 130]), 4, 400
    query = torch.randn(2, 2, seq_len, 16)
    keys, values = (torch.randn(2, 1, max_len, 16) for _ in range(2))
    positions = lengths[:, None] + torch.arange(seq_len)  # (2, seq_len)
    key_positions = torch.arange(max_len)
    for window in (None, 3):
        visible = key_positions <= positions[..., None]
        if window is not None:
            visible = visible & (key_positions > positions[..., None] - window)

        block_mask = cached_block_mask(lengths, seq_len, max_len, window)

        expected = _dense_attention(query, keys.expand(-1, 2, -1, -1), values.expand(-1, 2, -1, -1), visible[:, None])
        torch.testing.assert_close(flex_sequence_attention(query, keys, values, block_mask), expected)
        # Only the blocks that hold the sequences' positions are read, not the whole buffer
        read = (block_mask.kv_num_blocks + block_mask.full_kv_num_blocks)[:, 0, 0]  # type: ignore[operator]
        assert read.tolist() == ([1, 2] if window is None else [1, 1])


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("training", [False, True])
def test_a_compiled_flex_layer_gives_the_outputs_of_scaled_dot_product_attention(
    layout: str, training: bool, flex_on_cpu: list[int]
) -> None:
    # Flex attention computes no gradients on the CPU, so training mode runs without them
    lm = _lm(layout).train(training)
    inputs = _inputs(layout)
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
        lm.set_run_settings(attention_kernel="flex")
        # Uncompiled, the layers attend as before, and say so
        with pytest.warns(FlexAttentionFallbackWarning, match="it is not compiled"):
            torch.testing.assert_close(lm(**inputs)["logits"], expected, rtol=0, atol=0)
        assert not flex_on_cpu
        logits = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"]

    assert len(flex_on_cpu) == SPEC.num_encoder_layers
    # Padded rows too: those that see no key get the same zeros
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


def test_flex_attention_runs_only_where_it_can(flex_on_cpu: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = _inputs("left_padded")
    compile_options: dict[str, Any] = {"backend": "aot_eager", "fullgraph": True}
    cases = {
        # Right padding without a window keeps is_causal=True, whose kernels skip blocks already
        "right_padded": (_lm("left_padded", padding_side="right"), None),
        # Flex attention applies no dropout to the attention weights
        "attention_dropout": (
            _lm("left_padded", attention_dropout_p=0.1).train(),
            "it trains with attention dropout 0.1, which flex attention does not apply",
        ),
        # Heads of 8 dimensions are too small for the kernel's blocks
        "small_heads": (
            _lm("left_padded", num_heads=4),
            "its heads have 8 dimensions, and flex attention needs a power of two of at least 16",
        ),
    }
    for name, (lm, reason) in cases.items():
        lm.set_run_settings(attention_kernel="flex")
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            right_inputs = _inputs("right_padded_window") if name == "right_padded" else inputs
            torch.compile(lm, **compile_options)(**right_inputs)
        assert not flex_on_cpu, name
        # Traced in a wrapper, each layer warns once, as it is traced
        assert [str(warning.message) for warning in caught if warning.category is FlexAttentionFallbackWarning] == (
            []
            if reason is None
            else [
                f"CausalEncoderLayer 'text_encoder_{index}' attends with scaled dot-product attention, not flex "
                f"attention (attention_kernel='flex'): {reason}"
                for index in range(SPEC.num_encoder_layers)
            ]
        ), name
    assert not use_flex_attention(12, 16, torch.device("cpu"), dropout_p=0.0)  # not compiling
    monkeypatch.setattr(sequence_attention, "FLEX_ATTENTION_DEVICE_TYPES", ("cuda",))
    lm = _lm("left_padded").eval()
    lm.set_run_settings(attention_kernel="flex")
    with torch.no_grad(), pytest.warns(FlexAttentionFallbackWarning, match="runs on a cpu device"):
        torch.compile(lm, **compile_options)(**inputs)
    assert not flex_on_cpu


def test_a_layer_that_cannot_run_flex_attention_warns_once_per_network_and_reasons() -> None:
    lm = _lm("left_padded").eval()
    lm.set_run_settings(attention_kernel="flex")
    inputs = _inputs("left_padded")
    with warnings.catch_warnings(record=True) as caught, torch.no_grad():
        warnings.simplefilter("always")
        for _ in range(3):
            lm(**inputs)
        lm.train()
        lm(**inputs)
        lm.eval()
        # Another network, whose layers have the same names
        other = _lm("left_padded").eval()
        other.set_run_settings(attention_kernel="flex")
        other(**inputs)

    messages = [str(warning.message) for warning in caught if warning.category is FlexAttentionFallbackWarning]
    # Once for each network and reasons, naming the first layer that fell back
    assert (
        messages
        == [
            "CausalEncoderLayer 'text_encoder_0' attends with scaled dot-product attention, not flex attention "
            "(attention_kernel='flex'): it is not compiled, and flex attention runs only where torch.compile traces it; "
            "it runs on a cpu device, and flex attention runs on cuda devices only"
        ]
        * 2
    )
    assert all(warning.filename == transformer_blocks.__file__ for warning in caught)


def test_one_token_steps_and_the_default_kernel_never_warn() -> None:
    lm = _lm("left_padded").eval()
    prompts = torch.randint(0, SPEC.vocab_size, (2, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexAttentionFallbackWarning)
        lm(**_inputs("left_padded"))
        lm.set_run_settings(attention_kernel="flex")
        # Prompts of one token: every call has one token per sequence
        generate(lm, prompts, max_new_tokens=4, cache=KVCache(lm, batch_size=2, max_len=SPEC.max_seq_len))


@pytest.mark.parametrize("training", [False, True])
def test_the_fallback_warning_leaves_compiled_graphs_whole(training: bool) -> None:
    # On the CPU, where flex attention does not run, with attention dropout in training
    lm = _lm("left_padded", attention_dropout_p=0.1).train(training)
    inputs = _inputs("left_padded")
    graphs: dict[str, int] = {}
    for kernel in ("sdpa", "flex"):
        lm.set_run_settings(attention_kernel=kernel)
        counter = torch._dynamo.testing.CompileCounter()
        torch._dynamo.reset()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compiled = torch.compile(lm, backend=counter, fullgraph=True)
            for _ in range(3):
                compiled(**inputs)
        graphs[kernel] = counter.frame_count
        fallbacks = [warning for warning in caught if warning.category is FlexAttentionFallbackWarning]
        # Warned once per layer, as Dynamo traced it, not on every call
        assert len(fallbacks) == (SPEC.num_encoder_layers if kernel == "flex" else 0)
    torch._dynamo.reset()
    assert graphs == {"sdpa": 1, "flex": 1}


@pytest.mark.parametrize("layout", ["left_padded", "grouped_rotary_window"])
def test_cached_prompts_attend_with_flex_attention_and_generate_the_same_tokens(
    layout: str, flex_on_cpu: list[int]
) -> None:
    lm = _lm(layout).eval()
    batches = []
    for length in (6, 4):
        prompts = torch.randint(0, SPEC.vocab_size, (2, length))
        pad_mask = torch.zeros(2, length, dtype=torch.bool)
        pad_mask[1, -2:] = True
        batches.append((prompts, pad_mask, generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=5)))
    # A cache takes the network's run settings when it is made
    lm.set_run_settings(attention_kernel="flex")
    cache = KVCache(lm, batch_size=2, max_len=SPEC.max_seq_len)
    cache.compile(backend="aot_eager", prompts=True)
    traced = []
    for prompts, pad_mask, (expected, expected_pad_mask) in batches:
        flex_on_cpu.clear()

        tokens, new_pad_mask = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=5, cache=cache)

        traced.append(len(flex_on_cpu))
        assert torch.equal(tokens, expected) and torch.equal(new_pad_mask, expected_pad_mask)
    # Traced once per layer for the prompts, whose dynamic shapes may serve the second length
    # too; the one-token steps take the cache's own kernel
    assert traced[0] == SPEC.num_encoder_layers and traced[1] in (0, SPEC.num_encoder_layers)


def test_rolling_buffers_keep_scaled_dot_product_attention(flex_on_cpu: list[int]) -> None:
    lm = _lm("right_padded_window").eval()
    lm.set_run_settings(attention_kernel="flex")
    prompts = torch.randint(0, SPEC.vocab_size, (2, 6))
    cache = KVCache(lm, batch_size=2, max_len=SPEC.max_seq_len, rolling_windows=True)
    cache.compile(backend="aot_eager", prompts=True)

    with pytest.warns(FlexAttentionFallbackWarning, match="its key-value cache keeps rolling buffers"):
        tokens, _ = generate(lm, prompts, max_new_tokens=4, cache=cache)

    assert not flex_on_cpu
    lm.set_run_settings(attention_kernel="sdpa")
    assert torch.equal(tokens, generate(lm, prompts, max_new_tokens=4)[0])


def test_attention_kernel_is_a_run_setting_that_networks_save(tmp_path: Any) -> None:
    lm = _lm("left_padded")
    layers = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if isinstance(visit.node, CausalEncoderLayer)]
    assert layers and all(layer.attention_kernel == "sdpa" for layer in layers)
    with pytest.raises(ValueError, match="attention_kernel must be 'sdpa', 'flex' or 'varlen', got 'fast'"):
        lm.set_run_settings(attention_kernel="fast")
    with pytest.raises(ValueError, match="attention_kernel must be 'sdpa', 'flex' or 'varlen'"):
        validate_attention_kernel(None)
    state_ids = [layer.state_id for layer in layers]

    lm.set_run_settings(attention_kernel="flex")
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    # A run setting: the layers keep their state IDs, and the network saves it
    assert [layer.state_id for layer in layers] == state_ids
    assert all(
        visit.node.attention_kernel == "flex"
        for visit in walk_child_nodes(loaded.nodes.values())
        if isinstance(visit.node, CausalEncoderLayer)
    )


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _cuda_lm(layout: str, seq_len: int) -> Any:
    """Return ``layout``'s network for ``seq_len`` positions on the GPU, with windows of 100 positions."""

    options = {**LAYOUTS[layout], "max_seq_len": seq_len}
    if "sliding_window" in options:
        options["sliding_window"] = 100
    torch.manual_seed(0)
    lm = build_default_lm(dataclasses.replace(SPEC, **options))
    with torch.no_grad():
        for name, parameter in lm.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.1)
    return lm.cuda()


def _cuda_inputs(layout: str, seq_len: int) -> dict[str, Tensor]:
    """Return inputs on the GPU whose padding covers whole blocks of 128 positions and parts of others."""

    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(3, seq_len, dtype=torch.bool)
    if layout.startswith("right"):
        pad_mask[1, 150:] = True
        pad_mask[2, 20:] = True
    else:
        pad_mask[1, :200] = True
        pad_mask[2, :] = True
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (3, seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(seq_len),
    }
    return {key: value.cuda() for key, value in inputs.items()}


@requires_cuda
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_attention_on_cuda_trains_as_scaled_dot_product_attention_does(
    layout: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq_len = 300
    lm = _cuda_lm(layout, seq_len).to(dtype).train()
    inputs = _cuda_inputs(layout, seq_len)
    # The positions training scores, with a random weight for each logit
    weights = torch.randn(3, seq_len, SPEC.vocab_size, generator=torch.Generator().manual_seed(2)).cuda()
    weights[inputs["pad_mask"]] = 0

    def step(network: Any) -> tuple[Tensor, dict[str, Tensor]]:
        lm.zero_grad(set_to_none=True)
        logits = network(**inputs)["logits"]
        (logits.float() * weights).sum().backward()
        grads = {
            name: parameter.grad.float() for name, parameter in lm.named_parameters() if parameter.grad is not None
        }
        return logits.detach().float(), grads

    expected, expected_grads = step(lm)
    calls: list[int] = []
    original = transformer_blocks.flex_sequence_attention

    def counted(*args: Any) -> Tensor:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(transformer_blocks, "flex_sequence_attention", counted)
    lm.set_run_settings(attention_kernel="flex")
    torch._dynamo.reset()
    logits, grads = step(torch.compile(lm, fullgraph=True))
    torch._dynamo.reset()

    assert len(calls) == SPEC.num_encoder_layers
    if dtype == torch.bfloat16:
        # Logits near 4 are a bfloat16 step of 0.03 apart, so a few always round the other way: compare norms
        error = float((logits - expected).norm() / expected.norm())
        assert error < 1e-2, f"logits: relative error {error:.2e}"
    else:
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)
    assert grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        error = float((grad - expected_grads[name]).norm() / expected_grads[name].norm().clamp_min(1e-12))
        assert error < (5e-2 if dtype == torch.bfloat16 else 1e-3), f"{name}: relative error {error:.2e}"
