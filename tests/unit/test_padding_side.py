from __future__ import annotations

from typing import Any
from unittest import mock
import copy
import types
import warnings

import pytest
import torch

from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    Node,
    SparseTopKCausalEncoderPopulationLayerNode,
    base_node,
    transformer_blocks,
)
from neubau.node_types.base_node import validate_right_padded
from neubau.utils import prepare_for_inference, prepare_for_training, walk_child_nodes

from helpers import causal_mask

SEQ_LEN, D_MODEL = 6, 8
LAYER_KINDS = ["causal_encoder_layer", "causal_population_layer"]
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _causal_layer(
    kind: str,
    *,
    d_model: int = D_MODEL,
    num_heads: int = 2,
    attention_dropout_p: float = 0.0,
    **options: Any,
) -> CausalEncoderLayer:
    # The same seed gives every layer of one kind the same weights, whatever its padding side.
    torch.manual_seed(0)
    if kind == "causal_population_layer":
        return SparseTopKCausalEncoderPopulationLayerNode(
            name="layer",
            d_model=d_model,
            num_heads=num_heads,
            d_ff=2 * d_model,
            num_experts=3,
            dropout_p=attention_dropout_p,
            **options,
        )
    return CausalEncoderLayer(
        name="layer",
        d_model=d_model,
        num_heads=num_heads,
        d_ff=2 * d_model,
        attention_dropout_p=attention_dropout_p,
        **options,
    )


def _right_padded_batch(device: torch.device | str = "cpu") -> torch.Tensor:
    # An unpadded, a partly padded and a fully padded sequence.
    mask = torch.zeros(3, SEQ_LEN, dtype=torch.bool, device=device)
    mask[1, 4:] = True
    mask[2] = True
    return mask


def _set_mode(layer: CausalEncoderLayer, training: bool) -> None:
    if training:
        prepare_for_training([layer])
    else:
        prepare_for_inference([layer])


def _move(layer: CausalEncoderLayer, device: torch.device, dtype: torch.dtype) -> None:
    for visit in walk_child_nodes([layer]):
        if visit.node.model is not None:
            visit.node.model.to(device=device, dtype=dtype)


@pytest.mark.parametrize("kind", LAYER_KINDS)
@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("grad_enabled", [False, True])
def test_right_padding_matches_any_padding_at_real_positions(
    kind: str, norm_first: bool, training: bool, grad_enabled: bool
) -> None:
    any_layer = _causal_layer(kind, norm_first=norm_first)
    right_layer = _causal_layer(kind, norm_first=norm_first, padding_side="right")
    assert any_layer.model is not None and right_layer.model is not None
    for (any_key, any_value), (right_key, right_value) in zip(
        any_layer.model.state_dict().items(), right_layer.model.state_dict().items(), strict=True
    ):
        assert any_key == right_key and torch.equal(any_value, right_value)
    _set_mode(any_layer, training)
    _set_mode(right_layer, training)
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    pad = _right_padded_batch()

    with torch.set_grad_enabled(grad_enabled):
        expected = any_layer(x, pad, causal_mask(SEQ_LEN))[0]
        actual = right_layer(x, pad, causal_mask(SEQ_LEN))[0]

    assert torch.isfinite(actual).all()
    # The eval-mode fast path of MultiheadAttention rounds differently from the SDPA call.
    torch.testing.assert_close(actual[~pad], expected[~pad], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind", LAYER_KINDS)
@pytest.mark.parametrize("training", [False, True])
def test_right_padding_calls_the_attention_kernel_with_is_causal_and_no_mask(kind: str, training: bool) -> None:
    layer = _causal_layer(kind, attention_dropout_p=0.25, padding_side="right")
    _set_mode(layer, training)
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    sdpa = torch.nn.functional.scaled_dot_product_attention

    with (
        torch.set_grad_enabled(training),
        mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", wraps=sdpa) as recorded,
    ):
        layer(x, _right_padded_batch(), causal_mask(SEQ_LEN))

    assert recorded.call_count == 1
    (query, key, value, *other_args), kwargs = recorded.call_args
    assert query.shape == key.shape == value.shape == (3, 2, SEQ_LEN, D_MODEL // 2)
    assert not any(isinstance(arg, torch.Tensor) for arg in (*other_args, *kwargs.values()))
    assert kwargs["is_causal"] is True
    assert kwargs["dropout_p"] == (0.25 if training else 0.0)


def test_any_padding_passes_a_merged_mask_to_the_attention_kernel() -> None:
    # The contrast to the test above: MultiheadAttention's training path hands SDPA a mask tensor.
    layer = _causal_layer("causal_encoder_layer")
    prepare_for_training([layer])
    sdpa = torch.nn.functional.scaled_dot_product_attention

    with mock.patch.object(torch.nn.functional, "scaled_dot_product_attention", wraps=sdpa) as recorded:
        layer(torch.randn(3, SEQ_LEN, D_MODEL), _right_padded_batch(), causal_mask(SEQ_LEN))

    assert recorded.call_count == 1
    _query, _key, _value, attn_mask, _dropout_p, is_causal = recorded.call_args.args
    assert isinstance(attn_mask, torch.Tensor) and attn_mask.shape == (3, 2, SEQ_LEN, SEQ_LEN)
    assert is_causal is False


def test_right_padding_still_passes_the_pad_mask_to_the_ffn_node() -> None:
    received: list[torch.Tensor] = []

    def record_ffn(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        received.append(pad_mask)
        return torch.zeros_like(x)

    layer = _causal_layer("causal_encoder_layer", ffn_node=Node(name="ffn", func=record_ffn), padding_side="right")
    pad = _right_padded_batch()
    layer(torch.randn(3, SEQ_LEN, D_MODEL), pad, causal_mask(SEQ_LEN))

    assert len(received) == 1 and received[0] is pad


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_rejects_a_real_token_after_padding(kind: str) -> None:
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    left_padded = torch.zeros(3, SEQ_LEN, dtype=torch.bool)
    left_padded[1, :2] = True
    with pytest.raises(ValueError, match=r"pad_mask must be right-padded.*rows \[1\]"):
        _causal_layer(kind, padding_side="right")(x, left_padded, causal_mask(SEQ_LEN))

    # The default accepts the same batch.
    assert torch.isfinite(_causal_layer(kind)(x, left_padded, causal_mask(SEQ_LEN))[0]).all()


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_rejects_a_causal_mask_that_blocks_more_than_the_future(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    blocked = causal_mask(SEQ_LEN)
    blocked[3, 0] = True
    with pytest.raises(ValueError, match="must block only future sequence positions.*blocks 1 past"):
        layer(torch.randn(3, SEQ_LEN, D_MODEL), _right_padded_batch(), blocked)


def test_padding_side_is_validated_and_only_causal_layers_take_it() -> None:
    with pytest.raises(ValueError, match="padding_side must be 'any' or 'right', got 'left'"):
        _causal_layer("causal_encoder_layer", padding_side="left")
    with pytest.raises(ValueError, match="padding_side must be 'any' or 'right', got 'left'"):
        _causal_layer("causal_population_layer", padding_side="left")
    with pytest.raises(TypeError, match="padding_side"):
        EncoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16, padding_side="right")


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_padding_side_is_a_run_setting_and_defaults_to_any(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    config = layer.to_persisted_config()
    assert "padding_side" not in config
    assert type(layer).RUN_SETTINGS["padding_side"] == "any"
    assert _causal_layer(kind).padding_side == "any"
    assert type(layer).from_persisted_config(name="layer", payload=config).padding_side == "any"

    # A configuration that holds the setting still sets it.
    restored = type(layer).from_persisted_config(name="layer", payload={**config, "padding_side": "right"})
    assert restored.padding_side == "right"


def _left_padded_batch() -> torch.Tensor:
    # The right-padded batch reversed: its partly padded row has real tokens after padding.
    return _right_padded_batch().flip(-1)


def _check_calls(layer: CausalEncoderLayer, x: torch.Tensor, pad_masks: list[torch.Tensor]) -> int:
    """Run the layer on each pad mask and return how many of them the right-padding check read."""

    with mock.patch.object(transformer_blocks, "validate_right_padded", wraps=validate_right_padded) as check:
        for pad_mask in pad_masks:
            layer(x, pad_mask, causal_mask(SEQ_LEN))
    return check.call_count


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_first_stops_once_a_padded_batch_passed(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    assert layer.right_padding_check == "first"
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    # A sanity check of the code that builds the batches: later batches are not checked.
    assert _check_calls(layer, x, [_right_padded_batch(), _left_padded_batch(), _right_padded_batch()]) == 1

    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        _causal_layer(kind, padding_side="right")(x, _left_padded_batch(), causal_mask(SEQ_LEN))


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_first_is_not_settled_by_batches_without_padding(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    unpadded = torch.zeros(3, SEQ_LEN, dtype=torch.bool)
    # A warm-up batch without padding passes whatever side the batches are padded on.
    layer(x, unpadded, causal_mask(SEQ_LEN))
    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        layer(x, _left_padded_batch(), causal_mask(SEQ_LEN))

    # A pipeline that never pads stops being checked after a few batches.
    layer = _causal_layer(kind, padding_side="right")
    limit = transformer_blocks.RIGHT_PADDING_BATCHES_WITHOUT_PADDING
    assert _check_calls(layer, x, [torch.zeros(3, SEQ_LEN, dtype=torch.bool) for _ in range(limit + 2)]) == limit


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_first_checks_each_mode_and_network_on_their_own(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    _set_mode(layer, True)
    layer(x, _right_padded_batch(), causal_mask(SEQ_LEN))

    # Evaluation batches often come from other code, such as a generation loop.
    _set_mode(layer, False)
    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        layer(x, _left_padded_batch(), causal_mask(SEQ_LEN))

    # So do the batches of another network that shares the layer.
    _set_mode(layer, True)
    token = base_node._RUNNING_NETWORK.set(types.SimpleNamespace(_run_key=base_node._RunKey()))
    try:
        with pytest.raises(ValueError, match="pad_mask must be right-padded"):
            layer(x, _left_padded_batch(), causal_mask(SEQ_LEN))
    finally:
        base_node._RUNNING_NETWORK.reset(token)


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_copied_layer_checks_its_first_batches_again(kind: str) -> None:
    layer = _causal_layer(kind, padding_side="right")
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    layer(x, _right_padded_batch(), causal_mask(SEQ_LEN))

    for copied in (layer.clone(), copy.deepcopy(layer)):
        assert isinstance(copied, CausalEncoderLayer)
        with pytest.raises(ValueError, match="pad_mask must be right-padded"):
            copied(x, _left_padded_batch(), causal_mask(SEQ_LEN))
    # The original keeps its record.
    layer(x, _left_padded_batch(), causal_mask(SEQ_LEN))


@pytest.mark.parametrize("kind", LAYER_KINDS)
@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_layers_run_under_inference_mode(kind: str, padding_side: str) -> None:
    # Inference tensors have no version counter, so their mask checks are not cached.
    check = "always" if padding_side == "right" else "first"
    layer = _causal_layer(kind, padding_side=padding_side, right_padding_check=check)
    prepare_for_inference([layer])
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    with torch.no_grad():
        expected = layer(x, _right_padded_batch(), causal_mask(SEQ_LEN))[0]
    with torch.inference_mode():
        mask = causal_mask(SEQ_LEN)
        actual = layer(x, _right_padded_batch(), mask)[0]
        again = layer(x, _right_padded_batch(), mask)[0]
        if padding_side == "right":
            with pytest.raises(ValueError, match="pad_mask must be right-padded"):
                layer(x, _left_padded_batch(), mask)
        allows_future = mask.clone()
        allows_future[0, 1] = False
        with pytest.raises(ValueError, match="future"):
            layer(x, _right_padded_batch(), allows_future)
    assert torch.equal(actual, expected) and torch.equal(again, expected)


def test_mask_checks_skip_the_contents_of_meta_tensors() -> None:
    meta_mask = torch.ones(3, SEQ_LEN, dtype=torch.bool, device="meta")
    assert validate_right_padded(meta_mask) is False
    base_node.validate_causal_mask(torch.zeros(SEQ_LEN, SEQ_LEN, dtype=torch.bool, device="meta"), tgt_len=SEQ_LEN)


def test_right_padding_check_reports_whether_the_mask_has_padding() -> None:
    padded = _right_padded_batch()
    assert validate_right_padded(padded) is True
    # The cached result gives the same answer.
    assert validate_right_padded(padded) is True
    assert validate_right_padded(torch.zeros(3, SEQ_LEN, dtype=torch.bool)) is False


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_always_checks_every_batch_and_off_none(kind: str) -> None:
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    always = _causal_layer(kind, padding_side="right", right_padding_check="always")
    always(x, _right_padded_batch(), causal_mask(SEQ_LEN))
    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        always(x, _left_padded_batch(), causal_mask(SEQ_LEN))

    off = _causal_layer(kind, padding_side="right", right_padding_check="off")
    with mock.patch.object(transformer_blocks, "validate_right_padded", wraps=validate_right_padded) as check:
        off(x, _left_padded_batch(), causal_mask(SEQ_LEN))
    assert check.call_count == 0


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_is_validated_is_a_run_setting_and_defaults_to_first(kind: str) -> None:
    with pytest.raises(ValueError, match=r"right_padding_check must be one of \['first', 'always', 'off'\]"):
        _causal_layer(kind, right_padding_check="sometimes")

    layer = _causal_layer(kind, padding_side="right", right_padding_check="off")
    config = layer.to_persisted_config()
    assert "right_padding_check" not in config
    assert type(layer).RUN_SETTINGS["right_padding_check"] == "first"
    assert type(layer).from_persisted_config(name="layer", payload=config).right_padding_check == "first"

    # A configuration that holds the setting still sets it.
    payload = {**config, "padding_side": "right", "right_padding_check": "off"}
    assert type(layer).from_persisted_config(name="layer", payload=payload).right_padding_check == "off"


def test_right_padding_check_accepts_right_padded_rows_and_names_the_others() -> None:
    validate_right_padded(_right_padded_batch())
    validate_right_padded(torch.zeros(2, 0, dtype=torch.bool))

    mask = torch.zeros(12, 4, dtype=torch.bool)
    mask[:, 1] = True  # padding followed by real tokens in every row
    with pytest.raises(ValueError, match=r"rows \[0, 1, 2, 3, 4, 5, 6, 7\] and 4 more"):
        validate_right_padded(mask)
    with pytest.raises(ValueError, match="pad_mask must be dtype=bool"):
        validate_right_padded(torch.zeros(2, 4))
    with pytest.raises(ValueError, match=r"pad_mask must have shape \(batch, seq_len\)"):
        validate_right_padded(torch.zeros(4, dtype=torch.bool))


def test_right_padding_check_runs_once_per_mask_version() -> None:
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[1, 2:] = True
    validate_right_padded(mask)

    # A write through .data keeps the version counter, so the cached result still applies.
    mask.data[0, 0] = True
    validate_right_padded(mask)

    # A tracked in-place write bumps the version, and the mask is checked again.
    mask[0, 1] = False
    with pytest.raises(ValueError, match=r"rows \[0\]"):
        validate_right_padded(mask)


def test_layer_stack_checks_a_shared_pad_mask_once() -> None:
    layers = [_causal_layer("causal_encoder_layer", padding_side="right") for _ in range(3)]
    pad = _right_padded_batch()
    hidden = torch.randn(3, SEQ_LEN, D_MODEL)
    cache_mask_check = base_node._cache_mask_check

    with mock.patch.object(base_node, "_cache_mask_check", wraps=cache_mask_check) as recorded:
        for layer in layers:
            hidden = layer(hidden, pad, causal_mask(SEQ_LEN))[0]

    right_padding_checks = [
        call for call in recorded.call_args_list if call.args[0] is base_node._RIGHT_PADDED_VALIDATED
    ]
    assert len(right_padding_checks) == 1


@requires_cuda
@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_right_padding_matches_any_padding_at_real_positions_in_bfloat16_on_cuda(
    norm_first: bool, training: bool
) -> None:
    device = torch.device("cuda")
    any_layer = _causal_layer("causal_encoder_layer", d_model=64, num_heads=4, norm_first=norm_first)
    right_layer = _causal_layer(
        "causal_encoder_layer", d_model=64, num_heads=4, norm_first=norm_first, padding_side="right"
    )
    for layer in (any_layer, right_layer):
        _move(layer, device, torch.bfloat16)
        _set_mode(layer, training)
    x = torch.randn(3, SEQ_LEN, 64, device=device, dtype=torch.bfloat16)
    pad = _right_padded_batch(device)
    causal = causal_mask(SEQ_LEN).to(device)

    with torch.set_grad_enabled(training):
        expected = any_layer(x, pad, causal)[0]
        actual = right_layer(x, pad, causal)[0]

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[~pad].float(), expected[~pad].float(), rtol=2e-2, atol=5e-2)


@requires_cuda
def test_right_padding_runs_on_the_flash_attention_kernel() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("this PyTorch build has no flash attention kernel")
    device = torch.device("cuda")
    right_layer = _causal_layer("causal_encoder_layer", d_model=64, num_heads=4, padding_side="right")
    any_layer = _causal_layer("causal_encoder_layer", d_model=64, num_heads=4)
    for layer in (right_layer, any_layer):
        _move(layer, device, torch.bfloat16)
        prepare_for_training([layer])
    x = torch.randn(3, SEQ_LEN, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    pad = _right_padded_batch(device)
    causal = causal_mask(SEQ_LEN).to(device)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        output = right_layer(x, pad, causal)[0]
        output.float().square().sum().backward()
        # With a merged pad mask no flash kernel applies.
        with pytest.raises(RuntimeError):
            any_layer(x, pad, causal)

    assert torch.isfinite(output).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("kind", LAYER_KINDS)
@pytest.mark.parametrize("right_padding_check", ["always", "off"])
def test_layers_warn_when_right_padding_check_has_no_effect(kind: str, right_padding_check: str) -> None:
    with pytest.warns(UserWarning, match="has no effect with padding_side='any'"):
        _causal_layer(kind, right_padding_check=right_padding_check)


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_layers_do_not_warn_about_right_padding_checks_that_run(kind: str) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*right_padding_check")
        _causal_layer(kind)
        for check in ("first", "always", "off"):
            _causal_layer(kind, padding_side="right", right_padding_check=check)


@pytest.mark.parametrize("kind", LAYER_KINDS)
def test_right_padding_check_first_is_not_settled_by_fully_padded_sequences(kind: str) -> None:
    # A fully padded sequence is padded on both sides, so it tells nothing about the collator.
    layer = _causal_layer(kind, padding_side="right")
    x = torch.randn(3, SEQ_LEN, D_MODEL)
    only_fully_padded = torch.zeros(3, SEQ_LEN, dtype=torch.bool)
    only_fully_padded[0] = True
    layer(x, only_fully_padded, causal_mask(SEQ_LEN))
    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        layer(x, _left_padded_batch(), causal_mask(SEQ_LEN))
