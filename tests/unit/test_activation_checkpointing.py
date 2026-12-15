from __future__ import annotations

from unittest import mock

import pytest
import torch

from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    SparseTopKCausalEncoderPopulationLayerNode,
)
from neubau.utils import prepare_for_inference, prepare_for_training, walk_child_nodes

from helpers import causal_mask

BATCH, SEQ_LEN, D_MODEL = 3, 6, 8
LAYER_KINDS = [
    "encoder_layer",
    "causal_encoder_layer",
    "right_padded_causal_encoder_layer",
    "causal_encoder_layer_with_moe",
    "causal_population_layer",
]


def _layer(kind: str, *, dropout_p: float, activation_checkpointing: bool, norm_first: bool = False) -> EncoderLayer:
    # The same seed gives the layers with and without checkpointing the same weights.
    torch.manual_seed(0)
    options = {
        "name": "layer",
        "d_model": D_MODEL,
        "num_heads": 2,
        "d_ff": 16,
        "norm_first": norm_first,
        "activation_checkpointing": activation_checkpointing,
    }
    if kind == "causal_population_layer":
        return SparseTopKCausalEncoderPopulationLayerNode(num_experts=3, dropout_p=dropout_p, **options)
    dropouts = {"attention_dropout_p": dropout_p, "ffn_dropout_p": dropout_p}
    if kind == "encoder_layer":
        return EncoderLayer(**dropouts, **options)
    if kind == "right_padded_causal_encoder_layer":
        return CausalEncoderLayer(padding_side="right", **dropouts, **options)
    if kind == "causal_encoder_layer_with_moe":
        moe = build_sparse_top2_moe_ffn_node(
            name="moe", d_model=D_MODEL, d_ff=16, num_experts=3, ffn_dropout_p=dropout_p
        )
        return CausalEncoderLayer(ffn_node=moe, **dropouts, **options)
    return CausalEncoderLayer(**dropouts, **options)


def _pad_mask() -> torch.Tensor:
    mask = torch.zeros(BATCH, SEQ_LEN, dtype=torch.bool)
    mask[1, 4:] = True
    return mask


def _named_parameters(layer: EncoderLayer) -> dict[str, torch.nn.Parameter]:
    parameters: dict[str, torch.nn.Parameter] = {}
    for visit in walk_child_nodes([layer]):
        if visit.node.model is not None:
            for parameter_name, parameter in visit.node.model.named_parameters():
                parameters.setdefault(f"{visit.node.name}.{parameter_name}", parameter)
    return parameters


def _forward_backward(layer: EncoderLayer, kind: str, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    # The same seed gives both runs the same dropout masks.
    torch.manual_seed(1)
    inputs = x.clone().requires_grad_(True)
    args = (inputs, _pad_mask()) if kind == "encoder_layer" else (inputs, _pad_mask(), causal_mask(SEQ_LEN))
    outputs = list(layer(*args))
    loss = outputs[0].square().sum()
    if kind == "causal_population_layer":
        loss = loss + outputs[3]  # router z-loss
    loss.backward()
    assert inputs.grad is not None
    return [output.detach() for output in outputs], inputs.grad


@pytest.mark.parametrize("kind", LAYER_KINDS)
@pytest.mark.parametrize("dropout_p", [0.0, 0.2])
@pytest.mark.parametrize("norm_first", [False, True])
def test_checkpointed_layer_matches_plain_layer_exactly(kind: str, dropout_p: float, norm_first: bool) -> None:
    plain = _layer(kind, dropout_p=dropout_p, activation_checkpointing=False, norm_first=norm_first)
    checkpointed = _layer(kind, dropout_p=dropout_p, activation_checkpointing=True, norm_first=norm_first)
    prepare_for_training([plain, checkpointed])
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    plain_outputs, plain_input_grad = _forward_backward(plain, kind, x)
    checkpointed_outputs, checkpointed_input_grad = _forward_backward(checkpointed, kind, x)

    assert len(plain_outputs) == len(checkpointed_outputs)
    for plain_output, checkpointed_output in zip(plain_outputs, checkpointed_outputs, strict=True):
        assert torch.equal(plain_output, checkpointed_output)
    assert torch.equal(plain_input_grad, checkpointed_input_grad)
    plain_parameters = _named_parameters(plain)
    checkpointed_parameters = _named_parameters(checkpointed)
    assert plain_parameters.keys() == checkpointed_parameters.keys()
    for parameter_name, parameter in plain_parameters.items():
        checkpointed_grad = checkpointed_parameters[parameter_name].grad
        if parameter.grad is None:
            assert checkpointed_grad is None, parameter_name
        else:
            assert checkpointed_grad is not None and torch.equal(parameter.grad, checkpointed_grad), parameter_name


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_checkpointed_layer_recomputes_its_sublayers_in_backward(activation_checkpointing: bool) -> None:
    layer = _layer("causal_encoder_layer", dropout_p=0.0, activation_checkpointing=activation_checkpointing)
    prepare_for_training([layer])
    calls: list[int] = []
    layer.ffn.register_forward_hook(lambda *_: calls.append(1))

    _forward_backward(layer, "causal_encoder_layer", torch.randn(BATCH, SEQ_LEN, D_MODEL))

    assert len(calls) == (2 if activation_checkpointing else 1)


@pytest.mark.parametrize(
    ("training", "grad_enabled", "expected_calls"),
    [(True, True, 1), (True, False, 0), (False, True, 0), (False, False, 0)],
)
def test_checkpointing_applies_only_in_training_with_gradients(
    training: bool, grad_enabled: bool, expected_calls: int
) -> None:
    layer = _layer("causal_encoder_layer", dropout_p=0.1, activation_checkpointing=True)
    if training:
        prepare_for_training([layer])
    else:
        prepare_for_inference([layer])
    checkpoint = torch.utils.checkpoint.checkpoint

    with (
        torch.set_grad_enabled(grad_enabled),
        mock.patch.object(torch.utils.checkpoint, "checkpoint", wraps=checkpoint) as recorded,
    ):
        layer(torch.randn(BATCH, SEQ_LEN, D_MODEL), _pad_mask(), causal_mask(SEQ_LEN))

    assert recorded.call_count == expected_calls
    if expected_calls:
        assert recorded.call_args.kwargs["use_reentrant"] is False


@pytest.mark.parametrize("kind", ["encoder_layer", "causal_encoder_layer", "causal_population_layer"])
def test_activation_checkpointing_is_a_run_setting_and_defaults_to_off(kind: str) -> None:
    layer = _layer(kind, dropout_p=0.0, activation_checkpointing=True)
    config = layer.to_persisted_config()
    assert "activation_checkpointing" not in config
    assert type(layer).RUN_SETTINGS["activation_checkpointing"] is False
    assert _layer(kind, dropout_p=0.0, activation_checkpointing=False).to_persisted_config() == config
    assert type(layer).from_persisted_config(name="layer", payload=config).activation_checkpointing is False

    # A configuration that holds the setting still sets it.
    restored = type(layer).from_persisted_config(name="layer", payload={**config, "activation_checkpointing": True})
    assert restored.activation_checkpointing is True


def test_activation_checkpointing_adds_no_weights() -> None:
    plain = _layer("causal_encoder_layer_with_moe", dropout_p=0.0, activation_checkpointing=False)
    checkpointed = _layer("causal_encoder_layer_with_moe", dropout_p=0.0, activation_checkpointing=True)
    assert plain.model is not None and checkpointed.model is not None
    assert plain.model.state_dict().keys() == checkpointed.model.state_dict().keys()
    assert _named_parameters(plain).keys() == _named_parameters(checkpointed).keys()
