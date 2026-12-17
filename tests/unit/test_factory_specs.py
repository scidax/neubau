from __future__ import annotations

from collections.abc import Callable
import dataclasses

import pytest

from neubau.builders import build_vision_input_group, build_vision_input_nodes
from neubau.factories import ModelFactorySpec, MoeFactorySpec, PopulationFactorySpec
from neubau.factories.specs import spec_fingerprint


@pytest.mark.parametrize(
    ("build_spec", "message"),
    [
        (lambda: ModelFactorySpec(patch_size=0), "patch_size"),
        (lambda: ModelFactorySpec(image_size=(8, 10), patch_size=4), "divisible"),
        (lambda: ModelFactorySpec(d_model=10, num_heads=3), "divisible by num_heads"),
        (lambda: ModelFactorySpec(num_encoder_layers=0), "num_encoder_layers"),
        (lambda: ModelFactorySpec(mtp_head_offsets=()), "mtp_head_offsets"),
        (lambda: ModelFactorySpec(mtp_adapter_type="mlp"), "mtp_adapter_type"),
        (lambda: ModelFactorySpec(norm_first=1), "norm_first"),
        (lambda: ModelFactorySpec(activation="swish"), "activation"),
        (lambda: ModelFactorySpec(positional_encoding="rotary"), "positional_encoding"),
        (lambda: ModelFactorySpec(embedding_scale=0), "embedding_scale"),
        (lambda: ModelFactorySpec(embedding_dropout_p=1.5), "embedding_dropout_p"),
        (lambda: ModelFactorySpec(attention_dropout_p=-0.1), "attention_dropout_p"),
        (lambda: ModelFactorySpec(ffn_dropout_p=True), "ffn_dropout_p"),
        (lambda: ModelFactorySpec(residual_dropout_p="0.1"), "residual_dropout_p"),
        (lambda: ModelFactorySpec(residual_dropout_p=float("nan")), "residual_dropout_p"),
        (lambda: MoeFactorySpec(num_experts=1), "num_experts"),
        (lambda: MoeFactorySpec(attention_dropout_p=1.1), "attention_dropout_p"),
        (lambda: MoeFactorySpec(input_layers={"text": 0}), "input_layers"),
        (lambda: MoeFactorySpec(router_dtype="bf16"), "router_dtype"),
        (lambda: MoeFactorySpec(residual_dropout_p=1.5), "residual_dropout_p"),
        (lambda: MoeFactorySpec(activation="tanh"), "activation"),
        (lambda: PopulationFactorySpec(top_k=0), "top_k"),
        (lambda: PopulationFactorySpec(num_experts=2, top_k=3), "num_experts"),
        (lambda: PopulationFactorySpec(activation="swish"), "activation"),
        (lambda: PopulationFactorySpec(residual_dropout_p=-0.1), "residual_dropout_p"),
    ],
)
def test_factory_specs_reject_invalid_values(build_spec: Callable[[], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_spec()


def test_factory_specs_accept_the_tanh_gelu_activation() -> None:
    assert MoeFactorySpec(activation="gelu_tanh").effective_activation() == "gelu_tanh"
    assert PopulationFactorySpec(activation="gelu_tanh").effective_activation() == "gelu_tanh"


@pytest.mark.parametrize("family_spec", [MoeFactorySpec, PopulationFactorySpec])
def test_family_specs_take_the_base_activation_unless_they_set_their_own(family_spec) -> None:
    assert family_spec().effective_activation() == "gelu"
    base = ModelFactorySpec(activation="gelu_tanh")
    assert family_spec(base=base).effective_activation() == "gelu_tanh"
    assert family_spec(base=base, activation="relu").effective_activation() == "relu"
    # The spec keeps "not set", so a new base passes its activation on.
    replaced = dataclasses.replace(family_spec(), base=base)
    assert replaced.activation is None and replaced.effective_activation() == "gelu_tanh"


def test_model_factory_spec_token_and_activation_options_default_to_previous_behaviour() -> None:
    spec = ModelFactorySpec()
    assert (spec.activation, spec.positional_encoding, spec.embedding_scale) == ("gelu", "sinusoidal", True)

    gpt2_like = ModelFactorySpec(activation="gelu_tanh", positional_encoding="learned", embedding_scale=False)
    assert (gpt2_like.activation, gpt2_like.positional_encoding, gpt2_like.embedding_scale) == (
        "gelu_tanh",
        "learned",
        False,
    )


def test_model_factory_spec_dropout_defaults_to_previous_behaviour() -> None:
    spec = ModelFactorySpec()
    assert spec.embedding_dropout_p == 0.0
    assert (spec.attention_dropout_p, spec.ffn_dropout_p, spec.residual_dropout_p) == (0.1, 0.1, None)
    # The fingerprint holds the new fields, so specs that differ only in dropout share no cached nodes
    assert spec_fingerprint(spec) != spec_fingerprint(ModelFactorySpec(embedding_dropout_p=0.1))


@pytest.mark.parametrize("builder", [build_vision_input_nodes, build_vision_input_group])
def test_vision_input_builders_reject_zero_patch_size(builder: Callable[..., object]) -> None:
    with pytest.raises(ValueError, match="patch_size must be > 0"):
        builder(
            in_channels=3,
            image_size=(8, 8),
            patch_size=0,
            d_model=8,
        )


@pytest.mark.parametrize("builder", [build_vision_input_nodes, build_vision_input_group])
def test_vision_input_builders_reject_non_divisible_images(
    builder: Callable[..., object],
) -> None:
    with pytest.raises(ValueError, match="divisible by patch_size"):
        builder(
            in_channels=3,
            image_size=(8, 10),
            patch_size=4,
            d_model=8,
        )


def test_model_factory_spec_padding_idx_defaults_to_none_and_is_validated() -> None:
    assert ModelFactorySpec().padding_idx is None
    assert ModelFactorySpec(vocab_size=10, padding_idx=9).padding_idx == 9
    for invalid in (10, -1, True, 1.5, "0"):
        with pytest.raises(ValueError, match="padding_idx must be None or an int"):
            ModelFactorySpec(vocab_size=10, padding_idx=invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize("family_spec", [MoeFactorySpec, PopulationFactorySpec])
def test_family_specs_validate_dispatch(family_spec) -> None:
    assert family_spec().dispatch == "grouped"
    assert family_spec(dispatch="loop").dispatch == "loop"
    with pytest.raises(ValueError, match="dispatch"):
        family_spec(dispatch="Grouped")


def test_specs_store_numpy_numbers_as_python_numbers() -> None:
    numpy = pytest.importorskip("numpy")
    base = ModelFactorySpec(d_model=numpy.int64(8), padding_idx=numpy.int64(3), image_size=(numpy.int64(8), 8))
    assert type(base.d_model) is int
    assert type(base.padding_idx) is int
    assert [type(dimension) for dimension in base.image_size] == [int, int]
    spec = MoeFactorySpec(base=base, capacity_factor=numpy.float32(1.5), output_layers={"text": numpy.int64(2)})
    assert type(spec.capacity_factor) is float
    assert type(spec.output_layers["text"]) is int
    # The fingerprint, taken when a factory builds, failed on NumPy numbers.
    assert spec_fingerprint(spec) == spec_fingerprint(
        MoeFactorySpec(base=ModelFactorySpec(padding_idx=3), capacity_factor=1.5, output_layers={"text": 2})
    )


@pytest.mark.parametrize("field_name", ["activation", "padding_side", "positional_encoding", "right_padding_check"])
def test_specs_refuse_unhashable_choices_with_a_value_error(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"ModelFactorySpec.{field_name}"):
        ModelFactorySpec(**{field_name: [field_name]})


@pytest.mark.parametrize("family_spec", [MoeFactorySpec, PopulationFactorySpec])
def test_family_specs_take_a_capacity_factor_of_zero_for_no_limit(family_spec) -> None:
    assert family_spec().capacity_factor == 1.25
    assert family_spec(capacity_factor=0).capacity_factor == 0
    for value in (-0.5, float("inf"), True):
        with pytest.raises(ValueError, match="capacity_factor"):
            family_spec(capacity_factor=value)
