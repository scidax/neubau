from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from neubau import Network
from neubau.builders import (
    build_causal_body,
    build_encoder_body,
    build_sparse_topk_causal_encoder_population_nodes,
    build_sparse_topk_encoder_population_nodes,
)
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_default_networks,
    build_moe_lm,
    build_moe_networks,
    build_population_lm,
    build_population_networks,
)
from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
    SparseTopKEncoderPopulationLayerNode,
    base_node,
)
from neubau.utils import make_causal_mask, walk_child_nodes

LmBuilder = Callable[[dict[str, Any]], Network]
LM_BUILDERS: dict[str, LmBuilder] = {
    "default": lambda options: build_default_lm(ModelFactorySpec(num_encoder_layers=2, **options)),
    "moe": lambda options: build_moe_lm(MoeFactorySpec(base=ModelFactorySpec(**options))),
    "population": lambda options: build_population_lm(
        PopulationFactorySpec(base=ModelFactorySpec(num_encoder_layers=2, **options))
    ),
}


def _encoder_layers(networks: dict[str, Network]) -> list[EncoderLayer]:
    """Return every encoder layer in the networks, including population experts."""

    layers: list[EncoderLayer] = []
    for network in networks.values():
        for node in network.nodes.values():
            if isinstance(node, SparseTopKEncoderPopulationLayerNode):
                layers.extend(node.expert_nodes)
            elif isinstance(node, EncoderLayer):
                layers.append(node)
    return layers


def _lm_inputs(spec: ModelFactorySpec) -> dict[str, torch.Tensor]:
    # Right-padded: the second sequence ends in three padding tokens.
    pad_mask = torch.zeros(2, spec.max_seq_len, dtype=torch.bool)
    pad_mask[1, -3:] = True
    return {
        "input_ids": torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }


def _seeded_lm(factory: str, **options: Any) -> Network:
    # The same seed gives networks of one factory the same weights, whatever the layer options.
    torch.manual_seed(0)
    return LM_BUILDERS[factory](options)


def test_bodies_and_population_builders_pass_padding_side_and_activation_checkpointing() -> None:
    sizes = {"d_model": 8, "num_heads": 2, "d_ff": 16}
    causal_layers = build_causal_body(
        num_encoder_layers=2, padding_side="right", right_padding_check="off", activation_checkpointing=True, **sizes
    )[:-1]
    encoder_layers = build_encoder_body(num_encoder_layers=2, activation_checkpointing=True, **sizes)[:-1]
    causal_population, _ = build_sparse_topk_causal_encoder_population_nodes(
        prefix="text_",
        num_layers=2,
        num_experts=2,
        padding_side="right",
        right_padding_check="off",
        activation_checkpointing=True,
        **sizes,
    )
    encoder_population, _ = build_sparse_topk_encoder_population_nodes(
        prefix="image_", num_layers=1, num_experts=2, activation_checkpointing=True, **sizes
    )

    for layer in causal_layers + causal_population:
        assert isinstance(layer, CausalEncoderLayer)
        assert layer.padding_side == "right" and layer.activation_checkpointing
        assert layer.right_padding_check == "off"
    assert all(isinstance(layer, SparseTopKCausalEncoderPopulationLayerNode) for layer in causal_population)
    population_layer = encoder_population[0]
    assert isinstance(population_layer, SparseTopKEncoderPopulationLayerNode)
    for layer in [*encoder_layers, *population_layer.expert_nodes]:
        assert isinstance(layer, EncoderLayer) and not isinstance(layer, CausalEncoderLayer)
        assert layer.activation_checkpointing


@pytest.mark.parametrize(
    "build_networks",
    [
        lambda base: build_default_networks(base),
        lambda base: build_moe_networks(MoeFactorySpec(base=base)),
        lambda base: build_population_networks(PopulationFactorySpec(base=base)),
    ],
    ids=["default", "moe", "population"],
)
def test_factories_pass_padding_side_to_causal_layers_and_checkpointing_to_all(
    build_networks: Callable[[ModelFactorySpec], dict[str, Network]],
) -> None:
    spec = ModelFactorySpec(padding_side="right", right_padding_check="always", activation_checkpointing=True)
    layers = _encoder_layers(build_networks(spec))
    causal_layers = [layer for layer in layers if isinstance(layer, CausalEncoderLayer)]
    assert causal_layers and len(causal_layers) < len(layers)
    assert all(layer.padding_side == "right" for layer in causal_layers)
    assert all(layer.right_padding_check == "always" for layer in causal_layers)
    assert all(layer.activation_checkpointing for layer in layers)

    default_layers = _encoder_layers(build_networks(ModelFactorySpec()))
    default_causal = [layer for layer in default_layers if isinstance(layer, CausalEncoderLayer)]
    assert all(layer.padding_side == "any" and layer.right_padding_check == "first" for layer in default_causal)
    assert not any(layer.activation_checkpointing for layer in default_layers)


@pytest.mark.parametrize("factory", sorted(LM_BUILDERS))
def test_right_padded_lms_match_default_lms_at_real_positions(factory: str) -> None:
    default_lm = _seeded_lm(factory)
    right_lm = _seeded_lm(factory, padding_side="right", activation_checkpointing=True)
    default_state, right_state = default_lm.state_dict(), right_lm.state_dict()
    assert default_state.keys() == right_state.keys()
    assert all(torch.equal(default_state[key], right_state[key]) for key in default_state)
    default_lm.eval()
    right_lm.eval()
    inputs = _lm_inputs(ModelFactorySpec())
    real = ~inputs["pad_mask"]

    with torch.no_grad():
        expected = default_lm(**inputs)["logits"]
        actual = right_lm(**inputs)["logits"]

    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[real], expected[real], rtol=1e-5, atol=1e-5)


NETWORK_BUILDERS: dict[str, Callable[[ModelFactorySpec], dict[str, Network]]] = {
    "default": build_default_networks,
    "moe": lambda base: build_moe_networks(MoeFactorySpec(base=base)),
    "population": lambda base: build_population_networks(PopulationFactorySpec(base=base)),
}


@pytest.mark.parametrize("factory", sorted(NETWORK_BUILDERS))
def test_networks_sharing_right_padded_layers_each_check_their_first_batches(factory: str) -> None:
    networks = NETWORK_BUILDERS[factory](ModelFactorySpec(padding_side="right"))
    spec = ModelFactorySpec()
    with torch.no_grad():
        # The language model's right-padded batch passes the shared causal layers' check ...
        networks["lm"](**_lm_inputs(spec))
        assert base_node._RUN_STATE.network is None and base_node._RUN_STATE.settings is None

        # ... and the contrastive network's left-padded batch is still checked.
        seq_len = spec.max_seq_len - 1
        text_pad_mask = torch.zeros(2, seq_len, dtype=torch.bool)
        text_pad_mask[1, :3] = True
        contrastive_inputs = {
            "input_ids": torch.randint(0, spec.vocab_size, (2, seq_len)),
            "text_pad_mask": text_pad_mask,
            "text_causal_mask": make_causal_mask(seq_len),
            "image": torch.randn(2, 3, 8, 8),
            "image_pad_mask": torch.zeros(2, 4, dtype=torch.bool),
        }
        with pytest.raises(ValueError, match="pad_mask must be right-padded"):
            networks["image_text_contrastive"](**contrastive_inputs)
        assert base_node._RUN_STATE.network is None and base_node._RUN_STATE.settings is None


@pytest.mark.parametrize("factory", sorted(LM_BUILDERS))
def test_checkpointed_lms_train_exactly_like_plain_lms(factory: str) -> None:
    inputs = _lm_inputs(ModelFactorySpec())
    results = []
    for activation_checkpointing in (False, True):
        lm = _seeded_lm(factory, padding_side="right", activation_checkpointing=activation_checkpointing)
        lm.train()
        torch.manual_seed(1)
        logits = lm(**inputs)["logits"]
        logits[~inputs["pad_mask"]].square().mean().backward()
        grads = {name: parameter.grad for name, parameter in lm.named_parameters()}
        results.append((logits.detach(), grads))

    (plain_logits, plain_grads), (checkpointed_logits, checkpointed_grads) = results
    assert torch.equal(plain_logits, checkpointed_logits)
    assert plain_grads.keys() == checkpointed_grads.keys()
    for name, plain_grad in plain_grads.items():
        checkpointed_grad = checkpointed_grads[name]
        if plain_grad is None:
            assert checkpointed_grad is None, name
        else:
            assert checkpointed_grad is not None and torch.equal(plain_grad, checkpointed_grad), name


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"padding_side": "left"}, "ModelFactorySpec.padding_side must be one of"),
        ({"right_padding_check": "never"}, "ModelFactorySpec.right_padding_check must be one of"),
        ({"activation_checkpointing": 1}, "ModelFactorySpec.activation_checkpointing must be bool; got 1"),
    ],
)
def test_model_factory_spec_validates_attention_options(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ModelFactorySpec(**options)


@pytest.mark.parametrize(
    ("build", "family_spec"),
    [(build_moe_lm, MoeFactorySpec), (build_population_lm, PopulationFactorySpec)],
    ids=["moe", "population"],
)
@pytest.mark.parametrize(("family_activation", "expected"), [(None, "gelu_tanh"), ("relu", "relu")])
def test_moe_and_population_networks_use_the_base_activation_unless_their_spec_sets_one(
    build, family_spec, family_activation, expected
) -> None:
    spec = family_spec(base=ModelFactorySpec(activation="gelu_tanh"), activation=family_activation)
    network = build(spec)
    activations = {
        visit.node.activation for visit in walk_child_nodes(network.nodes.values()) if hasattr(visit.node, "activation")
    }
    assert activations == {expected}


def test_causal_population_layers_use_the_spec_attention_dropout() -> None:
    # attention_dropout_p reached only the non-causal expert layers; the causal layers took
    # ffn_dropout_p for their attention.
    spec = PopulationFactorySpec(attention_dropout_p=0.3, ffn_dropout_p=0.05)
    layers = [
        visit.node
        for visit in walk_child_nodes(build_population_lm(spec).nodes.values())
        if isinstance(visit.node, SparseTopKCausalEncoderPopulationLayerNode)
    ]
    assert layers
    for layer in layers:
        assert layer.self_attn.dropout == 0.3
        assert layer.ffn_dropout_p == 0.05
        assert {expert.dropout_p for expert in layer.expert_nodes} == {0.05}


@pytest.mark.parametrize(
    ("build", "family_spec"),
    [(build_moe_lm, MoeFactorySpec), (build_population_lm, PopulationFactorySpec)],
    ids=["moe", "population"],
)
@pytest.mark.parametrize("dispatch", ["grouped", "loop", "fixed"])
def test_moe_and_population_factories_pass_dispatch_to_their_mixtures(build, family_spec, dispatch) -> None:
    network = build(family_spec(dispatch=dispatch))
    mixtures = [
        visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]
    assert mixtures
    assert {mixture.dispatch for mixture in mixtures} == {dispatch}


@pytest.mark.parametrize(
    ("build", "family_spec"),
    [(build_moe_lm, MoeFactorySpec), (build_population_lm, PopulationFactorySpec)],
    ids=["moe", "population"],
)
def test_moe_and_population_factories_pass_capacity_factor_to_their_mixtures(build, family_spec) -> None:
    network = build(family_spec(capacity_factor=0.0))
    mixtures = [
        visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]
    assert mixtures
    assert {mixture.capacity_factor for mixture in mixtures} == {0.0}
