"""Run settings: set by the network on its nodes, and no part of a node's state ID."""

from __future__ import annotations

from typing import Any
import warnings

import pytest
import torch

from neubau import Network
from neubau.factories import build_default_networks, build_population_lm
from neubau.factories.specs import ModelFactorySpec, PopulationFactorySpec
from neubau.node_types import (
    CausalEncoderLayer,
    InputNode,
    Node,
    OutputNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.persistence.nodes import compute_node_state_id
from neubau.run_settings import RUN_SETTING_NAMES
from neubau.utils import walk_child_nodes

from helpers import causal_mask, pad_mask

D_MODEL = 8
SEQ_LEN = 5


def _causal_layer(name: str, **options: Any) -> CausalEncoderLayer:
    return CausalEncoderLayer(name=name, d_model=D_MODEL, num_heads=2, d_ff=16, **options)


def _population_layer(name: str, **options: Any) -> SparseTopKCausalEncoderPopulationLayerNode:
    return SparseTopKCausalEncoderPopulationLayerNode(
        name=name, d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=3, **options
    )


def _moe(layer: Node) -> SparseTopKMoELayerNode:
    return next(node for node in layer.child_nodes() if isinstance(node, SparseTopKMoELayerNode))


def _network(name: str, layers: dict[str, Node], **options: Any) -> Network:
    """Chain causal layers between masked inputs and an output."""

    network = Network(
        name=name,
        nodes={
            "x": InputNode(name="x", schema=[SEQ_LEN, D_MODEL]),
            "pad_mask": InputNode(name="pad_mask", schema=[SEQ_LEN]),
            "causal_mask": InputNode(name="causal_mask", schema=[SEQ_LEN, SEQ_LEN]),
            **layers,
            "out": OutputNode(name="out"),
        },
        **options,
    )
    previous = "x"
    for key in layers:
        network.link(previous, key, input_index=0)
        network.link("pad_mask", key, input_index=1)
        network.link("causal_mask", key, input_index=2)
        previous = key
    network.link(previous, "out")
    return network


def _inputs() -> dict[str, torch.Tensor]:
    return {
        "x": torch.randn(2, SEQ_LEN, D_MODEL),
        "pad_mask": pad_mask(2, SEQ_LEN),
        "causal_mask": causal_mask(SEQ_LEN),
    }


def test_run_setting_names() -> None:
    assert RUN_SETTING_NAMES == ("activation_checkpointing", "padding_side", "right_padding_check", "dispatch")


@pytest.mark.parametrize(
    ("name", "value"),
    [("activation_checkpointing", True), ("padding_side", "right"), ("right_padding_check", "off")],
)
@pytest.mark.parametrize("kind", ["causal_encoder_layer", "causal_population_layer"])
def test_layer_run_settings_leave_the_node_state_id_unchanged(kind: str, name: str, value: Any) -> None:
    layer = _causal_layer("layer") if kind == "causal_encoder_layer" else _population_layer("layer")
    before = compute_node_state_id(layer)
    setattr(layer, name, value)
    assert compute_node_state_id(layer) == before


def test_dispatch_leaves_the_node_state_id_unchanged() -> None:
    layer = _population_layer("layer")
    moe = _moe(layer)
    before = (compute_node_state_id(layer), compute_node_state_id(moe))
    moe.dispatch = "loop"
    assert (compute_node_state_id(layer), compute_node_state_id(moe)) == before


def test_run_settings_are_validated_and_a_failing_call_changes_nothing() -> None:
    first, second = _causal_layer("first"), _causal_layer("second")
    network = _network("net", {"first": first, "second": second})
    with pytest.raises(ValueError, match="Unknown run setting 'checkpointing'"):
        network.set_run_settings(checkpointing=True)
    with pytest.raises(ValueError, match="activation_checkpointing must be True or False"):
        network.set_run_settings(activation_checkpointing="yes")
    with pytest.raises(ValueError, match="padding_side must be 'any' or 'right'"):
        network.set_run_settings(padding_side="left")
    with pytest.raises(ValueError, match="dispatch must be 'grouped' or 'loop'"):
        network.set_run_settings(dispatch="sorted")
    with pytest.raises(ValueError, match=r"has no nodes \['missing'\]"):
        network.set_run_settings(nodes=["missing"], padding_side="right")
    with pytest.raises(
        ValueError, match="no node at 'x' or among its child nodes takes the run setting 'padding_side'"
    ):
        network.set_run_settings(nodes=["first", "x"], padding_side="right")
    assert network.run_settings == {}
    assert first.padding_side == "any"
    assert network._run_settings_to_save() == ({}, {})


def test_network_wide_settings_reach_every_node_and_child_and_leave_node_state_ids() -> None:
    first, second = _population_layer("first"), _population_layer("second")
    network = _network("net", {"first": first, "second": second})
    network(**_inputs())
    node_state_ids = [compute_node_state_id(layer) for layer in (first, second)]
    network_state_id = network.state_id

    network.set_run_settings(activation_checkpointing=True, padding_side="right", dispatch="loop")

    assert network.run_settings == {"activation_checkpointing": True, "padding_side": "right", "dispatch": "loop"}
    for layer in (first, second):
        assert layer.activation_checkpointing is True
        assert layer.padding_side == "right"
        assert _moe(layer).dispatch == "loop"
    assert [compute_node_state_id(layer) for layer in (first, second)] == node_state_ids
    assert network.state_id != network_state_id
    network(**_inputs())


def test_settings_for_single_nodes_hold_until_a_network_wide_setting_replaces_them() -> None:
    first, second = _population_layer("first"), _population_layer("second")
    network = _network("net", {"first": first, "second": second}, run_settings={"dispatch": "loop"})
    network.set_run_settings(nodes="second", dispatch="grouped")
    assert (_moe(first).dispatch, _moe(second).dispatch) == ("loop", "grouped")

    network.set_run_settings(dispatch="loop")
    assert (_moe(first).dispatch, _moe(second).dispatch) == ("loop", "loop")


def test_shared_nodes_run_with_the_settings_of_the_running_network() -> None:
    layer = _causal_layer("layer")
    training = _network("training", {"layer": layer}, run_settings={"activation_checkpointing": True})
    inference = _network("inference", {"layer": layer}, run_settings={"activation_checkpointing": False})
    plain = _network("plain", {"layer": layer})
    assert layer.activation_checkpointing is False

    training(**_inputs())
    assert layer.activation_checkpointing is True
    # A network that sets no value leaves the node's value as it is.
    plain(**_inputs())
    assert layer.activation_checkpointing is True
    inference(**_inputs())
    assert layer.activation_checkpointing is False

    # A value set on the node itself holds until a network that sets one runs it.
    layer.activation_checkpointing = True
    plain(**_inputs())
    assert layer.activation_checkpointing is True
    inference(**_inputs())
    assert layer.activation_checkpointing is False


def test_nodes_added_later_take_the_network_wide_settings() -> None:
    network = _network("net", {"first": _causal_layer("first")}, run_settings={"padding_side": "right"})
    extra = _causal_layer("extra")
    network.add_node("extra", extra)
    assert extra.padding_side == "right"
    more = _causal_layer("more")
    network.add_nodes({"more": more})
    assert more.padding_side == "right"


def test_a_run_setting_without_effect_warns() -> None:
    network = _network("net", {"layer": _causal_layer("layer")})
    with pytest.warns(UserWarning, match="right_padding_check='off' has no effect with padding_side='any'"):
        network.set_run_settings(right_padding_check="off")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        network.set_run_settings(padding_side="right")


def test_the_experts_of_a_sequence_routed_population_take_activation_checkpointing() -> None:
    layer = SparseTopKEncoderPopulationLayerNode(name="pop", d_model=D_MODEL, num_heads=2, d_ff=16, num_experts=2)
    network = Network(name="net", nodes={"pop": layer})
    network.set_run_settings(activation_checkpointing=True)
    assert all(expert.activation_checkpointing is True for expert in layer.expert_nodes)
    assert layer.activation_checkpointing is True
    with pytest.raises(ValueError, match="no node at 'pop' or among its child nodes takes the run setting 'dispatch'"):
        network.set_run_settings(nodes="pop", dispatch="loop")


def test_factories_set_the_spec_run_settings_that_their_networks_take() -> None:
    networks = build_default_networks(ModelFactorySpec(padding_side="right", activation_checkpointing=True))
    assert networks["lm"].run_settings == {
        "activation_checkpointing": True,
        "padding_side": "right",
        "right_padding_check": "first",
    }
    assert networks["image_cls"].run_settings == {"activation_checkpointing": True}
    assert networks["rl_policy"].run_settings == {}

    population = build_population_lm(PopulationFactorySpec(dispatch="loop"))
    assert population.run_settings["dispatch"] == "loop"
    moe_layers = [
        visit.node
        for visit in walk_child_nodes(population.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]
    assert moe_layers
    assert all(moe.dispatch == "loop" for moe in moe_layers)


def test_a_network_compiled_in_place_sets_its_run_settings_on_every_call() -> None:
    layer = _causal_layer("layer")
    compiled = _network("compiled", {"layer": layer}, run_settings={"activation_checkpointing": True})
    eager = _network("eager", {"layer": layer}, run_settings={"activation_checkpointing": False})
    torch.compiler.reset()
    try:
        compiled.compile(backend="eager")
        compiled(**_inputs())
        assert layer.activation_checkpointing is True
        eager(**_inputs())
        assert layer.activation_checkpointing is False
        compiled(**_inputs())
        assert layer.activation_checkpointing is True
    finally:
        torch.compiler.reset()
