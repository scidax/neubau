"""Run settings: set by the network on its nodes, and no part of a node's state ID."""

from __future__ import annotations

from typing import Any
import gc
import warnings

import pytest
import torch

from neubau import Network
from neubau.factories import build_default_networks, build_population_lm
from neubau.factories.specs import ModelFactorySpec, PopulationFactorySpec
from neubau.node_types import base_node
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
from neubau.utils import deepcopy_network, walk_child_nodes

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
    assert RUN_SETTING_NAMES == (
        "activation_checkpointing",
        "padding_side",
        "right_padding_check",
        "dispatch",
        "attention_kernel",
        "kv_cache",
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("activation_checkpointing", True),
        ("padding_side", "right"),
        ("right_padding_check", "off"),
        ("attention_kernel", "flex"),
    ],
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
    with pytest.raises(ValueError, match="dispatch must be 'grouped', 'loop' or 'fixed'"):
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
    # A network that sets no value runs the node with the node's own value.
    plain(**_inputs())
    assert layer.activation_checkpointing is False
    inference(**_inputs())
    assert layer.activation_checkpointing is False

    # An assignment changes the node's own value, which networks that set none run it with.
    layer.activation_checkpointing = True
    inference(**_inputs())
    assert layer.activation_checkpointing is False
    plain(**_inputs())
    assert layer.activation_checkpointing is True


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


@pytest.mark.parametrize(
    ("name", "value"),
    [("activation_checkpointing", "false"), ("padding_side", "left"), ("right_padding_check", "sometimes")],
)
def test_run_settings_assigned_to_a_node_are_validated(name: str, value: Any) -> None:
    layer = _causal_layer("layer")
    with pytest.raises(ValueError, match=name):
        setattr(layer, name, value)
    assert getattr(layer, name) == CausalEncoderLayer.RUN_SETTINGS[name]
    moe = _moe(_population_layer("population"))
    with pytest.raises(ValueError, match="dispatch must be 'grouped', 'loop' or 'fixed'"):
        moe.dispatch = "sorted"  # type: ignore[assignment]
    assert moe.dispatch == "grouped"


def test_a_network_saves_the_own_values_of_its_nodes_not_those_other_networks_set() -> None:
    layer = _causal_layer("layer")
    plain = _network("plain", {"layer": layer})
    state_id = plain.state_id
    other = _network(
        "other", {"layer": layer}, run_settings={"activation_checkpointing": True, "padding_side": "right"}
    )
    other(**_inputs())
    assert layer.activation_checkpointing is True and layer.padding_side == "right"
    assert plain.state_id == state_id
    assert plain._run_settings_to_save() == ({}, {})

    # An assignment gives the node its own value, which the network saves and runs with.
    layer.padding_side = "right"
    assert plain._run_settings_to_save() == ({}, {str(layer.object_id): {"padding_side": "right"}})
    assert plain.state_id != state_id
    other.set_run_settings(padding_side="any")
    other(**_inputs())
    plain(**_inputs())
    assert layer.padding_side == "right" and layer.activation_checkpointing is False


def test_run_settings_of_an_outer_network_leave_a_composite_node_state_id() -> None:
    outer = _network("outer", {"a": _causal_layer("a"), "b": _causal_layer("b")})
    composite = outer.lock("comp", ["a"])
    state_id = compute_node_state_id(composite)
    outer.set_run_settings(activation_checkpointing=True, padding_side="right")
    outer(**_inputs())
    assert compute_node_state_id(composite) == state_id


def test_copies_of_a_network_keep_the_settings_of_single_nodes() -> None:
    network = _network(
        "net",
        {"first": _population_layer("first"), "second": _population_layer("second")},
        run_settings={"dispatch": "loop"},
    )
    network.set_run_settings(nodes="second", dispatch="grouped")
    copied = deepcopy_network(network)
    assert copied._run_key is not network._run_key
    copied(**_inputs())
    assert _moe(copied.nodes["first"]).dispatch == "loop"
    assert _moe(copied.nodes["second"]).dispatch == "grouped"
    assert copied._run_settings_to_save()[1] == {str(_moe(copied.nodes["second"]).object_id): {"dispatch": "grouped"}}


def _parameter_gradients(network: Network) -> list[torch.Tensor]:
    return [parameter.grad.clone() for parameter in network.parameters() if parameter.grad is not None]


@pytest.mark.parametrize(
    ("forward_settings", "other_settings"),
    [
        ({"padding_side": "right"}, {"padding_side": "any"}),
        ({"padding_side": "any"}, {"padding_side": "right"}),
        ({"dispatch": "grouped"}, {"dispatch": "loop"}),
    ],
)
def test_checkpointed_layers_recompute_with_the_settings_of_their_forward_pass(
    forward_settings: dict[str, Any], other_settings: dict[str, Any]
) -> None:
    # Backward recomputes a checkpointed layer after a network that shares it with other run
    # settings has run, as when two networks' losses are summed before one backward pass.
    torch.manual_seed(0)
    layers: dict[str, Node] = {"a": _causal_layer("a", residual_dropout_p=0.1), "b": _population_layer("b")}
    training = _network("training", layers, run_settings={"activation_checkpointing": True, **forward_settings})
    other = _network("other", layers, run_settings=other_settings)
    inputs = _inputs()

    torch.manual_seed(1)
    training(**inputs)["out"].sum().backward()
    expected = _parameter_gradients(training)
    training.zero_grad(set_to_none=True)

    torch.manual_seed(1)
    output = training(**inputs)["out"]
    other(**inputs)
    output.sum().backward()
    for actual, reference in zip(_parameter_gradients(training), expected, strict=True):
        torch.testing.assert_close(actual, reference)
    # The recomputation ran inside the forward pass's network, so it left no record outside one
    records = layers["a"]._right_padding_checks  # type: ignore[attr-defined]
    assert records is None or base_node._NO_NETWORK not in records


def test_a_network_called_through_forward_sets_its_run_settings() -> None:
    layer = _causal_layer("layer")
    checkpointing = _network("checkpointing", {"layer": layer}, run_settings={"activation_checkpointing": True})
    plain = _network("plain", {"layer": layer})
    plain(**_inputs())
    assert layer.activation_checkpointing is False
    checkpointing.forward(**_inputs())
    assert layer.activation_checkpointing is True


def test_restored_settings_for_single_nodes_must_belong_to_nodes_that_take_them() -> None:
    # Loading checks the manifest's content hash first, so this guards hand-made manifests.
    layer = _causal_layer("layer")
    network = _network("net", {"layer": layer})
    with pytest.raises(ValueError, match="which it lacks"):
        network._restore_run_settings({}, {"0" * 32: {"padding_side": "right"}})
    with pytest.raises(ValueError, match="which takes none of them"):
        network._restore_run_settings({}, {str(layer.object_id): {"dispatch": "loop"}})


def test_records_a_shared_layer_keeps_for_each_network_go_with_the_network() -> None:
    layer = _causal_layer("layer", padding_side="right")
    network = _network("kept", {"layer": layer})
    network(**_inputs())
    for _ in range(3):
        _network("temporary", {"layer": layer})(**_inputs())
    gc.collect()
    records = layer._right_padding_checks
    assert records is not None and list(records) == [network._run_key]
