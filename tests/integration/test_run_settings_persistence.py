"""Run settings saved with the network: round trips, checkpoints and older files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from neubau import Network
from neubau.node_types import (
    CausalEncoderLayer,
    InputNode,
    Node,
    OutputNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.persistence import load_checkpoint, load_network, save_checkpoint, save_network
from neubau.persistence.networks import network_state_part_dir

from helpers import assert_networks_behave_identically, causal_mask, pad_mask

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
    inputs = {
        "x": torch.randn(2, SEQ_LEN, D_MODEL),
        "pad_mask": pad_mask(2, SEQ_LEN),
        "causal_mask": causal_mask(SEQ_LEN),
    }
    inputs["pad_mask"][1, -2:] = True
    return inputs


def _manifest_path(parts_dir: Path, network: Network, state_id: str) -> Path:
    return network_state_part_dir(parts_dir, network.object_id, state_id) / "network.json"


def test_run_settings_survive_a_network_round_trip(tmp_path: Path) -> None:
    first = _population_layer("first")
    # A value of the node's own, which the network does not set.
    second = _population_layer("second", activation_checkpointing=True)
    network = _network("net", {"first": first, "second": second}, run_settings={"padding_side": "right"})
    network.set_run_settings(nodes="first", dispatch="loop")
    network(**_inputs())

    state_id = save_network(network, parts_dir=tmp_path)
    manifest = json.loads(_manifest_path(tmp_path, network, state_id).read_text())
    assert manifest["format"] == "neubau.network.v2"
    assert manifest["run_settings"] == {"padding_side": "right"}
    assert manifest["node_run_settings"] == {
        _moe(first).object_id: {"dispatch": "loop"},
        second.object_id: {"activation_checkpointing": True},
    }

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    loaded_first, loaded_second = loaded.nodes["first"], loaded.nodes["second"]
    assert isinstance(loaded_first, CausalEncoderLayer) and isinstance(loaded_second, CausalEncoderLayer)
    assert (loaded_first.padding_side, loaded_second.padding_side) == ("right", "right")
    assert (_moe(loaded_first).dispatch, _moe(loaded_second).dispatch) == ("loop", "grouped")
    assert (loaded_first.activation_checkpointing, loaded_second.activation_checkpointing) == (False, True)
    assert loaded.run_settings == {"padding_side": "right"}
    assert loaded.state_id == state_id
    assert_networks_behave_identically(network, loaded, _inputs(), output_key="out")


def test_a_run_setting_changes_the_network_state_but_not_the_node_states(tmp_path: Path) -> None:
    layer = _causal_layer("layer")
    network = _network("net", {"layer": layer})
    network(**_inputs())
    first_state = save_network(network, parts_dir=tmp_path)
    layer_state = layer.last_saved_state_id

    network.set_run_settings(activation_checkpointing=True)
    second_state = save_network(network, parts_dir=tmp_path)
    assert second_state != first_state
    assert layer.last_saved_state_id == layer_state

    # Without run settings the manifest holds none, so the state ID is computed as in 0.1.0.
    manifest = json.loads(_manifest_path(tmp_path, network, first_state).read_text())
    assert "run_settings" not in manifest and "node_run_settings" not in manifest


def test_network_files_written_by_0_1_0_still_load(tmp_path: Path) -> None:
    network = _network("net", {"layer": _causal_layer("layer")})
    network(**_inputs())
    state_id = save_network(network, parts_dir=tmp_path)
    path = _manifest_path(tmp_path, network, state_id)
    manifest = json.loads(path.read_text())
    manifest["format"] = "neubau.network.v1"
    path.write_text(json.dumps(manifest))

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert loaded.run_settings == {}
    assert loaded.nodes["layer"].padding_side == "any"
    assert_networks_behave_identically(network, loaded, _inputs(), output_key="out")


def test_invalid_saved_run_settings_are_refused(tmp_path: Path) -> None:
    network = _network("net", {"layer": _causal_layer("layer")}, run_settings={"padding_side": "right"})
    network(**_inputs())
    state_id = save_network(network, parts_dir=tmp_path)
    path = _manifest_path(tmp_path, network, state_id)
    manifest = json.loads(path.read_text())
    manifest["run_settings"] = {"padding_side": "left"}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="padding_side must be 'any' or 'right'"):
        load_network(network.object_id, parts_dir=tmp_path)


def test_networks_of_a_checkpoint_keep_their_own_settings_for_shared_nodes(tmp_path: Path) -> None:
    layer = _causal_layer("layer")
    training = _network("training", {"layer": layer}, run_settings={"activation_checkpointing": True})
    inference = _network("inference", {"layer": layer}, run_settings={"activation_checkpointing": False})
    training(**_inputs())
    inference(**_inputs())
    checkpoint_id = save_checkpoint(
        name="run", networks={"training": training, "inference": inference}, parts_dir=tmp_path
    )

    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    shared = loaded.networks["training"].nodes["layer"]
    assert shared is loaded.networks["inference"].nodes["layer"]
    loaded.networks["training"](**_inputs())
    assert shared.activation_checkpointing is True
    loaded.networks["inference"](**_inputs())
    assert shared.activation_checkpointing is False
