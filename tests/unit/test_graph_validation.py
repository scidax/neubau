from __future__ import annotations

import dataclasses
from pathlib import Path
import re
from typing import Any
import weakref

import pytest
import torch

from neubau import Connection, Network, load_network
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import (
    WILDCARD_DIM,
    FullyConnectedNode,
    InputNode,
    Node,
    OutputNode,
    PositionalEncodingNode,
    ReLUNode,
    base_node,
)
from neubau.node_types.base_node import validate_causal_mask
from neubau.node_types.transformer_blocks import CausalEncoderLayer
from neubau.utils import make_causal_mask


def _linear_network(name: str = "g") -> Network:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc": FullyConnectedNode(name="fc", in_features=4, out_features=2),
        "out": OutputNode(name="out"),
    }
    network = Network(name=name, nodes=nodes)
    network.link("x", "fc")
    network.link("fc", "out")
    return network


def test_cycle_detection_raises() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "a": FullyConnectedNode(name="a", in_features=4, out_features=4),
        "b": FullyConnectedNode(name="b", in_features=4, out_features=4),
    }
    network = Network(name="cycle", nodes=nodes)
    network.link("x", "a")
    network.link("a", "b")
    original_connections = network.connections
    original_reverse_connections = network.reverse_connections
    original_execution_order = network.execution_order
    original_modules = network._node_modules
    original_dirty = network._structure_dirty
    with pytest.raises(ValueError):
        network.link("b", "a")
    assert network.connections is original_connections
    assert network.reverse_connections is original_reverse_connections
    assert network.execution_order is original_execution_order
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty


def test_duplicate_connection_raises() -> None:
    network = _linear_network()
    with pytest.raises(ValueError):
        network.link("x", "fc")


def test_non_contiguous_input_index_raises() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc": FullyConnectedNode(name="fc", in_features=4, out_features=4),
        "sink": FullyConnectedNode(name="sink", in_features=4, out_features=4),
    }
    network = Network(name="ports", nodes=nodes)
    network.link("x", "sink", input_index=0)
    original_connections = network.connections
    original_reverse_connections = network.reverse_connections
    original_execution_order = network.execution_order
    original_modules = network._node_modules
    original_dirty = network._structure_dirty
    with pytest.raises(ValueError):
        # input_index 2 leaves a gap (missing index 1).
        network.link("fc", "sink", input_index=2)
    assert network.connections is original_connections
    assert network.reverse_connections is original_reverse_connections
    assert network.execution_order is original_execution_order
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty


def test_invalid_source_output_port_rejection_is_atomic() -> None:
    network = _linear_network()
    original_connections = network.connections
    original_reverse_connections = network.reverse_connections
    original_execution_order = network.execution_order
    original_modules = network._node_modules
    original_dirty = network._structure_dirty

    with pytest.raises(ValueError, match="does not have output port 1"):
        network.link("fc", "out", output_index=1)

    assert network.connections is original_connections
    assert network.reverse_connections is original_reverse_connections
    assert network.execution_order is original_execution_order
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty
    assert network(x=torch.randn(2, 4))["out"].shape == (2, 2)


def test_unlink_input_gap_rejection_is_atomic() -> None:
    merge = Node(name="merge", func=lambda left, _right: left)
    merge.schema_reuse = "tolerant"
    nodes = {
        "left": InputNode(name="left", schema=[4]),
        "right": InputNode(name="right", schema=[4]),
        "merge": merge,
        "out": OutputNode(name="out"),
    }
    network = Network(name="unlink_ports", nodes=nodes)
    network.link("left", "merge", input_index=0)
    network.link("right", "merge", input_index=1)
    network.link("merge", "out")
    original_connections = network.connections
    original_reverse_connections = network.reverse_connections
    original_execution_order = network.execution_order
    original_modules = network._node_modules
    original_dirty = network._structure_dirty

    with pytest.raises(ValueError, match="must be contiguous"):
        network.unlink("left", "merge", input_index=0)

    assert network.connections is original_connections
    assert network.reverse_connections is original_reverse_connections
    assert network.execution_order is original_execution_order
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty
    output = network(left=torch.randn(2, 4), right=torch.randn(2, 4))["out"]
    assert output.shape == (2, 4)


def test_schema_update_rejection_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    network = _linear_network()
    network.add_node("extra_out", OutputNode(name="extra_out"))
    original_connections = network.connections
    original_reverse_connections = network.reverse_connections
    original_execution_order = network.execution_order
    original_modules = network._node_modules
    original_dirty = network._structure_dirty
    original_schema_state = network.nodes["fc"]._capture_schema_state()

    def reject_schema_update(*, strict: bool = True) -> bool:
        _ = strict
        network.nodes["fc"].output_schema = [99]
        raise ValueError("schema validation failed")

    with monkeypatch.context() as patch:
        patch.setattr(network, "_configure_schemas", reject_schema_update)
        with pytest.raises(ValueError, match="schema validation failed"):
            network.link("fc", "extra_out")

    assert network.connections is original_connections
    assert network.reverse_connections is original_reverse_connections
    assert network.execution_order is original_execution_order
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty
    assert network.nodes["fc"]._capture_schema_state() == original_schema_state
    assert network(x=torch.randn(2, 4))["out"].shape == (2, 2)


def test_link_to_missing_node_raises() -> None:
    network = _linear_network()
    with pytest.raises(ValueError):
        network.link("fc", "does_not_exist")


def _two_layer_nodes() -> dict[str, Node]:
    return {
        "x": InputNode(name="x", schema=[4]),
        "hidden": FullyConnectedNode(name="hidden", in_features=4, out_features=3),
        "fc": FullyConnectedNode(name="fc", in_features=3, out_features=2),
        "out": OutputNode(name="out"),
    }


def test_nodes_link_in_any_order_and_run_once_every_feeding_node_is_fed(tmp_path: Path) -> None:
    network = Network(name="backwards", nodes=_two_layer_nodes())
    # From the output back to the input: 'fc' and 'hidden' feed nodes before anything feeds them
    network.link("fc", "out")
    network.link("hidden", "fc")

    message = "node 'hidden' feeds 'fc', but no connection feeds it, so its output schemas are unknown"
    with pytest.raises(ValueError, match=message):
        network(x=torch.randn(2, 4))
    with pytest.raises(ValueError, match=message):
        network.save(parts_dir=tmp_path)
    assert network.nodes["fc"].input_schemas is None

    network.link("x", "hidden")

    assert network.execution_order == ["x", "hidden", "fc", "out"]
    assert network.nodes["fc"].input_schemas == [[3]]
    assert network(x=torch.randn(2, 4))["out"].shape == (2, 2)


def test_connections_link_a_second_network_over_the_nodes_of_another() -> None:
    first = Network(name="first", nodes=_two_layer_nodes())
    first.link("x", "hidden")
    first.link("hidden", "fc")
    first.link("fc", "out")
    states = {key: node._capture_schema_state() for key, node in first.nodes.items()}
    # Listed from the output back to the input, as a loaded network may list them
    backwards = dict(reversed(list(first.connections.items())))

    second = Network("second", nodes=first.nodes, connections=backwards, run_settings=first.run_settings)

    assert all(second.nodes[key] is node for key, node in first.nodes.items())
    assert second.execution_order == first.execution_order and second.object_id != first.object_id
    assert second.connections == first.connections
    features = torch.randn(2, 4)
    assert torch.equal(second(x=features)["out"], first(x=features)["out"])
    assert all(parameter is other for parameter, other in zip(second.parameters(), first.parameters(), strict=True))
    # The networks keep mappings of their own, so a change of one leaves the other as it was
    second.add_node("second_out", OutputNode(name="second_out"))
    second.link("hidden", "second_out")
    assert "second_out" not in first.nodes and len(first.connections["hidden"]) == 1
    assert set(second(x=features)) == {"out", "second_out"} and set(first(x=features)) == {"out"}
    # The shared nodes keep the schemas the first network configured, and know both networks
    for key in ("hidden", "fc", "out"):
        node = first.nodes[key]
        assert node._capture_schema_state() == {**states[key], "used_in_networks": {"first", "second"}}


@pytest.mark.parametrize(
    ("connections", "message"),
    [
        ({"x": [Connection("x", "missing")]}, "target node 'missing' is not available"),
        ({"missing": [Connection("missing", "fc")]}, "source node 'missing' is not available"),
        ({"hidden": [Connection("x", "hidden")]}, "is listed under source 'hidden', expected 'x'"),
        ({"x": [Connection("x", "hidden", 0, -1)]}, r"must be >= 0, got Connection\(source='x'"),
        ({"x": [Connection("x", "hidden"), Connection("x", "hidden")]}, "duplicate connection"),
        ({"x": [("x", "hidden")]}, "must hold Connection objects, got tuple for source 'x'"),
        ({"x": [Connection("x", "hidden", 0, 1)]}, "must be contiguous"),
        ({"hidden": [Connection("hidden", "fc")], "fc": [Connection("fc", "hidden")]}, "graph contains a cycle"),
        ({"hidden": [Connection("hidden", "fc")], "fc": [Connection("fc", "out")]}, "no connection feeds it"),
        ({"x": [Connection("x", "fc")], "fc": [Connection("fc", "out")]}, r"'fc' expected \[3\], got \[4\]"),
    ],
)
def test_connections_that_make_no_graph_the_nodes_fit_are_refused(connections: Any, message: str) -> None:
    first = Network(name="first", nodes=_two_layer_nodes())
    first.link("x", "hidden")
    first.link("hidden", "fc")
    first.link("fc", "out")
    states = {key: node._capture_schema_state() for key, node in first.nodes.items()}

    with pytest.raises(ValueError, match=message):
        Network("second", nodes=first.nodes, connections=connections)

    # The shared nodes keep their schemas and belong to the first network alone
    assert {key: node._capture_schema_state() for key, node in first.nodes.items()} == states
    assert first(x=torch.randn(2, 4))["out"].shape == (2, 2)


def test_networks_loaded_with_one_node_cache_share_the_nodes_saved_once(tmp_path: Path) -> None:
    first = Network(name="first", nodes=_two_layer_nodes())
    first.link("x", "hidden")
    first.link("hidden", "fc")
    first.link("fc", "out")
    second = Network("second", nodes=first.nodes, connections=first.connections)
    second.add_node("second_out", OutputNode(name="second_out"))
    second.link("hidden", "second_out")
    first.save(parts_dir=tmp_path)
    second.save(parts_dir=tmp_path)

    node_cache: dict[str, Any] = {}
    loaded_first = Network.load(first.object_id, parts_dir=tmp_path, node_cache=node_cache)
    loaded_second = Network.load(second.object_id, parts_dir=tmp_path, node_cache=node_cache)

    assert all(loaded_second.nodes[key] is node for key, node in loaded_first.nodes.items())
    assert len(node_cache) == 5
    # Without the cache each network loads nodes of its own
    alone = Network.load(second.object_id, parts_dir=tmp_path)
    assert all(alone.nodes[key] is not node for key, node in loaded_first.nodes.items())
    features = torch.randn(2, 4)
    assert torch.equal(alone(x=features)["out"], loaded_first(x=features)["out"])


def test_multi_device_network_raises_on_device_property() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA for a second device")
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc1": FullyConnectedNode(name="fc1", in_features=4, out_features=4),
        "fc2": FullyConnectedNode(name="fc2", in_features=4, out_features=2),
        "out": OutputNode(name="out"),
    }
    network = Network(name="g", nodes=nodes)
    network.link("x", "fc1")
    network.link("fc1", "fc2")
    network.link("fc2", "out")
    assert network.device == torch.device("cpu")
    network.nodes["fc2"].to(torch.device("cuda"))
    with pytest.raises(ValueError, match="multiple devices"):
        _ = network.device
    network.nodes["fc1"].to(torch.device("cuda"))
    device = network.device
    assert device is not None and device.type == "cuda"


def test_structural_signature_is_weight_independent() -> None:
    left = _linear_network("left")
    right = _linear_network("right")
    # Same structure, different weights -> equal signature (ignoring network name).
    with torch.no_grad():
        for parameter in right.parameters():
            parameter.add_(1.0)
    left_sig = left.structural_signature()
    right_sig = right.structural_signature()
    left_sig.pop("network_name")
    right_sig.pop("network_name")
    assert left_sig == right_sig


def test_structural_signature_differs_for_different_structure() -> None:
    base = _linear_network("base")
    other_nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc": FullyConnectedNode(name="fc", in_features=4, out_features=2),
        "relu": ReLUNode(name="relu"),
        "out": OutputNode(name="out"),
    }
    other = Network(name="base", nodes=other_nodes)
    other.link("x", "fc")
    other.link("fc", "relu")
    other.link("relu", "out")
    assert base.structural_signature() != other.structural_signature()


def test_input_node_exact_length_one_dim_rejects_mismatch() -> None:
    node = InputNode(name="x", schema=[1])
    assert node(torch.randn(4, 1))[0].shape == (4, 1)
    with pytest.raises(ValueError, match="does not match schema"):
        node(torch.randn(4, 3))


def test_input_node_wildcard_dim_matches_any_size() -> None:
    from neubau.node_types import WILDCARD_DIM

    node = InputNode(name="x", schema=[WILDCARD_DIM])
    assert node(torch.randn(4, 7))[0].shape == (4, 7)
    assert node(torch.randn(4, 2))[0].shape == (4, 2)


def test_causal_mask_schema_matches_square_mask() -> None:
    node = InputNode(name="causal_mask", schema=[5, 5])
    output = OutputNode(name="output", schema=[5, 5])
    mask = make_causal_mask(5)
    assert node(mask)[0].shape == (5, 5)
    assert output(mask)[0] is mask
    with pytest.raises(ValueError, match="does not match schema"):
        node(make_causal_mask(6))


def test_causal_mask_content_check_runs_once_per_mask_version() -> None:
    mask = make_causal_mask(5)
    validate_causal_mask(mask, tgt_len=5)

    # A write through .data keeps the version counter, so the cached result still applies.
    mask.data[0, 4] = False
    validate_causal_mask(mask, tgt_len=5)

    # A tracked in-place write bumps the version, and the mask is checked again.
    mask[0, 3] = False
    with pytest.raises(ValueError, match="must block every future sequence position"):
        validate_causal_mask(mask, tgt_len=5)


def test_causal_mask_check_cache_ignores_entries_of_other_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    checked = make_causal_mask(4)
    validate_causal_mask(checked, tgt_len=4)
    unchecked = torch.zeros(4, 4, dtype=torch.bool)

    # A mask allocated where a freed mask lived gets that mask's id and version 0; a cache
    # entry under its key that refers to another tensor must not skip its check.
    reused_key = (id(unchecked), unchecked._version, 4, str(unchecked.device), False)
    monkeypatch.setitem(base_node._CAUSAL_MASK_VALIDATED, reused_key, weakref.ref(checked))
    with pytest.raises(ValueError, match="must block every future sequence position"):
        validate_causal_mask(unchecked, tgt_len=4)


def test_duplicate_node_names_rejected() -> None:
    nodes = {
        "a": InputNode(name="dup", schema=[2]),
        "b": InputNode(name="dup", schema=[2]),
        "out": OutputNode(name="out"),
    }
    with pytest.raises(ValueError, match="duplicate node names"):
        Network(name="net", nodes=nodes)


def test_add_node_duplicate_name_rejection_is_atomic() -> None:
    network = _linear_network()
    original_nodes = dict(network.nodes)
    original_modules = network._node_modules
    original_dirty = network._structure_dirty

    with pytest.raises(ValueError, match="duplicate node names"):
        network.add_node("duplicate", ReLUNode(name="fc"))

    assert network.nodes == original_nodes
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty


def test_add_nodes_duplicate_name_rejection_is_atomic() -> None:
    network = _linear_network()
    original_nodes = dict(network.nodes)
    original_modules = network._node_modules
    original_dirty = network._structure_dirty

    with pytest.raises(ValueError, match="duplicate node names"):
        network.add_nodes(
            {
                "valid": ReLUNode(name="valid"),
                "duplicate": ReLUNode(name="out"),
            }
        )

    assert network.nodes == original_nodes
    assert network._node_modules is original_modules
    assert network._structure_dirty is original_dirty


def test_rejected_shared_schema_reuse_restores_original_node_state() -> None:
    shared = ReLUNode(name="shared")
    first = Network(
        name="first",
        nodes={
            "x": InputNode(name="first_x", schema=[4]),
            "shared": shared,
            "out": OutputNode(name="first_out"),
        },
    )
    first.link("x", "shared")
    first.link("shared", "out")
    original_state = shared._capture_schema_state()
    original_state_id = shared.state_id

    second = Network(
        name="second",
        nodes={
            "x": InputNode(name="second_x", schema=[3]),
            "shared": shared,
            "out": OutputNode(name="second_out"),
        },
    )
    second.link("x", "shared")
    second.link("shared", "out")

    with pytest.raises(ValueError, match="reused with incompatible schemas"):
        second(second_x=torch.randn(2, 3))

    assert shared._capture_schema_state() == original_state
    assert shared.state_id == original_state_id
    assert first(first_x=torch.randn(2, 4))["first_out"].shape == (2, 4)


def test_a_strict_node_only_its_network_uses_takes_the_interface_of_its_new_links() -> None:
    positions = PositionalEncodingNode(name="positions", d_model=4, encoding="learned")
    nodes = {
        "x": InputNode(name="x", schema=[3, 4]),
        "documents": InputNode(name="documents", schema=[3], optional=True),
        "positions": positions,
        "out": OutputNode(name="out"),
    }
    network = Network(name="first", nodes=nodes)
    network.link("x", "positions")
    network.link("positions", "out")
    assert positions.configured_schema == ([[3, 4]], [[3, 4]])

    # An optional port linked after the others: the node is no other network's, so it takes the new interface
    network.link("documents", "positions", input_index=1)
    output = network(x=torch.zeros(1, 3, 4), documents=torch.tensor([[0, 0, 1]]))["out"]

    assert positions.configured_schema == ([[3, 4], [3]], [[3, 4]])
    embedding = positions.model["position_embedding"].weight  # type: ignore[index]
    torch.testing.assert_close(output[0], embedding[[0, 1, 0]])

    # Shared with another network, the node keeps its interface and the change raises
    other = Network(
        name="second",
        nodes={"x": InputNode(name="x2", schema=[3, 4]), "positions": positions, "out": OutputNode(name="out2")},
    )
    other.link("x", "positions")
    other.link("positions", "out")
    with pytest.raises(ValueError, match="reused with incompatible schemas"):
        other(x2=torch.zeros(1, 3, 4))


def _shared_relu_network(name: str, shared: Node, schema: list[int]) -> Network:
    network = Network(
        name=name,
        nodes={
            "x": InputNode(name=f"{name}_x", schema=schema),
            "shared": shared,
            "after": ReLUNode(name=f"{name}_after"),
            "out": OutputNode(name=f"{name}_out"),
        },
    )
    network.link("x", "shared")
    network.link("shared", "after")
    network.link("after", "out")
    return network


@pytest.mark.parametrize(("first_len", "second_len"), [(5, WILDCARD_DIM), (WILDCARD_DIM, 5)])
def test_shared_strict_node_reuse_treats_wildcard_lengths_as_matching(first_len: int, second_len: int) -> None:
    shared = ReLUNode(name="shared")
    first = _shared_relu_network("first", shared, [first_len, 4])
    first_state = shared._capture_schema_state()
    first_state_id = shared.state_id

    second = _shared_relu_network("second", shared, [second_len, 4])
    assert second(second_x=torch.randn(2, 5, 4))["second_out"].shape == (2, 5, 4)
    assert first(first_x=torch.randn(2, 5, 4))["first_out"].shape == (2, 5, 4)

    # The node keeps the interface of its first configuration, so it persists with one state id.
    assert shared.configured_schema == first_state["configured_schema"] == ([[first_len, 4]], [[first_len, 4]])
    assert shared.input_schemas == [[first_len, 4]]
    assert shared.output_schemas == [[first_len, 4]]
    assert shared.state_id == first_state_id
    assert shared.used_in_networks == {"first", "second"}
    # Each network passes its own schemas downstream.
    assert first.nodes["after"].input_schemas == [[first_len, 4]]
    assert second.nodes["after"].input_schemas == [[second_len, 4]]


@pytest.mark.parametrize(
    ("first_schema", "second_schema"),
    [
        ([5, 4], [6, 4]),  # concrete lengths differ
        ([WILDCARD_DIM, 4], [5, 3]),  # a wildcard length does not excuse a concrete mismatch
        ([5, 4], [WILDCARD_DIM]),  # ranks differ
    ],
)
def test_shared_strict_node_reuse_still_rejects_concrete_mismatches(
    first_schema: list[int], second_schema: list[int]
) -> None:
    shared = ReLUNode(name="shared")
    first = _shared_relu_network("first", shared, first_schema)
    original_state = shared._capture_schema_state()
    second = _shared_relu_network("second", shared, second_schema)

    expected = (
        f"Node 'shared' was reused with incompatible schemas: previous=([{first_schema}], [{first_schema}]), "
        f"current=([{second_schema}], [{second_schema}])"
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        second(second_x=torch.randn(2, *[3 if dim == WILDCARD_DIM else dim for dim in second_schema]))
    assert shared._capture_schema_state() == original_state
    assert first.nodes["shared"] is shared


def test_lock_uses_this_networks_schemas_downstream_of_a_wildcard_reused_node() -> None:
    shared = ReLUNode(name="shared")
    _shared_relu_network("fixed", shared, [5, 4])
    any_length = _shared_relu_network("any_length", shared, [WILDCARD_DIM, 4])

    composite = any_length.lock("block", ["after"])

    assert composite.input_schemas == [[WILDCARD_DIM, 4]]
    assert any_length(any_length_x=torch.randn(2, 3, 4))["any_length_out"].shape == (2, 3, 4)


def _lm_to_lock(**options: Any) -> tuple[Network, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    spec = ModelFactorySpec(vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_seq_len=8, num_encoder_layers=3)
    lm = build_default_lm(dataclasses.replace(spec, **options)).eval()
    inputs = {
        "input_ids": torch.randint(0, 40, (2, 8)),
        "pad_mask": torch.zeros(2, 8, dtype=torch.bool),
        "causal_mask": make_causal_mask(8),
    }
    return lm, inputs


def _layer_keys(network: Network) -> list[str]:
    return [key for key, node in network.nodes.items() if isinstance(node, CausalEncoderLayer)]


def test_lock_takes_consecutive_layers_whose_ports_come_from_inside_and_outside() -> None:
    lm, inputs = _lm_to_lock()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    layers = _layer_keys(lm)
    assert len(layers) == 3

    # The second layer's port 0 comes from the first, its masks from outside the block
    composite = lm.lock("block", layers[:2])

    # Three inputs of the first layer, the masks of the second, and the second's output
    assert sorted(composite.network.nodes) == sorted([*layers[:2], *(f"__in_{index}" for index in range(5)), "__out_0"])
    assert layers[2] in lm.nodes and not set(layers[:2]) & set(lm.nodes)
    with torch.no_grad():
        assert torch.equal(lm(**inputs)["logits"], expected)


def test_lock_refuses_a_selection_that_a_path_leaves_and_comes_back_into_before_changing_anything() -> None:
    lm, inputs = _lm_to_lock()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    layers = _layer_keys(lm)
    nodes = dict(lm.nodes)
    connections = {source: list(connections) for source, connections in lm.connections.items()}

    with pytest.raises(ValueError, match=f"the path through '{layers[1]}' leaves the selection"):
        lm.lock("block", [layers[0], layers[2]])

    assert lm.nodes == nodes and lm.connections == connections
    with torch.no_grad():
        assert torch.equal(lm(**inputs)["logits"], expected)


@pytest.mark.parametrize(("key", "name"), [("fc", "__in_0"), ("__in_0", "fc"), ("__out_0", "fc")])
def test_lock_refuses_nodes_keyed_or_named_like_its_ports_before_changing_anything(key: str, name: str) -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        key: FullyConnectedNode(name=name, in_features=4, out_features=4),
        "relu": ReLUNode(name="relu"),
        "out": OutputNode(name="out"),
    }
    network = Network(name="g", nodes=nodes)
    network.link("x", key)
    network.link(key, "relu")
    network.link("relu", "out")
    node = network.nodes[key]
    schemas = (node.input_schemas, node.output_schemas, set(node.used_in_networks))

    with pytest.raises(ValueError, match=re.escape(f"cannot lock ['{key}'], whose keys or names the composite's")):
        network.lock("block", [key, "relu"])

    assert list(network.nodes) == ["x", key, "relu", "out"]
    assert (node.input_schemas, node.output_schemas, node.used_in_networks) == schemas


@pytest.mark.parametrize("training", [True, False])
def test_a_locked_network_gives_its_composite_its_training_mode(training: bool) -> None:
    lm, _ = _lm_to_lock()
    lm.train(training)

    composite = lm.lock("block", _layer_keys(lm)[:2])

    assert composite.network.training is training
    assert composite.network._node_modules.training is training
    assert composite.model is not None and composite.model.training is training


def test_a_locked_optional_input_may_be_left_out_before_and_after_loading(tmp_path: Path) -> None:
    lm, inputs = _lm_to_lock(documents=True)
    with torch.no_grad():
        expected = lm(**inputs)["logits"]

    lm.lock("block", _layer_keys(lm))
    loaded = load_network(lm.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()

    with torch.no_grad():
        assert torch.equal(lm(**inputs)["logits"], expected)
        assert torch.equal(loaded(**inputs)["logits"], expected)


def test_a_locked_network_keeps_its_parameter_names_when_loaded(tmp_path: Path) -> None:
    lm, _ = _lm_to_lock()
    lm.lock("block", _layer_keys(lm)[:2])

    loaded = load_network(lm.save(parts_dir=tmp_path), parts_dir=tmp_path)

    expected, actual = lm.state_dict(), loaded.state_dict()
    assert list(actual) == list(expected)
    assert all(torch.equal(actual[name], expected[name]) for name in expected)


@pytest.mark.parametrize("selection", [[], ["x"], ["out"], ["x", "fc"]])
def test_lock_rejects_empty_and_boundary_selections_atomically(
    selection: list[str],
) -> None:
    network = _linear_network()
    original_nodes = dict(network.nodes)
    original_connections = {source: list(connections) for source, connections in network.connections.items()}
    original_modules = network._node_modules
    original_order = list(network.execution_order or [])

    with pytest.raises(ValueError, match="cannot lock"):
        network.lock("block", selection)

    assert network.nodes == original_nodes
    assert network.connections == original_connections
    assert network._node_modules is original_modules
    assert network.execution_order == original_order
    assert network(x=torch.randn(2, 4))["out"].shape == (2, 2)
