from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from neubau import Network, NodeHistory, StateRef, TrainingRecord, load_node_history, node_lineage
from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.history import record_training
from neubau.node_types import (
    CompositeNode,
    FullyConnectedNode,
    InputNode,
    Node,
    OutputNode,
    SoftmaxGatingNode,
    SparseTopKMoELayerNode,
)
from neubau.persistence import load_checkpoint, load_network, load_node, save_checkpoint, save_network, save_node
from neubau.persistence.nodes import compute_node_state_id, node_state_part_dir

from helpers import dense_network


def _train(node: Node) -> None:
    # Any change of the weights gives the node a new state
    assert node.model is not None
    with torch.no_grad():
        for parameter in node.model.parameters():
            parameter.add_(0.01)


def _manifest_path(parts_dir: Path, node: Node) -> Path:
    return node_state_part_dir(parts_dir, node.object_id, str(node.last_saved_state_id)) / "node.json"


def _ref(node: Node) -> StateRef:
    return StateRef(node.object_id, str(node.last_saved_state_id))


def test_records_add_up_per_sources_and_tasks() -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources=["web", "code"], tasks="lm")
    node.record_training(50, sources=["code", "web", "web"], tasks=["lm"], steps=2)
    node.record_training(30, sources="books", tasks=["lm", "qa"])

    history = node.history
    assert history.parent is None
    assert history.training == (
        TrainingRecord(sources=("code", "web"), tasks=("lm",), tokens=150, steps=3),
        TrainingRecord(sources=("books",), tasks=("lm", "qa"), tokens=30, steps=1),
    )
    assert history.total == history.training
    assert history.tokens == history.total_tokens == 180


def test_a_saved_state_holds_its_history_and_becomes_the_parent(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources="web", tasks="lm")
    first = StateRef(node.object_id, save_node(node, parts_dir=tmp_path))

    saved = load_node_history(node.object_id, parts_dir=tmp_path)
    assert saved == NodeHistory(
        parent=None,
        training=(TrainingRecord(sources=("web",), tasks=("lm",), tokens=100, steps=1),),
        total=(TrainingRecord(sources=("web",), tasks=("lm",), tokens=100, steps=1),),
    )
    # Records after the save refer to the saved state, and the total adds them to its total
    _train(node)
    node.record_training(40, sources="code", tasks="lm")
    assert node.history.parent == first
    assert node.history.tokens == 40
    assert node.history.total_tokens == 140

    second = StateRef(node.object_id, save_node(node, parts_dir=tmp_path))
    assert second != first
    assert [state for state, _ in node_lineage(node.object_id, parts_dir=tmp_path)] == [second, first]
    latest = load_node_history(node.object_id, parts_dir=tmp_path)
    assert latest.parent == first
    assert latest.tokens == 40
    assert latest.total == (
        TrainingRecord(sources=("web",), tasks=("lm",), tokens=100, steps=1),
        TrainingRecord(sources=("code",), tasks=("lm",), tokens=40, steps=1),
    )


def test_the_history_changes_no_state_id(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    untrained_state = compute_node_state_id(node)
    node.record_training(100, sources="web", tasks="lm")
    assert compute_node_state_id(node) == untrained_state
    assert save_node(node, parts_dir=tmp_path) == untrained_state

    # A state saved without a history, as by NEUBAU 0.2.0, has the same ID and loads with an empty one
    manifest_path = _manifest_path(tmp_path, node)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["history"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert load_node_history(node.object_id, parts_dir=tmp_path) == NodeHistory()
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.history == NodeHistory(parent=StateRef(node.object_id, untrained_state))


def test_saving_an_unchanged_node_keeps_its_state_history_and_records(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources="web")
    state = save_node(node, parts_dir=tmp_path)
    written = _manifest_path(tmp_path, node).read_text(encoding="utf-8")

    # Records without a change of the weights wait for the next new state
    node.record_training(10, sources="web")
    assert save_node(node, parts_dir=tmp_path) == state
    assert _manifest_path(tmp_path, node).read_text(encoding="utf-8") == written
    assert node.history.parent == StateRef(node.object_id, state)
    assert node.history.tokens == 10

    _train(node)
    save_node(node, parts_dir=tmp_path)
    latest = load_node_history(node.object_id, parts_dir=tmp_path)
    assert latest.parent == StateRef(node.object_id, state)
    assert latest.tokens == 10
    assert latest.total_tokens == 110


def test_a_loaded_node_trained_further_has_the_loaded_state_as_parent(tmp_path: Path) -> None:
    network = dense_network()
    network.record_training(64, sources="web", tasks="classify")
    save_network(network, parts_dir=tmp_path)
    saved_head = _ref(network.nodes["head"])

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    head = loaded.nodes["head"]
    assert head.history.parent == saved_head
    assert head.history.training == ()
    assert head.history.total_tokens == 64

    _train(head)
    loaded.record_training(32, sources="code", tasks="classify")
    save_network(loaded, parts_dir=tmp_path)
    lineage = node_lineage(head.object_id, parts_dir=tmp_path)
    assert [state for state, _ in lineage] == [_ref(head), saved_head]
    assert [history.tokens for _, history in lineage] == [32, 64]
    assert lineage[0][1].total_tokens == 96


def test_a_network_records_on_the_nodes_that_train() -> None:
    network = dense_network()
    hidden = network.nodes["hidden"]
    assert hidden.model is not None
    hidden.model.requires_grad_(False)
    network.record_training(10, sources="web")

    # Nodes without parameters and frozen nodes record nothing
    tokens = {key: node.history.tokens for key, node in network.nodes.items()}
    assert tokens == {"features": 0, "hidden": 0, "relu": 0, "head": 10, "output": 0}


def test_a_mixture_records_with_its_router_and_experts() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=3)
    frozen_expert = moe.expert_nodes[2]
    assert frozen_expert.model is not None
    frozen_expert.model.requires_grad_(False)
    moe.record_training(10, sources="web")
    assert moe.history.tokens == 10
    assert [child.history.tokens for child in moe.child_nodes()] == [10, 10, 10, 0]

    # Experts that two mixtures share record once per record
    other = SparseTopKMoELayerNode(
        name="other",
        d_model=8,
        num_experts=3,
        gating_node=SoftmaxGatingNode(name="other_gate", d_model=8, num_experts=3),
        expert_nodes=list(moe.expert_nodes),
    )
    record_training([moe, other], tokens=5)
    assert [child.history.tokens for child in other.child_nodes()] == [5, 15, 15, 0]


def test_a_shared_node_collects_the_records_of_every_network() -> None:
    first, second = dense_network("first"), dense_network("second")
    shared = first.nodes["head"]
    second.nodes["head"] = shared
    second._refresh_modules()

    first.record_training(10, tasks="a")
    second.record_training(20, tasks="b")
    assert shared.history.training == (
        TrainingRecord(tasks=("a",), tokens=10, steps=1),
        TrainingRecord(tasks=("b",), tokens=20, steps=1),
    )
    assert first.nodes["hidden"].history.tokens == 10
    assert second.nodes["hidden"].history.tokens == 20


def test_composite_nodes_record_with_their_internal_nodes(tmp_path: Path) -> None:
    network = dense_network()
    composite = network.lock("body", ["hidden", "relu"])
    assert isinstance(composite, CompositeNode)
    network.record_training(10, sources="web")
    internal = composite.network.nodes
    assert composite.history.tokens == 10
    assert internal["hidden"].history.tokens == 10
    assert all(node.history.tokens == 0 for key, node in internal.items() if key != "hidden")

    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    loaded_composite = loaded.nodes["body"]
    assert isinstance(loaded_composite, CompositeNode)
    assert loaded_composite.history.total_tokens == 10
    assert loaded_composite.network.nodes["hidden"].history.total_tokens == 10


def test_a_copy_continues_the_lineage_of_its_original(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources="web")
    save_node(node, parts_dir=tmp_path)
    original = _ref(node)
    node.record_training(5, sources="web")

    copy = node.clone()
    assert copy.object_id != node.object_id
    copy.record_training(7, sources="code")
    # Unchanged weights give the copy the original's state ID under its own object ID
    save_node(copy, parts_dir=tmp_path)
    lineage = node_lineage(copy.object_id, parts_dir=tmp_path)
    assert [state for state, _ in lineage] == [_ref(copy), original]
    assert lineage[0][1].training == (
        TrainingRecord(sources=("web",), tokens=5, steps=1),
        TrainingRecord(sources=("code",), tokens=7, steps=1),
    )
    assert lineage[0][1].total_tokens == 112


def test_a_node_given_another_node_s_weights_continues_its_history(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources="web")
    save_node(node, parts_dir=tmp_path)
    saved = _ref(node)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    loaded.record_training(5, sources="web")

    # A node built anew holds nothing of the weights it is given, module to module
    built = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    built.record_training(9, sources="its own")
    assert built.model is not None and loaded.model is not None
    built.model.load_state_dict(loaded.model.state_dict())
    assert built.history.parent is None
    assert built.history.total_tokens == 9

    built.continue_history(loaded)
    assert built.object_id != loaded.object_id
    assert built.history == loaded.history
    assert built.history.parent == saved
    assert built.history.training == (TrainingRecord(sources=("web",), tokens=5, steps=1),)
    assert built.history.total_tokens == 105

    # From here the two record apart
    _train(built)
    built.record_training(40, sources="code")
    assert loaded.history.tokens == 5
    save_node(built, parts_dir=tmp_path)
    lineage = node_lineage(built.object_id, parts_dir=tmp_path)
    assert [state for state, _ in lineage] == [_ref(built), saved]
    assert lineage[0][1].total == (
        TrainingRecord(sources=("web",), tokens=105, steps=2),
        TrainingRecord(sources=("code",), tokens=40, steps=1),
    )


def test_child_nodes_continue_the_histories_in_the_same_places() -> None:
    source = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=3)
    source.record_training(10, sources="web")
    source.expert_nodes[0].record_training(4, sources="code")

    built = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=3)
    built.continue_history(source)
    assert built.history.tokens == 10
    assert [child.history.tokens for child in built.child_nodes()] == [10, 14, 10, 10]
    assert [child.history for child in built.child_nodes()] == [child.history for child in source.child_nodes()]

    # A child node that both share keeps its history, as it keeps its weights
    sharing = SparseTopKMoELayerNode(
        name="sharing",
        d_model=8,
        num_experts=3,
        gating_node=SoftmaxGatingNode(name="sharing_gate", d_model=8, num_experts=3),
        expert_nodes=list(source.expert_nodes),
    )
    source.expert_nodes[1].record_training(2, sources="code")
    sharing.continue_history(source)
    assert sharing.gating_node.history.tokens == 10
    assert [expert.history.tokens for expert in sharing.expert_nodes] == [14, 12, 10]
    assert [expert.history.tokens for expert in source.expert_nodes] == [14, 12, 10]


def test_a_node_with_other_child_nodes_continues_no_history() -> None:
    source = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=3)
    source.record_training(10, sources="web")
    larger = build_sparse_top2_moe_ffn_node(name="larger", d_model=8, d_ff=16, num_experts=4)
    larger.record_training(3, sources="its own")
    with pytest.raises(ValueError, match="'larger' can continue the history of a node with the same child nodes"):
        larger.continue_history(source)
    # Refused before any node changed
    assert [child.history.tokens for child in larger.child_nodes()] == [3, 3, 3, 3, 3]

    linear = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    with pytest.raises(ValueError, match="FullyConnectedNode"):
        linear.continue_history(source)
    with pytest.raises(ValueError, match="same child nodes"):
        source.gating_node.continue_history(source.expert_nodes[0])


def test_an_unchanged_state_saved_elsewhere_keeps_its_history(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    node.record_training(100, sources="web")
    save_node(node, parts_dir=tmp_path / "first")
    save_node(node, parts_dir=tmp_path / "second")
    assert load_node_history(node.object_id, parts_dir=tmp_path / "second") == load_node_history(
        node.object_id, parts_dir=tmp_path / "first"
    )


def test_the_lineage_ends_at_a_pruned_parent_whose_total_stays(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    states = []
    for tokens in (1, 2, 4, 8):
        _train(node)
        node.record_training(tokens, sources="web")
        save_node(node, parts_dir=tmp_path, keep_n_previous_states=1)
        states.append(_ref(node))

    lineage = node_lineage(node.object_id, parts_dir=tmp_path)
    assert [state for state, _ in lineage] == [states[3], states[2]]
    assert lineage[-1][1].parent == states[1]
    assert lineage[0][1].total_tokens == 15


def test_a_checkpoint_restores_the_histories_of_shared_nodes(tmp_path: Path) -> None:
    first, second = dense_network("first"), dense_network("second")
    second.nodes["head"] = first.nodes["head"]
    second._refresh_modules()
    first.record_training(10, tasks="a")
    second.record_training(20, tasks="b")
    checkpoint_id = save_checkpoint(name="run", networks={"first": first, "second": second}, parts_dir=tmp_path)

    checkpoint = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    head = checkpoint.networks["first"].nodes["head"]
    assert head is checkpoint.networks["second"].nodes["head"]
    assert head.history.total == (
        TrainingRecord(tasks=("a",), tokens=10, steps=1),
        TrainingRecord(tasks=("b",), tokens=20, steps=1),
    )


@pytest.mark.parametrize(
    ("history", "message"),
    [
        ([], "must be an object"),
        ({"parent": "abc"}, "field 'parent'"),
        ({"training": [{"sources": [], "tasks": [], "tokens": -1, "steps": 1}]}, "tokens must be"),
        ({"total": [{"sources": [""], "tasks": [], "tokens": 1, "steps": 1}]}, "sources must hold"),
        ({"training": [{"sources": [], "tasks": [], "tokens": 1}]}, "steps must be"),
        ({"statistics": [1]}, "field 'statistics'"),
        ({"notes": "x"}, "unknown fields"),
    ],
)
def test_a_malformed_history_is_refused(tmp_path: Path, history: object, message: str) -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    save_node(node, parts_dir=tmp_path)
    manifest_path = _manifest_path(tmp_path, node)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["history"] = history
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_node(node.object_id, parts_dir=tmp_path)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"tokens": -1}, "tokens must be a non-negative integer"),
        ({"tokens": True}, "tokens must be a non-negative integer"),
        ({"tokens": 1.0}, "tokens must be a non-negative integer"),
        ({"tokens": 1, "steps": -1}, "steps must be a non-negative integer"),
        ({"tokens": 1, "sources": [""]}, "sources must hold non-empty strings"),
        ({"tokens": 1, "tasks": [1]}, "tasks must hold non-empty strings"),
        ({"tokens": 1, "sources": 3}, "sources must be a string or an iterable"),
    ],
)
def test_invalid_records_are_refused(arguments: dict[str, object], message: str) -> None:
    network = dense_network()
    with pytest.raises(ValueError, match=message):
        network.record_training(**arguments)  # type: ignore[arg-type]
    assert network.nodes["head"].history.training == ()


def test_a_network_without_trained_nodes_records_nothing() -> None:
    network = Network(name="identity", nodes={"x": InputNode(name="x", schema=[4]), "out": OutputNode(name="out")})
    network.link("x", "out")
    network.record_training(10)
    assert all(node.history.training == () for node in network.nodes.values())
