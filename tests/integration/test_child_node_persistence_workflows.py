from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import torch

from neubau import Network
from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.factories import ModelFactorySpec, PopulationFactorySpec, build_population_lm
from neubau.node_types import (
    CompositeNode,
    FFNExpertNode,
    InputNode,
    OutputNode,
    SoftmaxGatingNode,
    SparseTopKMoELayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKCausalEncoderPopulationLayerNode,
)
from neubau.persistence import (
    load_network,
    load_node,
    save_checkpoint,
    save_network,
    save_node,
)
from neubau.persistence.backend import read_current_state_id
from neubau.persistence.checkpoints import (
    checkpoint_part_dir,
    checkpoint_state_part_dir,
    checkpoints_dir,
)
import neubau.persistence.gc as persistence_gc
from neubau.persistence.gc import SaveContext
from neubau.persistence.networks import network_part_dir
from neubau.persistence.nodes import build_node_spec, node_part_dir
from neubau.utils import prepare_for_inference, walk_child_nodes

from helpers import assert_networks_behave_identically, causal_mask, pad_mask


def _moe_network() -> Network:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    network = Network(
        name="moe_net",
        nodes={"x": InputNode(name="x", schema=[5, 8]), "moe": moe, "out": OutputNode(name="out")},
    )
    network.link("x", "moe")
    network.link("moe", "out")
    return network


def _moe_with_first_expert(name: str, expert: FFNExpertNode) -> SparseTopKMoELayerNode:
    return SparseTopKMoELayerNode(
        name=name,
        d_model=8,
        num_experts=2,
        gating_node=SoftmaxGatingNode(name=f"{name}_gate", d_model=8, num_experts=2),
        expert_nodes=[
            expert,
            FFNExpertNode(name=f"{name}_expert_1", d_model=8, d_ff=16),
        ],
    )


def _population_network() -> Network:
    pop = SparseTopKEncoderPopulationLayerNode(name="pop", d_model=8, num_heads=2, d_ff=16, num_experts=2, top_k=2)
    network = Network(
        name="pop_net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "pad_mask": InputNode(name="pad_mask", schema=[5]),
            "population": pop,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "population", input_index=0)
    network.link("pad_mask", "population", input_index=1)
    network.link("population", "out")
    return network


def _composite_network() -> Network:
    inner = Network(
        name="inner",
        nodes={
            "input_key": InputNode(name="internal_input", schema=[3]),
            "output_key": OutputNode(name="internal_output"),
        },
    )
    inner.link("input_key", "output_key")
    composite = CompositeNode(
        name="composite",
        network=inner,
        input_node_names=["input_key"],
        output_node_names=["output_key"],
    )
    network = Network(
        name="outer",
        nodes={"x": InputNode(name="x", schema=[3]), "composite": composite, "out": OutputNode(name="out")},
    )
    network.link("x", "composite")
    network.link("composite", "out")
    return network


def test_network_with_moe_round_trips(tmp_path) -> None:
    network = _moe_network()
    inputs = {"x": torch.randn(2, 5, 8)}
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert_networks_behave_identically(network, loaded, inputs, output_key="out")


def test_network_with_population_round_trips(tmp_path) -> None:
    network = _population_network()
    inputs = {"x": torch.randn(2, 5, 8), "pad_mask": pad_mask(2, 5)}
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    # Population routing output (element 0) must match after reload.
    network.eval()
    loaded.eval()
    assert torch.allclose(network(**inputs)["out"], loaded(**inputs)["out"], atol=1e-6)


def test_network_with_causal_population_round_trips(tmp_path) -> None:
    pop = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop", d_model=8, num_heads=2, d_ff=16, num_experts=3, top_k=2
    )
    network = Network(
        name="cpop_net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "pad_mask": InputNode(name="pad_mask", schema=[5]),
            "causal_mask": InputNode(name="causal_mask", schema=[5, 5]),
            "population": pop,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "population", input_index=0)
    network.link("pad_mask", "population", input_index=1)
    network.link("causal_mask", "population", input_index=2)
    network.link("population", "out")

    inputs = {
        "x": torch.randn(2, 5, 8),
        "pad_mask": pad_mask(2, 5),
        "causal_mask": causal_mask(5),
    }
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    network.eval()
    loaded.eval()
    assert torch.allclose(network(**inputs)["out"], loaded(**inputs)["out"], atol=1e-6)


def test_network_with_composite_round_trips(tmp_path) -> None:
    network = _composite_network()
    inputs = {"x": torch.randn(2, 3)}
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert_networks_behave_identically(network, loaded, inputs, output_key="out")


def test_moe_parent_weights_exclude_child_tensors() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    spec = build_node_spec(moe)
    # Parent stores no own weights; all params belong to gating/expert children.
    child_param_total = sum(
        int(p.numel()) for child in moe.child_nodes() for p in (child.model.parameters() if child.model else [])
    )
    assert spec["weights"]["num_params"] == 0
    assert child_param_total > 0


def test_child_node_shared_across_networks_after_load(tmp_path) -> None:
    net_a = _moe_network()
    moe_a = cast(SparseTopKMoELayerNode, net_a.nodes["moe"])
    shared_expert = moe_a.expert_nodes[0]
    # Build a second network reusing the same expert node object.
    moe_b = _moe_with_first_expert("moe_b", cast(FFNExpertNode, shared_expert))
    net_b = Network(
        name="moe_net_b",
        nodes={"x": InputNode(name="x", schema=[5, 8]), "moe_b": moe_b, "out": OutputNode(name="out")},
    )
    net_b.link("x", "moe_b")
    net_b.link("moe_b", "out")

    checkpoint_id = save_checkpoint(name="shared", networks={"a": net_a, "b": net_b}, parts_dir=tmp_path)
    from neubau.persistence import load_checkpoint

    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    expert_a = cast(SparseTopKMoELayerNode, loaded.networks["a"].nodes["moe"]).expert_nodes[0]
    expert_b = cast(SparseTopKMoELayerNode, loaded.networks["b"].nodes["moe_b"]).expert_nodes[0]
    assert expert_a is expert_b


def test_moe_constructor_shared_expert_persists_weights(tmp_path) -> None:
    moe_a = build_sparse_top2_moe_ffn_node(name="moe_a", d_model=8, d_ff=16, num_experts=2)
    shared_expert = moe_a.expert_nodes[0]
    # Give the shared expert a recognisable weight signature.
    with torch.no_grad():
        assert shared_expert.model is not None
        next(shared_expert.model.parameters()).fill_(3.14)
    moe_b = _moe_with_first_expert("moe_b", cast(FFNExpertNode, shared_expert))

    # Parent stores no own weights; the swapped expert is a child, not parent-owned.
    spec = build_node_spec(moe_b)
    assert spec["weights"]["num_params"] == 0

    save_node(moe_b, parts_dir=tmp_path)
    loaded = load_node(moe_b.object_id, parts_dir=tmp_path)
    loaded_moe = cast(SparseTopKMoELayerNode, loaded)
    assert loaded_moe.expert_nodes[0].model is not None
    assert shared_expert.model is not None
    assert torch.allclose(
        next(loaded_moe.expert_nodes[0].model.parameters()),
        next(shared_expert.model.parameters()),
    )


def test_standalone_node_preserves_duplicate_positional_child_refs(tmp_path) -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe = SparseTopKMoELayerNode(
        name="moe",
        d_model=8,
        num_experts=2,
        gating_node=SoftmaxGatingNode(name="moe_gate", d_model=8, num_experts=2),
        expert_nodes=[shared_expert, shared_expert],
    )

    save_node(moe, parts_dir=tmp_path)

    child_refs = build_node_spec(moe)["config"]["child_node_refs"]
    assert [ref["object_id"] for ref in child_refs] == [
        moe.gating_node.object_id,
        shared_expert.object_id,
        shared_expert.object_id,
    ]
    loaded = cast(SparseTopKMoELayerNode, load_node(moe.object_id, parts_dir=tmp_path))
    assert len(loaded.expert_nodes) == 2
    assert loaded.expert_nodes[0] is loaded.expert_nodes[1]
    prepare_for_inference([moe, loaded])
    inputs = torch.randn(2, 5, 8)
    assert torch.allclose(moe(inputs)[0], loaded(inputs)[0])


def test_standalone_node_prunes_once_after_hierarchy_is_saved(tmp_path, monkeypatch) -> None:
    network = _moe_network()
    moe = cast(SparseTopKMoELayerNode, network.nodes["moe"])
    calls: list[set[str]] = []
    original_prune = persistence_gc.prune_saved_state_history

    def track_prune(
        parts_dir: Path,
        *,
        context: SaveContext,
        keep_n_previous_states: int,
    ) -> None:
        assert (node_part_dir(parts_dir, moe.object_id) / "current.json").exists()
        for child in moe.child_nodes():
            assert (node_part_dir(parts_dir, child.object_id) / "current.json").exists()
        calls.append(set(context.touched_stores))
        original_prune(
            parts_dir,
            context=context,
            keep_n_previous_states=keep_n_previous_states,
        )

    monkeypatch.setattr(persistence_gc, "prune_saved_state_history", track_prune)

    save_node(moe, parts_dir=tmp_path)

    assert calls == [{"nodes"}]


def test_standalone_network_prunes_once_after_composite_hierarchy_is_saved(tmp_path, monkeypatch) -> None:
    network = _composite_network()
    composite = cast(CompositeNode, network.nodes["composite"])
    calls: list[set[str]] = []
    original_prune = persistence_gc.prune_saved_state_history

    def track_prune(
        parts_dir: Path,
        *,
        context: SaveContext,
        keep_n_previous_states: int,
    ) -> None:
        assert (network_part_dir(parts_dir, network.object_id) / "current.json").exists()
        assert (network_part_dir(parts_dir, composite.network.object_id) / "current.json").exists()
        assert (node_part_dir(parts_dir, composite.object_id) / "current.json").exists()
        calls.append(set(context.touched_stores))
        original_prune(
            parts_dir,
            context=context,
            keep_n_previous_states=keep_n_previous_states,
        )

    monkeypatch.setattr(persistence_gc, "prune_saved_state_history", track_prune)

    save_network(network, parts_dir=tmp_path)

    assert calls == [{"nodes", "networks"}]


def test_checkpoint_prunes_once_after_all_networks_are_saved(tmp_path, monkeypatch) -> None:
    networks = {"a": _moe_network(), "b": _composite_network()}
    calls: list[set[str]] = []
    original_prune = persistence_gc.prune_saved_state_history

    def track_prune(
        parts_dir: Path,
        *,
        context: SaveContext,
        keep_n_previous_states: int,
    ) -> None:
        for network in networks.values():
            assert (network_part_dir(parts_dir, network.object_id) / "current.json").exists()
        checkpoint_objects = list(checkpoints_dir(parts_dir).iterdir())
        assert len(checkpoint_objects) == 1
        assert (checkpoint_objects[0] / "current.json").exists()
        calls.append(set(context.touched_stores))
        original_prune(
            parts_dir,
            context=context,
            keep_n_previous_states=keep_n_previous_states,
        )

    monkeypatch.setattr(persistence_gc, "prune_saved_state_history", track_prune)

    save_checkpoint(name="deferred", networks=networks, parts_dir=tmp_path)

    assert calls == [{"nodes", "networks", "checkpoints"}]


def test_node_state_history_pruned_to_keep_default(tmp_path) -> None:
    network = _moe_network()
    moe = cast(SparseTopKMoELayerNode, network.nodes["moe"])
    # Save several distinct states by mutating gating weights each time.
    for _ in range(5):
        with torch.no_grad():
            assert moe.gating_node.model is not None
            next(moe.gating_node.model.parameters()).add_(1.0)
        save_network(network, parts_dir=tmp_path)
    states_dir = node_part_dir(tmp_path, moe.gating_node.object_id) / "states"
    kept = [d for d in states_dir.iterdir() if d.is_dir()]
    # keep_n_previous_states default = 2 -> current + 2 backups = 3.
    assert len(kept) == 3


def test_pruning_keeps_current_state(tmp_path) -> None:
    network = _moe_network()
    moe = cast(SparseTopKMoELayerNode, network.nodes["moe"])
    current_state_id = None
    for _ in range(5):
        with torch.no_grad():
            assert moe.gating_node.model is not None
            next(moe.gating_node.model.parameters()).add_(1.0)
        save_network(network, parts_dir=tmp_path)
        current_state_id = moe.gating_node.last_saved_state_id
    object_dir = node_part_dir(tmp_path, moe.gating_node.object_id)
    pointer = json.loads((object_dir / "current.json").read_text())
    assert pointer["state_id"] == current_state_id
    assert current_state_id is not None
    assert (object_dir / "states" / current_state_id).exists()


def test_checkpoint_records_phase_and_written_at(tmp_path) -> None:
    network = _moe_network()
    checkpoint_id = save_checkpoint(name="ck", networks={"m": network}, parts_dir=tmp_path, phase="in_progress")
    state_id = read_current_state_id(checkpoint_part_dir(tmp_path, checkpoint_id), object_id=checkpoint_id)
    spec = json.loads((checkpoint_state_part_dir(tmp_path, checkpoint_id, state_id) / "checkpoint.json").read_text())
    assert spec["phase"] == "in_progress"
    assert isinstance(spec["written_at"], str) and spec["written_at"]


def test_a_parent_state_id_follows_its_children_between_saves(tmp_path: Path) -> None:
    base = ModelFactorySpec(vocab_size=32, d_model=16, num_heads=2, d_ff=32, num_encoder_layers=1, max_seq_len=8)
    network = build_population_lm(PopulationFactorySpec(base=base))
    expert = next(
        visit.node for visit in walk_child_nodes(network.nodes.values()) if isinstance(visit.node, FFNExpertNode)
    )
    saved = save_network(network, parts_dir=tmp_path)
    assert network.state_id == saved
    assert expert.model is not None
    with torch.no_grad():
        for parameter in expert.model.parameters():
            parameter.add_(1.0)
    changed = network.state_id
    assert changed != saved
    assert save_network(network, parts_dir=tmp_path) == changed
