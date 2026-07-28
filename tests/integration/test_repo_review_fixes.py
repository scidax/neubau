from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.builders import build_sparse_top2_moe_ffn_node
from baukasten_core.callables import register_callable
from baukasten_core.factories import build_default_lm
from baukasten_core.factories.specs import FactoryState, ModelFactorySpec
from baukasten_core.node_types import (
    EmbeddingNode,
    FullyConnectedNode,
    InputNode,
    OutputNode,
    PreprocessingNode,
    TiedTokenProjectionNode,
)
from baukasten_core.persistence import load_network, save_network
from baukasten_core.persistence.nodes import build_node_spec, load_node, save_node


def _double_tensor(x: torch.Tensor) -> torch.Tensor:
    """Test preprocessing step doubling its input."""

    return x * 2.0


register_callable("test.double_tensor", _double_tensor)


# Point 1: MoE expert swap keeps aggregate model in sync.
def test_moe_expert_swap_rebuilds_model_weights(tmp_path) -> None:
    moe_a = build_sparse_top2_moe_ffn_node(name="moe_a", d_model=8, d_ff=16, num_experts=2)
    moe_b = build_sparse_top2_moe_ffn_node(name="moe_b", d_model=8, d_ff=16, num_experts=2)
    shared_expert = moe_a.expert_nodes[0]
    # Give the shared expert a recognizable weight signature.
    with torch.no_grad():
        next(shared_expert.model.parameters()).fill_(3.14)
    moe_b.expert_nodes[0] = shared_expert
    moe_b.rebuild_model()

    # Parent stores no own weights; the swapped expert is a child, not parent-owned.
    spec = build_node_spec(moe_b)
    assert spec["weights"]["num_params"] == 0

    save_node(moe_b, parts_dir=tmp_path)
    loaded = load_node(moe_b.object_id, parts_dir=tmp_path)
    assert torch.allclose(
        next(loaded.expert_nodes[0].model.parameters()),
        next(shared_expert.model.parameters()),
    )


# Point 2: PreprocessingNode persists registered steps.
def test_preprocessing_node_round_trips_steps(tmp_path) -> None:
    node = PreprocessingNode(name="prep", steps=[_double_tensor])
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    x = torch.ones(3)
    assert torch.equal(loaded(x)[0], x * 2.0)


def test_preprocessing_node_rejects_unregistered_step(tmp_path) -> None:
    node = PreprocessingNode(name="prep", steps=[lambda t: t + 1])
    with pytest.raises(ValueError, match="unregistered callable"):
        save_node(node, parts_dir=tmp_path)


# Point 3: tied embedding survives standalone head save and stays shared.
def test_tied_head_standalone_round_trips_embedding(tmp_path) -> None:
    embedding = EmbeddingNode(name="embed", vocab_size=16, d_model=8)
    head = TiedTokenProjectionNode(name="head", embedding_node=embedding, d_model=8)
    save_node(head, parts_dir=tmp_path)
    loaded = load_node(head.object_id, parts_dir=tmp_path)
    assert isinstance(loaded.embedding_node, EmbeddingNode)
    x = torch.randn(2, 4, 8)
    assert torch.allclose(loaded(x)[0], head(x)[0], atol=1e-6)


def test_tied_head_shares_embedding_in_network(tmp_path) -> None:
    network = build_default_lm(ModelFactorySpec())
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    embed = loaded.nodes["text_embed"]
    head = loaded.nodes["lm_head"]
    assert head.embedding_node is embed


# Point 4: disconnected nodes survive a save/load round-trip.
def test_disconnected_node_persists(tmp_path) -> None:
    network = Network(
        name="with_orphan",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "fc": FullyConnectedNode(name="fc", in_features=4, out_features=2),
            "out": OutputNode(name="out"),
            "orphan": FullyConnectedNode(name="orphan", in_features=4, out_features=4),
        },
    )
    network.link("x", "fc")
    network.link("fc", "out")
    with torch.no_grad():
        next(network.nodes["orphan"].model.parameters()).fill_(1.5)

    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert "orphan" in loaded.nodes
    assert torch.allclose(
        next(loaded.nodes["orphan"].model.parameters()),
        next(network.nodes["orphan"].model.parameters()),
    )


# Point 5: FactoryState refuses reuse across differing specs.
def test_factory_state_rejects_spec_mismatch() -> None:
    state = FactoryState()
    build_default_lm(ModelFactorySpec(d_model=8), state)
    with pytest.raises(ValueError, match="different spec"):
        build_default_lm(ModelFactorySpec(d_model=16), state)


def test_factory_state_allows_matching_spec() -> None:
    state = FactoryState()
    spec = ModelFactorySpec(d_model=8)
    first = build_default_lm(spec, state)
    second = build_default_lm(spec, state)
    assert first.nodes["text_embed"] is second.nodes["text_embed"]
