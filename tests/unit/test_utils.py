from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.builders import build_sparse_top2_moe_ffn_node
from baukasten_core.node_types import (
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReLUNode,
    SoftmaxGatingNode,
    SparseTop2MoELayerNode,
    TiedTokenProjectionNode,
)
from baukasten_core.node_types.embeddings import EmbeddingNode
from baukasten_core.utils import (
    collect_parameter_sources,
    collect_unique_nodes,
    collect_unique_parameters,
    duplicate_network_object_ids,
    freeze_network,
    make_causal_mask,
    walk_child_nodes,
)


def _network(name: str = "n") -> Network:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc": FullyConnectedNode(name="fc", in_features=4, out_features=4),
        "relu": ReLUNode(name="relu"),
        "out": OutputNode(name="out"),
    }
    network = Network(name=name, nodes=nodes)
    network.link("x", "fc")
    network.link("fc", "relu")
    network.link("relu", "out")
    return network


def _moe_with_first_expert(name: str, expert: FFNExpertNode) -> SparseTop2MoELayerNode:
    return SparseTop2MoELayerNode(
        name=name,
        d_model=8,
        num_experts=2,
        gating_node=SoftmaxGatingNode(
            name=f"{name}_gate", d_model=8, num_experts=2
        ),
        expert_nodes=[
            expert,
            FFNExpertNode(name=f"{name}_expert_1", d_model=8, d_ff=16),
        ],
    )


def test_causal_mask_shape_dtype_device() -> None:
    mask = make_causal_mask(4, device=torch.device("cpu"))
    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    assert mask.device.type == "cpu"
    assert mask[0, 1]
    assert not mask[1, 0]


def test_standalone_node_to_moves_child_modules() -> None:
    mtp_embedding = EmbeddingNode(name="mtp_embedding", vocab_size=16, d_model=8)
    mtp_head = MultiTokenPredictionHeadNode(
        name="mtp_head",
        embedding_node=mtp_embedding,
        d_model=8,
        adapter_hidden_dim=16,
    )
    tied_embedding = EmbeddingNode(name="tied_embedding", vocab_size=16, d_model=8)
    tied_head = TiedTokenProjectionNode(
        name="tied_head", embedding_node=tied_embedding, d_model=8
    )

    mtp_head.to(torch.device("meta"))
    tied_head.to(torch.device("meta"))

    assert mtp_head.model is not None
    assert next(mtp_head.model.parameters()).device.type == "meta"
    assert mtp_embedding.model is not None
    assert next(mtp_embedding.model.parameters()).device.type == "meta"
    assert tied_embedding.model is not None
    assert next(tied_embedding.model.parameters()).device.type == "meta"


def test_collect_unique_nodes_preserves_first_seen_order() -> None:
    network = _network()
    nodes = collect_unique_nodes([network])
    assert [node.name for node in nodes] == ["x", "fc", "relu", "out"]


def test_collect_unique_nodes_requires_execution_order() -> None:
    network = Network(name="unlinked", nodes={"x": InputNode(name="x", schema=[4])})
    with pytest.raises(ValueError):
        collect_unique_nodes([network])


def test_collect_parameter_sources_excludes_non_trainable() -> None:
    network = _network()
    sources = collect_parameter_sources(collect_unique_nodes([network]))
    # Only the FullyConnectedNode carries trainable parameters.
    assert [source.node.name for source in sources] == ["fc"]


def test_collect_unique_parameters_dedups_shared() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "in_a": InputNode(name="in_a", schema=[4]),
        "in_b": InputNode(name="in_b", schema=[4]),
        "shared": shared,
        "out_a": OutputNode(name="out_a"),
        "out_b": OutputNode(name="out_b"),
    }
    net_a = Network(name="a", nodes=nodes)
    net_a.link("in_a", "shared")
    net_a.link("shared", "out_a")
    net_b = Network(name="b", nodes=nodes)
    net_b.link("in_b", "shared")
    net_b.link("shared", "out_b")

    params = collect_unique_parameters([net_a, net_b])
    ids = [id(p) for p in params]
    assert len(ids) == len(set(ids))
    assert shared.model is not None
    assert len(params) == len(list(shared.model.parameters()))


def test_duplicate_network_object_ids_reuses_cache_for_shared_nodes() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "shared": shared,
        "out": OutputNode(name="out"),
    }
    network = Network(name="dup", nodes=nodes)
    network.link("x", "shared")
    network.link("shared", "out")

    old_ids = {key: node.object_id for key, node in network.nodes.items()}
    duplicate_network_object_ids(network)
    for key, node in network.nodes.items():
        assert node.object_id != old_ids[key]


def test_duplicate_recurses_into_child_nodes() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    network = Network(
        name="net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "moe": moe,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "moe")
    network.link("moe", "out")

    original_child_ids = {expert.object_id for expert in moe.expert_nodes}
    original_child_ids.add(moe.gating_node.object_id)

    duplicate_network_object_ids(network)

    new_child_ids = {expert.object_id for expert in moe.expert_nodes}
    new_child_ids.add(moe.gating_node.object_id)
    # Every child received a fresh object id and cleared its saved-state marker.
    assert original_child_ids.isdisjoint(new_child_ids)
    for expert in moe.expert_nodes:
        assert expert.last_saved_state_id is None


def test_duplicate_preserves_shared_child_identity() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = _moe_with_first_expert("moe_a", shared_expert)
    moe_b = _moe_with_first_expert("moe_b", shared_expert)

    network = Network(
        name="net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "moe_a": moe_a,
            "moe_b": moe_b,
            "out": OutputNode(name="out"),
        },
    )
    duplicate_network_object_ids(network)
    assert moe_a.expert_nodes[0] is moe_b.expert_nodes[0]
    assert moe_a.expert_nodes[0].object_id == moe_b.expert_nodes[0].object_id


def test_shared_child_single_parameter_source() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = _moe_with_first_expert("moe_a", shared_expert)
    moe_b = _moe_with_first_expert("moe_b", shared_expert)

    sources = collect_parameter_sources([moe_a, moe_b])
    shared_sources = [s for s in sources if s.node is shared_expert]
    assert len(shared_sources) == 1
    # No duplicate Parameter across the assembled per-node optimizer groups.
    all_param_ids = [id(p) for s in sources for p in s.params]
    assert len(all_param_ids) == len(set(all_param_ids))


def test_walk_child_nodes_is_cycle_safe_and_deduplicates_identity() -> None:
    class ChildNode(Node):
        def __init__(self, name: str) -> None:
            super().__init__(name=name)
            self.children: list[Node] = []

        def child_nodes(self) -> list[Node]:
            return self.children

    parent = ChildNode("parent")
    child = ChildNode("child")
    parent.children = [child, child]
    child.children = [parent]

    visits = list(walk_child_nodes([parent]))

    assert [visit.node for visit in visits] == [parent, child]
    assert visits[1].parent_node is parent
    assert visits[1].child_path == (0,)


def test_freeze_network_reaches_standalone_tied_embedding_child() -> None:
    embedding = EmbeddingNode(name="embedding", vocab_size=8, d_model=4)
    head = TiedTokenProjectionNode(
        name="head", embedding_node=embedding, d_model=4
    )
    network = Network(
        name="standalone_tie",
        nodes={
            "x": InputNode(name="x", schema=[2, 4]),
            "head": head,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "head")
    network.link("head", "out")

    assert network.device == torch.device("cpu")
    freeze_network(network)
    assert embedding.model is not None
    assert all(not parameter.requires_grad for parameter in embedding.model.parameters())


def test_network_device_uses_model_less_node_override() -> None:
    class DeviceNode(Node):
        @property
        def device(self) -> torch.device:
            return torch.device("meta")

    network = Network(
        name="custom_device",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "custom": DeviceNode(name="custom"),
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "custom")
    network.link("custom", "out")

    assert network.device == torch.device("meta")
