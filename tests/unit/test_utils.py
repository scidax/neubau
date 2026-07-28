from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    Node,
    OutputNode,
    ReLUNode,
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


def test_causal_mask_shape_dtype_device() -> None:
    mask = make_causal_mask(4, device=torch.device("cpu"))
    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    assert mask.device.type == "cpu"
    assert mask[0, 1]
    assert not mask[1, 0]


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
