from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode, ReLUNode
from baukasten_core.utils import (
    collect_parameter_sources,
    collect_unique_nodes,
    collect_unique_parameters,
    duplicate_network_object_ids,
    make_causal_mask,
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
