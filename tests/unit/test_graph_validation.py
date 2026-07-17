from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode, ReLUNode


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
    with pytest.raises(ValueError):
        network.link("b", "a")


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
    with pytest.raises(ValueError):
        # input_index 2 leaves a gap (missing index 1).
        network.link("fc", "sink", input_index=2)


def test_link_to_missing_node_raises() -> None:
    network = _linear_network()
    with pytest.raises(ValueError):
        network.link("fc", "does_not_exist")


def test_multi_device_network_raises_on_device_property() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA for a second device")
    network = _linear_network()
    network.nodes["fc"].to(torch.device("cuda"))
    with pytest.raises(ValueError):
        _ = network.device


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
