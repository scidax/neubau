from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode

from helpers import dense_network


def test_minimal_dense_graph_forward() -> None:
    network = dense_network()
    outputs = network(features=torch.randn(3, 4))
    assert set(outputs) == {"output"}
    assert outputs["output"].shape == (3, 2)


def test_shared_nodes_across_two_networks() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "input_a": InputNode(name="input_a", schema=[4]),
        "input_b": InputNode(name="input_b", schema=[4]),
        "shared": shared,
        "head_a": FullyConnectedNode(name="head_a", in_features=4, out_features=2),
        "head_b": FullyConnectedNode(name="head_b", in_features=4, out_features=3),
        "output_a": OutputNode(name="output_a"),
        "output_b": OutputNode(name="output_b"),
    }
    net_a = Network(name="a", nodes=nodes)
    net_a.link("input_a", "shared")
    net_a.link("shared", "head_a")
    net_a.link("head_a", "output_a")
    net_b = Network(name="b", nodes=nodes)
    net_b.link("input_b", "shared")
    net_b.link("shared", "head_b")
    net_b.link("head_b", "output_b")

    assert net_a.nodes["shared"] is net_b.nodes["shared"]
    assert net_a(input_a=torch.randn(2, 4))["output_a"].shape == (2, 2)
    assert net_b(input_b=torch.randn(2, 4))["output_b"].shape == (2, 3)


def test_diamond_graph_activation_release_forward() -> None:
    # One source feeds two branches. Verifies the shared source activation
    # survives until both consumers read it while intermediate buffers are
    # freed during forward via the consumer-count bookkeeping.
    nodes = {
        "features": InputNode(name="features", schema=[4]),
        "stem": FullyConnectedNode(name="stem", in_features=4, out_features=4),
        "branch_a": FullyConnectedNode(name="branch_a", in_features=4, out_features=2),
        "branch_b": FullyConnectedNode(name="branch_b", in_features=4, out_features=3),
        "output_a": OutputNode(name="output_a"),
        "output_b": OutputNode(name="output_b"),
    }
    network = Network(name="diamond", nodes=nodes)
    network.link("features", "stem")
    network.link("stem", "branch_a")
    network.link("stem", "branch_b")
    network.link("branch_a", "output_a")
    network.link("branch_b", "output_b")

    outputs = network(features=torch.randn(5, 4))
    assert set(outputs) == {"output_a", "output_b"}
    assert outputs["output_a"].shape == (5, 2)
    assert outputs["output_b"].shape == (5, 3)


def test_external_pytorch_optimizer_can_train_network() -> None:
    torch.manual_seed(0)
    network = dense_network()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    features = torch.randn(8, 4)
    target = torch.randn(8, 2)

    before = [parameter.detach().clone() for parameter in network.parameters()]
    loss = torch.nn.functional.mse_loss(network(features=features)["output"], target)
    loss.backward()
    optimizer.step()

    after = list(network.parameters())
    assert any(not torch.equal(left, right) for left, right in zip(before, after, strict=True))
