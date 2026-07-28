from __future__ import annotations

import pytest
import torch
from baukasten_core.node_types import EncoderLayer

from baukasten_core import Network
from baukasten_core.factories import MoeFactorySpec, build_moe_image_classifier
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode
from baukasten_core.utils import collect_parameter_sources, collect_unique_nodes

from helpers import dense_network


def test_torch_optimizers_step_network_parameters() -> None:
    for optimizer_ctor in (torch.optim.SGD, torch.optim.Adam):
        torch.manual_seed(0)
        network = dense_network()
        optimizer = optimizer_ctor(network.parameters(), lr=0.1)
        before = [p.detach().clone() for p in network.parameters()]
        loss = torch.nn.functional.mse_loss(
            network(features=torch.randn(8, 4))["output"], torch.randn(8, 2)
        )
        loss.backward()
        optimizer.step()
        after = list(network.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


def test_per_node_parameter_groups_with_distinct_lrs() -> None:
    network = dense_network()
    sources = collect_parameter_sources(collect_unique_nodes([network]))
    # One trainable source per FullyConnectedNode (hidden, head).
    assert len(sources) == 2
    param_groups = [
        {"params": source.params, "lr": 0.1 * (index + 1)}
        for index, source in enumerate(sources)
    ]
    optimizer = torch.optim.SGD(param_groups)
    assert [group["lr"] for group in optimizer.param_groups] == [0.1, 0.2]
    # Each parameter belongs to exactly one group.
    seen = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(seen) == len(set(seen))
    # TODO: Add small training step to validate it works in practice


def test_shared_parameter_appears_once_in_sources() -> None:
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

    sources = collect_parameter_sources(collect_unique_nodes([net_a, net_b]))
    shared_sources = [s for s in sources if s.node is shared]
    assert len(shared_sources) == 1


def test_lr_scheduler_integration() -> None:
    torch.manual_seed(0)
    network = dense_network()
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    features = torch.randn(8, 4)
    target = torch.randn(8, 2)

    initial_lr = optimizer.param_groups[0]["lr"]
    initial_loss: float | None = None
    final_loss = 0.0
    for _ in range(4):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(network(features=features)["output"], target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if initial_loss is None:
            initial_loss = float(loss.detach())
        final_loss = float(loss.detach())
    assert optimizer.param_groups[0]["lr"] < initial_lr
    assert initial_loss is not None and final_loss < initial_loss


def test_network_to_device_propagates_to_node_modules() -> None:
    network = dense_network()
    network.to(torch.device("cpu"))
    for parameter in network.parameters():
        assert parameter.device.type == "cpu"


def test_network_registers_nested_moe_parameters() -> None:
    network = build_moe_image_classifier(MoeFactorySpec())
    network_parameter_ids = {id(parameter) for parameter in network.parameters()}
    moe_nodes = [
        node.ffn_node
        for node in network.nodes.values()
        if isinstance(node, EncoderLayer) and node.ffn_node is not None
    ]

    assert moe_nodes
    for moe_node in moe_nodes:
        for child_node in moe_node.child_nodes():
            assert child_node.model is not None
            assert {
                id(parameter) for parameter in child_node.model.parameters()
            } <= network_parameter_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_network_to_cuda_moves_all_modules_and_runs() -> None:
    network = dense_network()
    network.to(torch.device("cuda"))
    for parameter in network.parameters():
        assert parameter.device.type == "cuda"
    out = network(features=torch.randn(4, 4, device="cuda"))["output"]
    assert out.device.type == "cuda"
