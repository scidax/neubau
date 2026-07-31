from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.builders import build_sparse_top2_moe_ffn_node
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode
from baukasten_core.persistence import load_network, save_network
from baukasten_core.utils import (
    collect_unique_parameters,
    freeze_network,
    load_network_model_state,
    set_modules_training_mode,
    snapshot_network_model_state,
)

from helpers import dense_network, train_until_loss_drops


def test_single_network_training_reduces_loss() -> None:
    torch.manual_seed(0)
    network = dense_network()
    features = torch.randn(16, 4)
    target = torch.randn(16, 2)
    initial, final = train_until_loss_drops(
        network, inputs={"features": features}, target=target, output_key="output"
    )
    assert final < initial


def test_shared_node_training_updates_once_and_both_losses_drop() -> None:
    torch.manual_seed(0)
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "in_a": InputNode(name="in_a", schema=[4]),
        "in_b": InputNode(name="in_b", schema=[4]),
        "shared": shared,
        "head_a": FullyConnectedNode(name="head_a", in_features=4, out_features=2),
        "head_b": FullyConnectedNode(name="head_b", in_features=4, out_features=2),
        "out_a": OutputNode(name="out_a"),
        "out_b": OutputNode(name="out_b"),
    }
    net_a = Network(name="a", nodes=nodes)
    net_a.link("in_a", "shared")
    net_a.link("shared", "head_a")
    net_a.link("head_a", "out_a")
    net_b = Network(name="b", nodes=nodes)
    net_b.link("in_b", "shared")
    net_b.link("shared", "head_b")
    net_b.link("head_b", "out_b")

    params = collect_unique_parameters([net_a, net_b])
    # Shared node params appear exactly once across the union.
    assert shared.model is not None
    shared_param_ids = {id(p) for p in shared.model.parameters()}
    assert all(any(id(p) == sid for p in params) for sid in shared_param_ids)
    optimizer = torch.optim.Adam(params, lr=0.1)

    x_a = torch.randn(8, 4)
    x_b = torch.randn(8, 4)
    target_a = torch.randn(8, 2)
    target_b = torch.randn(8, 2)

    def step() -> tuple[float, float]:
        optimizer.zero_grad()
        loss_a = torch.nn.functional.mse_loss(net_a(in_a=x_a)["out_a"], target_a)
        loss_b = torch.nn.functional.mse_loss(net_b(in_b=x_b)["out_b"], target_b)
        (loss_a + loss_b).backward()
        optimizer.step()
        return float(loss_a.detach()), float(loss_b.detach())

    first_a, first_b = step()
    for _ in range(20):
        last_a, last_b = step()
    assert last_a < first_a
    assert last_b < first_b
    assert net_a.nodes["shared"] is net_b.nodes["shared"]


def test_training_before_and_after_persistence_reload(tmp_path) -> None:
    torch.manual_seed(0)
    network = dense_network()
    features = torch.randn(16, 4)
    target = torch.randn(16, 2)
    initial, final = train_until_loss_drops(
        network, inputs={"features": features}, target=target, output_key="output"
    )
    assert final < initial
    # Get test output to compare with output after loading
    set_modules_training_mode(network.nodes.values(), train=False)
    test_output_org = network(features=features)["output"]
    
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    set_modules_training_mode(loaded.nodes.values(), train=False)
    test_output_loaded = loaded(features=features)["output"]
    assert torch.equal(test_output_org, test_output_loaded)

    # Check training still works
    initial, final = train_until_loss_drops(
        loaded, inputs={"features": features}, target=target, output_key="output"
    )
    assert final < initial


def test_train_eval_mode_switching_changes_dropout() -> None:
    from baukasten_core.node_types import DropoutNode

    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "drop": DropoutNode(name="drop", p=1.0),
        "output": OutputNode(name="output"),
    }
    network = Network(name="drop_net", nodes=nodes)
    network.link("x", "drop")
    network.link("drop", "output")
    x = torch.ones(3, 4)

    set_modules_training_mode(network.nodes.values(), train=True)
    assert torch.equal(network(x=x)["output"], torch.zeros_like(x))
    set_modules_training_mode(network.nodes.values(), train=False)
    assert torch.equal(network(x=x)["output"], x)


def test_freeze_network_disables_grads_and_updates() -> None:
    network = dense_network()
    freeze_network(network)
    for node in network.nodes.values():
        if node.model is not None:
            assert all(not p.requires_grad for p in node.model.parameters())

    before = snapshot_network_model_state(network)
    optimizer = torch.optim.SGD(
        [p for p in network.parameters() if p.requires_grad] or [torch.zeros(1, requires_grad=True)],
        lr=0.1,
    )
    optimizer.zero_grad()
    optimizer.step()
    after = snapshot_network_model_state(network)
    for key, tensor in before.items():
        assert torch.equal(tensor, after[key])


def test_snapshot_and_load_network_model_state_restores_weights() -> None:
    torch.manual_seed(0)
    network = dense_network()
    snapshot = snapshot_network_model_state(network)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(1.0)
    load_network_model_state(network, snapshot)
    restored = snapshot_network_model_state(network)
    for key, tensor in snapshot.items():
        assert torch.equal(tensor, restored[key])


def test_snapshot_restores_nested_moe_children() -> None:
    moe = build_sparse_top2_moe_ffn_node(
        name="moe", d_model=8, d_ff=16, num_experts=2
    )
    network = Network(
        name="nested",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "moe": moe,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "moe")
    network.link("moe", "out")
    snapshot = snapshot_network_model_state(network)
    assert any("child" in key for key in snapshot)

    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(1.0)
        for buffer in network.buffers():
            if buffer.is_floating_point():
                buffer.add_(1.0)

    load_network_model_state(network, snapshot)

    restored = network.state_dict()
    assert restored.keys() == snapshot.keys()
    for key, tensor in snapshot.items():
        assert torch.equal(restored[key], tensor)


def test_validate_runtime_ready_passes_and_raises() -> None:
    network = dense_network()
    network.validate_runtime_ready()

    empty = Network(name="empty")
    try:
        empty.validate_runtime_ready()
        raise AssertionError("expected ValueError for empty network")
    except ValueError:
        pass
