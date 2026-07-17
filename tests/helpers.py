from __future__ import annotations

from typing import Any

import torch

from baukasten_core import Network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    OutputNode,
    ReLUNode,
)


def dense_network(name: str = "dense", *, in_features: int = 4, hidden: int = 8, out_features: int = 2) -> Network:
    """Build a small dense classification network for reuse across tests."""

    nodes = {
        "features": InputNode(name="features", schema=[in_features]),
        "hidden": FullyConnectedNode(name="hidden", in_features=in_features, out_features=hidden),
        "relu": ReLUNode(name="relu"),
        "head": FullyConnectedNode(name="head", in_features=hidden, out_features=out_features),
        "output": OutputNode(name="output"),
    }
    network = Network(name=name, nodes=nodes)
    network.link("features", "hidden")
    network.link("hidden", "relu")
    network.link("relu", "head")
    network.link("head", "output")
    return network


def causal_mask(seq_len: int) -> torch.Tensor:
    """Return a boolean upper-triangular causal mask `(seq_len, seq_len)`."""

    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)


def pad_mask(batch: int, seq_len: int) -> torch.Tensor:
    """Return an all-valid boolean pad mask `(batch, seq_len)`."""

    return torch.zeros(batch, seq_len, dtype=torch.bool)


def assert_networks_behave_identically(
    left: Network,
    right: Network,
    inputs: dict[str, Any],
    *,
    output_key: str,
) -> None:
    """Assert two networks produce close outputs for the same inputs in eval mode."""

    left.eval()
    right.eval()
    left_out = left(**inputs)[output_key]
    right_out = right(**inputs)[output_key]
    assert torch.allclose(left_out, right_out, atol=1e-6), (
        f"networks diverge: max abs diff {(left_out - right_out).abs().max().item()}"
    )


def train_until_loss_drops(
    network: Network,
    *,
    inputs: dict[str, Any],
    target: torch.Tensor,
    output_key: str,
    steps: int = 20,
    lr: float = 0.1,
) -> tuple[float, float]:
    """Run a short MSE training loop and return `(initial_loss, final_loss)`."""

    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    initial_loss: float | None = None
    final_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad()
        prediction = network(**inputs)[output_key]
        loss = torch.nn.functional.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        if initial_loss is None:
            initial_loss = float(loss.detach())
        final_loss = float(loss.detach())
    assert initial_loss is not None
    return initial_loss, final_loss
