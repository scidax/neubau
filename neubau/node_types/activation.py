from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from neubau.node_types.base_node import Node


class ReLUNode(Node):
    """Apply ReLU without changing schema."""

    def __init__(self, name: str) -> None:
        """Create a ReLU node."""

        super().__init__(name=name)
        self.type = "relu_node"
        self.model = torch.nn.ReLU()

    def per_position_inputs(self) -> tuple[int, ...]:
        """The input: every entry is computed alone."""

        return (0,)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply ReLU."""

        if self.model is None:
            raise ValueError(f"ReLUNode {self.name!r} has no model")
        return (self.model(x),)


class LogSoftmaxNode(Node):
    """Apply `log_softmax` over a selected dimension."""

    def __init__(self, name: str, dim: int = 1) -> None:
        """Create a log-softmax node."""

        super().__init__(name=name)
        self.type = "logsoftmax_node"
        self.dim = int(dim)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted activation configuration."""

        return {"dim": int(self.dim)}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> LogSoftmaxNode:
        """Create a log-softmax node from persisted configuration."""

        if "dim" not in payload:
            raise ValueError(f"LogSoftmaxNode payload missing 'dim': {payload}")
        return cls(name=name, dim=int(payload["dim"]))

    def per_position_inputs(self) -> tuple[int, ...]:
        """The input, if the softmax is over its last dimension and so within each position."""

        schemas = self.input_schemas
        # A batched tensor has one dimension more than the schema
        last = self.dim == -1 or (schemas is not None and self.dim == len(schemas[0]))
        return (0,) if last else ()

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply log-softmax."""

        return (torch.nn.functional.log_softmax(x, dim=self.dim),)


__all__ = ["LogSoftmaxNode", "ReLUNode"]
