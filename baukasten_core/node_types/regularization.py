from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node


class DropoutNode(Node):
    """A node wrapping `torch.nn.Dropout`.

    This is the right dropout variant for vectors / fully-connected layers.
    """

    def __init__(self, name: str, p: float = 0.5, inplace: bool = False) -> None:
        """Create a dropout node."""

        super().__init__(name=name)
        self.type = "dropout_node"
        self.p = float(p)
        self.inplace = bool(inplace)
        self.model = torch.nn.Dropout(p=self.p, inplace=self.inplace)
        self.trainable = False

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted dropout configuration."""

        return {"p": float(self.p), "inplace": self.inplace}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> DropoutNode:
        """Create dropout from persisted configuration."""

        p = payload.get("p")
        if p is None:
            raise ValueError(f"DropoutNode persisted payload missing 'p': {payload}")
        return cls(
            name=name,
            p=float(p),
            inplace=bool(payload.get("inplace", False)),
        )

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply dropout."""

        if self.model is None:
            raise ValueError(f"DropoutNode '{self.name}' has no model")
        return (self.model(x),)


class Dropout2dNode(Node):
    """A node wrapping `torch.nn.Dropout2d`.

    Dropout2d has no parameters; it is not trainable but still behaves
    differently depending on train/eval mode.
    """

    def __init__(self, name: str, p: float = 0.5, inplace: bool = False) -> None:
        """Create a 2D dropout node."""

        super().__init__(name=name)
        self.type = "dropout2d_node"
        self.p = float(p)
        self.inplace = bool(inplace)
        self.model = torch.nn.Dropout2d(p=self.p, inplace=self.inplace)
        self.trainable = False

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted dropout configuration."""

        return {"p": float(self.p), "inplace": self.inplace}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> Dropout2dNode:
        """Create 2D dropout from persisted configuration."""

        p = payload.get("p")
        if p is None:
            raise ValueError(f"Dropout2dNode persisted payload missing 'p': {payload}")
        return cls(
            name=name,
            p=float(p),
            inplace=bool(payload.get("inplace", False)),
        )

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply 2D dropout."""

        if self.model is None:
            raise ValueError(f"Dropout2dNode '{self.name}' has no model")
        return (self.model(x),)


__all__ = ["Dropout2dNode", "DropoutNode"]
