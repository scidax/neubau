from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list


class PreprocessingNode(Node):
    """A stateless preprocessing pipeline over tensors."""

    def __init__(self, name: str, steps: list[Callable[[Tensor], Tensor]] | None = None) -> None:
        """Create a preprocessing node from optional transform steps."""

        super().__init__(name=name)
        self.type = "preprocessing_node"
        self.steps = list(steps or [])

    def add_step(self, step: Callable[[Tensor], Tensor]) -> None:
        """Append one preprocessing step."""

        self.steps.append(step)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply all preprocessing steps in order."""

        for step in self.steps:
            x = step(x)
        return (x,)


class UnsqueezeSeqDimNode(Node):
    """Insert a length-1 sequence dimension: `(B, d_model)` -> `(B, 1, d_model)`."""

    def __init__(self, name: str, *, d_model: int) -> None:
        """Create an unsqueeze-sequence node."""

        super().__init__(name=name)
        self.type = "unsqueeze_seq_dim"
        self.d_model = int(d_model)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted configuration."""

        return {"d_model": self.d_model}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> UnsqueezeSeqDimNode:
        """Create a node from persisted configuration."""

        if "d_model" not in payload:
            raise ValueError(f"UnsqueezeSeqDimNode payload missing 'd_model': {payload}")
        return cls(name=name, d_model=int(payload["d_model"]))

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer `(1, d_model)` schema from `(d_model,)`."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 1 or schema[0] != self.d_model:
            raise ValueError(
                f"UnsqueezeSeqDimNode {self.name!r} expected [{self.d_model}], got {schema}"
            )
        output_schema = [1, self.d_model]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(output_schema)
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Insert a sequence dimension at index 1."""

        return (x.unsqueeze(1),)


class SqueezeSeqDimNode(Node):
    """Remove a length-1 sequence dimension: `(B, 1, d_model)` -> `(B, d_model)`."""

    def __init__(self, name: str, *, d_model: int) -> None:
        """Create a squeeze-sequence node."""

        super().__init__(name=name)
        self.type = "squeeze_seq_dim"
        self.d_model = int(d_model)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted configuration."""

        return {"d_model": self.d_model}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> SqueezeSeqDimNode:
        """Create a node from persisted configuration."""

        if "d_model" not in payload:
            raise ValueError(f"SqueezeSeqDimNode payload missing 'd_model': {payload}")
        return cls(name=name, d_model=int(payload["d_model"]))

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer `(d_model,)` schema from `(1, d_model)`."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[0] != 1 or schema[1] != self.d_model:
            raise ValueError(
                f"SqueezeSeqDimNode {self.name!r} expected [1, {self.d_model}], got {schema}"
            )
        output_schema = [self.d_model]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(output_schema)
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Remove the sequence dimension at index 1."""

        return (x.squeeze(1),)


__all__ = ["PreprocessingNode", "SqueezeSeqDimNode", "UnsqueezeSeqDimNode"]
