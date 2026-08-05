from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list


class FlattenNode(Node):
    """Flatten each sample to a vector."""

    def __init__(self, name: str) -> None:
        """Create a flatten node."""

        super().__init__(name=name)
        self.type = "flatten_node"

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer the flattened per-sample schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) == 1:
            output_schema = list(schema)
        elif len(schema) == 3:
            channels, height, width = schema
            output_schema = [int(channels * height * width)]
        else:
            raise ValueError(
                f"FlattenNode {self.name!r} expected vector or CHW schema, got {schema}"
            )
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Flatten one sample or each sample in a batch to a vector."""

        if self.input_schema is not None:
            sample_rank = len(self.input_schema)
            if x.ndim == sample_rank:
                start_dim = 0
            elif x.ndim == sample_rank + 1:
                start_dim = 1
            else:
                raise ValueError(
                    f"FlattenNode {self.name!r} expected rank {sample_rank} or "
                    f"{sample_rank + 1}, got shape {tuple(x.shape)}"
                )
        elif x.ndim in {1, 3}:
            start_dim = 0
        elif x.ndim in {2, 4}:
            start_dim = 1
        else:
            raise ValueError(
                f"FlattenNode {self.name!r} expected vector or CHW input with an "
                f"optional batch axis, got shape {tuple(x.shape)}"
            )
        return (torch.flatten(x, start_dim=start_dim),)


class FullyConnectedNode(Node):
    """A node wrapping `torch.nn.Linear`."""

    def __init__(
        self,
        name: str,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ) -> None:
        """Create a linear projection node."""

        super().__init__(name=name)
        self.type = "fully_connected_node"
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.model = torch.nn.Linear(self.in_features, self.out_features, bias=bias)
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted linear configuration."""

        bias = self.model.bias is not None if self.model is not None else True
        return {
            "in_features": int(self.in_features),
            "out_features": int(self.out_features),
            "bias": bool(bias),
        }

    @classmethod
    def from_persisted_config(
        cls, *, name: str, payload: dict[str, Any]
    ) -> FullyConnectedNode:
        """Create a linear node from persisted configuration."""

        for key in ("in_features", "out_features", "bias"):
            if key not in payload:
                raise ValueError(f"FullyConnectedNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            in_features=int(payload["in_features"]),
            out_features=int(payload["out_features"]),
            bias=bool(payload.get("bias", True)),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer output schema for vector or sequence inputs."""

        schema = ensure_int_list(input_schema)
        if len(schema) == 1:
            if schema[0] != self.in_features:
                raise ValueError(
                    f"FullyConnectedNode {self.name!r} expected [{self.in_features}], "
                    f"got {schema}"
                )
            output_schema = [self.out_features]
        elif len(schema) == 2:
            seq_len, in_features = schema
            if in_features != self.in_features:
                raise ValueError(
                    f"FullyConnectedNode {self.name!r} expected last dim "
                    f"{self.in_features}, got {in_features}"
                )
            output_schema = [seq_len, self.out_features]
        else:
            raise ValueError(
                f"FullyConnectedNode {self.name!r} expected [F] or [T, F], got {schema}"
            )
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(output_schema)
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply the wrapped linear layer."""

        if self.model is None:
            raise ValueError(f"FullyConnectedNode {self.name!r} has no model")
        return (self.model(x),)


__all__ = ["FlattenNode", "FullyConnectedNode"]
