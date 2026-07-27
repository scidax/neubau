from __future__ import annotations

from typing import Any
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list, get_value_pair


class MaxPool2dNode(Node):
    """A node wrapping `torch.nn.MaxPool2d`."""

    def __init__(
        self,
        name: str,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        ceil_mode: bool = False,
    ) -> None:
        """Create a max-pooling node."""

        super().__init__(name=name)
        self.type = "maxpool2d_node"
        self.kernel_size = get_value_pair(kernel_size)
        self.stride = get_value_pair(stride) if stride is not None else self.kernel_size
        self.padding = get_value_pair(padding)
        self.dilation = get_value_pair(dilation)
        self.ceil_mode = bool(ceil_mode)
        self.model = torch.nn.MaxPool2d(
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            ceil_mode=self.ceil_mode,
        )

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted pooling configuration."""

        return {
            "kernel_size": list(self.kernel_size),
            "stride": list(self.stride),
            "padding": list(self.padding),
            "dilation": list(self.dilation),
            "ceil_mode": bool(self.ceil_mode),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> MaxPool2dNode:
        """Create a pooling node from persisted configuration."""

        for key in ("kernel_size", "stride", "padding", "dilation", "ceil_mode"):
            if key not in payload:
                raise ValueError(f"MaxPool2dNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            kernel_size=get_value_pair(payload["kernel_size"]),
            stride=get_value_pair(payload["stride"]),
            padding=get_value_pair(payload["padding"]),
            dilation=get_value_pair(payload["dilation"]),
            ceil_mode=bool(payload["ceil_mode"]),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer max-pooling output CHW schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 3:
            raise ValueError(f"MaxPool2dNode {self.name!r} expected CHW schema, got {schema}")
        channels, height, width = schema
        pad_h, pad_w = self.padding
        stride_h, stride_w = self.stride
        dil_h, dil_w = self.dilation
        kernel_h, kernel_w = self.kernel_size
        extra_h = stride_h - 1 if self.ceil_mode else 0
        extra_w = stride_w - 1 if self.ceil_mode else 0
        height_out = ((height + 2 * pad_h - dil_h * (kernel_h - 1) - 1 + extra_h) // stride_h) + 1
        width_out = ((width + 2 * pad_w - dil_w * (kernel_w - 1) - 1 + extra_w) // stride_w) + 1
        if height_out <= 0 or width_out <= 0:
            raise ValueError(
                f"MaxPool2dNode {self.name!r} produced invalid output size "
                f"{(height_out, width_out)} from {(height, width)}"
            )
        output_schema = [channels, int(height_out), int(width_out)]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply max-pooling."""

        if self.model is None:
            raise ValueError(f"MaxPool2dNode {self.name!r} has no model")
        return (self.model(x),)


__all__ = ["MaxPool2dNode"]
