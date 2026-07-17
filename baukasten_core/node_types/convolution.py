from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema, ensure_int_list


def _pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalize a scalar or length-2 value to a pair."""

    if isinstance(value, (tuple, list)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


class Conv2dNode(Node):
    """A node wrapping `torch.nn.Conv2d` for NCHW tensors."""

    def __init__(
        self,
        name: str,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
    ) -> None:
        """Create a convolution node."""

        super().__init__(name=name)
        self.type = "conv2d_node"
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.model = torch.nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=bias,
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted convolution configuration."""

        bias = self.model.bias is not None if self.model is not None else True
        return {
            "in_channels": int(self.in_channels),
            "out_channels": int(self.out_channels),
            "kernel_size": list(self.kernel_size),
            "stride": list(self.stride),
            "padding": list(self.padding),
            "dilation": list(self.dilation),
            "bias": bool(bias),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> Conv2dNode:
        """Create a convolution node from persisted configuration."""

        for key in ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation"):
            if key not in payload:
                raise ValueError(f"Conv2dNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            in_channels=int(payload["in_channels"]),
            out_channels=int(payload["out_channels"]),
            kernel_size=_pair(payload["kernel_size"]),
            stride=_pair(payload["stride"]),
            padding=_pair(payload["padding"]),
            dilation=_pair(payload["dilation"]),
            bias=bool(payload.get("bias", True)),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer convolution output CHW schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 3:
            raise ValueError(f"Conv2dNode {self.name!r} expected CHW schema, got {schema}")
        channels, height, width = schema
        if channels != self.in_channels:
            raise ValueError(
                f"Conv2dNode {self.name!r} expected {self.in_channels} channels, got {channels}"
            )
        pad_h, pad_w = self.padding
        stride_h, stride_w = self.stride
        dil_h, dil_w = self.dilation
        kernel_h, kernel_w = self.kernel_size
        height_out = ((height + 2 * pad_h - dil_h * (kernel_h - 1) - 1) // stride_h) + 1
        width_out = ((width + 2 * pad_w - dil_w * (kernel_w - 1) - 1) // stride_w) + 1
        if height_out <= 0 or width_out <= 0:
            raise ValueError(
                f"Conv2dNode {self.name!r} produced invalid output size "
                f"{(height_out, width_out)} from {(height, width)}"
            )
        output_schema = [self.out_channels, int(height_out), int(width_out)]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply the wrapped convolution."""

        if self.model is None:
            raise ValueError(f"Conv2dNode {self.name!r} has no model")
        return (self.model(x),)


__all__ = ["Conv2dNode"]
