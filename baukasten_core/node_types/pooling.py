from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from baukasten_core.node_types.base_node import (
    Node,
    Schema,
    Schemas,
    format_device_mismatch,
    validate_batch_sequence_hidden,
    validate_batch_sequence_mask,
)
from baukasten_core.utils import ensure_int_list, get_value_pair


class MaskedTokenMeanPoolNode(Node):
    """Mean-pool valid sequence tokens using a boolean padding mask."""

    def __init__(self, name: str) -> None:
        """Create a masked token mean-pooling node."""

        super().__init__(name=name)
        self.type = "masked_token_mean_pool"

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from `[tokens, pad_mask]` schemas `[[T, D], [T]]`."""

        schemas = [ensure_int_list(schema) for schema in input_schemas]
        if len(schemas) != 2:
            raise ValueError(
                f"MaskedTokenMeanPoolNode {self.name!r} expected 2 input schemas "
                f"[tokens, pad_mask], got {len(schemas)}"
            )
        tokens_schema, pad_mask_schema = schemas
        if len(tokens_schema) != 2:
            raise ValueError(
                f"MaskedTokenMeanPoolNode {self.name!r} expected tokens schema "
                f"[seq_len, hidden_size], got {tokens_schema}"
            )
        expected_mask_schema = [tokens_schema[0]]
        if pad_mask_schema != expected_mask_schema:
            raise ValueError(
                f"MaskedTokenMeanPoolNode {self.name!r} expected pad_mask schema "
                f"{expected_mask_schema}, got {pad_mask_schema}"
            )

        output_schema = [tokens_schema[1]]
        self.input_schema = None
        self.input_schemas = [list(tokens_schema), list(pad_mask_schema)]
        self.output_schema = list(output_schema)
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return [list(output_schema)]

    def __call__(self, tokens: Tensor, pad_mask: Tensor) -> tuple[Tensor, ...]:
        """Pool `(B, T, D)` tokens; True mask entries indicate padding."""

        batch_size, seq_len, _hidden_size = validate_batch_sequence_hidden(
            tokens,
            name="tokens",
        )
        validate_batch_sequence_mask(
            pad_mask,
            name="pad_mask",
            batch_size=batch_size,
            seq_len=seq_len,
        )
        if pad_mask.device != tokens.device:
            raise ValueError(
                format_device_mismatch(
                    context=f"MaskedTokenMeanPoolNode {self.name!r}",
                    entity="pad_mask",
                    actual=pad_mask.device,
                    expected=tokens.device,
                )
            )

        valid_tokens = tokens.masked_fill(pad_mask.unsqueeze(-1), 0)
        valid_count = (~pad_mask).sum(dim=1, keepdim=True).clamp_min(1)
        return (valid_tokens.sum(dim=1) / valid_count,)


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
        if self.ceil_mode and (height_out - 1) * stride_h >= height + pad_h:
            height_out -= 1
        if self.ceil_mode and (width_out - 1) * stride_w >= width + pad_w:
            width_out -= 1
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


__all__ = ["MaskedTokenMeanPoolNode", "MaxPool2dNode"]
