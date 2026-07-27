from __future__ import annotations

from typing import Any
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list


class PatchEmbeddingNode(Node):
    """Project non-overlapping image patches to token embeddings."""

    def __init__(
        self,
        name: str,
        *,
        in_channels: int = 3,
        patch_size: int = 4,
        d_model: int = 64,
        image_size: tuple[int, int] | list[int] = (32, 32),
    ) -> None:
        """Create a patch embedding node."""

        super().__init__(name=name)
        self.type = "patch_embedding"
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        if len(image_size) != 2:
            raise ValueError(f"image_size must contain height and width, got {image_size!r}")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        image_height, image_width = self.image_size
        if image_height % self.patch_size != 0 or image_width % self.patch_size != 0:
            raise ValueError(
                f"image_size {self.image_size} must be divisible by patch_size {self.patch_size}"
            )
        self.num_patches = (image_height // self.patch_size) * (image_width // self.patch_size)
        self.model = torch.nn.Conv2d(
            self.in_channels,
            self.d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted patch embedding configuration."""

        return {
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "d_model": self.d_model,
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> PatchEmbeddingNode:
        """Create a patch embedding from persisted configuration."""

        for key in ("in_channels", "patch_size", "d_model", "image_size"):
            if key not in payload:
                raise ValueError(f"PatchEmbeddingNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            in_channels=int(payload["in_channels"]),
            patch_size=int(payload["patch_size"]),
            d_model=int(payload["d_model"]),
            image_size=payload["image_size"],
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer token sequence schema from CHW image schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 3:
            raise ValueError(f"PatchEmbeddingNode {self.name!r} expected CHW, got {schema}")
        channels, height, width = schema
        if channels != self.in_channels or (height, width) != self.image_size:
            raise ValueError(
                f"PatchEmbeddingNode {self.name!r} expected "
                f"[{self.in_channels}, {self.image_size[0]}, {self.image_size[1]}], got {schema}"
            )
        output_schema = [self.num_patches, self.d_model]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Return patch embeddings shaped `(batch, num_patches, d_model)`."""

        if self.model is None:
            raise ValueError(f"PatchEmbeddingNode {self.name!r} has no model")
        if x.ndim != 4:
            raise ValueError(f"PatchEmbeddingNode {self.name!r} expected NCHW, got {tuple(x.shape)}")
        out = self.model(x)
        return (out.reshape(out.shape[0], self.d_model, -1).transpose(1, 2),)


class LayerNormNode(Node):
    """Apply layer normalization over the last dimension."""

    def __init__(self, name: str, *, normalized_shape: int, eps: float = 1e-5) -> None:
        """Create a layer normalization node."""

        super().__init__(name=name)
        self.type = "layer_norm"
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.model = torch.nn.LayerNorm(self.normalized_shape, eps=self.eps)
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted layer norm configuration."""

        return {"normalized_shape": self.normalized_shape, "eps": self.eps}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> LayerNormNode:
        """Create layer norm from persisted configuration."""

        for key in ("normalized_shape", "eps"):
            if key not in payload:
                raise ValueError(f"LayerNormNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            normalized_shape=int(payload["normalized_shape"]),
            eps=float(payload["eps"]),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve schema."""

        schema = ensure_int_list(input_schema)
        if not schema or schema[-1] != self.normalized_shape:
            raise ValueError(
                f"LayerNormNode {self.name!r} expected last dim {self.normalized_shape}, "
                f"got {schema}"
            )
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply layer normalization."""

        if self.model is None:
            raise ValueError(f"LayerNormNode {self.name!r} has no model")
        return (self.model(x),)


__all__ = ["LayerNormNode", "PatchEmbeddingNode"]
