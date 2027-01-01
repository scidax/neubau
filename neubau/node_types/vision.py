from __future__ import annotations

from typing import Any
import torch
from torch import Tensor

from neubau.node_types.base_node import Node, Schema
from neubau.node_types.layer_modules import LlamaRMSNorm, validate_positive_number
from neubau.utils import ensure_int_list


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
            raise ValueError(f"image_size {self.image_size} must be divisible by patch_size {self.patch_size}")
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
    """Apply layer normalisation over the last dimension."""

    def __init__(self, name: str, *, normalized_shape: int, eps: float = 1e-5) -> None:
        """Create a layer normalisation node."""

        super().__init__(name=name)
        self.type = "layer_norm"
        # Layer norm depends only on the last dim, so it may be shared across
        # networks with differing sequence lengths.
        self.schema_reuse = "tolerant"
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
            raise ValueError(f"LayerNormNode {self.name!r} expected last dim {self.normalized_shape}, " f"got {schema}")
        return super().configure_from_schema(schema)

    def per_position_inputs(self) -> tuple[int, ...]:
        """The input: the norm is over the last dimension, so each position's own."""

        return (0,)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply layer normalisation."""

        if self.model is None:
            raise ValueError(f"LayerNormNode {self.name!r} has no model")
        return (self.model(x),)


class RMSNormNode(Node):
    """Apply RMS normalisation over the last dimension, with learned scales and no bias.

    The model, a :class:`~neubau.node_types.layer_modules.LlamaRMSNorm`, divides by the root
    mean square of the features plus ``eps`` under the square root, computing in float32 for
    lower-precision inputs, casts back and then multiplies by its weight, as Llama's final norm
    does.
    """

    def __init__(self, name: str, *, normalized_shape: int, eps: float = 1e-5) -> None:
        """Create an RMS normalisation node."""

        super().__init__(name=name)
        self.type = "rms_norm"
        # Like layer norm, RMS norm depends only on the last dim
        self.schema_reuse = "tolerant"
        self.normalized_shape = int(normalized_shape)
        self.eps = validate_positive_number("eps", eps)
        self.model = LlamaRMSNorm(self.normalized_shape, eps=self.eps)
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted RMS norm configuration."""

        return {"normalized_shape": self.normalized_shape, "eps": self.eps}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> RMSNormNode:
        """Create an RMS norm from persisted configuration."""

        for key in ("normalized_shape", "eps"):
            if key not in payload:
                raise ValueError(f"RMSNormNode payload missing {key!r}: {payload}")
        return cls(name=name, normalized_shape=int(payload["normalized_shape"]), eps=float(payload["eps"]))

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve schema."""

        schema = ensure_int_list(input_schema)
        if not schema or schema[-1] != self.normalized_shape:
            raise ValueError(f"RMSNormNode {self.name!r} expected last dim {self.normalized_shape}, got {schema}")
        return super().configure_from_schema(schema)

    def per_position_inputs(self) -> tuple[int, ...]:
        """The input: the norm is over the last dimension, so each position's own."""

        return (0,)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply RMS normalisation."""

        if self.model is None:
            raise ValueError(f"RMSNormNode {self.name!r} has no model")
        return (self.model(x),)


class ReshapePatchesToImageNode(Node):
    """Reshape per-patch predictions back into a CHW image."""

    def __init__(
        self,
        name: str,
        *,
        in_channels: int,
        image_size: tuple[int, int] | list[int],
        patch_size: int,
    ) -> None:
        """Create a patch-to-image reshape node."""

        super().__init__(name=name)
        self.type = "reshape_patches_to_image"
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        if len(image_size) != 2:
            raise ValueError(f"image_size must contain height and width, got {image_size!r}")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        image_height, image_width = self.image_size
        if image_height % self.patch_size != 0 or image_width % self.patch_size != 0:
            raise ValueError(f"image_size {self.image_size} must be divisible by patch_size {self.patch_size}")
        self.patches_high = image_height // self.patch_size
        self.patches_wide = image_width // self.patch_size
        self.num_patches = self.patches_high * self.patches_wide
        self.patch_dim = self.in_channels * self.patch_size * self.patch_size

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted reshape configuration."""

        return {
            "in_channels": self.in_channels,
            "patch_size": self.patch_size,
            "image_size": list(self.image_size),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> ReshapePatchesToImageNode:
        """Create a reshape node from persisted configuration."""

        for key in ("in_channels", "patch_size", "image_size"):
            if key not in payload:
                raise ValueError(f"ReshapePatchesToImageNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            in_channels=int(payload["in_channels"]),
            patch_size=int(payload["patch_size"]),
            image_size=payload["image_size"],
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer CHW image schema from `(num_patches, patch_dim)`."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[0] != self.num_patches or schema[1] != self.patch_dim:
            raise ValueError(
                f"ReshapePatchesToImageNode {self.name!r} expected "
                f"[{self.num_patches}, {self.patch_dim}], got {schema}"
            )
        output_schema = [self.in_channels, self.image_size[0], self.image_size[1]]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(output_schema)
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Fold patch predictions into a `(batch, C, H, W)` image."""

        if x.ndim != 3:
            raise ValueError(
                f"ReshapePatchesToImageNode {self.name!r} expected "
                f"(batch, num_patches, patch_dim), got {tuple(x.shape)}"
            )
        batch_size = x.shape[0]
        # (B, Ph, Pw, C, ph, pw)
        patches = x.reshape(
            batch_size,
            self.patches_high,
            self.patches_wide,
            self.in_channels,
            self.patch_size,
            self.patch_size,
        )
        # -> (B, C, Ph, ph, Pw, pw) -> (B, C, H, W)
        image = patches.permute(0, 3, 1, 4, 2, 5).reshape(
            batch_size,
            self.in_channels,
            self.image_size[0],
            self.image_size[1],
        )
        return (image,)


__all__ = ["LayerNormNode", "PatchEmbeddingNode", "RMSNormNode", "ReshapePatchesToImageNode"]
