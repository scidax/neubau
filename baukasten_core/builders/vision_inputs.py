from __future__ import annotations

import math

from baukasten_core.node_types import InputNode, Node, PatchEmbeddingNode, PositionalEncodingNode


def _validate_vision_input_config(
    *,
    in_channels: int,
    image_size: tuple[int, int],
    patch_size: int,
    d_model: int,
    dropout_p: float,
) -> tuple[int, int, int]:
    """Validate vision dimensions and return height, width, and patch count."""

    if len(image_size) != 2:
        raise ValueError(f"image_size must contain height and width, got {image_size!r}")
    image_height, image_width = (int(image_size[0]), int(image_size[1]))
    normalized_patch_size = int(patch_size)
    if image_height <= 0 or image_width <= 0:
        raise ValueError(
            f"image_size dimensions must be > 0, got {(image_height, image_width)}"
        )
    if normalized_patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size!r}")
    if image_height % normalized_patch_size or image_width % normalized_patch_size:
        raise ValueError(
            "image_size dimensions must be divisible by patch_size; "
            f"got image_size={(image_height, image_width)}, patch_size={normalized_patch_size}"
        )
    if int(in_channels) <= 0:
        raise ValueError(f"in_channels must be > 0, got {in_channels!r}")
    if int(d_model) <= 0:
        raise ValueError(f"d_model must be > 0, got {d_model!r}")
    if not math.isfinite(float(dropout_p)) or not 0.0 <= float(dropout_p) <= 1.0:
        raise ValueError(f"dropout_p must be finite and in [0.0, 1.0], got {dropout_p!r}")
    patch_count = (image_height // normalized_patch_size) * (
        image_width // normalized_patch_size
    )
    return image_height, image_width, patch_count


def build_vision_input_nodes(
    *,
    in_channels: int,
    image_size: tuple[int, int],
    patch_size: int,
    d_model: int,
    dropout_p: float = 0.0,
) -> dict[str, Node]:
    """Build patch embedding and positional encoding nodes for images."""

    _, _, patch_count = _validate_vision_input_config(
        in_channels=in_channels,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model,
        dropout_p=dropout_p,
    )
    return {
        "vision_patch_embed": PatchEmbeddingNode(
            name="vision_patch_embed",
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            d_model=d_model,
        ),
        "vision_pos_enc": PositionalEncodingNode(
            name="vision_pos_enc",
            d_model=d_model,
            max_len=patch_count,
            dropout_p=dropout_p,
        ),
    }


def build_vision_input_group(
    *,
    in_channels: int,
    image_size: tuple[int, int],
    patch_size: int,
    d_model: int,
    dropout_p: float = 0.0,
) -> dict[str, Node]:
    """Build the raw image/pad-mask `InputNode`s plus patch/positional nodes."""

    image_height, image_width, patch_count = _validate_vision_input_config(
        in_channels=in_channels,
        image_size=image_size,
        patch_size=patch_size,
        d_model=d_model,
        dropout_p=dropout_p,
    )
    nodes: dict[str, Node] = {
        "image": InputNode(
            name="image",
            schema=[int(in_channels), int(image_height), int(image_width)],
        ),
        "pad_mask": InputNode(name="pad_mask", schema=[patch_count]),
    }
    nodes.update(
        build_vision_input_nodes(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            d_model=d_model,
            dropout_p=dropout_p,
        )
    )
    return nodes
