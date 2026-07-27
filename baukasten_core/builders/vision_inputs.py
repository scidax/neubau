from __future__ import annotations

from baukasten_core.node_types import InputNode, Node, PatchEmbeddingNode, PositionalEncodingNode


def build_vision_input_nodes(
    *,
    in_channels: int,
    image_size: tuple[int, int],
    patch_size: int,
    d_model: int,
    dropout_p: float = 0.0,
) -> dict[str, Node]:
    """Build patch embedding and positional encoding nodes for images."""

    patch_count = (int(image_size[0]) // int(patch_size)) * (int(image_size[1]) // int(patch_size))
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

    image_height, image_width = image_size
    patch_count = (image_height // int(patch_size)) * (image_width // int(patch_size))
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
