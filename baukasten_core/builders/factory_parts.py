from __future__ import annotations

from baukasten_core.builders.language_inputs import build_text_input_nodes
from baukasten_core.builders.transformer_parts import (
    build_causal_encoder_nodes,
    build_shared_encoder_nodes,
)
from baukasten_core.builders.vision_inputs import build_vision_input_nodes
from baukasten_core.node_types import InputNode, Node


def build_text_input_group(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    seq_len: int | None = None,
    dropout_p: float = 0.0,
    padding_idx: int = 0,
    prefix: str = "text_",
) -> dict[str, Node]:
    """Build raw token `InputNode`s plus embedding/positional-encoding nodes.

    Returns ``input_ids``, ``pad_mask``, ``causal_mask`` inputs sized to ``seq_len``
    (defaulting to ``max_seq_len``) together with the ``{prefix}embed`` and
    ``{prefix}pos`` nodes produced by :func:`build_text_input_nodes`.
    """

    effective_len = int(seq_len if seq_len is not None else max_seq_len)
    nodes: dict[str, Node] = {
        "input_ids": InputNode(name="input_ids", schema=[effective_len]),
        "pad_mask": InputNode(name="pad_mask", schema=[effective_len]),
        "causal_mask": InputNode(name="causal_mask", schema=[effective_len]),
    }
    nodes.update(
        build_text_input_nodes(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout_p=dropout_p,
            padding_idx=padding_idx,
            prefix=prefix,
        )
    )
    return nodes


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


def build_causal_body(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: str = "gelu",
    prefix: str = "text_",
) -> list[Node]:
    """Build an ordered list of causal-encoder body nodes with trailing norm."""

    return list(
        build_causal_encoder_nodes(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_encoder_layers=num_encoder_layers,
            attention_dropout_p=attention_dropout_p,
            ffn_dropout_p=ffn_dropout_p,
            activation=activation,
            prefix=prefix,
        ).values()
    )


def build_encoder_body(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: str = "gelu",
    prefix: str = "image_",
) -> list[Node]:
    """Build an ordered list of non-causal encoder body nodes with trailing norm."""

    return list(
        build_shared_encoder_nodes(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_encoder_layers=num_encoder_layers,
            attention_dropout_p=attention_dropout_p,
            ffn_dropout_p=ffn_dropout_p,
            activation=activation,
            prefix=prefix,
        ).values()
    )


__all__ = [
    "build_causal_body",
    "build_encoder_body",
    "build_text_input_group",
    "build_vision_input_group",
]
