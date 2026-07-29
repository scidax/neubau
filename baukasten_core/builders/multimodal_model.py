from __future__ import annotations

from typing import Any

from baukasten_core.network import Network
from baukasten_core.node_types import CausalEncoderLayer, EncoderLayer, LayerNormNode, Node


def _require_keys(mapping: dict[str, Any], required: tuple[str, ...], *, label: str) -> None:
    """Raise `ValueError` if any required key is missing from a node mapping."""

    for key in required:
        if key not in mapping:
            raise ValueError(f"{label} is missing required node {key!r}")


def _link_encoder_body(
    network: Network,
    *,
    previous_name: str,
    body_nodes: list[Node],
    pad_mask_name: str,
) -> str:
    """Wire a non-causal encoder body and return its terminal node name."""

    for node in body_nodes:
        if isinstance(node, EncoderLayer):
            network.link(source=previous_name, target=node.name, input_index=0)
            network.link(source=pad_mask_name, target=node.name, input_index=1)
            previous_name = node.name
        elif isinstance(node, LayerNormNode):
            network.link(source=previous_name, target=node.name)
            previous_name = node.name
        else:
            network.link(source=previous_name, target=node.name)
            previous_name = node.name
    return previous_name


def _link_causal_encoder_body(
    network: Network,
    *,
    previous_name: str,
    body_nodes: list[Node],
    pad_mask_name: str,
    causal_mask_name: str,
) -> str:
    """Wire a causal encoder body and return its terminal node name."""

    for node in body_nodes:
        if isinstance(node, CausalEncoderLayer):
            network.link(source=previous_name, target=node.name, input_index=0)
            network.link(source=pad_mask_name, target=node.name, input_index=1)
            network.link(source=causal_mask_name, target=node.name, input_index=2)
            previous_name = node.name
        elif isinstance(node, LayerNormNode):
            network.link(source=previous_name, target=node.name)
            previous_name = node.name
        else:
            network.link(source=previous_name, target=node.name)
            previous_name = node.name
    return previous_name


def build_image_text_contrastive_network(
    *,
    network_name: str = "image_text_contrastive",
    text_input_nodes: dict[str, Node],
    text_body_nodes: list[Node],
    vision_input_nodes: dict[str, Node],
    vision_body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
) -> Network:
    """Assemble a dual-encoder image-text contrastive network from node groups.

    The model emits image and text projections; CLIP-style dot-product logits are
    computed by the training criterion/evaluation code from those projections.
    """

    # Validate inputs
    _require_keys(
        text_input_nodes,
        ("input_ids", "text_pad_mask", "text_causal_mask", "text_embed", "text_pos"),
        label="text_input_nodes",
    )
    _require_keys(
        vision_input_nodes,
        ("image", "image_pad_mask", "vision_patch_embed", "vision_pos_enc"),
        label="vision_input_nodes",
    )
    _require_keys(
        output_head_nodes,
        (
            "image_pool",
            "text_pool",
            "image_proj",
            "text_proj",
            "image_embedding",
            "text_embedding",
        ),
        label="output_head_nodes",
    )

    # Assemble nodes
    nodes: dict[str, Node] = {}
    nodes.update(text_input_nodes)
    nodes.update(vision_input_nodes)
    nodes.update({node.name: node for node in text_body_nodes})
    nodes.update({node.name: node for node in vision_body_nodes})
    nodes.update(output_head_nodes)

    # Wire the graph
    network = Network(name=network_name, nodes=nodes)

    network.link(source="image", target="vision_patch_embed")
    network.link(source="vision_patch_embed", target="vision_pos_enc")
    vision_terminal = _link_encoder_body(
        network,
        previous_name="vision_pos_enc",
        body_nodes=vision_body_nodes,
        pad_mask_name="image_pad_mask",
    )
    network.link(source=vision_terminal, target="image_pool", input_index=0)
    network.link(source="image_pad_mask", target="image_pool", input_index=1)
    network.link(source="image_pool", target="image_proj")
    network.link(source="image_proj", target="image_embedding")

    network.link(source="input_ids", target="text_embed")
    network.link(source="text_embed", target="text_pos")
    text_terminal = _link_causal_encoder_body(
        network,
        previous_name="text_pos",
        body_nodes=text_body_nodes,
        pad_mask_name="text_pad_mask",
        causal_mask_name="text_causal_mask",
    )
    network.link(source=text_terminal, target="text_pool", input_index=0)
    network.link(source="text_pad_mask", target="text_pool", input_index=1)
    network.link(source="text_pool", target="text_proj")
    network.link(source="text_proj", target="text_embedding")
    return network


__all__ = ["build_image_text_contrastive_network"]
