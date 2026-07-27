from __future__ import annotations

from torch import Tensor

from baukasten_core.callables import register_callable
from baukasten_core.network import Network
from baukasten_core.node_types import EncoderLayer, LayerNormNode, Node

def mean_pool_tokens(x: Tensor) -> tuple[Tensor, ...]:
    """Mean-pool sequence embeddings across token dimension."""

    return (x.mean(dim=1),)


register_callable("baukasten_core.builders.vision_model.mean_pool_tokens.v1", mean_pool_tokens)


def _link_encoder_body(network: Network, *, previous: str, body_nodes: list[Node], mask_name: str) -> str:
    """Wire encoder/layernorm body nodes."""

    for node in body_nodes:
        if isinstance(node, EncoderLayer):
            network.link(previous, node.name, input_index=0)
            network.link(mask_name, node.name, input_index=1)
        elif isinstance(node, LayerNormNode):
            network.link(previous, node.name)
        else:
            network.link(previous, node.name)
        previous = node.name
    return previous


def build_image_classification_network(
    *,
    network_name: str = "image_cls",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
    child_nodes: list[Node] | None = None,
) -> Network:
    """Assemble a ViT-style image classification network."""

    child_nodes = child_nodes or []
    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **{node.name: node for node in child_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)
    network.link("image", "vision_patch_embed")
    network.link("vision_patch_embed", "vision_pos_enc")
    previous = _link_encoder_body(network, previous="vision_pos_enc", body_nodes=body_nodes, mask_name="pad_mask")
    network.link(previous, "mean_pool")
    network.link("mean_pool", "cls_head")
    network.link("cls_head", "output")
    return network


def build_image_reconstruction_network(
    *,
    network_name: str = "image_recon",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
    child_nodes: list[Node] | None = None,
) -> Network:
    """Assemble a ViT-style image reconstruction autoencoder with a pooled embedding.

    Emits a per-patch ``reconstruction`` image and a pooled ``image_embedding`` from
    the shared encoder body. ``output_head_nodes`` must provide ``decoder_head``,
    ``reshape_to_image``, ``reconstruction``, ``image_pool``, ``image_proj`` and
    ``image_embedding`` nodes.
    """

    child_nodes = child_nodes or []
    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **{node.name: node for node in child_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)
    network.link("image", "vision_patch_embed")
    network.link("vision_patch_embed", "vision_pos_enc")
    previous = _link_encoder_body(network, previous="vision_pos_enc", body_nodes=body_nodes, mask_name="pad_mask")
    # Reconstruction head: per-token decode then fold patches back to an image.
    network.link(previous, "decoder_head")
    network.link("decoder_head", "reshape_to_image")
    network.link("reshape_to_image", "reconstruction")
    # Embedding head: pool tokens then project.
    network.link(previous, "image_pool")
    network.link("image_pool", "image_proj")
    network.link("image_proj", "image_embedding")
    return network
