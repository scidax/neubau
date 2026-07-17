from __future__ import annotations

from baukasten_core.network import Network
from baukasten_core.node_types import Node


def build_lm_network(
    *,
    network_name: str = "lm",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
) -> Network:
    """Assemble a causal LM graph from node groups."""

    nodes = {**input_nodes, **{node.name: node for node in body_nodes}, **output_head_nodes}
    network = Network(name=network_name, nodes=nodes)
    network.link("input_ids", "text_embed")
    network.link("text_embed", "text_pos")
    previous = "text_pos"
    for node in body_nodes:
        if getattr(node, "type", None) == "causal_encoder_layer":
            network.link(previous, node.name, input_index=0)
            network.link("pad_mask", node.name, input_index=1)
            network.link("causal_mask", node.name, input_index=2)
        else:
            network.link(previous, node.name)
        previous = node.name
    network.link(previous, "lm_head")
    network.link("lm_head", "logits")
    return network


def build_multi_token_lm_network(
    *,
    network_name: str = "multi_token_lm",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
) -> Network:
    """Assemble an LM graph with multiple output heads."""

    nodes = {**input_nodes, **{node.name: node for node in body_nodes}, **output_head_nodes}
    network = Network(name=network_name, nodes=nodes)
    network.link("input_ids", "text_embed")
    network.link("text_embed", "text_pos")
    previous = "text_pos"
    for node in body_nodes:
        if getattr(node, "type", None) == "causal_encoder_layer":
            network.link(previous, node.name, input_index=0)
            network.link("pad_mask", node.name, input_index=1)
            network.link("causal_mask", node.name, input_index=2)
        else:
            network.link(previous, node.name)
        previous = node.name
    head_names = [name for name in output_head_nodes if name.startswith("mtp_head_")]
    for head_name in sorted(head_names):
        suffix = head_name.rsplit("_", 1)[-1]
        output_name = f"multi_token_logits_{suffix}"
        network.link(previous, head_name)
        network.link(head_name, output_name)
    return network
