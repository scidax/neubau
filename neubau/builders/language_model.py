from __future__ import annotations

from neubau.network import Network
from neubau.node_types import Node

# Node types that consume (hidden_states, pad_mask, causal_mask) inputs.
_CAUSAL_MASKED_TYPES = {
    "causal_encoder_layer",
    "sparse_topk_causal_encoder_population_layer",
}


def _link_lm_body(network: Network, body_nodes: list[Node]) -> str:
    """Wire the shared LM body chain and return the terminal node name.

    A ``documents`` input, if the network has one, goes to the positional encoding's second
    port and each causal layer's fourth, and a ``continuations`` input to the ports after them.
    """

    documents = "documents" in network.nodes
    continuations = "continuations" in network.nodes
    if continuations and not documents:
        raise ValueError("a continuations input needs a documents input, whose port comes before its own")
    if documents:
        network.link("documents", "text_pos", input_index=1)
    if continuations:
        network.link("continuations", "text_pos", input_index=2)
    previous = "text_pos"
    for node in body_nodes:
        if getattr(node, "type", None) in _CAUSAL_MASKED_TYPES:
            network.link(previous, node.name, input_index=0)
            network.link("pad_mask", node.name, input_index=1)
            network.link("causal_mask", node.name, input_index=2)
            if documents:
                network.link("documents", node.name, input_index=3)
            if continuations:
                network.link("continuations", node.name, input_index=4)
        else:
            network.link(previous, node.name)
        previous = node.name
    return previous


def build_lm_network(
    *,
    network_name: str = "lm",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
) -> Network:
    """Assemble a causal LM graph from node groups.

    With a ``documents`` input among ``input_nodes`` (see
    :func:`~neubau.builders.build_text_input_group`), rows may pack several documents, and with
    a ``continuations`` input a document may hold several continuations of the tokens they share.
    """

    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)
    network.link("input_ids", "text_embed")
    network.link("text_embed", "text_pos")
    previous = _link_lm_body(network, body_nodes)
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

    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)
    network.link("input_ids", "text_embed")
    network.link("text_embed", "text_pos")
    previous = _link_lm_body(network, body_nodes)
    head_names = [name for name in output_head_nodes if name.startswith("mtp_head_")]
    for head_name in sorted(head_names):
        suffix = head_name.rsplit("_", 1)[-1]
        output_name = f"multi_token_logits_{suffix}"
        network.link(previous, head_name)
        network.link(head_name, output_name)
    return network
