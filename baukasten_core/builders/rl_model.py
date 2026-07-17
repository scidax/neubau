from __future__ import annotations

from baukasten_core.network import Network
from baukasten_core.node_types import Node


def build_rl_policy_network(
    *,
    network_name: str = "rl_policy",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
    child_nodes: list[Node] | None = None,
) -> Network:
    """Assemble a simple linear-chain policy network."""

    child_nodes = child_nodes or []
    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **{node.name: node for node in child_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)
    previous = "states"
    chain = [node for key, node in input_nodes.items() if key != "states"] + list(body_nodes) + list(output_head_nodes.values())
    for node in chain:
        network.link(previous, node.name)
        previous = node.name
    return network
