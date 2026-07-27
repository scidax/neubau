from __future__ import annotations

from baukasten_core.network import Network
from baukasten_core.node_types import EncoderLayer, InputNode, LayerNormNode, Node


def build_rl_policy_network(
    *,
    network_name: str = "rl_policy",
    input_nodes: dict[str, Node],
    body_nodes: list[Node],
    output_head_nodes: dict[str, Node],
    child_nodes: list[Node] | None = None,
    pad_mask_name: str | None = None,
) -> Network:
    """Assemble a policy network with an optional encoder body.

    Non-``states`` `InputNode`s (for example a padding mask) are treated as
    auxiliary graph inputs rather than chain steps. When body nodes are encoder
    layers they receive ``pad_mask_name`` on their mask input port.
    """

    child_nodes = child_nodes or []
    nodes = {
        **input_nodes,
        **{node.name: node for node in body_nodes},
        **{node.name: node for node in child_nodes},
        **output_head_nodes,
    }
    network = Network(name=network_name, nodes=nodes)

    # Chain non-input preprocessing nodes, then the body, then the output heads.
    preprocessing = [node for key, node in input_nodes.items() if key != "states" and not isinstance(node, InputNode)]
    previous = "states"
    for node in preprocessing:
        network.link(previous, node.name)
        previous = node.name
    for node in body_nodes:
        if isinstance(node, EncoderLayer):
            network.link(previous, node.name, input_index=0)
            if pad_mask_name is not None:
                network.link(pad_mask_name, node.name, input_index=1)
        elif isinstance(node, LayerNormNode):
            network.link(previous, node.name)
        else:
            network.link(previous, node.name)
        previous = node.name
    for node in output_head_nodes.values():
        network.link(previous, node.name)
        previous = node.name
    return network
