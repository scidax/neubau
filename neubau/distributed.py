from __future__ import annotations

from collections.abc import Sequence

import torch

from neubau.network import Network
from neubau.node_types import SparseTopKMoELayerNode
from neubau.utils import walk_child_nodes


def spread_experts(network: Network, devices: Sequence[torch.device | str]) -> None:
    """Spread the experts of every sparse mixture of ``network`` evenly over ``devices``, in order.

    Expert ``i`` of a mixture of ``n`` experts goes to ``devices[i * len(devices) // n]``, so each
    device holds a contiguous share of each mixture (see
    :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`). The mixtures may be child
    nodes, such as those of encoder layers, and nodes of composite nodes. The rest of the network
    stays on its device, which its inputs must be on.
    """

    if isinstance(devices, (str, torch.device)) or not devices:
        raise ValueError(f"devices must be a non-empty sequence of devices, got {devices!r}")
    mixtures = {
        id(visit.node): visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    }
    for mixture in mixtures.values():
        num_experts = len(mixture.expert_nodes)
        mixture.place_experts([devices[index * len(devices) // num_experts] for index in range(num_experts)])


__all__ = ["spread_experts"]
