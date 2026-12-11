from __future__ import annotations


# Node files are v2 since NEUBAU 0.2.0: a node may save options that 0.1.0 does not know, such as
# norm_first, so 0.1.0 must refuse them rather than load a model that computes something else.
# v1 files, written by 0.1.0, hold none of those options and still load.
NODE_PART_FORMAT = "neubau.node.v2"
READABLE_NODE_PART_FORMATS = ("neubau.node.v1", NODE_PART_FORMAT)
NETWORK_PART_FORMAT = "neubau.network.v1"
CHECKPOINT_PART_FORMAT = "neubau.checkpoint.v1"
NODE_WEIGHTS_BACKEND_FORMAT = "torch.state_dict.v1"
NODE_STATE_PAYLOAD_FORMAT = "neubau.node_state_payload.v1"
NETWORK_STATE_PAYLOAD_FORMAT = "neubau.network_state_payload.v1"
CHECKPOINT_STATE_PAYLOAD_FORMAT = "neubau.checkpoint_state_payload.v2"
WILDCARD_DIM = -1
