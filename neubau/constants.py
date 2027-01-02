from __future__ import annotations


# Node files are v2 since neubau 0.2.0: a node may save options that 0.1.0 does not know, such as
# norm_first, so 0.1.0 must refuse them rather than load a model that computes something else.
# v1 files, written by 0.1.0, hold none of those options and still load.
NODE_PART_FORMAT = "neubau.node.v2"
# A node that requires something 0.2.0 does not have, such as rotary positions or 8-bit weights,
# is saved as v3 with a list of what it requires (neubau.persistence.requirements). 0.2.0 refuses
# v3, and later versions refuse a v3 file that requires something they do not know. Every other
# node is still saved as v2, which 0.2.0 loads.
NODE_PART_FORMAT_WITH_REQUIREMENTS = "neubau.node.v3"
READABLE_NODE_PART_FORMATS = ("neubau.node.v1", NODE_PART_FORMAT, NODE_PART_FORMAT_WITH_REQUIREMENTS)
# Network files are v2 since neubau 0.2.0: a network may save run settings, which 0.1.0 would
# ignore. v1 files, written by 0.1.0, hold none and still load.
NETWORK_PART_FORMAT = "neubau.network.v2"
# A network with experts placed on devices of their own saves the placement and is v3, which
# neubau 0.2.0 refuses: it would not take the placement into the network's state ID. Every other
# network is still saved as v2.
NETWORK_PART_FORMAT_WITH_PLACEMENT = "neubau.network.v3"
READABLE_NETWORK_PART_FORMATS = ("neubau.network.v1", NETWORK_PART_FORMAT, NETWORK_PART_FORMAT_WITH_PLACEMENT)
CHECKPOINT_PART_FORMAT = "neubau.checkpoint.v1"
# A node's weights are a PyTorch state dict in both formats. v2 records a digest of the tensors'
# contents, and keeps the file under that digest in the weights store of the persistence root,
# where every node state with these weights refers to it (see `neubau.persistence.backend.weights_file`).
# v1, written up to 0.3.0, records a digest of each tensor as `torch.save` serialises
# it, which holds an identifier that depends on the build of PyTorch: such a file is checked only
# by a build that serialises as the one that wrote it (see `serialized_state_dict_digest`). It
# lies in its state's directory as `weights.pt`, as a v2 file of a development version may.
NODE_WEIGHTS_BACKEND_FORMAT = "torch.state_dict.v2"
SERIALIZED_DIGEST_WEIGHTS_FORMAT = "torch.state_dict.v1"
READABLE_NODE_WEIGHTS_BACKEND_FORMATS = (SERIALIZED_DIGEST_WEIGHTS_FORMAT, NODE_WEIGHTS_BACKEND_FORMAT)
NODE_STATE_PAYLOAD_FORMAT = "neubau.node_state_payload.v1"
NETWORK_STATE_PAYLOAD_FORMAT = "neubau.network_state_payload.v1"
CHECKPOINT_STATE_PAYLOAD_FORMAT = "neubau.checkpoint_state_payload.v2"
WILDCARD_DIM = -1
