# Share parts between networks
How to use one part in several networks, train them together and save the part only once.

- [One node, two networks](#one-node-two-networks)
- [Train them](#train-them)
- [Save them](#save-them)
- [A second network over all nodes](#a-second-network-over-all-nodes)
- [Copy instead of share](#copy-instead-of-share)

## One node, two networks
Sharing in neubau has one rule: **the same node object is the same part.** Put it into as many networks as you like:
```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode

encoder = FullyConnectedNode(name="encoder", in_features=8, out_features=16)


def with_head(name: str, num_outputs: int) -> Network:
    network = Network(
        name=name,
        nodes={
            "x": InputNode(name="x", schema=[8]),
            "encoder": encoder,
            "head": FullyConnectedNode(name="head", in_features=16, out_features=num_outputs),
            "y": OutputNode(name="y"),
        },
    )
    network.link("x", "encoder")
    network.link("encoder", "head")
    network.link("head", "y")
    return network


policy, critic = with_head("policy", 4), with_head("critic", 1)
print(policy.nodes["encoder"] is critic.nodes["encoder"])
```
```text
True
```
Most shared nodes have to see the same input shapes in every network. If they don't, the second network raises a
`ValueError`. Encoder layers take sequences of any length. For the other nodes, if the lengths differ, use `WILDCARD_DIM` in the schema of the input (see
[schemas](build_a_network.md#schemas)).

![Two networks, classifier and regressor, use one shared encoder node; save_checkpoint stores it once.](../../shared-node.svg)

## Train them
An optimiser step through one network changes the encoder of both. If one optimiser trains several networks, collect the
parameters so that a shared one appears once:
```python
from neubau.utils import collect_unique_parameters

optimizer = torch.optim.AdamW(collect_unique_parameters([policy, critic]), lr=1e-3)
x = torch.randn(32, 8)
loss = policy(x=x)["y"].square().mean() + critic(x=x)["y"].square().mean()
loss.backward()  # the encoder gets the gradients of both
optimizer.step()
```

## Save them
A checkpoint stores the encoder once. Loading brings back the sharing:
```python
from neubau import load_checkpoint, save_checkpoint
from neubau.visualization import list_saved_nodes

checkpoint_id = save_checkpoint(name="agent", networks={"policy": policy, "critic": critic})
print(len(policy.nodes) + len(critic.nodes), "nodes in two networks,", len(list_saved_nodes()), "saved")

loaded = load_checkpoint(checkpoint_id).networks
print(loaded["policy"].nodes["encoder"] is loaded["critic"].nodes["encoder"])
```
```text
8 nodes in two networks, 7 saved
True
```

## A second network over all nodes
To try a change without touching the first network, make a second one over the same nodes:
```python
second = Network("second", nodes=policy.nodes, connections=policy.connections)
```
Nodes that you add to or replace in `second` don't appear in `policy`, while everything else stays shared. This is how a
large model gets [several extensions](../advanced/extend_a_model.md) without a second copy of it.

## Copy instead of share
`node.clone()` returns a copy with weights of its own, and `deepcopy_network(network)` from `neubau.utils` copies a whole
network:
```python
from neubau.utils import deepcopy_network

independent = deepcopy_network(policy)
print(independent.nodes["encoder"] is policy.nodes["encoder"])
```
```text
False
```
