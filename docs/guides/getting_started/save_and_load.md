# Save and load
How to save nodes, networks and checkpoints, what the files are, and how to go on with a training.

- [Which one do I need?](#which-one-do-i-need)
- [Networks](#networks)
- [Checkpoints](#checkpoints)
- [Single nodes](#single-nodes)
- [What's on the disk](#whats-on-the-disk)
- [What isn't saved](#what-isnt-saved)

## Which one do I need?
| I want to save ... | Use |
|---|---|
| One network | `network.save()` and `Network.load(network_id)` |
| Several networks, or the state of a training | `save_checkpoint(...)` and `load_checkpoint(checkpoint_id)` |
| A part to use elsewhere | `node.save()` and `Node.load(node_id)` |
| The optimiser | `save_optimizer_state(...)` and `load_optimizer_state(...)` |

Each save returns an ID, which is what you need to load it again.

**Only load files you trust.** neubau reads weights without running code from them, but a saved node names the Python
module of its class, and loading imports it.

## Networks
```python
from pathlib import Path

import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode

network = Network(
    name="regressor",
    nodes={
        "features": InputNode(name="features", schema=[4]),
        "linear": FullyConnectedNode(name="linear", in_features=4, out_features=1),
        "output": OutputNode(name="output"),
    },
)
network.link("features", "linear")
network.link("linear", "output")

parts_dir = Path("parts/regressor")
network_id = network.save(parts_dir=parts_dir)
restored = Network.load(network_id, parts_dir=parts_dir, map_location="cpu")

features = torch.randn(2, 4)
print(torch.equal(restored(features=features)["output"], network(features=features)["output"]))
```
```text
True
```
- Without `parts_dir` the files go to `.parts` in the working directory
- `map_location` chooses the device to load to, the CPU by default
- The graph is saved as well, so you don't need the code that built the network. Classes and functions of your own have to
  be importable, see [custom nodes](custom_nodes.md#save-it)

## Checkpoints
A checkpoint keeps several networks under names you choose, with a phase and any metadata that fits into JSON. Nodes that
the networks share are saved once and are shared again after loading:
```python
from neubau import load_checkpoint, save_checkpoint

checkpoint_id = save_checkpoint(
    name="run_1",
    networks={"regressor": network},
    parts_dir=parts_dir,
    phase="in_progress",
    metadata={"step": 100},
)
checkpoint = load_checkpoint(checkpoint_id, parts_dir=parts_dir)
print(checkpoint.phase, checkpoint.metadata, list(checkpoint.networks))
```
```text
in_progress {'step': 100} ['regressor']
```
To go on with a training you also need the state of the optimiser, see
[stop and go on](train.md#stop-and-go-on).

## Single nodes
Any part of a network can be saved alone and put into another one:
```python
linear_id = network.nodes["linear"].save(parts_dir=parts_dir)
linear = FullyConnectedNode.load(linear_id, parts_dir=parts_dir)
```
See what a folder holds:
```python
from neubau.visualization import list_saved_nodes, render_saved_nodes_table

print(render_saved_nodes_table(list_saved_nodes(parts_dir=parts_dir)))
```

## What's on the disk
```text
.parts/
  .nodes/<object_id>/states/<state_id>/
  .networks/<object_id>/states/<state_id>/
  .checkpoints/<object_id>/states/<state_id>/
  .weights/<digest>.pt
```
- **The object ID** stays the same for all saves of one object. It's the ID that `save` returns
- **The state ID** is a hash of the content. Saving something unchanged doesn't write it again
- **Networks and checkpoints only hold references** to the nodes they use. That's why a shared node takes space once
- **Weights are stored once**, under a hash of their values. A node that you freeze or copy refers to the weights that
  are there. `node_weights_file(object_id)` from `neubau.persistence` gives a node's file
- **Old states** are removed: a save keeps the current state, the two before it, and every state that a kept network or
  checkpoint needs. Change it with `keep_n_previous_states` in `save_node`, `save_network` and `save_checkpoint`

Move or copy the whole folder, not single files in it. [Persistence](../../architecture/core_concepts/persistence.md)
describes the format in detail.

## What isn't saved
- **The optimiser and the scheduler.** `save_optimizer_state` keeps the first in a folder of its own, the second belongs
  to your training script
- **The key-value cache** of a generation
- **Whether a network was compiled.** Compile it again after loading

**Next:** [published models](published_models.md) or [custom nodes](custom_nodes.md).
