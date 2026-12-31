# Node settings
What you can set for one node and leave as it is for the rest: whether it trains, its learning rate, how it computes,
what it counts and the notes it carries. Every part of a neubau network is a node with a name, so each of these takes
one line.

- [What a node can be set to](#what-a-node-can-be-set-to)
- [Find the node](#find-the-node)
- [Freeze a node](#freeze-a-node)
- [A learning rate per node](#a-learning-rate-per-node)
- [How a node computes](#how-a-node-computes)
- [Statistics and training records](#statistics-and-training-records)
- [Notes on a node](#notes-on-a-node)
- [More that works per node](#more-that-works-per-node)

## What a node can be set to
| Setting | How | Kept when saved |
|---|---|---|
| [Trains or is frozen](#freeze-a-node) | `node.model.requires_grad_(False)` | With the node |
| [Learning rate, weight decay](#a-learning-rate-per-node) | A parameter group of the optimiser per node | With the state of the optimiser |
| [How it computes](#how-a-node-computes): memory, kernels, dispatch | `network.set_run_settings(nodes=[key], ...)` | With the network |
| [Statistics](#statistics-and-training-records) | `node.statistics_enabled = True` | The counts, with the node. Counting is off again after loading |
| [What it was trained on](#statistics-and-training-records) | `node.record_training(...)` | With the node |
| [Notes](#notes-on-a-node) | `node.metadata[...] = ...` | With the node |
| What it computes: sizes, attention, norms, dropout | The arguments it's built with | With the node |

The last row is the node itself and not a setting: [Transformer layer options](transformer_layer_options.md) explains
those arguments.

## Find the node
A network keeps its nodes under their keys:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import collect_unique_trainable_nodes, make_causal_mask

spec = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16)
lm = build_default_lm(spec)
print(list(lm.nodes))
```
```text
['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_1', 'text_encoder_ln', 'lm_head', 'logits']
```
```python
first, second = lm.nodes["text_encoder_0"], lm.nodes["text_encoder_1"]
print([node.name for node in collect_unique_trainable_nodes([lm])])
```
```text
['text_embed', 'text_encoder_0', 'text_encoder_1', 'text_encoder_ln']
```
`collect_unique_trainable_nodes` lists the nodes that own weights, each once. It also finds the nodes inside others, such
as the experts of a [mixture](mixtures_of_experts.md), and takes several networks that
[share nodes](../getting_started/shared_nodes.md). `lm_head` isn't in the list, as it uses the weights of the embedding.

## Freeze a node
A node keeps its PyTorch module in `node.model`. Switch off its gradients, and it no longer trains:
```python
first.model.requires_grad_(False)
trained = sum(weight.numel() for weight in lm.parameters() if weight.requires_grad)
print(trained, "of", sum(weight.numel() for weight in lm.parameters()), "weights train")
```
```text
11808 of 20352 weights train
```
- **It stays frozen** when the node or the network is saved and loaded
- **A shared node is frozen in every network** that holds it, as it is one object
- **To freeze everything,** use `freeze_network(network)` from `neubau.utils`, which also switches to evaluation
- **To train again,** call `requires_grad_(True)` and build the optimiser again

## A learning rate per node
PyTorch's optimisers take groups of weights with their own options. Make one group per node:
```python
rates = {"text_embed": 1e-4}  # every other node trains with 1e-3

groups = []
for node in collect_unique_trainable_nodes([lm]):
    weights = [weight for weight in node.model.parameters() if weight.requires_grad]
    if weights:
        groups.append({"params": weights, "lr": rates.get(node.name, 1e-3)})
optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
print([(group["lr"], sum(weight.numel() for weight in group["params"])) for group in optimizer.param_groups])
```
```text
[(0.0001, 3200), (0.001, 8544), (0.001, 64)]
```
A group takes every option of the optimiser, so a node can also have its own `weight_decay` or `betas`. The frozen layer
has no group. `save_optimizer_state` keeps the settings of each group, see [stop and go on](../getting_started/train.md#stop-and-go-on).

## How a node computes
Run settings change how fast a node computes and how much memory it needs, not its results. Set them for the whole
network, for single nodes, or both:
```python
lm.set_run_settings(activation_checkpointing=True)  # all layers
lm.set_run_settings(nodes=["text_encoder_1"], activation_checkpointing=False)  # but not this one
print(first.activation_checkpointing, second.activation_checkpointing)
```
```text
True False
```
- **Later calls win.** A call without `nodes` replaces what was set for single nodes before
- **They belong to the network.** Two networks that share a layer can run it with different settings
- **The list of settings** is in the reference of the [run settings](../reference/run_settings.md), and
  [optimisation and speed](performance.md) says when to use which

## Statistics and training records
Let one node count while it trains, and record what it trained on:
```python
second.statistics_enabled = True
lm.train()

input_ids = torch.randint(0, 100, (4, 16))
pad_mask = torch.zeros(4, 16, dtype=torch.bool)
logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(16))["logits"]
print(list(lm.statistics()), list(second.statistics()))
```
```text
['text_encoder_1'] ['tokens', 'attention_entropy', 'attention_rms', 'feed_forward_rms', 'unit_activity']
```
```python
second.record_training(input_ids.numel(), sources="my_corpus", tasks="next_token")
print(second.history.training)
```
```text
(TrainingRecord(sources=('my_corpus',), tasks=('next_token',), tokens=64, steps=1),)
```
`lm.enable_statistics()` and `lm.record_training(...)` do the same for all nodes that train.
[Training history and statistics](training_history.md) explains the numbers and how to read them from saved nodes.

## Notes on a node
`node.metadata` is a dict for anything that fits into JSON. It's saved with the node and comes back with it:
```python
from neubau import load_node

second.metadata["dataset"] = "my_corpus"
state_id = second.save()
print(load_node(state_id).metadata)
```
```text
{'dataset': 'my_corpus'}
```
Changed metadata gives the node a new state, like changed weights. `node.description` holds a text for
`node.architecture()` and isn't saved.

## More that works per node
Many functions take the keys of the nodes they should change:

| I want to ... | Use | Guide |
|---|---|---|
| Store only some nodes in fewer bits | `quantize(network, nodes=...)` | [Quantisation](quantisation.md) |
| Give only some layers adapters | `add_lora_adapters(network, layers=...)` | [Low-rank adapters](low_rank_adapters.md) |
| Put experts on devices of their own | `mixture.place_experts(...)` | [Several devices](several_devices.md#experts-on-devices-of-their-own) |
| Widen, prune or split one node | The transformations, which name their node | [Transform and grow networks](transform_and_grow.md) |
| Swap a node for another | `replace_node(network, key, node)` | [Build a network](../getting_started/build_a_network.md#change-a-network) |
| Save or load one node alone | `node.save()`, `load_node(state_id)` | [Save and load](../getting_started/save_and_load.md) |
