# Inspect a network
See what a network is made of: its nodes with their sizes and shapes, the links between them, what several networks
share, and which nodes are saved on disk. Everything comes as text for the terminal and as data for your own tools.

- [A summary](#a-summary)
- [The graph](#the-graph)
- [Several networks](#several-networks)
- [As data](#as-data)
- [Saved nodes](#saved-nodes)

## A summary
```python
from neubau.factories import FactoryState, ModelFactorySpec, build_default_lm, build_default_multi_token_lm
from neubau.visualization import render_network_summary, summarize_network

spec = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16)
state = FactoryState()
lm = build_default_lm(spec, state)

print(render_network_summary(summarize_network(lm)))
```
```text
Network Architecture: lm
Nodes: 10
Parameters: 20,352 total, 20,352 trainable

Inputs:
  input_ids    [16]
  pad_mask     [16]
  causal_mask  [16, 16]

Outputs:
  logits  [16, 100]

Nodes:
  name            | type                  | parameters | trainable | input                      | output
  ----------------+-----------------------+------------+-----------+----------------------------+------------
  input_ids       | input_node            | 0          | False     | [[16]]                     | [[16]]
  pad_mask        | input_node            | 0          | False     | [[16]]                     | [[16]]
  causal_mask     | input_node            | 0          | False     | [[16, 16]]                 | [[16, 16]]
  text_embed      | embedding             | 3,200      | True      | [[16]]                     | [[16, 32]]
  text_pos        | positional_encoding   | 0          | False     | [[16, 32]]                 | [[16, 32]]
  text_encoder_0  | causal_encoder_layer  | 8,544      | True      | [[16, 32], [16], [16, 16]] | [[16, 32]]
  text_encoder_1  | causal_encoder_layer  | 8,544      | True      | [[16, 32], [16], [16, 16]] | [[16, 32]]
  text_encoder_ln | layer_norm            | 64         | True      | [[16, 32]]                 | [[16, 32]]
  lm_head         | tied_token_projection | 3,200      | False     | [[16, 32]]                 | [[16, 100]]
  logits          | output_node           | 0          | False     | [[16, 100]]                | [[16, 100]]

Execution order:
  0. causal_mask
  1. input_ids
  2. pad_mask
  3. text_embed
  4. text_pos
  5. text_encoder_0
  6. text_encoder_1
  7. text_encoder_ln
  8. lm_head
  9. logits
```
- **The inputs and outputs** are the names you call the network with and read the results by
- **The shapes** are those of one sample, without the batch dimension. A node with several inputs lists each
- **`lm_head` counts 3,200 parameters that don't train there,** as it uses the weights of the embedding. The total counts
  them once

## The graph
`render_graph_tree` draws the links, from each input to the outputs:
```python
from neubau.visualization import render_graph_tree

tree = render_graph_tree(lm.export_graph_repr())
print("\n".join(tree.splitlines()[:7]))
```
```text
Network graph (inputs -> outputs):

node: causal_mask (#0 causal_mask)
↓ edge: causal_mask.out0 -> text_encoder_0.in2
├─ node: text_encoder_0 (#5 text_encoder_0)
│  ↓ edge: text_encoder_0.out0 -> text_encoder_1.in0
│  └─ node: text_encoder_1 (#6 text_encoder_1)
```
`out0` and `in2` are the ports: the mask leaves its node at the first output and enters the layer at its third input.
A node that the tree has drawn before is marked `(ref)`.

## Several networks
`summarize_networks` returns a summary per network. Nodes that networks share are the same objects, so comparing them
shows what is shared:
```python
from neubau.visualization import summarize_networks

multi_token_lm = build_default_multi_token_lm(spec, state)
summaries = summarize_networks([lm, multi_token_lm])
print({name: summary["total_parameters"] for name, summary in summaries.items()})
print([key for key in lm.nodes if multi_token_lm.nodes.get(key) is lm.nodes[key]])
```
```text
{'lm': 20352, 'multi_token_lm': 20904}
['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_1', 'text_encoder_ln']
```
[Shared nodes](../getting_started/shared_nodes.md) explains how sharing works.

## As data
A summary is a dict, and so is the graph. Use them in your own tables, plots and checks:
```python
from neubau.visualization import network_to_dict

summary = summarize_network(lm)
print(summary["nodes"][3]["name"], summary["nodes"][3]["module_architecture"])
print(network_to_dict(lm)["edges"][0])
```
```text
text_embed Embedding(100, 32)
{'source': 'causal_mask', 'target': 'text_encoder_0', 'output_index': 0, 'input_index': 2}
```

| I want ... | Use |
|---|---|
| The nodes by key | `network.nodes` |
| The order in which the nodes run | `network.execution_order` |
| The graph as a dict or as JSON | `network_to_dict(network)`, `network_to_json(network)` |
| The graph in a file | `network.export_graph_to_file(path)` |
| One node's sizes, shapes and notes | `node.architecture()` |
| What a node counted while training | `node.statistics()`, see [training history and statistics](training_history.md) |

## Saved nodes
`list_saved_nodes` reads a folder of saved parts, and `render_saved_nodes_table` prints it:
```python
from pathlib import Path

from neubau.visualization import list_saved_nodes, render_saved_nodes_table

lm.save(parts_dir=Path("parts"))
saved = list_saved_nodes(parts_dir=Path("parts"))
print(len(saved), sorted(node.name for node in saved)[:3])
print(render_saved_nodes_table(saved).splitlines()[0])
```
```text
10 ['causal_mask', 'input_ids', 'lm_head']
current | name            | type                  | trainable | params | saved_at                         | state_id
```
A node that was saved in several states has one row per state, and `current` marks the newest. What each of them was
trained on is in its [history](training_history.md#read-the-history).

**Next:** set single nodes with [node settings](node_settings.md), or look up every function in the
[reference of the visualisations](../reference/api/visualisation.md).
