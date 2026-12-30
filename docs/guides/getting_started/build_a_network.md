# Build a network
How to connect nodes into a network, what ports and schemas are, and how to change a network later.

- [Nodes, keys and names](#nodes-keys-and-names)
- [Link them](#link-them)
- [Several inputs and outputs](#several-inputs-and-outputs)
- [Schemas](#schemas)
- [Look at a network](#look-at-a-network)
- [Change a network](#change-a-network)

## Nodes, keys and names
A `Network` takes a dict of nodes. The **key** is how you refer to a node when you link it. The **name** identifies inputs
and outputs when you call the network, and appears in errors. Most code uses the same string for both. Both have to be
unique within a network.

neubau has nodes for the usual layers, all of them listed in the [reference](../reference/api/nodes.md):

| For | Nodes |
|---|---|
| Inputs and outputs | `InputNode`, `OutputNode` |
| Dense and convolutional layers | `FullyConnectedNode`, `Conv2dNode`, `FlattenNode`, `MaxPool2dNode`, `ReLUNode`, `LogSoftmaxNode`, `DropoutNode`, `Dropout2dNode` |
| Tokens and images | `EmbeddingNode`, `PositionalEncodingNode`, `PatchEmbeddingNode` |
| Transformer layers | `EncoderLayer`, `CausalEncoderLayer`, `DecoderLayer`, `FeedForwardBlock` |
| Attention and norms | `SelfAttentionNode`, `CrossAttentionNode`, `MultiHeadAttentionNode`, `LayerNormNode`, `RMSNormNode` |
| Mixtures of experts | `SparseTopKMoELayerNode`, `MoELayerNode`, `FFNExpertNode`, `SoftmaxGatingNode` |

If one is missing, [write your own](own_nodes.md).

## Link them
`link(source, target)` connects the output of one node to the input of another. You can link in any order, as neubau works
out the execution order from the links:
```python
import torch

from neubau import Conv2dNode, FlattenNode, FullyConnectedNode, InputNode, MaxPool2dNode, Network, OutputNode, ReLUNode

network = Network(
    name="digits",
    nodes={
        "image": InputNode(name="image", schema=[1, 28, 28]),
        "conv": Conv2dNode(name="conv", in_channels=1, out_channels=8, kernel_size=3, padding=1),
        "relu": ReLUNode(name="relu"),
        "pool": MaxPool2dNode(name="pool", kernel_size=2),
        "flatten": FlattenNode(name="flatten"),
        "head": FullyConnectedNode(name="head", in_features=8 * 14 * 14, out_features=10),
        "logits": OutputNode(name="logits"),
    },
)
layers = ["image", "conv", "relu", "pool", "flatten", "head", "logits"]
for source, target in zip(layers, layers[1:]):
    network.link(source, target)

print(network(image=torch.randn(4, 1, 28, 28))["logits"].shape)
```
```text
torch.Size([4, 10])
```

## Several inputs and outputs
Each output and each input of a node is a **port** with a number, starting at 0. `link` uses port 0 unless you say
otherwise. An encoder layer, for example, takes the hidden states at port 0 and the mask of the padding at port 1:
```python
from neubau import EmbeddingNode, EncoderLayer, MaskedTokenMeanPoolNode

tagger = Network(
    name="tagger",
    nodes={
        "tokens": InputNode(name="tokens", schema=[12]),
        "pad_mask": InputNode(name="pad_mask", schema=[12]),
        "embed": EmbeddingNode(name="embed", vocab_size=100, d_model=32),
        "encoder": EncoderLayer(name="encoder", d_model=32, num_heads=4, d_ff=64),
        "tag_head": FullyConnectedNode(name="tag_head", in_features=32, out_features=5),
        "tags": OutputNode(name="tags"),
        "pool": MaskedTokenMeanPoolNode(name="pool"),
        "class_head": FullyConnectedNode(name="class_head", in_features=32, out_features=2),
        "classes": OutputNode(name="classes"),
    },
)
tagger.link("tokens", "embed")
tagger.link("embed", "encoder")
tagger.link("pad_mask", "encoder", input_index=1)
# One output can feed several nodes
tagger.link("encoder", "tag_head")
tagger.link("tag_head", "tags")
tagger.link("encoder", "pool")
tagger.link("pad_mask", "pool", input_index=1)
tagger.link("pool", "class_head")
tagger.link("class_head", "classes")

outputs = tagger(tokens=torch.randint(0, 100, (2, 12)), pad_mask=torch.zeros(2, 12, dtype=torch.bool))
print({name: tuple(output.shape) for name, output in outputs.items()})
```
```text
{'tags': (2, 12, 5), 'classes': (2, 2)}
```
- The input ports of a node have to be linked without gaps, starting at 0
- `output_index` chooses the output port of the source, for nodes that return several values
- In a mask, `True` marks padding. That holds everywhere in neubau
- An `InputNode` with `optional=True` can be left out of a call

## Schemas
A schema is the shape of **one sample**. It never includes the batch dimension:

| Data | Schema |
|---|---|
| A feature vector | `[features]` |
| An image | `[channels, height, width]` |
| Token IDs, or a padding mask | `[sequence length]` |
| Hidden states | `[sequence length, d_model]` |
| A causal mask, which has no batch dimension | `[sequence length, sequence length]` |

neubau passes the schemas along the links and each node checks them. This happens before the network computes anything,
when you call or save it for the first time, and the error names the node that doesn't fit:
```python
from neubau import LayerNormNode

broken = Network(
    name="broken",
    nodes={
        "features": InputNode(name="features", schema=[16]),
        "norm": LayerNormNode(name="norm", normalized_shape=32),
    },
)
broken.link("features", "norm")
try:
    broken(features=torch.randn(2, 16))
except ValueError as error:
    print(error)
```
```text
LayerNormNode 'norm' expected last dim 32, got [16]
```
Links are checked at once: an unknown node, a port that's taken or a cycle raises an error when you link it.

For sequences of any length use `WILDCARD_DIM` in the schema:
```python
from neubau.node_types import WILDCARD_DIM

any_length = InputNode(name="tokens", schema=[WILDCARD_DIM])
```

## Look at a network
```python
from neubau.visualization import render_network_summary, summarize_network

print(render_network_summary(summarize_network(network)))
```
This prints the inputs, the outputs, and every node with its parameters and shapes. `render_graph_tree`, which the
[quickstart](quickstart.md#2-look-at-it) uses, draws the links. For your own tools, `network.nodes`, `network.connections`
and `network.execution_order` hold the graph, and `network.export_graph_json()` returns it as JSON.

## Change a network
A network can change at any time, also after it was trained:

| Method | What it does |
|---|---|
| `network.add_node(key, node)` | Adds a node, which you link afterwards |
| `network.link(...)`, `network.unlink(...)` | Add or remove a connection |
| `insert_node(network, key, node, after=...)` | Puts a node between another one and everything that it feeds |
| `replace_node(network, key, node)` | Swaps a node and keeps its connections |
| `network.lock(name, nodes)` | Turns some connected nodes into one [composite node](../advanced/composite_nodes.md) |

```python
from neubau import DropoutNode, insert_node

insert_node(network, "dropout", DropoutNode(name="dropout", p=0.1), after="flatten")
print(network.execution_order)
```
```text
['image', 'conv', 'relu', 'pool', 'flatten', 'dropout', 'head', 'logits']
```
A new part has new parameters, so build the optimiser again after a change.

**Next:** [train the network](train.md), or skip the linking with [ready-made networks](ready_made_networks.md).
