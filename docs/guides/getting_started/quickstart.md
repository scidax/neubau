# Quickstart
Build two networks that share a part, train one of them, and save both. It takes about five minutes and no GPU. neubau has
to be [installed](installation.md).

All blocks of this page belong together. Run them one after another, for example in a notebook.

## 1. Build a network
A model in neubau is a graph. Its **nodes** are the parts: inputs, layers and outputs. The **links** say what feeds what:
```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, ReLUNode

encoder = FullyConnectedNode(name="encoder", in_features=16, out_features=32)


def build_network(name: str, num_outputs: int) -> Network:
    network = Network(
        name=name,
        nodes={
            "features": InputNode(name="features", schema=[16]),
            "encoder": encoder,
            "relu": ReLUNode(name="relu"),
            "head": FullyConnectedNode(name="head", in_features=32, out_features=num_outputs),
            "output": OutputNode(name="output"),
        },
    )
    network.link("features", "encoder")
    network.link("encoder", "relu")
    network.link("relu", "head")
    network.link("head", "output")
    return network


classifier = build_network("classifier", num_outputs=3)
```
`schema=[16]` is the shape of one sample, without the batch dimension. From it neubau works out the shapes of all other
nodes, and names the node if two parts don't fit.

## 2. Look at it
```python
from neubau.visualization import render_graph_tree

print(render_graph_tree(classifier.export_graph_repr()))
```
```text
Network graph (inputs -> outputs):

node: features (#0 features)
↓ edge: features.out0 -> encoder.in0
└─ node: encoder (#1 encoder)
   ↓ edge: encoder.out0 -> relu.in0
   └─ node: relu (#2 relu)
      ↓ edge: relu.out0 -> head.in0
      └─ node: head (#3 head)
         ↓ edge: head.out0 -> output.in0
         └─ node: output (#4 output)
```

## 3. Run it
Inputs go in by name, outputs come back as a dict:
```python
features = torch.randn(8, 16)  # a batch of 8 samples
logits = classifier(features=features)["output"]
print(logits.shape)
```
```text
torch.Size([8, 3])
```

## 4. Train it
A network is a `torch.nn.Module`, so the training is plain PyTorch:
```python
torch.manual_seed(0)
labels = torch.randint(0, 3, (8,))
optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-2)
for step in range(100):
    loss = torch.nn.functional.cross_entropy(classifier(features=features)["output"], labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(loss.item() < 0.1)
```
```text
True
```

## 5. Share a part
`build_network` puts the same `encoder` object into every network it builds. So a second network starts with the encoder
that was just trained, and training one of them changes it for both:
```python
regressor = build_network("regressor", num_outputs=1)
print(regressor.nodes["encoder"] is classifier.nodes["encoder"])
```
```text
True
```

## 6. Save and load
A checkpoint saves several networks. The shared encoder is stored once, and after loading it's shared again:
```python
from neubau import load_checkpoint, save_checkpoint

checkpoint_id = save_checkpoint(name="two_heads", networks={"classifier": classifier, "regressor": regressor})
networks = load_checkpoint(checkpoint_id).networks

print(networks["classifier"].nodes["encoder"] is networks["regressor"].nodes["encoder"])
print(torch.equal(networks["classifier"](features=features)["output"], classifier(features=features)["output"]))
```
```text
True
True
```
The files are in the folder `.parts` of your working directory.

## Next steps
| I want to ... | Guide |
|---|---|
| Understand links, ports and shapes | [Build a network](build_a_network.md) |
| Get a complete Transformer with one call | [Ready-made networks](ready_made_networks.md) |
| Load GPT-2 or Llama | [Published models](published_models.md) |
| See everything else | [Getting started](index.md) |
