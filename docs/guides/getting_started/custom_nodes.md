# Custom nodes
How to turn a function or a PyTorch module of yours into a node, and save it with the network.

- [A node from a function](#a-node-from-a-function)
- [A node with weights](#a-node-with-weights)
- [A node with settings](#a-node-with-settings)
- [Several inputs and outputs](#several-inputs-and-outputs)
- [Work position by position](#work-position-by-position)
- [Save it](#save-it)

## A node from a function
Pass a function to `Node`. Register it under an ID of your choice if you want to save the network, as the files refer to
the function by this ID:
```python
from pathlib import Path

import torch

from neubau import InputNode, Network, Node, OutputNode, register_callable


def double(value: torch.Tensor) -> torch.Tensor:
    return value * 2


register_callable("my_project.double", double)

network = Network(
    name="doubler",
    nodes={
        "x": InputNode(name="x", schema=[3]),
        "double": Node(name="double", func=double),
        "output": OutputNode(name="output"),
    },
)
network.link("x", "double")
network.link("double", "output")

network_id = network.save(parts_dir=Path("parts/doubler"))
restored = Network.load(network_id, parts_dir=Path("parts/doubler"))
print(restored(x=torch.ones(3))["output"])
```
```text
tensor([2., 2., 2.])
```
Whoever loads the network has to register the function first.

## A node with weights
Write a class that extends `Node`. Put your module into `self.model` and set `self.trainable`:
```python
from typing import Any

from torch import Tensor, nn


class GatedLinearNode(Node):
    """A linear layer whose output is scaled by a gate of the input."""

    def __init__(self, name: str, *, in_features: int, out_features: int) -> None:
        super().__init__(name=name)
        self.type = "gated_linear"
        self.in_features, self.out_features = in_features, out_features
        self.model = nn.Sequential(nn.Linear(in_features, 2 * out_features), nn.GLU())
        self.trainable = True

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        return (self.model(value),)

    def configure_from_schema(self, input_schema: list[int]) -> list[int]:
        if input_schema[-1] != self.in_features:
            raise ValueError(f"{self.name}: expected {self.in_features} features, got {input_schema[-1]}")
        return [*input_schema[:-1], self.out_features]

    def to_persisted_config(self) -> dict[str, Any]:
        return {"in_features": self.in_features, "out_features": self.out_features}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> "GatedLinearNode":
        return cls(name=name, **payload)


network = Network(
    name="gated",
    nodes={
        "x": InputNode(name="x", schema=[8]),
        "gated": GatedLinearNode(name="gated", in_features=8, out_features=4),
        "y": OutputNode(name="y"),
    },
)
network.link("x", "gated")
network.link("gated", "y")
print(network(x=torch.randn(2, 8))["y"].shape, len(list(network.parameters())))
```
```text
torch.Size([2, 4]) 2
```
| Method | What it's for |
|---|---|
| `__call__` | Computes. It always returns a tuple with one value per output |
| `configure_from_schema` | Takes the shape of one input sample and returns that of the output. You only need it if the shape changes, or to check the input |
| `to_persisted_config` | Returns the arguments of the constructor, for saving. They have to fit into JSON |
| `from_persisted_config` | Builds the node again from them |

neubau registers the weights with the network, moves them between devices and saves them. You don't need to do anything
for that.

## A node with settings
A node without weights is even shorter, since it leaves out `self.model`:
```python
class ScaleNode(Node):
    """Multiply tensors by a fixed number."""

    def __init__(self, name: str, *, scale: float) -> None:
        super().__init__(name=name)
        self.type = "scale"
        self.scale = float(scale)

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        return (value * self.scale,)

    def to_persisted_config(self) -> dict[str, Any]:
        return {"scale": self.scale}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> "ScaleNode":
        return cls(name=name, scale=payload["scale"])


print(ScaleNode("scale", scale=3.0)(torch.ones(2)))
```
```text
(tensor([3., 3.]),)
```

## Several inputs and outputs
The arguments of `__call__` are the input ports in their order, the returned tuple has the output ports:
```python
class SplitNode(Node):
    """Split the last dimension into two halves, after adding a second input."""

    def __call__(self, value: Tensor, offset: Tensor) -> tuple[Tensor, ...]:
        first, second = (value + offset).chunk(2, dim=-1)
        return first, second

    def configure_from_schemas(self, input_schemas: list[list[int]]) -> list[list[int]]:
        half = [*input_schemas[0][:-1], input_schemas[0][-1] // 2]
        return [half, half]


split = Network(
    name="split",
    nodes={
        "value": InputNode(name="value", schema=[6]),
        "offset": InputNode(name="offset", schema=[6]),
        "split": SplitNode(name="split"),
        "first": OutputNode(name="first"),
        "second": OutputNode(name="second"),
    },
)
split.link("value", "split")
split.link("offset", "split", input_index=1)
split.link("split", "first")
split.link("split", "second", output_index=1)
outputs = split(value=torch.randn(2, 6), offset=torch.randn(2, 6))
print({name: tuple(output.shape) for name, output in outputs.items()})
```
```text
{'first': (2, 3), 'second': (2, 3)}
```

## Work position by position
[`outputs_at`](../advanced/performance.md#outputs-at-some-positions-only) returns a network's outputs at some positions of
each sequence. A node that maps the last dimension only, so that no position depends on another, can say so. The network
then gives it the chosen positions alone:
```python
class ScaleEachNode(ScaleNode):
    """A scale node that prints the shape it gets, and says that it treats every position alone."""

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        print("scaling", tuple(value.shape))
        return super().__call__(value)

    def per_position_inputs(self) -> tuple[int, ...]:
        return (0,)  # the first input port


sequences = Network(
    name="sequences",
    nodes={
        "x": InputNode(name="x", schema=[5, 8]),
        "scale": ScaleEachNode("scale", scale=2.0),
        "y": OutputNode(name="y"),
    },
)
sequences.link("x", "scale")
sequences.link("scale", "y")
x = torch.randn(2, 5, 8)
whole = sequences(x=x)["y"]
last = sequences.outputs_at(torch.tensor([4, 4]), x=x)["y"]
print(tuple(whole.shape), tuple(last.shape), torch.equal(last, whole[:, 4]))
```
```text
scaling (2, 5, 8)
scaling (2, 1, 8)
(2, 5, 8) (2, 8) True
```
Without `per_position_inputs` the result is the same, but the node scales all five positions before the network picks one
of each sequence. Don't return a port if the node mixes positions, as an average over the sequence does: `outputs_at`
would then return other values than a call. neubau's norms, linear layers and vocabulary projections return theirs.

## Save it
A saved node records its class by module and name. So the class has to be in a file that Python can import when the network
is loaded, such as `my_project/nodes.py`. A class from a notebook or from the script you started can't be loaded elsewhere.

If you think the node is useful for others, see [how to add it to neubau](../../architecture/contributing/development.md#add-a-node-type).
