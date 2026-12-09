# NEUBAU

[![CI](https://github.com/scidax/neubau/actions/workflows/ci.yml/badge.svg)](https://github.com/scidax/neubau/actions/workflows/ci.yml)

NEUBAU (package `neubau`) is a PyTorch-native framework for building neural networks as explicit
graphs of reusable computational nodes. It provides the graph runtime, a growing set
of node types, standardized builders and model factories, node-centric persistence,
checkpointing, and terminal-friendly architecture visualization.

The project is intended for users who want to assemble, share, inspect, train, and
persist model components, with particular focus on sharability, modularity and reusability.

**Status: pre-alpha.** The public API and the on-disk save format can still change between
releases. Nodes, networks and checkpoints saved with one version may not load with the next.

## Key functionality

- Build directed acyclic graphs called `Network`s from named nodes and explicit port connections.
- Reuse the same node objects across networks to share parameters by identity.
- Compose nodes hierarchically, including nodes that own other nodes or entire networks.
- Build common architectures through builders and factories.
- Persist nodes, networks, and multi-network checkpoints while preserving shared state.

## Inspiration and design principles

NEUBAU stands for *Neuronaler Baukasten*, German for "neural construction kit". The
framework applies the idea of a construction kit to model architecture: small, understandable components should combine into larger
systems without losing their identity.

The main design principles are:

- **PyTorch-native:** parameters, devices, training mode, forward execution, and
  optimizers use standard PyTorch behavior.
- **Node-centric:** computation and parameter ownership live in self-contained nodes.
- **Explicit graphs:** connections, input ports, output ports, and execution order are
  inspectable rather than hidden in a monolithic forward method.
- **Composition over duplication:** nodes and subgraphs can be shared or nested to build
  larger architectures from existing parts.
- **Persistence by ownership:** each node stores its own configuration and weights;
  networks and checkpoints reference those persisted components.
- **Small reusable construction tools:** builders standardize graph assembly, while
  factories turn user-facing specifications into complete model families.

See [architecture_docs.md](architecture_docs.md) for contributor-focused architecture
details and invariants.

## Installation

Requires Python `>=3.12,<3.15`. The package is installed from GitHub; pin a release tag
for reproducible installs:

```bash
pip install "git+https://github.com/scidax/neubau.git@v0.1.0"
```

With Poetry, add it as a dependency of your project:

```bash
poetry add "git+https://github.com/scidax/neubau.git#v0.1.0"
```

## Development

Clone the repository and install the package with its development tools using
[Poetry](https://python-poetry.org/):

```bash
poetry install
```

Run the tests, linter and type checker inside the managed environment:

```bash
poetry run pytest
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy
```

CI runs the same checks on Python 3.12, 3.13 and 3.14. Notable changes are listed in
[CHANGELOG.md](CHANGELOG.md). Two tests need a CUDA device
and are skipped without one.

Formatting-only commits are listed in `.git-blame-ignore-revs`. GitHub skips them in its
blame view; to do the same locally, run `git config blame.ignoreRevsFile .git-blame-ignore-revs`.

MNIST tooling is optional because dataset loading is not required by the core package:

```bash
poetry install --with examples
```

## First steps

A network is a mapping of nodes plus explicit directed connections. Schemas describe
one sample and omit the batch dimension.

```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, ReLUNode

network = Network(
    name="classifier",
    nodes={
        "features": InputNode(name="features", schema=[4]),
        "hidden": FullyConnectedNode(name="hidden", in_features=4, out_features=8),
        "activation": ReLUNode(name="activation"),
        "head": FullyConnectedNode(name="head", in_features=8, out_features=2),
        "output": OutputNode(name="output"),
    },
)
network.link("features", "hidden")
network.link("hidden", "activation")
network.link("activation", "head")
network.link("head", "output")

batch = torch.randn(16, 4)
logits = network(features=batch)["output"]

optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
loss = logits.square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Inputs are passed by `InputNode.name`. `Network.forward()` returns a dictionary keyed by
`OutputNode.name`. Calling `network.train()`, `network.eval()`, or `network.to(device)`
propagates through registered node modules and nested child nodes.

### MNIST example

[`examples/mnist_example.py`](examples/mnist_example.py) demonstrates a complete user
workflow. Run it with:

```bash
poetry install --with examples
poetry run python examples/mnist_example.py
```

MNIST data is cached in `.data/`. Persisted example state is written under
`.parts/mnist_example/`. Both locations are ignored by Git.

## Builders and factories

Builders and factories operate at different abstraction levels.

**Builders** are focused graph-construction tools. They create standardized groups of
nodes or wire supplied node groups into a network. Examples include:

- `build_text_input_group` and `build_vision_input_group`
- `build_causal_body` and `build_encoder_body`
- `build_image_classification_network`
- `build_seq2seq_transformer_network`
- `build_sparse_top2_moe_ffn_nodes`

**Factories** create complete architectures from dataclass specifications. The public
factory families are:

- Default dense Transformer-style networks
- Sparse Top-2 mixture-of-experts networks
- Sparse Top-K population networks

```python
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    build_moe_image_classifier,
)

base = ModelFactorySpec(
    image_size=(28, 28),
    patch_size=7,
    in_channels=1,
    num_classes=10,
    d_model=32,
    num_heads=4,
    d_ff=64,
)
network = build_moe_image_classifier(
    MoeFactorySpec(base=base, num_experts=2)
)
```

Pass the same `FactoryState` to multiple factory calls when architectures should reuse
cached shared nodes. This makes parameter sharing explicit and consistent across the
resulting networks.

## Persistence

Persistence follows node ownership. Trainable tensors are saved with the node that owns
them. A network manifest stores graph configuration and references to exact node object
and state IDs instead of embedding all weights in one network file.

```python
from pathlib import Path

from neubau import Network

parts_dir = Path(".parts/my_model")
object_id = network.save(parts_dir=parts_dir)
loaded_network = Network.load(object_id, parts_dir=parts_dir, map_location="cpu")
```

For collections of networks, use 'checkpoints':

```python
from neubau import load_checkpoint, save_checkpoint

checkpoint_id = save_checkpoint(
    name="training_result",
    networks={"classifier": network},
    parts_dir=parts_dir,
)
loaded_networks = load_checkpoint(checkpoint_id, parts_dir=parts_dir)
```

Checkpoints preserve network slots and restore shared nodes through a common load cache.
Persistence also tracks content-derived state IDs, current-state pointers, metadata,
checkpoint phase, and bounded state history.
All node, network, and checkpoint load APIs accept `map_location`; persisted tensor dtypes
are preserved while tensors default to CPU placement.

As a PyTorch-native architecture framework NEUBAU only persists networks & nodes, not training tooling such as optimizer state. These are typically handled by the training framework.

Only load saved parts you trust. Weights are read with `torch.load(..., weights_only=True)`
and loading only accepts `Node` subclasses, but a saved node names the module its class
lives in, and loading imports that module.

## Custom node types

All node types extend `Node`. A node can wrap a `torch.nn.Module`, execute a plain callable, coordinate child nodes, or implement any other tensor computation.

For a custom class, define execution and override schema inference when the operation
changes shape. Implement persistence configuration when constructor arguments must be
reconstructed:

```python
from typing import Any

from torch import Tensor

from neubau import Node


class ScaleNode(Node):
    """Multiply tensors by a fixed scalar."""

    def __init__(self, name: str, *, scale: float) -> None:
        super().__init__(name=name)
        self.type = "scale"
        self.scale = float(scale)

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        return (value * self.scale,)

    def to_persisted_config(self) -> dict[str, Any]:
        return {"scale": self.scale}

    @classmethod
    def from_persisted_config(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
    ) -> "ScaleNode":
        return cls(name=name, scale=float(payload["scale"]))
```

This node preserves its input schema, so the inherited schema behavior is sufficient.
A trainable custom node should assign its module to `self.model` and set
`self.trainable = True`. Persistable custom classes must live in an importable module.

Function-based nodes can be created directly with `Node(name=..., func=...)`. Register
their callable with `register_callable` when they must survive persistence and reload.

## History

NEUBAU was first written by hand in a private research repository and has been developed
with the help of coding agents since early 2026. It was extracted as a standalone package,
then named `baukasten_core`, in July 2026. The commit history of this repository starts with
that extraction, so its first commit already contains most of the code, and earlier commits
use the old package name.

## License

NEUBAU is released under the [MIT License](LICENSE).
