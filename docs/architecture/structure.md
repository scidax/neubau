# Structure of the repo
What is where in the repo, why it's laid out like this, and what happens when a network is built, runs, is saved and is
loaded. It's for everyone who wants to change neubau or to know what happens inside. To use it, the
[guides](../guides/getting_started/index.md) are enough.

- [The four layers](#the-four-layers)
- [The folders](#the-folders)
- [Why it's laid out like this](#why-its-laid-out-like-this)
- [The package](#the-package)
- [How a network is built](#how-a-network-is-built)
- [How a call runs](#how-a-call-runs)
- [How a network is saved and loaded](#how-a-network-is-saved-and-loaded)
- [How text is generated](#how-text-is-generated)
- [Where to change what](#where-to-change-what)

The ideas behind the design are in the [principles](principles.md), the choices within the parts in the
[core concepts](core_concepts/index.md).

## The four layers
Everything in neubau is one of these, and each only knows the ones below it:

```mermaid
flowchart TD
    Checkpoint["Checkpoint<br/>networks under slot names"] --> Network["Network<br/>nodes and the connections between them"]
    Network --> Node["Node<br/>computation, weights, child nodes"]
    Node --> Module["torch.nn.Module<br/>the weights themselves"]
    Factories["Factories<br/>a specification becomes whole networks"] --> Builders["Builders<br/>groups of nodes, linked into a network"]
    Builders --> Network
```

- A **node** computes something and owns its weights. It can hold other nodes
- A **network** connects nodes into a graph without cycles and runs it. The same node can be in several networks
- A **checkpoint** is a named collection of networks, for example a policy and a critic that share an encoder
- **Builders** and **factories** save the work of linking everything by hand. What they return are ordinary networks

## The folders
| Folder | What's in it |
|---|---|
| `neubau/` | The package itself |
| `tests/unit/`, `tests/integration/` | The tests of single parts, and tests that follow whole workflows of a user |
| `benchmarks/` | The speed test of a release and the measurement of the attention kernels, with their results in `benchmarks/results/`. Not part of the package |
| `examples/` | The MNIST example |
| `docs/guides/` | How to use neubau: getting started, the user guide, troubleshooting and the reference |
| `docs/architecture/` | How neubau is built and tested, for contributors |
| `docs/planning/` | What comes next, ideas, and what was done or retired |
| `.github/workflows/` | The CI, the releases and the website of the docs |

Saved networks go to `.parts/` in the working directory, which isn't part of the repo.

## Why it's laid out like this
- **By the role of the code, not by model.** There is no file for Llama's layers. The layers are in `node_types/`, and
  `factories/llama.py` only says which options make them a Llama and where its weights go
- **The graph core knows no training.** `network.py` and `node_types/` build and run graphs. Everything that needs more,
  such as generation, quantisation or adapters, is a module of its own on top, so the core stays small
- **What changes a trained model is separate from the nodes.** `transformations.py`, `growing.py`, `lora.py` and
  `quantization.py` take a network and change it. A node doesn't know that it can be widened
- **Saving has one place.** Nodes only say what their configuration is. Paths, IDs, digests, atomic writes and pruning
  are in `persistence/`, so every node type gets them
- **The docs are split by reader.** A user only needs the guides. How neubau works inside, how it was tested and what's
  planned are separate, so they don't get in the way

## The package
**The graph**

| Module | What it does |
|---|---|
| `network.py` | `Network` and `Connection`: links, execution order, shapes, the forward pass, run settings, locking a part into one node |
| `node_types/base_node.py` | `Node`, the contract of all nodes, and the state that belongs to the running thread |
| `node_types/` | The node types: `io`, `dense`, `convolution`, `activation`, `pooling`, `regularization`, `preprocessing`, `embeddings`, `attention`, `transformer_blocks`, `transformer_heads`, `vision`, `moe`, `population`, `composite`, `lora` |
| `node_types/layer_modules.py` | The PyTorch modules inside the encoder layers: grouped-query attention, gated feed-forward layers, RMS norms, rotary positions |
| `node_types/layer_statistics.py` | What layers count while they train |
| `run_settings.py` | The names and values of the run settings |
| `callables.py` | The register of plain functions, so that a function node can be saved |
| `utils.py`, `constants.py` | Masks, parameters without duplicates, freezing, copies, walking through child nodes |

**Whole networks**

| Module | What it does |
|---|---|
| `builders/` | Inputs, bodies and heads as groups of nodes, and the templates that link them: language, images, image and text, sequence to sequence, policies |
| `factories/specs.py` | `ModelFactorySpec`, `MoeFactorySpec`, `PopulationFactorySpec` and `FactoryState` |
| `factories/default.py`, `moe.py`, `population.py` | The three families, each with six networks |
| `factories/gpt2.py`, `llama.py` | The layouts of published models and the maps of their weights |

**Saving**

| Module | What it does |
|---|---|
| `persistence/backend.py` | Paths, content hashes, atomic writes, the lock, the pointer to the current state |
| `persistence/nodes.py`, `networks.py`, `checkpoints.py` | Save and load one kind of object each |
| `persistence/requirements.py` | What a saved node needs from the version that loads it |
| `persistence/validation.py`, `gc.py` | Checks of manifests and digests, and the removal of old states |
| `history.py` | What a node was trained on |

**On top**

| Module | What it does |
|---|---|
| `generation.py` | `KVCache` and `generate` |
| `decode_attention.py`, `sequence_attention.py` | Flex attention for cached steps, and for whole sequences |
| `transformations.py`, `growing.py` | Changes of single trained nodes, and of whole stacks |
| `lora.py` | Low-rank adapters of a network |
| `quantization.py`, `export.py` | Weights in 8 or 4 bits, and programs of `torch.export` |
| `distributed.py` | Sharded weights, spread experts, saved optimiser states |
| `visualization.py` | Summaries, trees and tables for the terminal |

## How a network is built
`link` adds a connection, and after each one the network brings itself up to date:

1. It checks that both nodes exist, that the input port is free and that no cycle arises
2. It sorts the nodes into an execution order
3. It walks through this order and gives each node the shapes of its inputs (`configure_from_schema` or
   `configure_from_schemas`). The node checks them and returns the shapes of its outputs. If a node refuses, everything
   goes back to how it was
4. It registers the module of each node and child node, so `parameters()` and `to()` find them

A shape is a *schema*: a list of the sizes of one sample, without the batch dimension. See
[nodes](core_concepts/nodes.md) for the contract of a node and
[networks](core_concepts/networks.md) for the graph.

## How a call runs
```mermaid
sequenceDiagram
    participant You
    participant Network
    participant Node
    You->>Network: network(input_ids=..., pad_mask=...)
    Network->>Network: put its run settings into the running thread
    Network->>Network: check names and devices of the inputs
    loop every node in execution order
        Network->>Node: the outputs its input ports are linked to
        Node->>Node: read its run settings, compute
        Node-->>Network: a tuple, one value per output port
    end
    Network-->>You: a dict by the names of the output nodes
```

Under `torch.compile` the same Python code is traced. Checks that read the contents of tensors are left out then, since
they would break the graph (see [PyTorch module integration](core_concepts/networks.md#pytorch-module-integration)).

## How a network is saved and loaded
```text
.parts/
  .nodes/<object_id>/states/<state_id>/          configuration of one node, with a reference to its weights
  .networks/<object_id>/states/<state_id>/       the graph, with references to node states
  .checkpoints/<object_id>/states/<state_id>/    references to network states
  .weights/<digest>.pt                           the weights of every node state with these values
```

1. `save` starts with the child nodes, then the nodes, then the network, so a reference never points to nothing
2. Each object gets a state ID, a hash of its content. If that state is there already, nothing is written
3. The files are flushed before `current.json` points to the new state, so a crash leaves the old state intact
4. Old states are removed, except those that a kept network or checkpoint refers to

Loading goes the other way and remembers which node states it has built. A node that two networks refer to becomes one
object again. The formats and digests are explained in [persistence](core_concepts/persistence.md).

## How text is generated
`generate` makes a `KVCache`, or takes yours. The cache holds a second network over the same node objects, with the cache
as a run setting. So the layers are the same, and only their attention reads the stored keys and values:

1. The prompts run in one call, which fills the cache
2. The next token of each sequence is chosen from the logits
3. One call per step computes one token per sequence
4. A sequence that stops makes room for the next prompt, or feeds padding until the batch ends

The [key-value cache](core_concepts/key_value_cache.md) and [generation](core_concepts/generation.md)
explain paging, compiled steps, preemption and speculative decoding.

## Where to change what
| You want to | Look at |
|---|---|
| Add a node type | `node_types/`, and the [steps](contributing/development.md#add-a-node-type) |
| Add an option to the encoder layers | `node_types/transformer_blocks.py`, `layer_modules.py`, `persistence/requirements.py`, and the [steps](contributing/development.md#add-a-layer-option) |
| Change how nodes run without changing the results | `run_settings.py`, and the [steps](contributing/development.md#add-a-run-setting) |
| Support another published model | `factories/llama.py`, and the [steps](contributing/development.md#add-a-published-model) |
| Add a network template | `builders/`, then a factory if it belongs to a family |
| Change how something is saved | `persistence/`. Files of the last version have to load, or the changelog says they don't |
| Change the choice of the next token | `generation.py` |
| Speed something up | Measure it first with `benchmarks/`, see [the speed report](reports/speed.md#measure-it-yourself) |
