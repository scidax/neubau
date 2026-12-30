# Reference API
To look things up. If you want to learn how to do something, the [guides](../getting_started/index.md) are the better
start.

**Rules and settings**

| Page | What it has |
|---|---|
| [Conventions](conventions.md) | Shapes, inputs, masks, sharing and devices: the rules that hold everywhere |
| [Run settings](run_settings.md) | The options that change how a network computes, and not what |

**Networks and nodes**

| Page | What it has |
|---|---|
| [Networks](api/networks.md) | `Network`, its links and settings, `Connection` |
| [Nodes](api/nodes.md) | Every node: layers, attention, mixtures, inputs and outputs, and the class to extend |
| [Factories](api/factories.md) | Complete networks from a specification, and those of published models |
| [Builders](api/builders.md) | Groups of nodes, and functions that link them |

**Trained networks**

| Page | What it has |
|---|---|
| [Saving and loading](api/persistence.md) | Nodes, networks, checkpoints, the training history |
| [Generation](api/generation.md) | `generate`, `KVCache`, `DraftStatistics` |
| [Transformations and growth](api/transformations.md) | Widen, deepen, prune, merge, turn into mixtures |
| [Low-rank adapters](api/adapters.md) | Add, attach, merge and remove adapters |
| [Quantisation and export](api/quantisation.md) | Weights in 8 or 4 bits, programs for PyTorch alone |
| [Several devices](api/devices.md) | Sharded weights, placed experts, the state of an optimiser |

**Tools**

| Page | What it has |
|---|---|
| [Look at networks](api/visualisation.md) | Summaries, graphs, tables of saved nodes |
| [Utilities](api/utilities.md) | Masks, parameters of several networks, freezing, copies, registered functions |

The pages on Python are built from the code, so they show their content only on the website, which
[one command](../../architecture/contributing/development.md#write-docs) builds. In Python, `help(neubau.generate)` shows
the same text.
