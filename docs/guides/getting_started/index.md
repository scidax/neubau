# Getting started
These guides lead from the installation to your first networks. Start with the first two and then pick what you need, each
guide stands on its own.

**Start here**

| I want to ... | Guide |
|---|---|
| Install neubau | [Installation](installation.md) |
| Build, train, save and share a network in five minutes | [Quickstart](quickstart.md) |

**Build networks**

| I want to ... | Guide |
|---|---|
| Connect nodes into a network of my own | [Build a network](build_a_network.md) |
| Get a complete network for text, images or reinforcement learning with one call | [Network recipes](network_recipes.md) |
| Use GPT-2, Llama, Mistral, Qwen or Phi with their published weights | [Published models](published_models.md) |
| Turn my own module or function into a node | [Custom nodes](custom_nodes.md) |

**Work with them**

| I want to ... | Guide |
|---|---|
| Train a network | [Train a network](train.md) |
| Use one node in several networks | [Shared nodes](shared_nodes.md) |
| Save and load nodes, networks and checkpoints | [Save and load](save_and_load.md) |
| Generate text with a language model | [Generate text](generate_text.md) |

**Next steps**

| I want to ... | Guide |
|---|---|
| Do more: layer options, node settings, mixtures of experts, adapters, growing models, faster generation | [User guide](../advanced/index.md) |
| Solve a problem or understand an error | [Troubleshooting](../troubleshooting.md) |
| Look up a class, a function or an option | [Reference API](../reference/index.md) |
| Know how neubau works inside, or change it | [Architecture](../../architecture/index.md) |

## The words used here
- A **node** is a part of a model: an input, a layer, a whole mixture of experts. It has a name and owns its weights
- A **link** connects the output of one node to the input of another. A node with several inputs or outputs numbers them,
  each is a **port**
- A **network** is a graph of linked nodes. It's a `torch.nn.Module`, so it trains like any PyTorch model
- A **schema** is the shape of one sample, without the batch dimension
- A **checkpoint** is a saved collection of networks that can share nodes
- A **builder** links a common kind of network from groups of nodes, a **factory** builds a complete one from a
  specification
- A **run setting** changes how a network computes, for example with less memory, and not what it computes
