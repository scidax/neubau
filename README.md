<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/scidax/neubau/main/docs/resources/logo_dark.svg">
  <img alt="The logo of neubau" src="https://raw.githubusercontent.com/scidax/neubau/main/docs/resources/logo_light.svg" width="88">
</picture>

# neubau

<!-- The coverage is the result of `poetry run pytest --cov` on a machine without a GPU, last on 31 December 2026 -->
[![CI](https://github.com/scidax/neubau/actions/workflows/ci.yml/badge.svg)](https://github.com/scidax/neubau/actions/workflows/ci.yml)
[![Test coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)](https://github.com/scidax/neubau/blob/main/docs/architecture/contributing/development.md)
[![Docs](https://img.shields.io/badge/docs-guides-blue)](https://github.com/scidax/neubau/blob/main/docs/index.md)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
[![PyPI](https://img.shields.io/pypi/v/neubau)](https://pypi.org/project/neubau/)
[![Python versions](https://img.shields.io/pypi/pyversions/neubau)](https://pypi.org/project/neubau/)
[![PyTorch 2.10 or newer](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C)](https://pytorch.org/)
[![Licence](https://img.shields.io/github/license/scidax/neubau?label=licence)](https://github.com/scidax/neubau/blob/main/LICENSE)
[![Status](https://img.shields.io/pypi/status/neubau)](https://pypi.org/project/neubau/)

neubau is a toolkit for building neural networks in PyTorch. You put a model together from named parts, and every part
can be shared between models, saved on its own, swapped and grown, also after the training.

In plain PyTorch a model is one module with one set of weights. To use its encoder in a second model, to save one part
alone or to replace a layer of a trained model, you write code of your own each time. neubau describes a model as a
graph of named nodes instead. Put the same node into two networks, and both train the same weights. Save them together,
and the node is stored once. Load GPT-2 or Llama, and every layer is a node that you can freeze, adapt, replace or
extend. A network is still a `torch.nn.Module`, so your optimiser, your training loop and `torch.compile` work as before.

If you try out architectures, you change a graph instead of rewriting a class. If you train several models on common
parts, such as an encoder with several heads, a policy with its critic or one model with many adapters, neubau keeps one
copy of what they share. If you start from a published model, you work on its parts one by one.

neubau aims for:
- **Models you can read and change.** Every part has a name, every connection is explicit, and a part that doesn't fit
  is named in the error. Add, replace or insert nodes at any time
- **Shared parts, saved once.** Networks that hold the same node train the same weights. A checkpoint stores the node
  once, and loading brings the sharing back
- **Complete models from one call.** Recipes build language models, vision Transformers, encoders of images and text and
  policies for reinforcement learning, dense or with mixtures of experts. The layers have the options of the open models
  of today: rotary positions, grouped-query attention, RMS norms, SwiGLU
- **Pretrained models as graphs.** GPT-2, Llama, Mistral, Qwen and Phi load with their published weights and
  [compute what Transformers computes](https://github.com/scidax/neubau/blob/main/docs/architecture/reports/published_models.md). Fine-tune them with adapters, extend them beside
  one copy of the model, quantise them, and give the weights back to Transformers
- **Models that grow.** Widen, deepen or prune a trained network, or turn its layers into mixtures of experts. Each step
  tells whether the outputs stay the same
- **Fast generation.** A key-value cache with compiled steps, more prompts than rows, paged memory and 8-bit keys and
  values, and speculative decoding with a draft model
- **Still plain PyTorch.** No training loop to adopt and no trainer to configure. A dense language model runs
  [as fast as one written by hand](https://github.com/scidax/neubau/blob/main/docs/architecture/reports/speed.md)

## Features
### Building blocks
| Area | What neubau has | Guide |
|---|---|---|
| **Nodes** | Dense and convolutional layers, embeddings, attention, Transformer layers, norms, pooling, and your own modules and functions | [Build a network](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/build_a_network.md), [custom nodes](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/custom_nodes.md) |
| **Network recipes** | Language models, also with several tokens ahead, image classifiers and autoencoders, encoders of images and text, policies, sequence to sequence | [Network recipes](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/network_recipes.md) |
| **Layer options** | Rotary, learned and sinusoidal positions, grouped-query attention, QK norm, sliding windows, RMS norms, SwiGLU, dropout | [Transformer layer options](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/transformer_layer_options.md) |
| **Mixtures of experts** | Sparse layers in which each token uses a few experts, pools of experts that layers share, routing statistics | [Mixtures of experts](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/mixtures_of_experts.md) |
| **Pretrained models** | GPT-2, Llama, Mistral, Qwen2, Qwen3, Phi-3 and Phi-4 with their weights, and back to Transformers | [Published models](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/published_models.md) |
| **Fine-tuning** | Low-rank adapters (LoRA) as nodes, new layers and experts beside a frozen model, settings per node | [Low-rank adapters](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/low_rank_adapters.md), [extend a model](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/extend_a_model.md), [node settings](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/node_settings.md) |
| **Transformations** | Wider, deeper, pruned, split into experts, merged | [Transform and grow networks](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/transform_and_grow.md) |
| **Training** | Compiled networks, flex attention, packed documents, checkpointed activations, several GPUs, a history of what each node was trained on | [Optimisation and speed](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/performance.md), [several devices](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/several_devices.md), [training history](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/training_history.md) |
| **Generation** | Sampling, stop conditions, log-probabilities, the key-value cache, speculative decoding | [Generate text](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/generate_text.md), [faster generation](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/faster_generation.md) |
| **Deployment** | Weights in 8 or 4 bits, programs of `torch.export` | [Quantisation](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/quantisation.md), [export](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/export.md) |
| **Persistence** | Nodes, networks and checkpoints of several networks, each node stored once by its content | [Save and load](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/save_and_load.md) |

### Share parts between models
A node is an object. Put it into as many networks as you like, and they all use its weights: an encoder under two heads,
a language model and the same model with more heads, or one pool of experts for all layers. Training any of the networks
trains the shared node, and a checkpoint stores it once.

![Two networks, classifier and regressor, use one shared encoder node; save_checkpoint stores it once.](https://raw.githubusercontent.com/scidax/neubau/main/docs/shared-node.svg)

[Shared nodes](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/shared_nodes.md) shows how to train and save them.

### Start from a pretrained model
A published model loads as a graph of named nodes with its weights, so each layer is yours to work on:

```python no-run
from safetensors.torch import load_file

from neubau.factories import build_gpt2_lm
from neubau.lora import add_lora_adapters

gpt2 = build_gpt2_lm(load_file("model.safetensors"))  # the published weights of GPT-2
gpt2.requires_grad_(False)  # freeze the model ...
adapters = add_lora_adapters(gpt2, rank=8, alpha=16.0, slots="attention")  # ... and train small adapters beside it
```

The same works for Llama, Mistral, Qwen and Phi. [Published models](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/published_models.md) explains
where the weights come from and how they go back to Transformers.

### Change a trained model
A trained network isn't final. Insert a node, swap one, add layers or experts, or make the model wider. For each step
the guides say whether the outputs stay the same. [Extend a model](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/extend_a_model.md) and
[transform and grow networks](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/transform_and_grow.md) have the steps, and a
[report](https://github.com/scidax/neubau/blob/main/docs/architecture/reports/transformations.md) measures how far each change moves the outputs.

## Quickstart
Install neubau:

```bash
pip install neubau
```

The core features in Python:

```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, ReLUNode
from neubau import generate, load_checkpoint, save_checkpoint
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import collect_unique_parameters
from neubau.visualization import render_graph_tree

# Build a network: name the nodes, then link them. A schema is the shape of one sample
encoder = FullyConnectedNode(name="encoder", in_features=16, out_features=32)


def with_head(name: str, num_outputs: int) -> Network:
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
    for source, target in [("features", "encoder"), ("encoder", "relu"), ("relu", "head"), ("head", "output")]:
        network.link(source, target)
    return network


# Share a node: both networks hold the same encoder, and with it the same weights
classifier, regressor = with_head("classifier", num_outputs=10), with_head("regressor", num_outputs=1)

# Look at it: the graph from the inputs to the outputs
print(render_graph_tree(regressor.export_graph_repr()))

# Train with plain PyTorch. A network is a torch.nn.Module: inputs go in by name, outputs come back by name
optimizer = torch.optim.AdamW(collect_unique_parameters([classifier, regressor]), lr=1e-3)
features, labels, targets = torch.randn(8, 16), torch.randint(0, 10, (8,)), torch.randn(8, 1)
loss = torch.nn.functional.cross_entropy(classifier(features=features)["output"], labels)
loss = loss + torch.nn.functional.mse_loss(regressor(features=features)["output"], targets)
loss.backward()
optimizer.step()

# Save both in one checkpoint. The encoder is stored once, and loading brings the sharing back
checkpoint_id = save_checkpoint(name="two_heads", networks={"classifier": classifier, "regressor": regressor})
networks = load_checkpoint(checkpoint_id).networks
print(networks["classifier"].nodes["encoder"] is networks["regressor"].nodes["encoder"])

# Or start from a recipe: a complete Transformer language model from one call, which generates right away
lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
prompts = torch.tensor([[5, 8, 13, 21]])
tokens, _ = generate(lm, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=8)
print(list(lm.nodes), tokens.shape)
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

True
['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_ln', 'lm_head', 'logits'] torch.Size([1, 8])
```

The [quickstart guide](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/quickstart.md) builds this step by step. The other guides of
[getting started](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/index.md) cover networks of your own, recipes, published models, training, saving
and generation, and the [user guide](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/index.md) everything else, from mixtures of experts to several GPUs.

## Installation
neubau needs Python 3.12 to 3.14 and PyTorch 2.10 or newer:

```bash
pip install neubau
```

The [installation guide](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/installation.md) explains how to choose the PyTorch build for your GPU and
how to install the newest code.

## Key conventions

- **Shapes describe one sample**, without the batch dimension: `[16]` for a vector, `[channels, height, width]` for an image
- **Inputs go in by name, outputs come back as a dict:** `network(features=x)["output"]`
- **The same node object is the same part.** Networks that hold it share its weights
- **`True` in a mask marks padding**
- **Load only files you trust:** loading imports the module that a saved node names

The [conventions](https://github.com/scidax/neubau/blob/main/docs/guides/reference/conventions.md) explain these and the others.

## Documentation

| Page | Answers |
|---|---|
| [Getting started](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/index.md) | How do I install it and take the first steps? |
| [User guide](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/index.md) | How do I use everything else? |
| [Reference API](https://github.com/scidax/neubau/blob/main/docs/guides/reference/index.md) | What does this class, function or option do? |
| [Troubleshooting](https://github.com/scidax/neubau/blob/main/docs/guides/troubleshooting.md) | What does this error mean? |
| [Architecture](https://github.com/scidax/neubau/blob/main/docs/architecture/index.md) | How is it built, and how was it tested? |
| [Planning](https://github.com/scidax/neubau/blob/main/docs/planning/index.md) | What comes next? |
| [Changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) | What changed? |
| [Contributing](https://github.com/scidax/neubau/blob/main/docs/CONTRIBUTING.md) | How do I change neubau? |

[llms.txt](https://github.com/scidax/neubau/blob/main/llms.txt) is an index of these pages for language models and coding agents.

## Status

neubau is pre-alpha. The public API and the save format can change in any 0.x release, and nodes, networks and
checkpoints saved with one version may not load with the next. The
[changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) lists the changes.

## History

neubau stands for *Neuronaler Baukasten*, German for "neural construction kit". It was first written by hand in a
private research repository and has been developed with the help of coding agents since early 2026. It was
extracted as a standalone package, then named `baukasten_core`, in July 2026. The commit history of this
repository starts with that extraction, so its first commit already contains most of the code, and earlier commits
use the old package name.

## Licence

neubau is released under the [MIT License](https://github.com/scidax/neubau/blob/main/LICENSE).
