<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/scidax/neubau/main/docs/resources/logo_dark.svg">
  <img alt="The logo of neubau" src="https://raw.githubusercontent.com/scidax/neubau/main/docs/resources/logo_light.svg" width="88">
</picture>

# neubau

[![CI](https://github.com/scidax/neubau/actions/workflows/ci.yml/badge.svg)](https://github.com/scidax/neubau/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/neubau)](https://pypi.org/project/neubau/)
[![Python versions](https://img.shields.io/pypi/pyversions/neubau)](https://pypi.org/project/neubau/)
[![Licence](https://img.shields.io/github/license/scidax/neubau?label=licence)](https://github.com/scidax/neubau/blob/main/LICENSE)

**Build PyTorch models from parts you can name, share between models and save on their own.**

neubau describes a model as a graph of named nodes. Put the same node object into two networks and both use
the same parameters. Save the networks together and that node is stored once, as a part of its own; load them
and both networks share one node object again. Networks are `torch.nn.Module`s, so PyTorch optimisers, devices
and `state_dict()` work as usual.

```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, ReLUNode, load_checkpoint, save_checkpoint
from neubau.visualization import render_graph_tree

encoder = FullyConnectedNode(name="encoder", in_features=16, out_features=32)  # the shared part


def build_network(name: str, num_outputs: int) -> Network:
    network = Network(
        name=name,
        nodes={
            "features": InputNode(name="features", schema=[16]),  # one sample, without the batch dimension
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


classifier = build_network("classifier", num_outputs=10)
regressor = build_network("regressor", num_outputs=1)

# One checkpoint under .parts/: the encoder is written once, and both network manifests refer to it.
checkpoint_id = save_checkpoint(name="two_heads", networks={"classifier": classifier, "regressor": regressor})
networks = load_checkpoint(checkpoint_id).networks
assert networks["classifier"].nodes["encoder"] is networks["regressor"].nodes["encoder"]

logits = networks["classifier"](features=torch.randn(8, 16))["output"]  # shape (8, 10)
print(render_graph_tree(networks["regressor"].export_graph_repr()))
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

This is the whole example. The [quickstart](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/quickstart.md) builds it step by step and trains it.

neubau is pre-alpha: the API and the save format may still change between versions (see
[Status](https://github.com/scidax/neubau/blob/main/README.md#status)).

## Install

```bash
pip install neubau
```

neubau needs Python 3.12 to 3.14 and PyTorch 2.10 or newer. The
[installation guide](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/installation.md) explains how to choose the PyTorch build for your GPU and how to
install the newest code.

## Why neubau

- **Graphs you can read and change.** Every part has a name, every connection is explicit, and a part that doesn't fit is
  named in the error. Add, replace or insert nodes at any time, also after the training
- **Shared parts, saved once.** Networks that use the same node object train the same weights. A checkpoint stores the
  part once, and loading brings the sharing back
- **Models that grow.** Widen, deepen or prune a trained network, or turn its layers into mixtures of experts. Each step
  tells whether the outputs stay the same
- **Published models as graphs.** GPT-2, Llama, Mistral, Qwen and Phi load with their weights. Freeze, extend or adapt
  their parts one by one, beside one copy of the model
- **Still plain PyTorch.** A network is a `torch.nn.Module`. Your optimiser, your training loop and `torch.compile` work
  as usual, and a dense language model runs [as fast as one written by hand](https://github.com/scidax/neubau/blob/main/docs/architecture/reports/speed.md)

![Two networks, classifier and regressor, use one shared encoder node; save_checkpoint stores it once.](https://raw.githubusercontent.com/scidax/neubau/main/docs/shared-node.svg)

## What you can do with it

| I want to ... | Guide |
|---|---|
| Connect nodes into a network of my own | [Build a network](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/build_a_network.md) |
| Get a complete Transformer with one call | [Ready-made networks](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/ready_made_networks.md) |
| Load GPT-2, Llama, Mistral, Qwen or Phi | [Published models](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/published_models.md) |
| Train a network | [Train a network](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/train.md) |
| Save and load nodes, networks and checkpoints | [Save and load](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/save_and_load.md) |
| Generate text | [Generate text](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/generate_text.md), [faster generation](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/faster_generation.md) |
| Turn my own module into a node | [Your own nodes](https://github.com/scidax/neubau/blob/main/docs/guides/getting_started/own_nodes.md) |
| Build mixtures of experts | [Mixtures of experts](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/mixtures_of_experts.md) |
| Fine-tune with low-rank adapters | [Low-rank adapters](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/low_rank_adapters.md) |
| Add layers or experts to a trained model | [Extend a model](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/extend_a_model.md), [transform and grow](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/transform_and_grow.md) |
| Make a model smaller or faster | [Quantisation](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/quantisation.md), [optimisation and speed](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/performance.md) |
| Use several GPUs | [Several devices](https://github.com/scidax/neubau/blob/main/docs/guides/advanced/several_devices.md) |

A complete Transformer language model, for example, is nine named nodes:

```python
import torch

from neubau import generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
print(list(lm.nodes))

prompts = torch.tensor([[5, 8, 13, 21]])
tokens, _ = generate(lm, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=8)
print(tokens.shape)
```

```text
['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_ln', 'lm_head', 'logits']
torch.Size([1, 8])
```

## When to use something else

- **One model whose parts you will not share or save separately:** a plain `torch.nn.Module` needs less code
- **Pretrained models in general:** [Hugging Face Transformers](https://github.com/huggingface/transformers) has far more
  of them. neubau loads the published weights of a few families and ships none itself
- **A training framework:** neubau has no training loop. Use plain PyTorch or a training library around it
- **A stable file format:** files saved by one version may not load with the next before 1.0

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
