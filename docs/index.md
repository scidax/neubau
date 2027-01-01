# neubau
Build PyTorch models from parts you can name, share between models and save on their own.

![Two networks built from blocks. Both contain the same red block, the encoder](resources/drawing.svg)

A model in neubau is a graph of named nodes. Networks that use the same node share its weights, and a checkpoint stores it
once. You link your own graphs or start from complete Transformers, mixtures of experts and published models such as
GPT-2, Llama and Qwen, and you can change, extend and grow them after the training. All of it stays plain PyTorch.

[Quickstart](guides/getting_started/quickstart.md) [Installation](guides/getting_started/installation.md)

## Use neubau
| Section | What it has |
|---|---|
| [Getting started](guides/getting_started/index.md) | Install neubau, build a first network, and a short guide for every goal after that |
| [User guide](guides/advanced/index.md) | Every topic in depth: layer options, node settings, experts, adapters, growing models, fast generation, several GPUs |
| [Reference API](guides/reference/index.md) | Every class, function and setting |
| [Troubleshooting](guides/troubleshooting.md) | Common problems and their solutions |

## Contribute to neubau
| Section | What it has |
|---|---|
| [Contributing](CONTRIBUTING.md) | How to report a bug, propose a change and open a pull request |
| [Architecture](architecture/index.md) | The principles, how the code works and how to change it, and how it was tested |
| [Planning](planning/index.md) | What comes next, ideas, and what was built or retired |

neubau is pre-alpha: the API and the format of saved files may still change before version 1.0. The
[changelog](../CHANGELOG.md) lists every change.
