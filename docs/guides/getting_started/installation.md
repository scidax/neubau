# Installation
neubau is a Python package on top of PyTorch and runs on the CPU, on NVIDIA GPUs and on Apple GPUs. Every change is tested
on Linux, and it's also used on macOS. Nothing in it is tied to one system, but Windows isn't tested.

- [What you need](#what-you-need)
- [Install neubau](#install-neubau)
- [Choose the PyTorch build](#choose-the-pytorch-build)
- [Check the installation](#check-the-installation)
- [Optional packages](#optional-packages)
- [Install the newest code](#install-the-newest-code)
- [Update](#update)

## What you need
| | Supported |
|---|---|
| Python | 3.12, 3.13 and 3.14 |
| PyTorch | 2.10 or newer, below 3.0 |
| NumPy | 2.5.1 or newer, below 3.0 |

Two features need PyTorch 2.13 or newer: [exporting](../advanced/export.md) a network for sequences of any length, and
[sharding](../advanced/several_devices.md) a network with sparse mixtures of experts.

## Install neubau
Create a virtual environment and install neubau into it:
```bash
python -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install neubau
```
On Windows the second command is `.venv\Scripts\activate`. With uv it's `uv add neubau`, with Poetry
`poetry add neubau`.

If PyTorch is missing, pip installs its standard build, which is a good choice for most: on Linux it runs on NVIDIA
GPUs and on the CPU, on a Mac on Apple GPUs and the CPU.

## Choose the PyTorch build
Install PyTorch first, before neubau, if you want another build:
- **Windows with an NVIDIA GPU:** the standard build there only runs on the CPU. Get the command for your CUDA version from
  [pytorch.org](https://pytorch.org/get-started/locally/)
- **Linux without a GPU:** the CPU build is a much smaller download:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  ```
- **An older NVIDIA driver:** choose a build for an older CUDA version on pytorch.org

## Check the installation
```bash
python -c "import neubau, torch; print(torch.__version__, torch.cuda.is_available())"
```
It prints the version of PyTorch, and `True` if PyTorch can use an NVIDIA GPU. On a Mac,
`torch.backends.mps.is_available()` tells whether it can use the Apple GPU. If something fails, see
[troubleshooting](../troubleshooting.md#installation).

## Optional packages
neubau needs none of these, but some guides use them:

| Package | For |
|---|---|
| `safetensors` | Reading the weights of [published models](published_models.md) |
| `transformers` | Their tokenizers, and comparing outputs |
| `torchvision` | The [MNIST example](train.md#a-complete-example) |

## Install the newest code
The website of the docs describes the newest code on GitHub, which can be ahead of the version on PyPI. The
[changelog](../../../CHANGELOG.md) lists under "Unreleased" what isn't on PyPI yet. To install it:
```bash
pip install git+https://github.com/scidax/neubau.git
```
To change neubau itself, see [working with the repo](../../architecture/contributing/development.md).

## Update
```bash
pip install --upgrade neubau
```
Read the [changelog](../../../CHANGELOG.md) first. Before version 1.0 the API and the format of saved files can change with
every minor version, so a file that an older version saved may not load.

**Next:** the [quickstart](quickstart.md).
