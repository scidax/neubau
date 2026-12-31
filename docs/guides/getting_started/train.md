# Train a network
A `Network` is a `torch.nn.Module`, so it trains with plain PyTorch: your loop, your optimiser, your loss. This guide has a
complete loop and shows what's different in neubau.

- [A training loop](#a-training-loop)
- [On a GPU](#on-a-gpu)
- [Freeze parts](#freeze-parts)
- [Train several networks together](#train-several-networks-together)
- [Stop and go on](#stop-and-go-on)
- [A complete example](#a-complete-example)

## A training loop
This trains a small language model to predict the next token of made-up sequences:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

torch.manual_seed(0)
spec = ModelFactorySpec(vocab_size=50, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16)
lm = build_default_lm(spec)
optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-2)


def next_batch() -> torch.Tensor:
    """Sequences that count up from a random token, which are easy to learn."""
    start = torch.randint(0, 50, (16, 1))
    return (start + torch.arange(16)) % 50


lm.train()
for step in range(100):
    input_ids = next_batch()
    logits = lm(
        input_ids=input_ids,
        pad_mask=torch.zeros_like(input_ids, dtype=torch.bool),
        causal_mask=make_causal_mask(16),
    )["logits"]
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 50), input_ids[:, 1:].reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(loss.item() < 1.0)
```
```text
True
```
Only two things differ from other PyTorch models: inputs go in by name, and the outputs are a dict.

`lm.eval()` switches the dropout off, and `torch.no_grad()` saves the memory of the gradients, as usual. Learning-rate
schedulers, gradient clipping, `torch.autocast` and gradient accumulation work as with every module.

## On a GPU
Move the network and the inputs to the same device:
```python
device = "cuda" if torch.cuda.is_available() else "cpu"
lm.to(device)
input_ids = next_batch().to(device)
```
If an input is on another device, the network raises a `ValueError` that names it. To make the training faster or use
less memory, see [optimisation and speed](../advanced/performance.md).

## Freeze parts
Each part is a node, so you can freeze it by its key:
```python
lm.nodes["text_encoder_0"].model.requires_grad_(False)
optimizer = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=1e-3)
print(sum(p.requires_grad for p in lm.nodes["text_encoder_0"].model.parameters()))
```
```text
0
```
`freeze_network(network)` from `neubau.utils` freezes all of it and switches it to evaluation. Frozen weights stay frozen
when the network is saved and loaded.

## Train several networks together
Networks can [share nodes](shared_nodes.md). `collect_unique_parameters` lists every shared weight once, where joining the
parameters of the networks would list it twice:
```python
from neubau.factories import FactoryState, build_default_multi_token_lm
from neubau.utils import collect_unique_parameters

state = FactoryState()
lm = build_default_lm(spec, state)
multi_token_lm = build_default_multi_token_lm(spec, state)
optimizer = torch.optim.AdamW(collect_unique_parameters([lm, multi_token_lm]), lr=1e-3)
```

## Stop and go on
Save the network and the state of the optimiser, and load both to go on:
```python
from neubau import Network, load_optimizer_state, save_optimizer_state

optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-3)
network_id = lm.save()
save_optimizer_state(lm, optimizer, "optimizer")

resumed = Network.load(network_id).train()
resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
load_optimizer_state(resumed, resumed_optimizer, "optimizer")
```
The new optimiser has to train the same weights as the saved one. The step, a scheduler and the position in your data belong to your training
script, for example in a file written with `torch.save`. The [guide to saving](save_and_load.md) explains the files.

## A complete example
[`examples/mnist_example.py`](../../../examples/mnist_example.py) trains a small image classifier with a mixture of
experts on MNIST, prints its summary, saves it, loads it again and evaluates it. It needs a clone of the repo and
TorchVision:
```bash
git clone https://github.com/scidax/neubau.git && cd neubau
```
```bash
poetry install --with examples
```
```bash
poetry run python examples/mnist_example.py
```
The data goes to `.data/` and the saved parts to `.parts/mnist_example/`, both in the repo.

**Next:** [save and load](save_and_load.md), or [record what a node was trained on](../advanced/training_history.md).
