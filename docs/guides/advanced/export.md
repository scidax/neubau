# Export
Write a network to a file that runs with PyTorch alone, without neubau and without your code.

- [Export a network](#export-a-network)
- [Inputs of any size](#inputs-of-any-size)
- [Limits](#limits)

## Export a network
Pass an example of the inputs and a path:
```python
import torch

from neubau import export_network
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
inputs = {
    "input_ids": torch.randint(0, 100, (2, 16)),
    "pad_mask": torch.zeros(2, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
export_network(lm, inputs, "lm.pt2")

# Elsewhere, with PyTorch only
program = torch.export.load("lm.pt2").module()
print(torch.allclose(program(**inputs)["logits"], lm(**inputs)["logits"], atol=1e-5))
```
```text
True
```
[Quantised](quantisation.md) networks can be exported as well.

## Inputs of any size
Such a program only takes inputs of the size of the example. For others:
- `any_batch=True` allows any number of sequences
- `any_length=True` allows sequences of any length up to the one the model was built for. It's for models with causal layers
  and needs PyTorch 2.13 or newer

```python no-run
export_network(lm, inputs, "lm.pt2", any_batch=True, any_length=True)
```
The example then needs at least two sequences and two tokens.

## Limits
- **Mixtures of experts** have to run with a fixed dispatch: `lm.set_run_settings(dispatch="fixed")`
- **There's no key-value cache** in the program, so generating text with it computes the whole text again for each token
- **For the weights alone,** `torch.save(lm.state_dict(), path)` works as with every PyTorch module, and
  [published models](../getting_started/published_models.md#give-the-weights-back) can go back to Transformers
