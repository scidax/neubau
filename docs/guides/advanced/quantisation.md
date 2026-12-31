# Quantisation
Store the weights of a trained model in 8 or 4 bits. It then needs a fraction of the memory, and a large model generates
single sequences faster.

- [Quantise a model](#quantise-a-model)
- [8 or 4 bits?](#8-or-4-bits)
- [Keep more accuracy](#keep-more-accuracy)
- [The output head](#the-output-head)
- [Limits](#limits)

## Quantise a model
```python
import torch

from neubau import QuantizedLinear, generate, quantize
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(
    ModelFactorySpec(vocab_size=100, d_model=128, num_heads=4, d_ff=256, num_encoder_layers=2, max_seq_len=16)
).eval()
small = quantize(lm, bits=8, copy=True)  # without copy=True it changes lm itself
print(sum(isinstance(module, QuantizedLinear) for module in small.modules()), "linear layers in 8 bits")

prompts = torch.tensor([[5, 8, 13, 21]])
tokens, _ = generate(small, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=8)

network_id = small.save()  # saves and loads like any network
```
```text
8 linear layers in 8 bits
```
All linear weights are quantised: attention, feed-forward layers, experts and an output layer of its own. Embeddings,
norms and routers stay as they are.

## 8 or 4 bits?
| | 8 bits | 4 bits |
|---|---|---|
| Size next to bfloat16 | About a half | A bit more than a quarter |
| Accuracy | Close to the original | Visibly worse for small models, much better with [calibration](#keep-more-accuracy) |
| Speed of one sequence, Qwen3 4B on an RTX 4070 | 72.7 tokens per second | 139 tokens per second |
| The same in bfloat16 | 54.4 | 54.4 |
| Speed of many sequences | Half as fast in large models | About as fast as bfloat16 in GPT-2 |

The gain for one sequence needs a [compiled cache](faster_generation.md#compile-the-steps). The reports have more on
[speed](../../architecture/reports/speed.md#generation) and
[accuracy](../../architecture/reports/published_models.md#quantised-weights).

In 4 bits the weights are quantised in groups of 128 inputs, so the inputs of every layer have to be a multiple of 128.
Smaller groups with `group_size=32` are more accurate and take more memory.

## Keep more accuracy
Some features of a model have very large values, and rounding their weights does most of the damage. Pass some real inputs
as `calibration`, and `quantize` finds and spares them:
```python
from neubau.utils import make_causal_mask

calibration = [
    {
        "input_ids": torch.randint(0, 100, (4, 16)),  # use real texts here
        "pad_mask": torch.zeros(4, 16, dtype=torch.bool),
        "causal_mask": make_causal_mask(16),
    }
]
better = quantize(lm, bits=4, copy=True, outlier_features=8, fit_scales=True, calibration=calibration)
```
- `outlier_features` keeps the weights of that many inputs per layer unquantised. This helps the most
- `fit_scales` chooses the scales so that the outputs change the least

With Qwen3 1.7B in 4 bits, 16 outlier features and fitted scales cut the distance to the original model from 0.84 to 0.11
(KL divergence).

## The output head
Many models use the embedding as the output layer too. Such a head stays unquantised unless you pass `tied_heads=True`. It
reacts the most to rounding, so a good compromise is a head in 8 bits and layers in 4:
```python
mixed = quantize(lm, bits=8, nodes="lm_head", tied_heads=True, copy=True)
quantize(mixed, bits=4)
print(sorted({module.bits for module in mixed.modules() if isinstance(module, QuantizedLinear)}))
```
```text
[4, 8]
```

## Limits
- It's for inference. Quantised layers don't train, take no [adapters](low_rank_adapters.md) and can't be
  [transformed](transform_and_grow.md). Do all of that before
- Files in the formats of other tools, such as GGUF, are neither read nor written. [Export](export.md) gives you a file that
  runs with PyTorch alone

**Next:** [export](export.md) the model into a file that runs without neubau.
