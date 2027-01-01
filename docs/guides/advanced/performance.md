# Optimisation and speed
How to make a network train faster and need less memory: the right versions, the right system and the settings that matter.

- [The short version](#the-short-version)
- [Versions and systems](#versions-and-systems)
- [CPU or GPU?](#cpu-or-gpu)
- [Compile](#compile)
- [Attention](#attention)
- [Less memory](#less-memory)
- [Outputs at some positions only](#outputs-at-some-positions-only)
- [How to set them](#how-to-set-them)
- [Measure](#measure)

## The short version
For a language model on an NVIDIA GPU, in this order:
1. **bfloat16:** run the network under `torch.autocast`
2. **Padding on the right only:** `padding_side="right"`
3. **Compile:** `lm.compile()`, with batches of one shape
4. **[Pack](packed_documents.md) short documents** instead of filling rows up, with `attention_kernel="flex"`

```python no-run
import torch

from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(...)).to("cuda")
lm.set_run_settings(padding_side="right")
lm.compile()

for batch in batches:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = lm(**batch)["logits"]
        ...
```
For generating text see [faster generation](faster_generation.md).

**The graph itself costs next to nothing.** A dense language model takes the same time as one written by hand in PyTorch,
see the [speed report](../../architecture/reports/speed.md#next-to-plain-pytorch).

## Versions and systems
| | Recommendation |
|---|---|
| PyTorch | 2.13 or newer. neubau works from 2.10 on, but [sharded mixtures](several_devices.md) and [exports of any length](export.md) need 2.13 |
| Python | 3.12 to 3.14. It makes no difference for the speed of a network |
| System | Linux for NVIDIA GPUs. Every change is tested there |
| GPU | bfloat16 needs an RTX 30 or newer. The measurements come from an RTX 4070 and an RTX 4090 |
| Apple GPUs | Training and generating work. The fastest kernels exist for CUDA only |

## CPU or GPU?
Small networks with small batches are often faster on the CPU, since starting a computation on a GPU takes longer than the
computation itself. Transformers with a `d_model` of some hundred belong on a GPU. If in doubt, time a hundred steps on
both.

On a CPU, `torch.set_num_threads` sets the threads. For tiny networks one thread can be the fastest.

## Compile
`lm.compile()` compiles a network in place, `torch.compile(lm)` returns a compiled one. The first step takes seconds to
minutes, later ones are faster.
- **Keep the shapes the same.** Each new batch size or length compiles again. Fill batches up to one length, and drop the
  last incomplete one
- **Mixtures of experts** break the graph into parts with the standard dispatch, see
  [compile a mixture](mixtures_of_experts.md#compile-it)
- **Changing a run setting** compiles again once, changing it back doesn't
- **While you search for an error,** don't compile. Some checks of the inputs only run uncompiled

## Attention
| Your batches | Setting | Why |
|---|---|---|
| Padding on the right, or none | `padding_side="right"` | Allows PyTorch's fastest kernels, as no mask has to be built |
| Padding anywhere | The default, `padding_side="any"` | Always correct |
| Packed documents, sliding windows or left padding | `attention_kernel="flex"`, compiled on a CUDA GPU | Skips what a token can't see. 1.1 to 1.6 times as fast on an RTX 4090, but slower on an RTX 4070, so [measure it](#measure) |

With `padding_side="right"` neubau checks the first batches for padding elsewhere and raises an error if it finds some.
`right_padding_check="always"` checks all of them, `"off"` none.

`attention_kernel="flex"` needs `attention_dropout_p=0.0` and a compiled network. Where it can't run, the layer uses the
usual kernel and warns once.

For packed documents there is also `attention_kernel="varlen"`, which needs no compiling and takes rows of any length
([packed documents](packed_documents.md#faster-on-a-gpu)). On an RTX 4070 it was as fast as flex attention when compiled, and
1.1 to 1.7 times as fast as the default without compiling.

## Less memory
| I can ... | How | Cost |
|---|---|---|
| Compute activations twice instead of keeping them | `activation_checkpointing=True` | More time per step |
| Use bfloat16 | `torch.autocast` | None on a recent GPU |
| Use smaller batches and add up their gradients | Several backward passes per optimiser step | Smaller steps use the GPU less well |
| Train only a few weights | [Low-rank adapters](low_rank_adapters.md) | The model itself stays as it is |
| Spread the network over several GPUs | [Several devices](several_devices.md) | Time to send weights around |
| Generate with fewer bits | [Quantisation](quantisation.md), an [8-bit cache](faster_generation.md#less-memory) | Some accuracy |
| Compute an output only where it's read | [`outputs_at`](#outputs-at-some-positions-only) | None |

## Outputs at some positions only
Often only some positions of an output are read: the logits after the last token, or a value where an agent acts.
`outputs_at` takes the positions first, then the inputs of a call:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
inputs = {
    "input_ids": torch.randint(0, 100, (4, 16)),
    "pad_mask": torch.zeros(4, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
with torch.no_grad():
    last = lm.outputs_at(torch.full((4,), 15), **inputs)["logits"]
    whole = lm(**inputs)["logits"]
print(last.shape, whole.shape, torch.allclose(last, whole[:, 15], atol=1e-5))
```
```text
torch.Size([4, 100]) torch.Size([4, 16, 100]) True
```
- **The result is the same** as picking the positions from a call's outputs, up to rounding
- **What it saves** is the end of the network: the final norm and the projection onto the vocabulary run for the chosen
  positions only. The layers before still compute every position, as they attend among them
- **Positions** are `(batch,)` for one per sequence or `(batch, count)` for several, which gives `(batch, count, ...)`
- **Some outputs** as a second argument: `lm.outputs_at(positions, ["logits"], **inputs)`
- **`generate` does this itself** for its prompts
- **A node of your own** takes part once it [says that it works position by position](../getting_started/custom_nodes.md#work-position-by-position)

## How to set them
These options are **run settings**: they change how a network computes, but not its result or its weights. Set them any time,
for all nodes or for some:
```python
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(num_encoder_layers=2))
lm.set_run_settings(activation_checkpointing=True, padding_side="right")
lm.set_run_settings(nodes=["text_encoder_1"], activation_checkpointing=False)
print(lm.run_settings)
```
```text
{'activation_checkpointing': True, 'padding_side': 'right', 'right_padding_check': 'first'}
```
They belong to the network, so two networks that share a layer can run it with different ones, and they're saved with the
network. The [reference](../reference/run_settings.md) lists them all.

## Measure
- Leave out the first steps, which compile and warm up
- On a GPU call `torch.cuda.synchronize()` before you read the clock, as the GPU works on while Python goes on
- `torch.cuda.max_memory_allocated()` gives the highest memory of a run
- Change one thing at a time, and repeat a measurement to see how much it varies

neubau's own [benchmarks](../../architecture/reports/speed.md#measure-it-yourself) compare it with plain PyTorch and the
attention kernels with each other on your machine.

**Next:** [packed documents](packed_documents.md) to spend no positions on padding, or [several devices](several_devices.md)
when one GPU isn't enough.
