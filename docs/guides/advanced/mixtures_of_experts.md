# Mixtures of experts
A mixture has several feed-forward networks, the **experts**, and a **router** that sends each token to a few of them.
The model gets more weights, while each token costs about the same.

- [Build one](#build-one)
- [The settings that matter](#the-settings-that-matter)
- [Is every expert used?](#is-every-expert-used)
- [Compile it](#compile-it)
- [Pools of experts that layers share](#pools-of-experts-that-layers-share)
- [From a dense model](#from-a-dense-model)

## Build one
```python
import torch

from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_lm
from neubau.utils import make_causal_mask

base = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16)
lm = build_moe_lm(MoeFactorySpec(base=base, num_experts=4))

inputs = {
    "input_ids": torch.randint(0, 100, (8, 16)),
    "pad_mask": torch.zeros(8, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
print(lm(**inputs)["logits"].shape)
```
```text
torch.Size([8, 16, 100])
```
Every token uses the two experts with the highest score. The network has three groups of layers: its own for the input,
shared ones in the middle, and its own for the output. Set their depth with `num_input_layers`,
`num_shared_encoder_layers` and `num_output_layers`, by default 1 each, so `num_encoder_layers` of the base isn't used. `build_sparse_top2_moe_ffn_nodes` from `neubau.builders` builds
such a mixture for layers you link yourself.

## The settings that matter
| Setting of `MoeFactorySpec` | Meaning |
|---|---|
| `num_experts` | How many experts each mixture has |
| `capacity_factor` | How many tokens an expert takes: 1.25 allows a quarter more than an even share, tokens beyond that skip this expert. 0 means no limit |
| `use_noisy_gating` | Adds learned noise to the scores in training, so that the router tries more experts |
| `input_jitter_eps` | Varies the input of the router a little in training, for the same reason |
| `router_dtype` | The precision of the router. `"fp32"` also under autocast, as small differences change the choice |
| `dispatch` | How the tokens get to the experts, see [below](#compile-it) |

**While a model generates there's no limit,** as dropped tokens would depend on the other sequences of the batch.

## Is every expert used?
Let the mixtures count:
```python
from neubau.node_types import SparseTopKMoELayerNode

lm.train()
lm.enable_statistics(types=SparseTopKMoELayerNode)
lm(**inputs)
for name, counts in lm.statistics().items():
    print(name, counts["tokens"], "tokens,", len(counts["expert_tokens"]), "experts")
```
```text
text_input_processing_ffn_moe_ffn_0 128 tokens, 4 experts
shared_core_ffn_moe_ffn_0 128 tokens, 4 experts
text_output_processing_ffn_moe_ffn_0 128 tokens, 4 experts
```
`expert_tokens` has the tokens of each expert, and `dropped_tokens` those it had no room for. If one expert takes most of
them, try noise or jitter. If many are dropped, raise the `capacity_factor`.

## Compile it
| `dispatch` | What it does | Use it |
|---|---|---|
| `"grouped"` | Sorts the tokens by expert and runs all experts together | The default, for training and evaluation without `torch.compile` |
| `"fixed"` | Gives each expert a block of a fixed size, so that nothing depends on the data | To compile the whole network into one graph, or to [export](export.md) it |
| `"loop"` | Runs one expert after the other | To compare or to debug |

```python no-run
lm.set_run_settings(dispatch="fixed")
compiled = torch.compile(lm, fullgraph=True)
```
All three give the same outputs up to rounding, and you can switch at any time. `"fixed"` also computes the empty places of
the blocks, which makes it slower on most GPUs, see the
[speed report](../../architecture/reports/speed.md#next-to-plain-pytorch). With `"grouped"` a compiled network works too,
but in several graphs.

## Pools of experts that layers share
In a **population** all layers choose from one pool. Its experts are whole encoder layers with their own attention:
```python
from neubau.factories import PopulationFactorySpec, build_population_lm

population = build_population_lm(PopulationFactorySpec(base=base, num_experts=6, top_k=2))
print(population(**inputs)["logits"].shape)
```
```text
torch.Size([8, 16, 100])
```

## From a dense model
`dense_to_moe` turns the feed-forward layers of a trained model into a mixture whose experts start as copies of them, so
the outputs stay the same. See [transform and grow](transform_and_grow.md) and
[extend a model](extend_a_model.md#add-experts).

To put experts on several GPUs, see [several devices](several_devices.md#experts-on-devices-of-their-own).
