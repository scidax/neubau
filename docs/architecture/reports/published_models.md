# Published models
Whether GPT-2, Llama and the other published models compute in neubau what they compute in Hugging Face Transformers, and
what quantised weights change. How to load them is in
[published models](../../guides/getting_started/published_models.md).

- [Setup](#setup)
- [Small models of every layout](#small-models-of-every-layout)
- [GPT-2 with its published weights](#gpt-2-with-its-published-weights)
- [Quantised weights](#quantised-weights)

## Setup
| Measurement | Hardware | Software | Date |
|---|---|---|---|
| Small models of every layout | CPU of a GitHub runner | Python 3.14, PyTorch 2.16.0, Transformers 5.27.1, neubau `bcb59a2` | 26 December 2026 |
| GPT-2, LAMBADA | NVIDIA RTX 4070, and a CPU for the 4-bit weights | neubau before 0.3.0 | December 2026 |

## Small models of every layout
**All 183 comparisons with Transformers pass**, in 18 seconds, with every push to the repo. They build small models with
random weights in both libraries, copy the weights and compare the outputs to 1e-5:

| Compared | For |
|---|---|
| The logits, for eager and `sdpa` attention and for different paddings | GPT-2, Llama, Mistral, Qwen2, Qwen3, Phi-3 and Phi-4-mini |
| Scaled rotary positions | Linear, Llama 3.1, dynamic, YaRN and LongRoPE |
| Sliding windows shorter than the sequences | Mistral, Qwen2, Qwen3 and Phi-3 |
| Logits with a key-value cache against Transformers' whole sequence, and against its cache where the frequencies change | The layouts of Llama |
| The tokens of greedy generation, compiled and not | The layouts of Llama, except Phi-3 with LongRoPE |
| Weights exported by neubau and loaded into Transformers | All |
| Where each dropout acts | GPT-2 |

Phi-3's generation with LongRoPE is left out, because the libraries differ on purpose: Transformers computes the whole
sequence again once it outgrows the original context, neubau keeps the cached keys.

## GPT-2 with its published weights
**neubau's GPT-2 (124M parameters) gives Transformers' logits up to rounding.** Over 512 passages of LAMBADA:

| Compared | Same most likely token | Largest difference of a logit | Mean KL divergence | Mean loss |
|---|---:|---:|---:|---:|
| Transformers in float32 | | | | 3.62579 |
| neubau in float32, against it | 100 % | 0.0098 | | 3.62579 |
| Transformers in bfloat16, against float32 | 88.58 % | | 0.01830 | 3.64071 |
| neubau in bfloat16, against float32 | 88.37 % | | 0.01827 | 3.64068 |

So in bfloat16 both lose equally little. TF32 was off for the comparison in float32.

## Quantised weights
How often GPT-2 with quantised weights keeps the most likely token of its bfloat16 model:

| Weights | Same most likely token | Measured on |
|---|---:|---|
| Layers in 8 bits | 91.7 % | 256 passages, RTX 4070 |
| Layers and head in 8 bits | 77.9 % | The same |
| Layers in 8 bits, head in 4 bits | 18 % | The same |
| Layers in 4 bits, groups of 128 | 77.7 % | 8 passages, CPU |
| Layers in 4 bits, groups of 32 | 81.0 % | The same |

The head costs the most, because GPT-2's last hidden states have a few very large features that magnify every rounding.

**Keeping a few features unquantised recovers most of the loss of 4-bit weights.** On 32 passages of LAMBADA, Qwen3 1.7B
with layers in 4 bits and groups of 128 had a mean KL divergence of 0.84 from its unquantised model. With 16 outlier
features per layer and fitted scales it was 0.11. The outlier features did more than the fitted scales in every model
measured, and add 1 to 3 % to the size of the weights. [Quantisation](../../guides/advanced/quantisation.md) explains both.
