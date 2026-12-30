# Published models
How to load GPT-2, Llama, Mistral, Qwen or Phi with their published weights as a graph of nodes, and give the weights back
to Hugging Face Transformers.

- [Which models work](#which-models-work)
- [Load GPT-2](#load-gpt-2)
- [Load Llama and its relatives](#load-llama-and-its-relatives)
- [Give the weights back](#give-the-weights-back)
- [What to do with it](#what-to-do-with-it)

## Which models work
| Models | Function | Class in Transformers |
|---|---|---|
| GPT-2, all sizes | `build_gpt2_lm` | `GPT2LMHeadModel` |
| Llama, and others in its layout | `build_llama_lm` | `LlamaForCausalLM` |
| Mistral | `build_mistral_lm` | `MistralForCausalLM` |
| Qwen2 and Qwen2.5 | `build_qwen2_lm` | `Qwen2ForCausalLM` |
| Qwen3 | `build_qwen3_lm` | `Qwen3ForCausalLM` |
| Phi-3 and Phi-4 | `build_phi3_lm` | `Phi3ForCausalLM` |

Only the dense text models work, not those with mixtures of experts or images. Up to rounding they give the outputs of
Transformers, which the [report](../../architecture/reports/published_models.md) shows.

## Load GPT-2
neubau doesn't download anything and needs no package of Hugging Face. You read the weights and pass them on:
1. Download `model.safetensors` from [the page of GPT-2](https://huggingface.co/openai-community/gpt2/tree/main)
2. Install the package that reads it: `pip install safetensors`
3. Build the model:

```python no-run
import torch
from safetensors.torch import load_file

from neubau.factories import build_gpt2_lm
from neubau.utils import make_causal_mask

gpt2 = build_gpt2_lm(load_file("model.safetensors")).eval()

input_ids = torch.tensor([[15496, 11, 616, 3290, 318]])  # "Hello, my dog is"
pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)  # True marks padding
with torch.no_grad():
    logits = gpt2(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(5))["logits"]
print(logits.shape)  # torch.Size([1, 5, 50257])
```
The defaults are those of the smallest GPT-2 with 124M weights. For another size pass its values, for example
`n_layer=24, n_head=16, n_embd=1024` for GPT-2 medium. If you have Transformers installed,
`GPT2LMHeadModel.from_pretrained("gpt2").state_dict()` gives you the weights as well.

## Load Llama and its relatives
These functions take the values of the model's `config.json` under the same names. The block below builds a tiny model with
random weights, which stands in for a downloaded one:
```python
import torch

from neubau import generate
from neubau.factories import build_llama_lm, llama_state_dict

config = dict(
    vocab_size=100,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    rms_norm_eps=1e-5,
)
weights = llama_state_dict(build_llama_lm(**config))  # in place of load_file("model.safetensors")
llama = build_llama_lm(weights, **config).eval()

prompts = torch.tensor([[1, 15, 27]])
tokens, _ = generate(llama, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=4)
print(tokens.shape)
```
```text
torch.Size([1, 4])
```
- **Large models come in several files.** Read each with `load_file` and join the dicts
- **The tokenizer** comes from the model's page, for example with `AutoTokenizer` of Transformers
- **Long contexts:** scaled rotary positions work as in Transformers (`rope_type` `llama3`, `linear`, `dynamic`, `yarn`
  and `longrope`). `max_seq_len` allows inputs that are longer than `max_position_embeddings`
- **An option neubau doesn't know** raises an error, so you never get a model that computes something else

## Give the weights back
`gpt2_state_dict`, `llama_state_dict` and `phi3_state_dict` return the weights under the names of Transformers.
`llama_state_dict` is also the one for Mistral and Qwen:
```python
weights = llama_state_dict(llama)
print(sorted(weights)[:3])
```
```text
['lm_head.weight', 'model.embed_tokens.weight', 'model.layers.0.input_layernorm.weight']
```
Transformers loads them with `LlamaForCausalLM(config).load_state_dict(weights)`.

## What to do with it
| I want to ... | Guide |
|---|---|
| Generate text | [Generate text](generate_text.md) |
| Fine-tune it with small adapters | [Low-rank adapters](../advanced/low_rank_adapters.md) |
| Add layers or experts without a second copy | [Extend a model](../advanced/extend_a_model.md) |
| Make it smaller | [Quantisation](../advanced/quantisation.md) |
