# Generate text
How to extend prompts with a language model: greedily or by sampling, one prompt or many.

- [The first tokens](#the-first-tokens)
- [Choose how tokens are picked](#choose-how-tokens-are-picked)
- [Stop at a token](#stop-at-a-token)
- [More prompts than fit into memory](#more-prompts-than-fit-into-memory)
- [Faster on a GPU](#faster-on-a-gpu)

## The first tokens
`generate` takes token IDs, so a tokenizer has to turn your text into numbers first. Prompts of different lengths are
filled up on the right, and `pad_mask` marks the filling with `True`:
```python
import torch

from neubau import generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()

prompts = torch.tensor([[5, 8, 13, 21], [3, 4, 0, 0]])
pad_mask = torch.tensor([[False, False, False, False], [False, False, True, True]])
tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=8)
print(tokens.shape)
```
```text
torch.Size([2, 8])
```
`tokens` holds the new tokens only, without the prompts. The model has to be in evaluation mode (`lm.eval()`), and the
prompt and the new tokens together have to fit into its `max_seq_len`.

This works with the language models of the [factories](ready_made_networks.md), with
[published models](published_models.md), and with your own if they have the same inputs.

## Choose how tokens are picked
| I want ... | Setting |
|---|---|
| Always the most likely token | The default |
| More varied text | `temperature=0.8`, higher values vary more |
| Only the 20 most likely tokens | `top_k=20`, together with a temperature |
| Only the most likely tokens that make up 90 % | `top_p=0.9`, together with a temperature |
| The same text every time | `generator=torch.Generator().manual_seed(0)` |

```python
tokens, stopped = generate(
    lm, prompts, pad_mask=pad_mask, max_new_tokens=8, temperature=0.8, top_p=0.9,
    generator=torch.Generator().manual_seed(0),
)
```

## Stop at a token
Models mark the end of a text with a token. Pass it as `stop_token`, and `stopped` tells which of the returned positions
come after the end:
```python
tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=8, stop_token=2)
texts = [row[~done].tolist() for row, done in zip(tokens, stopped)]
```
To stop at a word, after a line, or to answer the model and let it go on, see
[control the generation](../advanced/control_generation.md).

## More prompts than fit into memory
Pass all prompts at once and choose how many run at the same time. As soon as one is done, the next takes its place:
```python
many = torch.randint(3, 100, (10, 4))
tokens, _ = generate(
    lm, many, pad_mask=torch.zeros_like(many, dtype=torch.bool), max_new_tokens=8, max_batch_size=4
)
print(tokens.shape)
```
```text
torch.Size([10, 8])
```

## Faster on a GPU
Move the model and the prompts to the GPU and compile the steps. The first call then takes a while, the others are much
faster:
```python no-run
from neubau import KVCache

lm.to("cuda")
cache = KVCache(lm, batch_size=2, max_len=16)  # the prompt and the new tokens have to fit into max_len
cache.compile()
tokens, _ = generate(lm, prompts.to("cuda"), pad_mask=pad_mask.to("cuda"), max_new_tokens=8, cache=cache)
```
[Faster generation](../advanced/faster_generation.md) explains the cache and everything else that saves time or memory.
