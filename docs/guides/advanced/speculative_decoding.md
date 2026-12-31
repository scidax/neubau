# Speculative decoding
A small model, the **draft**, proposes several tokens, and the large model checks them all in one call. Where the draft is
right, one call of the large model gives several tokens. The text stays the one of the large model.

- [Use a draft](#use-a-draft)
- [Does it pay off?](#does-it-pay-off)
- [Limits](#limits)

## Use a draft
Both models need the same vocabulary, inputs and device:
```python
import torch

from neubau import DraftStatistics, generate
from neubau.factories import ModelFactorySpec, build_default_lm

large = build_default_lm(
    ModelFactorySpec(vocab_size=100, d_model=64, num_heads=4, d_ff=128, num_encoder_layers=4, max_seq_len=64)
).eval()
small = build_default_lm(
    ModelFactorySpec(vocab_size=100, d_model=16, num_heads=2, d_ff=32, num_encoder_layers=1, max_seq_len=64)
).eval()
prompts = torch.randint(0, 100, (2, 8))
no_padding = torch.zeros_like(prompts, dtype=torch.bool)

statistics = DraftStatistics()
tokens, _ = generate(
    large, prompts, pad_mask=no_padding, max_new_tokens=16, draft=small, draft_tokens=4, draft_statistics=statistics
)
greedy, _ = generate(large, prompts, pad_mask=no_padding, max_new_tokens=16)
print(torch.equal(tokens, greedy))
```
```text
True
```
With a temperature the tokens follow the distribution of the large model, but aren't the same ones as without a draft.

To compile both, make a cache for each and pass them as `cache` and `draft_cache`. They need room for `draft_tokens` more
positions than usual.

## Does it pay off?
`statistics.acceptance_rate` tells how many proposals the large model kept. It pays off if

- the draft is right often, for example a small model of the same family or one distilled from the large one,
- the draft is much faster, and
- the large model is so large that reading its weights takes most of a step, which is typical for single sequences on a GPU.

With 4 draft tokens a call gives between 1 and 5 tokens. neubau hasn't measured the gain on a GPU yet, so compare both ways
with your models.

## Limits
A draft can't be combined with `stop`, `continuation`, `use_cache=False` or a cache with rolling windows. Several prompts,
a generator per prompt and more prompts than rows do work.

**Next:** [quantisation](quantisation.md) for a model that needs less memory.
