# Control the generation
Stop where you want, answer the model and let it go on, get the probability of each token, or continue one prompt in
several ways.

- [Stop at your own condition](#stop-at-your-own-condition)
- [Conversations and agents](#conversations-and-agents)
- [Log-probabilities](#log-probabilities)
- [Several answers to one prompt](#several-answers-to-one-prompt)

## Stop at your own condition
`stop` is called after each new token, with the index of the prompt and the tokens generated so far. Return `True` to end
the sequence:
```python
import torch

from neubau import KVCache, generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
prompts = torch.tensor([[5, 8, 13, 21], [3, 4, 0, 0]])
pad_mask = torch.tensor([[False, False, False, False], [False, False, True, True]])


def three_tokens(index: int, segment: list[int]) -> bool:
    return len(segment) == 3  # or decode the tokens and look for a word


tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=8, stop=three_tokens)
print((~stopped).sum(dim=1).tolist())
```
```text
[3, 3]
```
`max_new_tokens` also takes a list with a number for each prompt.

## Conversations and agents
`continuation` is called when a sequence stops. Return the tokens of the answer, and the model reads them and goes on. Return
`None` to end it. The model doesn't have to read the conversation again, and the other sequences don't wait:
```python
turns = [0, 0]


def answer(index: int, segment: list[int]) -> list[int] | None:
    turns[index] += 1
    return [1, 2] if turns[index] == 1 else None  # an answer after the first turn, then the end


tokens, stopped = generate(
    lm,
    prompts,
    pad_mask=pad_mask,
    max_new_tokens=[6, 4],  # counts the generated tokens, not the answers
    stop=three_tokens,
    continuation=answer,
    cache=KVCache(lm, batch_size=2, max_len=16),  # needs room for the prompt, the texts and the answers
)
print(tokens[:, 3:5].tolist(), (~stopped).sum(dim=1).tolist())
```
```text
[[1, 2], [1, 2]] [8, 6]
```
The returned tokens contain the answers at their place. A sequence also stops when its row of the cache is full.

## Log-probabilities
`return_log_probs=True` returns the log-probability of each generated token, for example for reinforcement learning:
```python
tokens, stopped, log_probs = generate(
    lm, prompts, pad_mask=pad_mask, max_new_tokens=8, temperature=0.8, return_log_probs=True
)
print(log_probs.shape, bool((log_probs <= 0).all()))
```
```text
torch.Size([2, 8]) True
```
They're taken after the temperature and before `top_k` and `top_p`. They are 0 after the end of a sequence, and NaN at
tokens that came from `continuation`.

## Several answers to one prompt
To score several continuations of one context, as in a multiple-choice test, compute the context once and copy its row:
```python
from neubau.utils import make_causal_mask

context = torch.tensor([[5, 8, 13, 21]])
answers = torch.tensor([[7, 9], [7, 11], [30, 2]])

cache = KVCache(lm, batch_size=3, max_len=16)
with torch.no_grad():
    with cache.for_rows([0]):
        first = cache.network(
            input_ids=context, pad_mask=torch.zeros_like(context, dtype=torch.bool), causal_mask=make_causal_mask(4)
        )["logits"][:, -1:]
    cache.copy_rows([0, 0], [1, 2])
    rest = cache.network(
        input_ids=answers, pad_mask=torch.zeros_like(answers, dtype=torch.bool), causal_mask=make_causal_mask(2)
    )["logits"]

logits = torch.cat([first.expand(3, -1, -1), rest[:, :-1]], dim=1)
scores = logits.log_softmax(-1).gather(-1, answers[..., None]).sum(dim=(1, 2))
print(scores.shape)
```
```text
torch.Size([3])
```
The highest score is the most likely answer. `copy_rows(parents, range(batch_size))` reorders the rows after each step,
which is what a beam search needs.

**Next:** [speculative decoding](speculative_decoding.md), where a small model drafts for a large one.
