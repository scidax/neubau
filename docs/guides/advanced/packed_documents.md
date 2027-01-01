# Packed documents
Short documents of different lengths waste time: every row is filled up to the longest one. Pack several documents into a
row instead. Each one still gets the outputs it would get alone, and on an RTX 4090 a training computed 1.8 to 1.9 times
as many real tokens per second ([speed report](../../architecture/reports/speed.md#packed-documents)).

- [Pack and train](#pack-and-train)
- [The loss](#the-loss)
- [Faster on a GPU](#faster-on-a-gpu)
- [With a cache](#with-a-cache)
- [One prompt, several replies](#one-prompt-several-replies)

## Pack and train
Build the model with `documents=True`. It then takes one more input, which says which document each token belongs to:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

spec = ModelFactorySpec(
    vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16,
    positional_encoding="learned", documents=True,
)
lm = build_default_lm(spec).eval()

first, second = torch.randint(0, 100, (1, 6)), torch.randint(0, 100, (1, 10))
packed = {
    "input_ids": torch.cat([first, second], dim=1),
    "documents": torch.tensor([[0] * 6 + [1] * 10]),  # the document of each token
    "pad_mask": torch.zeros(1, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
logits = lm(**packed)["logits"]

# The first document alone, padded to the same length
alone = lm(
    input_ids=torch.cat([first, torch.zeros(1, 10, dtype=torch.long)], dim=1),
    pad_mask=torch.arange(16)[None] >= 6,
    causal_mask=make_causal_mask(16),
)["logits"]
print(torch.allclose(logits[:, :6], alone[:, :6], atol=1e-5))
```
```text
True
```
- Positions start again at 0 with each document, and a token only sees its own document
- The tokens of a document have to be next to each other
- Without the input `documents` the network works as usual, for example in `generate`
- With the rotary scalings `dynamic` and `longrope` a document's outputs depend on the longest document of the batch

If you link the network yourself, `build_text_input_group(..., documents=True)` adds the input and `build_lm_network` links
it.

## The loss
The last token of a document must not predict the first one of the next. Leave these places out:
```python
targets = packed["input_ids"][:, 1:].clone()
targets[packed["documents"][:, 1:] != packed["documents"][:, :-1]] = -100  # ignored by cross_entropy
loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 100), targets.reshape(-1), ignore_index=-100)
print(int((targets != -100).sum()))
```
```text
14
```

## Faster on a GPU
Compile the network and use flex attention, which skips the blocks of the other documents:
```python no-run
lm.set_run_settings(attention_kernel="flex")
lm.compile()
```
On an RTX 4090 this was 1.1 to 1.6 times as fast as the default, the more the longer the rows. Attention dropout has to be
0 for it. Keep all rows at the same length, since each new length compiles again.

If the rows' length changes from batch to batch, or you don't compile, use the variable-length kernel instead:
```python no-run
lm.set_run_settings(attention_kernel="varlen", padding_side="right")
```
It takes where each document starts instead of a mask, and computes nothing between documents. It needs:
- A CUDA GPU and half precision, for example bfloat16 autocast
- Padding on the right only, and attention dropout 0
- PyTorch 2.13 or later for sliding windows and for fewer key and value heads (`num_kv_heads`). PyTorch 2.10 has the
  kernel without them

Where one of these is missing, the layer uses the default kernel and warns with a `VarlenAttentionFallbackWarning` that
says why. On an RTX 4070 it was 1.1 to 1.7 times as fast as the default without compiling, and as fast as flex attention
when compiled ([speed report](../../architecture/reports/speed.md#packed-documents)).

## With a cache
`KVCache(lm, ..., documents=True)` takes the input as well, so a row of the [cache](faster_generation.md) can hold several
documents. A call without it goes on with the last document of each row.

## One prompt, several replies
Training on a preference pair, or on a group of sampled replies, runs the same prompt once per reply. Put the prompt into
the row once instead, with its replies after it. Build the model with `continuations=True` as well, and say for each
token which reply it belongs to, with 0 for the prompt:
```python
spec = ModelFactorySpec(
    vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16,
    positional_encoding="learned", documents=True, continuations=True,
)
lm = build_default_lm(spec).eval()

prompt, first_reply, second_reply = (torch.randint(0, 100, (1, length)) for length in (6, 4, 6))
shared = {
    "input_ids": torch.cat([prompt, first_reply, second_reply], dim=1),
    "documents": torch.zeros(1, 16, dtype=torch.long),  # one prompt with its replies
    "continuations": torch.tensor([[0] * 6 + [1] * 4 + [2] * 6]),  # 0 is the prompt
    "pad_mask": torch.zeros(1, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
logits = lm(**shared)["logits"]

# The prompt and the second reply in a row of their own, padded to the same length
alone = lm(
    input_ids=torch.cat([prompt, second_reply, torch.zeros(1, 4, dtype=torch.long)], dim=1),
    pad_mask=torch.arange(16)[None] >= 12,
    causal_mask=make_causal_mask(16),
)["logits"]
print(torch.allclose(logits[:, 10:], alone[:, 6:12], atol=1e-5))
```
```text
True
```
- A reply sees its prompt and itself, not the other replies, and its positions go on from the prompt's end
- Each reply's tokens have to be next to each other, after the prompt
- A row can hold several prompts with their replies: give each prompt and its replies one number in `documents`
- A sliding window counts these positions, so a reply's first tokens still see the end of the prompt
- Flex attention skips the blocks between the replies. The variable-length kernel can't share a prompt: with it, such
  rows use the default kernel and warn
- A `KVCache` refuses the input. To sample several replies after one prompt, use
  [`copy_rows`](control_generation.md#several-answers-to-one-prompt)

The prompt's last token predicts the first token of every reply. Score it against each of them, or start each reply with
a copy of the prompt's last token and leave the prompt's own last place out of the loss.

On an RTX 4070 with flex attention this trained 1.7 to 2.2 times as many reply tokens per second for pairs, and 2.7 to
3.9 times for groups of 8 ([speed report](../../architecture/reports/speed.md#shared-prompts)). Time your own rows with
`python -m benchmarks.attention run --cases continuations`.

**Next:** [optimisation and speed](performance.md#attention) for the attention kernels.
