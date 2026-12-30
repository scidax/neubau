# Packed documents
Short documents of different lengths waste time: every row is filled up to the longest one. Pack several documents into a
row instead. Each one still gets the outputs it would get alone, and on an RTX 4090 a training computed 1.8 to 1.9 times
as many real tokens per second ([speed report](../../architecture/reports/speed.md#packed-documents)).

- [Pack and train](#pack-and-train)
- [The loss](#the-loss)
- [Faster on a GPU](#faster-on-a-gpu)
- [With a cache](#with-a-cache)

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
says why. Its speed isn't measured yet ([roadmap](../../planning/roadmap.md)), so time your own training with both.

## With a cache
`KVCache(lm, ..., documents=True)` takes the input as well, so a row of the [cache](faster_generation.md) can hold several
documents. A call without it goes on with the last document of each row.
