# Faster generation
How to generate text faster and with less memory. All of it is about the **key-value cache**: it keeps what the attention
computed for earlier tokens, so that each step only computes the new one.

- [Compile the steps](#compile-the-steps)
- [How large the cache has to be](#how-large-the-cache-has-to-be)
- [More prompts than rows](#more-prompts-than-rows)
- [Less memory](#less-memory)
- [Long contexts with sliding windows](#long-contexts-with-sliding-windows)
- [Use the cache yourself](#use-the-cache-yourself)
- [Give the memory back](#give-the-memory-back)

If you're new to `generate`, start with [generate text](../getting_started/generate_text.md).

## Compile the steps
Without a cache of your own `generate` makes one for each call. Make it yourself, compile it once, and use it again for
every call:
```python no-run
import torch

from neubau import KVCache, generate

lm = lm.to("cuda", torch.bfloat16).eval()
cache = KVCache(lm, batch_size=16, max_len=1024)
cache.compile(mode="reduce-overhead")  # CUDA graphs, the fastest mode for single steps
tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=256, cache=cache)
```
- **The first call is slow**, as it compiles. Later ones with the same cache aren't
- **Prompts run uncompiled** unless you pass `cache.compile(prompts=True)`. That pays off for many calls: GPT-2 read
  prompts of 64 tokens in 1.9 instead of 6.9 ms on an RTX 4070, after a first prompt that takes seconds
- **Keep to a few sizes of caches.** PyTorch compiles a step for at most 8 different sizes by default, more of them run
  uncompiled
- **On a CUDA GPU** compiled steps use a kernel that only reads the positions in use. If it's slower for you, compile with
  `decode_attention="sdpa"`

The [speed report](../../architecture/reports/speed.md#generation) has the numbers, [quantisation](quantisation.md) and
[speculative decoding](speculative_decoding.md) make single sequences faster still.

## How large the cache has to be
| Argument | Value |
|---|---|
| `batch_size` | How many sequences run at the same time |
| `max_len` | The longest prompt plus `max_new_tokens`, at most the `max_seq_len` of the model |

`cache.nbytes` tells how much memory it takes. A cache doesn't have to be full: with fewer prompts than rows, the others
stay idle.

## More prompts than rows
Pass more prompts than the cache has rows, and `generate` batches them continuously: a row whose sequence is finished takes
the next prompt at once, instead of waiting for the longest one:
```python
import torch

from neubau import KVCache, generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=32)).eval()
prompts = torch.randint(0, 100, (10, 6))
no_padding = torch.zeros_like(prompts, dtype=torch.bool)

cache = KVCache(lm, batch_size=4, max_len=32)
seeds = [torch.Generator().manual_seed(index) for index in range(10)]
tokens, _ = generate(
    lm, prompts, pad_mask=no_padding, max_new_tokens=8, temperature=0.8, generator=seeds, cache=cache
)
print(tokens.shape)
```
```text
torch.Size([10, 8])
```
With one generator per prompt, the text of a prompt doesn't depend on the others or on the size of the cache. The
generators can stay on the CPU while the model is on a GPU: each gives one number per token, and the tokens are drawn on
the GPU for all rows at once.

## Less memory
| Option of `KVCache` | What it does | Cost |
|---|---|---|
| `block_size=16, num_blocks=...` | Pages the cache: sequences share blocks and take only as many as they need | 3 to 28 % slower on an RTX 4070 |
| `dtype=torch.int8` | Keeps keys and values in 8 bits, about half the memory of bfloat16 | Slower, more so for a large `max_len` |
| `rolling_windows=True` | Layers with a sliding window only keep the window | See [below](#long-contexts-with-sliding-windows) |

Paging helps when the lengths differ a lot. If the blocks run out, `generate` pauses the sequence that started last and
goes on with it later, without a change to its text:
```python
paged = KVCache(lm, batch_size=4, max_len=32, block_size=4, num_blocks=12)
paged_tokens, _ = generate(lm, prompts, pad_mask=no_padding, max_new_tokens=8, cache=paged)
greedy, _ = generate(lm, prompts, pad_mask=no_padding, max_new_tokens=8)
print(torch.equal(paged_tokens, greedy), paged.nbytes < cache.nbytes)
```
```text
True True
```
Models with fewer key and value heads (`num_kv_heads`, see [Transformer layer options](transformer_layer_options.md#attention)) need less memory
from the start.

## Long contexts with sliding windows
Layers with a `sliding_window`, like those of the first Mistral, only look back a fixed number of positions. With
`rolling_windows=True` the cache keeps no more than that, however long the text gets. For eight sequences with windows of
256 positions it was faster too, for one about the same.

A context longer than the model takes needs another way: `generate(..., use_cache=False)` computes the last positions anew
for each token. That's slow, but always works, also for networks that a cache can't run.

## Use the cache yourself
`cache.network` is the model with the cache. Call it with new tokens only:
```python
from neubau.utils import make_causal_mask

cache.reset()
with torch.no_grad():
    for start in (0, 3):  # two calls of three tokens each
        logits = cache.network(
            input_ids=prompts[:4, start : start + 3],
            pad_mask=no_padding[:4, start : start + 3],
            causal_mask=make_causal_mask(3),
        )["logits"]
    filled = torch.nn.functional.pad(prompts[:4], (0, 26))  # this model takes 32 positions without a cache
    whole = lm(input_ids=filled, pad_mask=torch.arange(32).expand(4, -1) >= 6, causal_mask=make_causal_mask(32))
print(torch.allclose(logits[:, -1], whole["logits"][:, 5], atol=1e-5))
```
```text
True
```
| Method | What it does |
|---|---|
| `cache.reset()`, `cache.reset(rows)` | Empties the cache, or some rows |
| `cache.for_rows(rows)` | Runs the calls inside a `with` block for these rows only |
| `cache.copy_rows(sources, targets)` | Copies rows, see [several answers](control_generation.md#several-answers-to-one-prompt) |
| `cache.truncate(lengths)` | Forgets the last positions |
| `cache.release()` | Frees the cache's memory at once; the cache can't be used after it |

A prompt only needs the logits after its last token. Ask for those with
[`outputs_at`](performance.md#outputs-at-some-positions-only), as `generate` does. The cache still takes in every token, but
the projection onto the vocabulary runs for one position per prompt:
```python
cache.reset()
with torch.no_grad():
    after_prompt = cache.network.outputs_at(
        torch.full((4,), 5), input_ids=prompts[:4], pad_mask=no_padding[:4], causal_mask=make_causal_mask(6)
    )["logits"]
print(after_prompt.shape, cache.lengths.tolist(), torch.allclose(after_prompt, whole["logits"][:, 5], atol=1e-5))
```
```text
torch.Size([4, 100]) [6, 6, 6, 6] True
```

## Give the memory back
Keep one cache and pass it to every call of `generate`, which empties it first. A cache that is no longer needed gives its
memory back with `cache.release()`, or at the end of a `with` block:
```python
with KVCache(lm, batch_size=4, max_len=32) as short_lived:
    print(short_lived.nbytes > 0)
print(short_lived.nbytes)
```
```text
True
0
```
Without it the memory stays taken until Python next collects unreachable objects, because a cache and its network refer to
each other. That matters when caches are made one after the other, for example one per batch on a GPU. A call of `generate`
without `cache=...` makes a cache of its own and releases it when it returns.

[The key-value cache](../../architecture/core_concepts/key_value_cache.md) explains how it works inside.

**Next:** [control the generation](control_generation.md): stop conditions, conversations and log-probabilities.
