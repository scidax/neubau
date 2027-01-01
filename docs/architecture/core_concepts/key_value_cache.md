# The key-value cache

How a causal network computes new tokens only. [Generation](generation.md) describes the loops on
top of it.

## A mode of causal attention

`neubau.generation.KVCache` makes a causal network compute new tokens only: a batch of prompts
once, then one token per sequence and call, where a network without it computes the whole
sequence again for every token. The cache is a mode of causal attention, set as the run setting
`kv_cache`, so the nodes stay the same objects with the same weights and only compute
differently while it is set:

- `CausalEncoderLayer`, population layers included, projects queries, keys and values for the new
  tokens only, with the `self_attn` weights as the `padding_side="right"` path does; a layer with
  rotary positions turns the queries and keys by their positions in the cache
  (`KVCache.new_positions`). It writes the keys and values into its own pair of cache buffers,
  `(batch, num_kv_heads, max_len, head_dim)`, or with `rolling_windows=True` and a sliding window
  shorter than `max_len` a rolling buffer of the window (see [Layer options of open
  models](attention.md#layer-options-of-open-models)), or in a paged cache into blocks of shared
  pools (see [The paged cache](#the-paged-cache)), which hold the key and value heads only, at the
  tokens' positions, and attends with `scaled_dot_product_attention` from each new token to the
  cached positions up to its own, through a boolean mask built from the positions, or in a compiled
  step on a CUDA device with flex attention's [decoding kernel](#the-decoding-kernel). The causal
  mask input must block exactly the future positions.
- `PositionalEncodingNode` takes each sequence's positions from the cache: its length, then one more
  for each further new token.
- `SparseTopKMoELayerNode` applies [no capacity limit](#no-capacity-limit-in-mixtures).

## Buffers of a fixed size

The cache allocates every buffer at full size when it is made and keeps the lengths in a `(batch,)`
tensor, so positions, writes and masks are tensor operations of the same shapes in every one-token
call. A network compiled once therefore serves every step, without recompiling as the sequences
grow. A dense model's step has no graph break. The grouped and loop dispatches of a mixture copy the
number of tokens per expert to the host, which breaks the graph. Once `cache.compile()` has compiled
the cache network, it therefore runs every call of one token per sequence with `dispatch="fixed"`,
whose blocks of a fixed size keep the step in one graph, on every node that takes the setting, the
mixtures of population layers included. Without a capacity limit the fixed dispatch selects the same
experts and computes the same outputs as the others. The choice depends only on whether the network
is compiled and on the call's length, both known before the call, so the compiled step sees the same
value every time and never recompiles for it. Calls of more tokens, such as prompts, keep each
node's own dispatch, since the fixed dispatch runs every expert on all tokens of the call. The cache
network has a second key of run settings (see [Run settings](run_settings.md)), under which every
node that takes `dispatch` keeps `"fixed"`, and it runs its one-token calls under that key, so the
nodes keep holding their own dispatch.

An uncompiled cache on a CUDA device takes the fixed dispatch for its one-token calls as well,
if it holds at most 128 sequences. Without a graph to keep whole, the reason is the host: the
grouped dispatch's copy to the host makes it wait until the device has run every kernel queued
so far before it can queue the mixture's next ones, so in each mixture of each step the device
idles while the host catches up, which the short kernels of a one-token step cannot hide. The
fixed dispatch runs each expert on one row per sequence rather than on its own tokens alone. For
128 rows or fewer, a matrix multiplication takes about as long as reading its weights, which
every dispatch does, so the extra rows cost little. With more sequences, where they would cost
more, and on the CPU, where the host runs the kernels itself and waits for nothing, uncompiled
caches keep each node's own dispatch in every call. On an RTX 4070, uncompiled one-token steps
of a 6-layer model with `d_model=384`, two of 8 or 32 experts per token and random weights took
1.2 to 1.9 times as long with the grouped dispatch as with the fixed one for 16 to 128
sequences, and about as long for one. With 32 experts, the fixed dispatch was the slower one
at 512 sequences, so the limit leaves room for larger models.

## The paged cache

A paged cache (`block_size`) keeps the positions of the layers without a rolling buffer in pools
of blocks, `(num_blocks + 1, num_kv_heads, block_size, head_dim)`, which all sequences share, and
one block table for all layers, `(batch, ceil(max_len / block_size) + 1)`. The first layer of a
call hands out the blocks, with the checks that the call fits, before any layer writes, so that a
call refused for too few free blocks leaves rolling buffers as they were too: each sequence needs
those up to the one that holds the last position of its real tokens in the call. Its padding
needs none: a padded position beyond the sequence's blocks finds the extra block in the table,
which no sequence holds, and no real token reads it, since padding follows the real tokens and a
real token attends to the positions up to its own. So a sequence that stopped and feeds padding,
an idle row, or a short prompt in a batch of longer ones takes no blocks it does not fill; only
the outputs at padding positions differ from an unpaged cache's, since padding there attends to
what other sequences' padding wrote. The free blocks are the first `free_count` entries of a
stack, `(num_blocks + 1,)`, and the sequences take the top ones in turn, each below those of the
sequences before it, by a cumulative sum on the device. `reset` puts every block back in order;
`reset(rows=...)` pushes the blocks of those rows, the first entries of their rows of the table,
onto the stack, also by a cumulative sum, so a sequence that starts in an emptied row takes the
blocks that one which stopped gave back. Nothing is read on the host, so a compiled step keeps
its shapes and its graph and can run as a CUDA graph; only the eager check that enough blocks are
free reads the count. A compiled call that runs out of blocks hands out the block at the bottom
of the stack for each block it lacks, so sequences write over each other's blocks and the outputs
are wrong, and leaves the count negative: the next eager call and `generate`, after its last
step, read it and raise `ValueError`. The extra block, which no sequence holds, fills the table's
empty entries, and the table's extra column takes the writes of the entries that a call hands no
block, since `index_put_` writes every entry of its index. A layer writes the new keys and values
into the blocks that the table names, then gathers each sequence's blocks into the layout of an
unpaged buffer, `(batch, num_kv_heads, max_len, head_dim)`, and attends to it as before, with the
same masks and kernels. The gathered buffer is needed for one layer's attention only, so a paged
cache holds its pools and about one layer's unpaged buffer at a time rather than one buffer per
layer. The gather reads every position of every sequence in every step, where flex attention's
decoding kernel reads only the blocks that each sequence holds. A kernel that reads the pools
through the table, as vLLM's paged attention does, would save the copy: flex attention can do
that with a block mask translated into the pools' blocks (PyTorch's experimental
`PagedAttention`), which needs blocks of the mask's block size, 128 positions, and a GPU to
measure it.

## Compiled steps

The sizes of a cache enter its compiled step as constants: the checks read `batch_size` and
`max_len` on the host, and the buffers have them as their shapes. Every cache network runs the
same `forward`, which PyTorch compiles for at most `torch._dynamo.config.recompile_limit` shapes
(8 by default), shared by all caches. A new cache of a shape it has compiled, for the same
network, reuses that graph; caches of new shapes beyond the limit run their steps uncompiled,
after a warning. Marking the sizes dynamic would not help, since the checks turn them back into
constants, so callers that generate for batches of many sizes keep to a few cache sizes instead.

The checks that read tensors on the host, whether a call fits into the cache and whether its
padding is on the right, run in eager mode only, like neubau's other content checks; `generate`
checks its prompts' padding itself and sizes its cache so that every step fits. A compiled cache
runs calls of several tokens per sequence, such as the prompts, eagerly, unless it compiles them
too (`cache.compile(prompts=True)`): apart from the steps and with dynamic shapes, so that
prompts of every length share one graph, while the steps keep their fixed shapes and CUDA graphs.
An eager call runs the module call of the cache's network itself, past its compiled one, and so
leaves other compiled code compiled, where a stance such as `force_eager` would hold in every
thread of the process. The check that every cached layer takes its turn
in a call runs in calls that run eagerly throughout, as a compiled call whose graph breaks, at a
mixture's dispatch, may run some layers eagerly and others compiled. Cached calls must run
without gradients, since the buffers are written in place.

The layers write their new keys and values with `index_put_`, at each sequence's own positions.
A compiled step writes an `index_put_` into the buffer itself, while it would compute a
`scatter_` into a new copy of the whole buffer, in every layer and step. On an RTX 4070, GPT-2
(124M parameters, float32) generated 5,540 instead of 3,723 tokens per second this way for 16
sequences, and 550 instead of 504 for one, with the step compiled. `cache.compile()`
also marks the buffers and the lengths as static inputs, whose addresses stay the same between
calls. CUDA graphs (`mode="reduce-overhead"`) need that to capture a step that writes into its
inputs, and skip it otherwise. The marks are unguarded, so a new cache of the same shape reuses
the compiled step, and the CUDA graphs are recorded again for its buffers.

## The decoding kernel

A one-token step attends from one query per sequence to a buffer of `max_len` positions, of
which each sequence holds its own number. `scaled_dot_product_attention` with a boolean mask
over the whole buffer selects the memory-efficient kernel, which reads every position of the
buffer, whatever the sequences hold, and splits the work only among sequences and heads: for
one sequence, GPT-2's 12 heads leave most of a GPU idle. On an RTX 4070 the attention of
GPT-2's bfloat16 step took 125 µs per token this way, against 59 µs in gpt-fast's loop.
`neubau.decode_attention` therefore attends with flex attention's decoding kernel, which also
splits the positions among the GPU's units. Its block mask (`decode_block_mask`) has it read
the blocks of 128 positions wholly at or before each sequence's position in full, the block
the position falls in with the mask `position <= lengths[b]`, and the rest not at all, so a
step's attention takes time in proportion to the positions held rather than to `max_len`. The
mask reads `KVCache.lengths` itself, an input of the compiled step: with PyTorch 2.15 Inductor
failed to lower a mask that read a tensor computed in the graph. Since the last layer's append
would otherwise advance the lengths before the attention reads them, a layer that attends with
flex attention appends with `advance=False` and counts the new tokens with `KVCache.advance`
afterwards. Grouped-query layers pass `enable_gqa`.

The kernel serves only compiled one-token steps on a CUDA device, without dropout, with heads
of a power of two of at least 16 features (`use_flex_decoding`): uncompiled, flex attention
computes the whole score matrix, its compiled CPU path does not lower calls of one query, and
its blocks need such heads. Everything else, prompts included, keeps the boolean mask.
`cache.compile(decode_attention="sdpa")` keeps it for the compiled steps too. On an RTX 4070,
GPT-2 (124M parameters) in bfloat16, with the steps as CUDA graphs, extended 64-token prompts
by 128 tokens at these rates:

| Sequences | Cache positions | Flex attention | Scaled dot-product attention |
| ---: | ---: | ---: | ---: |
| 1 | 192 | 1,079 tokens/s | 1,024 tokens/s |
| 1 | 384 | 1,115 tokens/s | 914 tokens/s |
| 16 | 192 | 11,083 tokens/s | 10,192 tokens/s |
| 16 | 384 | 10,815 tokens/s | 8,192 tokens/s |

Flex attention was the faster kernel in every case measured, and more so in the longer cache,
whose unused positions it skips. In float32, 16 sequences generated 7,913 against 5,873 tokens
per second, with the same tokens in every row. In bfloat16, 3 of the 16 rows parted from scaled
dot-product attention's tokens from their third new token on: the kernels round differently,
and greedy decoding follows a different token as soon as two candidates swap places.

## Flex attention for calls of several tokens

Calls of several tokens have the same trouble wherever their mask is dense. A batch with
`padding_side="any"` merges each sequence's padding into the causal mask, a sliding window masks all
but a band, and a cached prompt attends over the cache's whole buffers, so the memory-efficient
kernel computes the scores above the diagonal, those of padding, those outside the window and those
of unused positions, only to discard them. With the run setting `attention_kernel="flex"`, causal
layers attend in these calls with flex attention under a block mask (`neubau.sequence_attention`)
made from the same masks (`block_mask_of`), which evaluates them once per call and keeps, per
block of 128 queries, the key blocks to read with the mask and those to read without it. The block
mask holds the tensors of PyTorch's `create_block_mask`, but neubau builds its lists itself:
`create_block_mask` counts each row's blocks with a reduction, which Inductor cannot fuse on a CUDA
device when the number of blocks follows a sequence length that the compiler keeps symbolic, so
that a network compiled for one length stopped at the next (`CantSplit`, PyTorch 2.13 and 2.15).
neubau counts along a running sum, and a compiled network takes rows of any length in three graphs:
that of the first length, one for all other lengths of several blocks and one for those of a
single block. As for the decoding kernel, the mask reads inputs of the graph only: the pad mask and causal mask as the layer
receives them, the cache's lengths, and positions computed from the indices. A cached prompt
likewise appends with `advance=False`. Rows that see no key get zeros from flex attention and the
output projection's bias after it, so the layer zeroes them as `padding_side="any"` does. Flex
attention runs only compiled on a CUDA device (`use_flex_attention`): uncompiled it computes the
whole score matrix, and on the CPU it has no backward and its compiled form serves inference only,
which is why the tests let it run on the CPU without gradients (`FLEX_ATTENTION_DEVICE_TYPES`). It
applies no dropout to the attention weights, so a layer with attention dropout attends as before in
training. Wherever a call of several tokens falls back, the layer warns
(`FlexAttentionFallbackWarning`, of the class `AttentionKernelFallbackWarning`, which the
variable-length kernel's fallback shares), once per network and reasons. While Dynamo traces the layer, the
warning goes through `torch._dynamo.comptime`, which runs it as Dynamo traces and adds nothing to
the graph: `warnings.warn` in traced code would break the graph in two. A network that
`torch.compile` wraps runs its outermost call inside the graph, so while it is traced no network is
known yet, and each layer warns once per compilation; Dynamo may trace a frame more than once in a
compilation, so the layers remember the compilation they warned in. Right-padded batches without a
window keep `is_causal=True`, whose flash and memory-efficient kernels skip the blocks above the
diagonal already. The setting stays opt-in, since two cards disagree. On an RTX 4070, in training
steps of GPT-2 small's shape at 1,024 positions in bfloat16, flex attention ran slower than scaled
dot-product attention with a dense mask, 22,200 tokens per second against 38,300 with left padding
and 33,900 against 39,000 within windows of 256 positions, with gradients within 0.7 % of scaled
dot-product attention's. On an RTX 4090 `benchmarks/attention.py` later measured it as the faster
kernel in every case, 72,100 against 63,500 with left padding and 96,600 against 86,900 within those
windows, and further ahead on longer rows (see the [speed
report](../reports/speed.md#attention-kernels)).

## Padding and positions

Padding is on the right, with a length per sequence. The new tokens of a sequence take the
positions from its length on, and padding in a call follows its real tokens, as in a
right-padded training batch, so the causal order keeps padding from every real token. After a
call each length grows by the sequence's real tokens, not its padding, and the next real token
overwrites the padded position. Prompts of different lengths therefore form one batch whose
positions match those of each prompt alone, and a sequence that has stopped keeps its row and
feeds padding, so the batch keeps its shapes. Left padding would give the shorter prompts'
tokens positions that the model never saw for them, which models with absolute positions cannot
take without per-sequence offsets. The pad mask keeps neubau's meaning, True for padding, and the
causal mask stays the plain square mask of the call.

## No capacity limit in mixtures

A mixture with a capacity limit drops the tokens an expert receives beyond its capacity, and the
capacity counts the tokens of one call: later tokens and the other sequences of the batch decide
which tokens are dropped. Run one token per call, the mixture would drop other tokens than it does
for the whole sequence, the keys and values cached from earlier calls would no longer match the
outputs the model computes for them, and a sequence's tokens would depend on its neighbours in the
batch. With a cache the mixture therefore applies no limit, in the prompt call and in every step,
and cached generation equals the whole sequence computed with `capacity_factor=0`, whatever the
batch. A model trained with a limit generates without one, also without a cache (see [Generation
without a cache](generation.md#generation-without-a-cache)); called outside `generate` without a
cache, it still drops tokens at capacity, also in evaluation mode.

## The network of a cache

`cache.network` is a second network over the source network's node objects, with the same
connections and new input nodes whose sequence dimensions are wildcards. It copies the source's run
settings when the cache is made and adds `kv_cache`. Making it configures the nodes for any length
and then restores their schema state, so the source network, its summaries and every state ID stay
as they were. Each call runs the nodes with these settings, under its keys (see [Run
settings](run_settings.md)), and leaves the values the nodes hold as they are, so the nodes run as
before in other networks. `cache.compile()` compiles it in place with `dynamic=False`. Called inside
another network's forward pass, `cache.network` would run with that network's settings, without the
cache, so its forward pass checks that the cached layers hold the cache and raises otherwise; the
check reads Python attributes only, so the compiled step stays one graph. Wrapped with
`torch.compile(cache.network)`, it raises a `ValueError` while PyTorch traces it, since the wrapper
would compile prompts and steps alike and step with the mixtures' own dispatch, which the cache
network chooses in Python before each call: with `fullgraph=True` PyTorch reports the error, and
otherwise it runs the frames that raised it without compiling them. Copies of `cache.network` raise
as well, since the cache holds buffers for the original layers only.

The cache holds its network and the network holds the cache, as a module attribute and as the run
setting `kv_cache`, so the two form a reference cycle. Reference counting alone never frees a cache
that nothing else holds: its buffers stay allocated until Python's cycle collector runs, which
counts container objects and knows nothing of the gigabytes behind a tensor. A loop that makes one
cache per batch therefore held several dead caches at once, in neubau-lm's reinforcement learning
up to 3.1 GiB on an RTX 4070 beside 1.2 GiB of live tensors. A weak reference in either direction
would break the cycle, and with it code that keeps only one of the two: `KVCache(...).network`
would lose its cache, or a cache its network. `KVCache.release()` frees the buffers instead, at a
moment the caller chooses: it empties the lists of keys, values and scales in place and drops the
document index, keeps the lengths and the block table, and marks the cache, whose network then
refuses calls. The cache is a context manager that releases on the way out, and `generate` releases
the caches it makes itself, also when it raises; a cache passed to it stays as it is.

The cache numbers its layers in the order the network runs them, recursing into composite nodes
in the order their networks run their nodes. That order can differ from the order of a network's
`nodes`: a network saved and loaded lists them sorted by key. The cache refuses networks it
cannot run: without a causal layer, with another node that combines positions (a non-causal
encoder layer, a decoder layer, an attention or pooling node), with a causal layer that runs
twice, with two causal layers of one object ID, as a layer and its deep copy have, whose buffers
would be keyed alike, or with a `PositionalEncodingNode` shorter than the cache. A cache made
before its network changed its nodes or connections, such as with `replace_node`, still holds the
old ones, and `generate` refuses it.

## Rows copied to other rows

Several continuations of one context need the context's keys and values once each, and a
multiple-choice benchmark scores four or more of them for every question. `copy_rows(sources,
targets)` gives row `targets[i]` what row `sources[i]` holds, in place of its own: the context runs
in one row inside `for_rows`, each further continuation gets a copy of that row, and one call of all
rows takes the continuations, each right-padded to the longest. A source may come several times and
the targets are distinct. The sources are gathered before the targets are written, so a row may be
both, and `copy_rows(parents, range(batch_size))` reorders the rows as beam search does after a
step.

What a row holds is its length, its row of each layer's buffers and, with `documents=True`, its rows
of the document indices and starts. A buffer of `max_len` positions is copied up to the longest
source only, since no call sees the positions past a row's length. A rolling buffer is copied whole:
which positions its slots hold follows from the sequence's length alone, which goes with it. In 8
bits the scales are copied with the keys and values. Everything is written in place with
`index_copy_`, so the buffers that compiled steps and CUDA graphs hold stay the same tensors. The
copy is no compiled call: it reads the lengths on the host.

A paged cache keeps blocks of its own for every row, so that a row which goes on never writes into a
block another row reads. Each target first gives back the blocks it holds, as `reset(rows=...)`
does, then takes one free block for every block that holds positions of its source, and those
blocks' contents are copied. A source that `truncate` shortened keeps more blocks than its length
needs, and only the needed ones are copied. The cache counts the blocks before it changes anything:
where the free blocks and those the targets give back hold fewer than the copies need, it raises
`ValueError` and stays as it was. Sharing the full blocks of a context between its copies, which
would save their memory, needs a count of the rows that hold each block and is not built.

## Keys and values in 8 bits

`KVCache(..., dtype=torch.int8)` stores keys and values in 8 bits, to fit more or longer
sequences into the same memory. Each vector of `head_dim` keys or values of one position and
head has its own symmetric scale, its largest magnitude over 127, kept in the dtype of the
layer's weights in a buffer of the same shape with a last dimension of 1; the values are
`round(x / scale)` against the scale as kept (rounded up to that dtype, so the largest magnitude
stays within 127 steps), within half a step of the vector. Multiplied back, the product is rounded
to the weights' dtype, as the keys and values were. Scales per position follow the tokens
wherever the cache moves them, since every write and read of a buffer applies the same index to
its scales: rows of a call for some rows, blocks of a paged cache and slots of a rolling buffer.
`KVCache.truncate` and `reset` only change lengths and block tables, so they need nothing more.
A call quantises the keys and values of its new tokens as it writes them, and the layers attend
to the buffers multiplied back by their scales. A call of several tokens with a rolling buffer,
which attends to its new keys before writing them, attends to them quantised and multiplied
back as well, so that every call sees the keys that later calls read.

A vector takes `head_dim + s` bytes, for scales of `s` bytes, instead of `head_dim * e` in a dtype
of `e` bytes: for a GPT-2-sized network in bfloat16 (12 layers of 12 heads of 64 dimensions), 8
sequences of 1024 positions take 148.5 MiB instead of 288 MiB, 51.6 %, which `KVCache.nbytes`
reports. In the tests the logits of every layout move by less than 1 % of their range, about 0.1 %
at initialisation, and each position's most likely token stays the same. The copy of each layer's
buffer multiplied back costs time in every call; reading 8-bit keys and values inside the attention
kernel would save it, which takes a kernel of its own that is not written here.
