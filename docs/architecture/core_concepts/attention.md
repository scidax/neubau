# Attention and layers

How the encoder layers attend: padding and masks, checkpointing, rows of several documents, and the
options that open models add to GPT-2's layer. Padding side, checkpointing and the attention kernel
are [run settings](run_settings.md): they choose how a layer computes and leave its weights unchanged.

## Padding and masks

By default (`padding_side="any"`) causal layers merge the pad mask into the causal mask, which
allows padding anywhere but keeps PyTorch's fused flash attention kernel out of reach. With
`padding_side="right"` they assume right-padded sequences, in which no real position can see a pad
key under the causal mask, and attend with `scaled_dot_product_attention(..., is_causal=True)` and
no mask tensor. Attached FFN children still receive the pad mask. In eager mode the layers check the
causal mask once per mask tensor and version. By default (`right_padding_check="first"`) they check
the right padding of the first batches only: for each network that runs the layer, in training and
in evaluation mode, until a batch with padding has passed, and at most eight batches without
padding. The code that builds the batches decides the padding, so a few batches test that code
without a host sync in every step. `"always"` checks every batch, `"off"` none. This path projects
with the `self_attn` weights itself, those of `torch.nn.MultiheadAttention` directly and through the
projection modules of `GroupedQueryAttention`, which quantised layers keep (see [Weight-only
quantisation](quantisation.md)), and calls `scaled_dot_product_attention`. Forward hooks on
`self_attn` and wrappers that replace its forward are therefore bypassed; layers that use them need
`padding_side="any"`. neubau's own low-rank adapters change what reading a weight returns, so this
path computes with them (see [Low-rank adapters](low_rank_adapters.md)).

## Activation checkpointing

Encoder layers with `activation_checkpointing=True` run their sub-layers (attention, the
FFN or MoE child, and for population layers the routing) under non-reentrant
`torch.utils.checkpoint` in training mode with gradients enabled. Backward recomputes them
with the forward pass's RNG state, so the option changes memory and compute but not
outputs, gradients or weights. Input checks run again in the recomputation; the mask
checks reuse their cached results there, so the repeat costs no host sync.

## Packed documents

A row can hold several documents one after another instead of one document and its padding.
A document index, an integer `(batch, seq_len)` tensor that gives the document each token
belongs to, then goes to an optional fourth port of the causal layers and an optional second
port of `PositionalEncodingNode`; `build_text_input_group(..., documents=True)` makes it an
optional input, which `build_lm_network` links. Learned, sinusoidal and rotary positions start
again at each document's first token (`neubau.utils.document_positions`), and a token sees only
the keys of its own document that the causal mask, the window and the padding leave visible.
Each document therefore gets the outputs and gradients it would get alone, up to rounding, except
under the rotary scalings `"dynamic"` and `"longrope"`, which choose a call's frequencies by its
largest position, that of its longest document. The documents' tokens must be consecutive in
their row: the positions restart wherever the index changes, while attention compares the
indices themselves.

With a document index the layer attends on one path, whatever `padding_side` says, which
projects with the `self_attn` weights itself, as the `padding_side="right"` path does, so the
remark above about hooks and wrappers on `self_attn` applies on both padding sides. The masks
combine into one per row. Under `attention_kernel="flex"`, where flex attention runs, it is a
block mask that reads the index and skips the blocks of keys that lie wholly in other documents;
elsewhere it is a dense boolean `(batch, 1, seq_len, seq_len)` mask, for which PyTorch picks its
memory-efficient kernel rather than flash attention. A `right_padding_check` still runs for
`padding_side="right"`. A row with no visible key, a padded position whose document holds no
real token before it, gets zeros, as with `padding_side="any"`. Statistics count the attention
within each document. Generation leaves the optional input out, and the network computes as one
built without it.

Under `attention_kernel="varlen"` the path takes no mask. PyTorch's variable-length flash kernel
(`torch.nn.attention.varlen.varlen_attn`) takes the tokens of all rows one after another,
`(batch * seq_len, heads, head_dim)`, and where each document starts among them
(`neubau.utils.document_boundaries`, `(documents + 1,)` in int32), and attends causally within
each document: it computes no scores between documents and none in blocks that two documents
share, which flex attention's block mask computes in full, and it runs compiled or not. A
document ends where the index changes and at each row's end, so that two rows never share one.
The choice is the run setting that chooses flex attention, not a port or a layer option: the
boundaries follow from the document index the layer has already, and which kernel computes the
same outputs is the running network's matter (see [Run settings](run_settings.md)).

- **Padding.** The kernel leaves no padded key out, so it runs with `padding_side="right"` only:
  padding at a row's end carries the index of the row's last document and lies behind every real
  token of it, where the causal order hides it. A real token gets the outputs and gradients of
  the dense mask, up to rounding; a padded position attends to its document's real tokens and
  gets other, finite values where the dense mask gives zeros, which the loss leaves out either
  way. `right_padding_check` runs as on the other paths
- **Where it runs.** On a CUDA device, in float16 or bfloat16, as the projections compute under
  bfloat16 autocast, without attention dropout while training, and with heads of at most 256
  dimensions (`varlen_attention_obstacles`). Elsewhere a call with a document index attends
  under the dense mask and warns with a `VarlenAttentionFallbackWarning`, as flex attention's
  fallback does and by the same code. Calls without a document index and calls with a key-value
  cache attend as with `"sdpa"` and do not warn: the setting is about packed rows
- **PyTorch's releases.** `varlen_attn` takes `is_causal` in 2.10 and, in 2.13 and 2.15,
  `window_size`, a pair of the keys before and after a query, and `enable_gqa`; the layer reads
  which arguments the installed function has (`VARLEN_ATTENTION_ARGUMENTS`). A sliding window of `w` tokens is
  `window_size=(w - 1, 0)`. Under 2.10 a layer with a window or with fewer key and value heads
  falls back with the reason
- **The boundaries.** In eager mode they are read once per document index, not once per layer:
  finding the documents' starts (`torch.nonzero`) waits for the device, so the layers of a stack
  share them through a cache keyed by the index tensor and its version, as the dense masks are.
  The longest document, which the kernel takes as a bound, is exact there. In a compiled graph
  the boundaries are computed in the graph: their number depends on the data, which Dynamo and
  Inductor trace as a size of its own, so one graph serves any number of documents, and the row
  length stands in for the longest document. A test compiles a network once for rows of two
  lengths and several numbers of documents
- **Tests without a GPU.** PyTorch has no CPU version of the kernel. The tests put a stand-in in
  its place, a custom operator with a hand-written backward that attends within the boundaries
  it is given and refuses boundaries the kernel would refuse, so the layers' path, its gradients
  and its compiled graph run on every machine; tests on a CUDA device compare the kernel itself
  with the dense mask, eager and compiled, and check the float32 refusal and the window's
  meaning

### Prompts shared by several continuations

The replies of a preference pair, or of a group sampled for one prompt, follow the same prompt. A
row can hold the prompt once and the replies after it. A second index, `continuations`, an
integer `(batch, seq_len)` tensor, says which tokens the continuations of a document share (0) and
which continuation any other token belongs to. It goes to the port after the document index's, the
fifth of the causal layers and the third of `PositionalEncodingNode`;
`build_text_input_group(..., documents=True, continuations=True)` makes it an optional input and
`build_lm_network` links it. Without a document index each row is one document.

- **What a token sees.** The shared tokens of its document and the tokens of its own continuation,
  among those the causal mask, the window and the padding leave visible
  (`neubau.utils.document_mask`). A shared token sees shared tokens only
- **Positions.** A token's position is the number of tokens before it that it sees
  (`document_positions(documents, continuations)`): the shared tokens count along, and each
  continuation counts on from the shared tokens before it. Each continuation therefore gets the
  outputs and gradients of a row that holds the shared tokens and itself, which a test shows for
  every kind of position, with windows, for population layers and for the factories' networks
- **Sliding windows.** Other continuations lie between a continuation and the shared tokens, so
  the window compares these positions and not the places in the row. The block mask reads the
  positions as it reads the two indices
- **Two indices, not one.** A single index of segments could not say which segments a token sees
  without a rule of its own. The document index keeps its meaning, so packing and sharing combine,
  and a call may leave either input out
- **The kernels.** The dense mask and flex attention's block mask express it, and the block mask
  skips the blocks of keys that lie wholly in other continuations. The variable-length kernel
  attends within one run of tokens: under `attention_kernel="varlen"` a call with continuations
  attends under the dense mask and says so with the fallback warning
- **No cache.** A key-value cache keeps one run of positions per row and refuses continuations.
  Generation leaves the input out. Sampling several replies after one cached prompt is what
  `KVCache.copy_rows` is for
- **The loss stays with the caller.** The shared tokens' last logits predict the first token of
  every continuation, so a training loop either scores them against each first token or starts
  each continuation with a copy of the token before it. neubau gives the logits; neubau-lm lays
  out its rows

`python -m benchmarks.attention run --cases continuations` times rows that share prompts against
one row per reply. On an RTX 4070 with flex attention the shared rows trained 1.7 to 2.2 times the reply tokens per
second for pairs and 2.7 to 3.9 times for groups of 8 ([speed report](../reports/speed.md#shared-prompts)).

### With a key-value cache

A key-value cache made with `KVCache(..., documents=True)` takes a document index too, so that a
cached row can hold several documents, such as prompts packed into one row. A one-token step cannot
compare its index with keys it no longer computes, so the cache keeps, for each position, its
document's index and the position where that document starts, two `(batch, max_len)` integer
tensors that no layer copies. A call's first token continues its row's last document if its index
equals that document's, and the row holds positions; any later token starts a document where its
index changes, as `document_positions` counts, and a call without an index continues each row's
last document. From these the call works out, on the device, where each new token's document
starts (`KVCache.document_starts`): its positions count from there, and it sees the positions
from there up to its own, a lower bound on the keys that combines with the causal order, the
window, the rolling buffers' slots and the paged blocks gathered into an unpaged layout as they
are. Each document's tokens being consecutive, that bound is exactly the keys whose index equals
its own, so the outputs are those of the whole packed row without a cache. The first layer of a
call writes the new tokens' indices and starts at their positions; the later ones read only the
positions before the call, so they work out the same starts, and `truncate`, `reset` and
`for_rows` need nothing of their own. Cached prompts under `attention_kernel="flex"` add the bound
to their block mask. One-token steps attend with scaled dot-product attention, not with the flex
decoding kernel: its block mask lists the blocks to read from the lengths, and PyTorch lowers it
only where it reads inputs of the graph (see `decode_block_mask`), not the starts the graph
computes, so a mask of its own for documents would have to be built and measured on a GPU.

## Layer options of open models

`EncoderLayer` and `CausalEncoderLayer` take the options that open models such as Llama, Mistral and
Qwen add to GPT-2's layer: `num_kv_heads`, `head_dim`, `qk_norm`, `rotary` with `rotary_base`,
`rotary_scaling` and `rotary_dim`, `attention_bias` with `attention_out_bias`, `norm` with
`norm_eps`, `gated_ffn`, `ffn_bias` and, for causal layers, `sliding_window`. They are options of
the existing layers rather than layer types of their own, so the builders, the mixture wiring, the
key-value cache and persistence serve them unchanged. Unlike run settings, they change what a layer
computes and which weights it has, so the layer saves them with its configuration, each only where
it differs from its default; layers that leave them alone save what they saved before and keep their
state IDs.

A layer keeps `torch.nn.MultiheadAttention` whenever its options allow it: as many key and value
heads as query heads, heads that together are `d_model` wide, no QK-norm and no rotary positions,
with biases in all four projections or in none. Existing layers therefore keep their modules,
state-dict keys, outputs and PyTorch's fast path. Otherwise the layer's `self_attn` is a
`GroupedQueryAttention`, which uses `MultiheadAttention`'s names: one fused `in_proj_weight` of
`(num_heads + 2 * num_kv_heads) * head_dim` rows computes the queries, then the keys, then the
values, and `out_proj` maps the merged heads back to `d_model`; `q_norm` and `k_norm` hold the
scales of QK-norm. The causal paths read both modules in the same way, and the layer attends in one
`scaled_dot_product_attention` call with `enable_gqa`, each key and value head serving `num_heads //
num_kv_heads` consecutive query heads. QK-norm normalises each query and key head before the rotary
positions turn it. The RMS norms, those of `norm="rms"`, QK-norm and `RMSNormNode`, are
`LlamaRMSNorm`, a `torch.nn.RMSNorm` that rounds as Transformers' `LlamaRMSNorm` does: it normalises
in float32, casts back to the input's dtype and only then multiplies by its weight, where
`torch.nn.RMSNorm` multiplies in float32 and casts once. The two orders are the same in float32; in
bfloat16 PyTorch's put the logits of SmolLM2-135M up to 1.6 away from those of Transformers' model
in bfloat16, and Transformers' order gives them exactly. The rotary angles follow the "rotate half"
convention of Transformers' Llama and are computed in float32 from the positions in every call: a
buffer of them would be rounded when the network is cast to bfloat16, and would be state to save.
With `rotary_dim` only the first `rotary_dim` features of each head turn, with the frequencies
spread over them as over a head of that size, and the others pass unturned, as Phi-4-mini's
`partial_rotary_factor` has it. A `RotaryScaling` lowers the frequencies before they meet the
positions, in Transformers' operations and order: `"linear"` divides them all by its factor;
`"llama3"`, Llama 3.1's, divides only those whose wavelength is above the context the model first
trained on, divided by `low_freq_factor`, and moves those between that and the context divided by
`high_freq_factor` smoothly towards their divided value; `"dynamic"` raises the base once a call's
largest position passes that context, from that call alone, where Transformers' model keeps the base
of its longest call until a call stays below that context again; `"yarn"` divides the frequencies
that turn few times over that context, keeps those that turn many times and ramps those between, and
multiplies the cosine and sine, and so the queries and keys, by its attention factor; and
`"longrope"` divides each frequency by a factor of its own, from one list within that context and
another beyond it, with an attention factor too. Dynamic scaling and LongRoPE thus depend on the
largest position of a call, padding included, as in Transformers: a sequence's outputs can depend on
the other sequences of its batch, and a cache's keys keep the frequencies of the call that computed
them, which agrees with Transformers' cache but not with one pass over the whole sequence. The layer
saves the scaling as a mapping of its fields. Positions count from the start of the input, or with a
key-value cache from each sequence's own length (`KVCache.new_positions`); since rotary attention
depends only on how far apart two positions are, left padding changes no output at a token, except
with dynamic scaling and LongRoPE, which choose their frequencies by the largest position, padding
included. `GatedFeedForward` computes `down(act(gate(x)) * up(x))` with one fused `gate_up_proj`,
whose rows hold the gate first, and drops out the product.

A causal layer with `sliding_window` lets each position see itself and the `sliding_window - 1`
positions before it, as Transformers' `sliding_window` does, with the positions counted as for
rotary positions. The window is a mask on every path: with `padding_side="any"` it joins the causal
mask, with `"right"` a `(T, T)` mask of the window takes the place of `is_causal=True`, which costs
the flash kernel, and with a key-value cache `KVCache.append` leaves out the cached positions before
the window. Compiled one-token steps on CUDA devices read only the window's blocks with flex
attention's decoding kernel: those wholly inside it in full, the one or two it cuts with the mask.
The cache holds every position unless made with `rolling_windows=True`, with which a layer whose
window is shorter than `max_len` keeps only the positions the window reaches, in a rolling buffer of
`sliding_window + 1` positions. Position `p` goes to `p % sliding_window`, in place of position
`p - sliding_window`, which no later token sees, so which positions the slots hold follows from each
sequence's length alone, and slots left from before a `reset` are masked rather than cleared. The
extra position takes what a call need not keep: its padding, and in a call of more than
`sliding_window` tokens the earlier ones. A one-token step writes first and attends to the buffer; a
call of several tokens could overwrite positions that its earlier tokens still see, so it attends to
the buffer as it was followed by its own keys and values, which it writes after. Layers with a
rolling buffer attend with `scaled_dot_product_attention` in every call: flex attention's decoding
kernel would need a block mask over the buffer's slots, and the buffer is as short as the window.
Bidirectional layers refuse the option. The factories give it to the text layers only: all of them,
or in the default family those whose indices `sliding_window_layers` lists, as Qwen2's
`max_window_layers` and `layer_types` do.

The factories apply the options to every encoder layer of the default and MoE families, text and
vision, and `norm` and `norm_eps` to the trailing norms of their bodies (`build_norm_node`). With
`positional_encoding="rotary"` the text layers turn their queries and keys, and the token inputs'
`PositionalEncodingNode` keeps only its dropout and length check (`encoding="none"`); vision
inputs keep their sinusoidal patch positions. The MoE family passes `gated_ffn` and `ffn_bias` to
its experts, `FFNExpertNode`s, rather than to its layers, whose feed-forward layers the mixtures
replace, and population layers take none of the options. The new spec fields, these options and
the dropout rates `embedding_dropout_p`, `attention_dropout_p`, `ffn_dropout_p` and
`residual_dropout_p`, count in `spec_fingerprint` only where they differ from their defaults, which
build the networks neubau 0.2.0 built. Specs that leave them alone keep the fingerprints they had in
0.2.0, and with them the keys under which a `FactoryState` shares nodes; the fingerprints key only
these in-memory caches and enter no saved state.
