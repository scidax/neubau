# Changelog

Notable changes to NEUBAU. Versions follow [semantic versioning](https://semver.org/); while the
version is below 1.0, minor versions may change the public API and the save format.

## Unreleased

### Upgrading from 0.2.0

- A network wrapped with `torch.compile(network)` runs its nodes with its own run settings. In
  0.2.0 its compiled calls ran them with the values the nodes held, which another network that
  shares them may have set, unless `Network.apply_run_settings()` set them before the call. Its
  graph now reads the settings and is compiled again when they change (see "New"). A wrapped
  network whose nodes no other network runs with other settings computes as before.
- In eager mode a network works out the device it checks its inputs against once, and again
  only after a move or a change of nodes that NEUBAU notices (see "New"). It does not notice
  tensors moved or replaced directly through PyTorch, such as with `node.model.to(...)`, by
  assigning parameters or with `load_state_dict(assign=True)`. Inputs on the device those
  tensors left then meet PyTorch's own device check, a `RuntimeError`, where 0.2.0 raised
  NEUBAU's `ValueError`. Inputs on their new device run, since the network works its device out
  again before it reports a mismatch.
- With a pad mask, `dispatch="grouped"` routes every row and marks the padding, as
  `dispatch="fixed"` does, instead of gathering the tokens first. The layer no longer reads the
  number of tokens on the host, and a compiled network no longer breaks its graph there: each
  call of a grouped mixture layer runs one graph fewer, 26 instead of 30 per forward pass of the
  speed test's mixture model. Training with input jitter (`input_jitter_eps`) or noisy gating
  and a pad mask therefore draws that noise for every row: the noise that reaches the tokens and
  the random state after the layer differ from 0.2.0's when padding comes before a token. The
  outputs, gradients and statistics are otherwise the same up to rounding.
- A node that uses something NEUBAU 0.2.0 does not have is saved with the format marker
  `neubau.node.v3` and a list of what it requires (see "New"): a layer with an option of open
  models, a layer or expert with the activation `"silu"`, a positional encoding `"none"` (the
  token positions of factory networks with rotary positions) and a quantised node. NEUBAU 0.2.0
  refuses these files with a format mismatch. It used to load a layer whose only such options were
  `rotary=True` or a `norm_eps` of its own as a layer without them, which computes something
  else there. Every other node keeps the marker `neubau.node.v2`, and networks keep
  `neubau.network.v2` unless they save experts placed on devices of their own (`neubau.network.v3`,
  see "New"), so 0.2.0 loads them as before; it ignores the history that node states now carry.
  Checked with 0.2.0 itself: a language model in GPT-2's layout saved with this version loads there
  and gives the same logits, as does a mixture-of-experts language model, while a rotary layer, a
  layer with its own `norm_eps`, a language model in Llama's layout, a quantised one and a
  mixture-of-experts language model with placed experts are refused.

### New

- `SparseTopKMoELayerNode` takes `dispatch="fixed"`, which compiles into the graph around the
  layer: `torch.compile(network, fullgraph=True)` traces a language model with mixture or causal
  population layers into one graph, forward and backward, and batches of the same shape reuse
  it. Each expert runs on a block of a fixed size, the capacity limit for all rows of the input,
  which the pairs it keeps fill in the order in which it keeps them and zero rows of filler
  complete. No shape depends on the data and nothing is read on the host, also with a pad mask.
  `"fixed"` keeps the same pairs as `"grouped"` and `"loop"`, at capacity too, and gives the same
  outputs and gradients up to rounding, except that every expert gets a gradient: zero for an
  expert without tokens, where the other dispatches give none, so optimisers such as AdamW still
  update it, as in a dense model. The filler costs compute and activation memory: the experts
  compute about `capacity_factor` times the rows of the routed pairs, more with padding, whose
  rows count towards the block size but not towards the limit. Without a limit
  (`capacity_factor=0`) a block has one row per input row, so the experts compute as much as a
  dense mixture of all experts, `num_experts / top_k` times the routed work. Plain
  `FFNExpertNode` experts with the same settings, parameter dtype and device, in any dtype and
  size, run in two batched matrix multiplications over their weights, which each call stacks, so
  a mixture that several layers share keeps one copy per layer for backward. Every other expert,
  such as one whose modules have hooks, runs its own module on its whole block, and its hooks see
  the filler rows after the expert's own ones. When all the experts form one class of the
  grouped dispatch, in bfloat16, on a CPU or on a CUDA GPU of compute capability 9.x or 10.x,
  they compute no filler: two grouped matrix multiplications run over one row per token-expert
  pair, the dropped and padded pairs on zero weights. On other GPUs, such as 8.x, PyTorch 2.15's
  grouped matrix multiplications copy their offsets to the host, so the experts keep their
  blocks there. On a CPU in bfloat16 the speed test's fixed mixture then runs about as fast as
  its grouped one. With a pad mask, input
  jitter and noisy gating draw other noise than in `"loop"`, as dropout does. The default stays
  `"grouped"`. `dispatch` is a run setting, so saved nodes and their state IDs are
  unchanged; NEUBAU 0.2.0 refuses to load a network saved with `"fixed"`. The builders, layers
  and factory specs that take `dispatch` take `"fixed"` too. The architecture notes describe the
  dispatch and its costs.
- `ModelFactorySpec` takes the dropout of the models it describes. `embedding_dropout_p` acts on
  the sum of token and position embeddings of the token inputs of every family (GPT-2's
  `embd_pdrop`). `attention_dropout_p`, `ffn_dropout_p` and `residual_dropout_p` configure the
  encoder layers of the default family, text and vision; the MoE and population families keep
  taking theirs from `MoeFactorySpec` and `PopulationFactorySpec`. The defaults, 0, 0.1, 0.1 and
  `None` (which uses `ffn_dropout_p`), are the values the factories used without a way to change
  them, so default models are unchanged. With `embedding_dropout_p=0.1`, `ffn_dropout_p=0.0` and
  `residual_dropout_p=0.1` next to 0.2.0's GPT-2 options, `build_default_lm` builds GPT-2's
  dropout as well as its layout: 0.1 on the embeddings, on the attention weights and on each
  residual branch, none between the two feed-forward layers. The layers and builders already took
  these rates and saved them with each node, so no saved option is new: files saved by 0.2.0
  load, and their nodes keep their state IDs.
- `neubau.factories.build_gpt2_lm` builds a language model in GPT-2's layout from the values of
  Hugging Face Transformers' `GPT2Config` (`n_layer`, `n_head`, `n_embd`, `n_positions`,
  `vocab_size`, `n_inner`, `activation_function`, `layer_norm_epsilon`, `embd_pdrop`, `attn_pdrop`
  and `resid_pdrop`, by default those of GPT-2's 124M model) and loads GPT-2's weights into it.
  It takes a mapping of GPT-2's parameter names to tensors, as `GPT2LMHeadModel.state_dict()` and
  GPT-2's published `model.safetensors` hold them, with or without the `transformer.` prefix and
  `lm_head.weight`. It transposes the weights of GPT-2's `Conv1D` layers, keeps query, key and
  value fused, ties the output head to the token embedding and ignores the attention-mask buffers
  that older Transformers versions save. Missing, unexpected or mis-shaped tensors, an
  `lm_head.weight` that differs from `wte.weight`, and a `layer_norm_epsilon` other than 1e-5,
  the epsilon of NEUBAU's layer norms and of every published GPT-2, raise a `ValueError` before
  any weight changes. The network is `build_default_lm`'s in GPT-2's layout, with inputs of any
  length up to `n_positions`. In evaluation mode it gives the logits of Transformers'
  `GPT2LMHeadModel` up to float32 rounding at every token position, with right and left padding
  too: with random weights in the 124M model's size, logits up to 88 differed by at most 6.5e-5.
  NEUBAU reads no weight files and depends on no Hugging Face package; read them with
  `safetensors.torch.load_file`, for example. `gpt2_state_dict` returns the weights of such a
  network under GPT-2's names, for `GPT2LMHeadModel.load_state_dict`.
- `KVCache`, in the new module `neubau.generation` and importable from `neubau`, keeps the keys
  and values of a network's causal attention layers, so that the network computes only new
  tokens: a batch of prompts once, then one token per sequence and call, instead of the whole
  sequence again for every token. `KVCache(network, batch_size=..., max_len=...)` allocates its
  buffers at full size, one key and one value buffer per `CausalEncoderLayer`, population layers
  included, and `cache.network` runs the network's nodes with it, with inputs of any length.
  Every one-token call has the same shapes, so `cache.compile()` compiles the step once for every
  token, and the step is one graph with `fullgraph=True`. The compiled step writes the new keys
  and values into the buffers in place, and since `cache.compile()` marks the buffers as static
  inputs, it also runs as a CUDA graph with `mode="reduce-overhead"`. A compiled cache runs the one-token
  calls of mixture and population language models with `dispatch="fixed"`, whatever the
  mixtures' own dispatch: it selects the same experts and, without a capacity limit, computes the
  same outputs, and unlike the grouped and loop dispatches it keeps the step in one graph. An
  uncompiled cache on a CUDA device does the same for up to 128 sequences, where the grouped
  dispatch's copy to the host holds up every step and the fixed dispatch's extra rows cost little.
  Prompts keep each mixture's own dispatch, and afterwards every mixture has it back. The outputs equal
  those of the whole sequence up to rounding, for the language models of the default, MoE and
  population factories: pre-norm and post-norm, sinusoidal and learned positions, with or without
  `embedding_scale`. On a CPU with three threads, a 4-layer `build_default_lm` with `d_model=128`
  and `max_seq_len=256` extends 4 prompts of 32 tokens by 128 tokens each in 0.13 s, against
  2.9 s computing the whole sequence for every token, and in 0.07 s with the step compiled.
- Prompts of different lengths form one right-padded batch, with the pad mask marking padding as
  elsewhere in NEUBAU. Each sequence keeps its own length in the cache, and its positions continue
  from it. Padding does not count towards the length, so a sequence that has stopped keeps its
  row and feeds padding, and every call keeps the same shapes.
- `SparseTopKMoELayerNode` applies no capacity limit while it runs with a cache. The limit counts
  the tokens of one call, so a step of one token per sequence would drop other tokens than the
  whole sequence does, and the cached keys and values of earlier positions would no longer match
  it. A mixture with a capacity limit therefore generates what the whole sequence computes with
  `capacity_factor=0`, whatever the batch.
- `generate(network, input_ids, pad_mask=..., max_new_tokens=...)` extends a batch of prompts with
  a cache: greedily by default, or by sampling with `temperature`, optionally from the `top_k`
  most likely tokens, with a `generator`. It stops a sequence after an optional `stop_token`, and
  returns the new tokens and a pad mask marking the positions after each sequence's stop. A cache
  passed to it is reset and reused, compiled step included, and the prompts run eagerly unless
  the cache compiles them (see below), so prompts of any length reuse one compiled step.
- The cache is a run setting, `kv_cache`, which `CausalEncoderLayer`,
  `SparseTopKCausalEncoderPopulationLayerNode`, `PositionalEncodingNode` and
  `SparseTopKMoELayerNode` take. Unlike the other run settings it holds an object of one session,
  so no network saves it (`neubau.run_settings.UNSAVED_RUN_SETTINGS`), and saved files and state IDs
  stay as they are. `cache.network` runs its nodes with it and leaves the values they hold as
  they are, so networks that share the nodes run as before. Without a cache every node computes
  as before.
- `KVCache.compile(prompts=True)` compiles the calls of more than one token per sequence as well,
  apart from the steps and with dynamic shapes, so that prompts of every length share one graph;
  `generate` then runs its prompts compiled instead of eagerly. A mapping gives their
  `torch.compile` options instead, and of the steps' options they take only `backend`.
  `cache.compiles_prompts` tells whether a cache compiles them. It is off by default, as the first
  prompt waits seconds for the compilation; every later one saves the time the host takes to
  launch its kernels one at a time. On an RTX 4070 the 64-token prompts of GPT-2 (124M
  parameters, bfloat16) took 1.9 instead of 6.9 ms for one sequence and 6.6 instead of 10.1 ms for
  16, compiled this way. In a model with mixtures the dispatch breaks the prompts' graph into
  pieces, which compile one by one. A call of a compiled cache's network checks that every cached
  layer takes its turn only where the call runs eagerly throughout, since a piece that breaks off
  may run eagerly in the middle of a layer.
- `KVCache.compile()` takes `decode_attention`, `"flex"` (the default) or `"sdpa"`; other values
  raise a `ValueError`. With `"flex"` the compiled one-token steps on a CUDA device attend with
  flex attention's decoding kernel (`neubau.decode_attention`). Scaled dot-product attention with
  a boolean mask over the whole buffer, which the steps called before and which `"sdpa"` keeps,
  selects the memory-efficient kernel: it reads every position of the buffer, whatever each
  sequence holds, and splits the work only among sequences and heads, so with few sequences most
  of a GPU idles. The decoding kernel also splits the positions among the GPU's units, and its
  block mask, which reads the cache's lengths, has it read the blocks of 128 positions up to each
  sequence's own and skip the rest, so a step's attention takes time in proportion to the
  positions held rather than to `max_len`. Layers whose heads do not have a power of two of at
  least 16 features, and layers that apply dropout, attend with scaled dot-product attention, as
  do uncompiled calls, prompts and calls on the CPU. Both kernels give the same outputs up to
  rounding, and a compiled step with flex attention stays one graph and runs as a CUDA graph with
  `mode="reduce-overhead"`, in GPT-2's layout and with grouped-query attention, rotary positions
  and QK-norm. On an RTX 4070, GPT-2 (124M parameters) in bfloat16, with the steps as CUDA graphs,
  extended 64-token prompts by 128 tokens at 1,079 tokens per second with flex attention against
  1,024 with scaled dot-product attention for one sequence in a cache of 192 positions, and at
  1,115 against 914 in a cache of 384; for 16 sequences at 11,083 against 10,192 and at 10,815
  against 8,192. Flex attention was the faster kernel in every case measured, more so in the
  longer cache, whose unused positions it skips. In float32, 16 sequences generated 7,913 against
  5,873 tokens per second, with the same tokens in every row; in bfloat16, 3 of the 16 rows parted
  from scaled dot-product attention's tokens from their third new token on, as rounding in
  another kernel can make them.
- Causal layers take the run setting `attention_kernel`, `"sdpa"` (the default) or `"flex"`. With
  `"flex"`, calls of several tokens that run compiled on a CUDA device, without attention dropout
  and with heads of a power of two of at least 16 features, attend with flex attention under a block
  mask (`neubau.sequence_attention`) in place of a dense boolean mask: batches with
  `padding_side="any"`, whose mask merges each sequence's padding into the causal mask, sliding
  windows, and prompts of a key-value cache, whose mask covers the cache's whole buffers. The block
  mask reads the pad mask, the causal mask and the cache's lengths themselves and lists the blocks
  of 128 queries and 128 keys that a query sees, so the blocks above the diagonal, those of a
  left-padded sequence's padding, those outside a window and the cache's unused positions are
  skipped. Right-padded batches without a window keep `is_causal=True`, layers with rolling buffers
  and one-token steps their kernels, and everything else scaled dot-product attention. The outputs
  equal those of `"sdpa"` up to rounding, rows that see no key zeros included, in compiled language
  models with left and right padding, grouped-query attention, rotary positions and windows, and
  generation with compiled prompts gives the same tokens; the tests run on the CPU with flex
  attention let through there, without gradients, which flex attention does not compute on the CPU.
  On a CUDA device, compiled training steps with left padding, a grouped rotary window and right
  padding with a window give `"sdpa"`'s logits and gradients, in float32 and bfloat16. On an RTX
  4070, in training steps of GPT-2 small's shape at 1,024 positions in bfloat16, the gradients came
  within 0.7 % of `"sdpa"`'s, but flex attention ran slower than scaled dot-product attention with a
  dense mask: 22,200 tokens per second against 38,300 with left padding and 33,900 against 39,000
  within windows of 256 positions, in up to 20 % more memory, so `"sdpa"` stays the default. A cache
  takes the setting, as every run setting, when it is made. NEUBAU 0.2.0 refuses networks saved with
  the setting.
- `EncoderLayer` and `CausalEncoderLayer` take the layer options of open models such as Llama,
  Mistral and Qwen, each off by default: `num_kv_heads`, grouped-query attention, in which each
  key and value head serves `num_heads // num_kv_heads` consecutive query heads; `head_dim`, a
  head size of its own, so that the heads together may be wider than `d_model`, as in Qwen3;
  `qk_norm`, RMS normalisation of each query and key head with learned scales, before the rotary
  positions; `rotary` and `rotary_base` (default 10000), rotary positions of queries and keys in
  the "rotate half" convention of Transformers' Llama; `rotary_scaling`, a `RotaryScaling` or a
  mapping of its fields, which lowers the rotary frequencies as Transformers does for contexts
  longer than a model first trained on: `"llama3"`, Llama 3.1's scaling, with `factor`,
  `low_freq_factor`, `high_freq_factor` and `original_max_position_embeddings`; `"linear"`, with
  `factor`; `"dynamic"`, dynamic NTK scaling, which raises the base once a call's positions pass
  `original_max_position_embeddings`; `"yarn"`, with YaRN's optional `beta_fast`, `beta_slow`,
  `mscale`, `mscale_all_dim`, `truncate` and `attention_factor`, which multiplies the queries and
  keys too; and `"longrope"`, with a `short_factor` and a `long_factor` for each frequency, chosen
  by a call's largest position, and an `attention_factor`; `rotary_dim`, the number of features of
  each head, the first ones, that the rotary positions turn (default all), as Phi-4-mini's
  `partial_rotary_factor` sets it, while the others pass unturned; `attention_bias`, and
  `attention_out_bias`, which gives the output projection a bias of its own, as Qwen2's query, key
  and value projections alone have biases; `norm`, `"layer"` or `"rms"`, with `norm_eps` (default
  1e-5); `gated_ffn`, a feed-forward layer `down(act(gate(x)) * up(x))` with the dropout on the
  product, which is SwiGLU with the new activation `"silu"`; and `ffn_bias`. Every option works in
  bidirectional and causal layers. Rotary positions count from the start of the input, and with a
  key-value cache from each sequence's own length; since rotary attention depends only on how far
  apart two positions are, left padding changes no output at a token. The layers compute the angles
  in float32 in every call and keep no buffer of them. A layer keeps `torch.nn.MultiheadAttention`
  whenever its options allow it, so existing layers keep their modules, state-dict keys and outputs;
  otherwise its attention is the new `GroupedQueryAttention`, with `MultiheadAttention`'s parameter
  names (`in_proj_weight`, `in_proj_bias`, `out_proj`) and `q_norm` and `k_norm`, which attends in
  one `scaled_dot_product_attention` call with `enable_gqa`. With `gated_ffn=True` the layer's `ffn`
  is the new `GatedFeedForward`, whose fused `gate_up_proj` holds the gate's rows first. A `KVCache`
  holds the key and value heads only, `(batch, num_kv_heads, max_len, head_dim)`, and
  `KVCache.new_positions` gives the positions of new tokens. A layer saves an option only where it
  differs from its default, so layers saved before load unchanged and keep their state IDs. Language
  models with these options compile into one graph with `fullgraph=True`, for training with either
  padding side and as compiled cache steps.
- `RMSNormNode` normalises with RMS norm and learned scales. `PositionalEncodingNode` takes
  `encoding="none"`, which adds no positions and keeps the dropout and the length check.
  `neubau.builders.build_norm_node` builds a `LayerNormNode` or, for `norm="rms"`, an
  `RMSNormNode`. The builders of encoder bodies take the layer options, pass them to every layer
  and build their trailing norm with `build_norm_node`.
- `ModelFactorySpec` takes the layer options, `positional_encoding="rotary"` with `rotary_base`,
  `rotary_scaling` and `rotary_dim`, and `tie_embeddings`. Rotary positions apply to the text
  layers, whose token inputs then add none; vision inputs keep sinusoidal patch positions, and
  `positional_encoding="none"` gives the token inputs no positions at all. With
  `tie_embeddings=False` a language model projects with an output head of its own, `lm_head`, a
  bias-free `FullyConnectedNode` that the models built with one `FactoryState` share; multi-token
  heads stay tied to the token embedding. The default and MoE families pass the options to every
  encoder layer, text and vision, and the norm options to the trailing norms. The MoE family's
  experts take `gated_ffn` and `ffn_bias` in place of its layers, and the population family refuses
  all layer options. The new fields count in `spec_fingerprint` only where they differ from their
  defaults, so existing specs keep their fingerprints.
- `FFNExpertNode` takes `gated_ffn` and `ffn_bias`, the feed-forward options of `EncoderLayer`: with
  `gated_ffn=True` an expert is a `GatedFeedForward`, which with `activation="silu"` is SwiGLU, as
  in the feed-forward layers of Llama-style models, and `ffn_bias=False` leaves out the biases of
  both projections. `build_sparse_top2_moe_ffn_node` and `build_sparse_top2_moe_ffn_nodes` pass them
  to every expert, and the MoE family passes `base.gated_ffn` and `base.ffn_bias` to its experts.
  `dense_to_moe` gives gated layers gated experts, and layers without biases experts without biases.
  The grouped dispatch runs a class of gated or bias-free experts in two grouped matrix
  multiplications in bfloat16, as it runs dense ones, the gate and up projections in the first, and
  the fixed dispatch in two batched ones in any dtype; gating, biases and the activation, now
  `"silu"` too, set the class. An expert saves the options only where they are set, so experts saved
  before load unchanged, and one that sets them requires them, so that NEUBAU 0.2.0 refuses it
  rather than load it as a dense expert with biases. Gated experts have run on the CPU only.
- `neubau.factories.build_llama_lm` builds a language model in Llama's layout from the values of
  Transformers' `LlamaConfig`, by default those of Llama 2 7B, and loads `LlamaForCausalLM`'s
  weights into it: pre-norm layers with RMS norms, rotary positions of base `rope_theta`,
  grouped-query attention, SwiGLU feed-forward layers, a final RMS norm and an output head of its
  own or, with `tie_word_embeddings=True`, the token embedding, with optional attention and MLP
  biases. `build_qwen2_lm` does the same for `Qwen2ForCausalLM`, whose query, key and value
  projections alone have biases, and `build_qwen3_lm` for `Qwen3ForCausalLM`, whose layers add
  QK-norm. Rotary positions scaled as in Llama 3.1 and later (`rope_type` `"llama3"` in
  `rope_parameters` or `rope_scaling`), linearly (`"linear"`), by dynamic NTK scaling (`"dynamic"`),
  YaRN (`"yarn"`) or LongRoPE (`"longrope"`) are scaled as Transformers scales them, with its
  defaults for `original_max_position_embeddings` and `factor`. `max_seq_len`, NEUBAU's own and by
  default `max_position_embeddings`, is the longest input, so that a model can run past the context
  its configuration names. `llama_state_dict` returns a network's weights under these names, for
  `load_state_dict` of the model with the matching configuration; its query, key and value
  projections, and its gate and up projections, are slices of NEUBAU's fused ones. The state dict is
  checked before anything is copied: missing, unexpected or mis-shaped tensors raise a `ValueError`,
  and so do a `hidden_act` other than `"silu"`, `"swish"`, `"gelu"`, `"gelu_pytorch_tanh"` and
  `"relu"`, other scalings of the rotary positions (such as `"proportional"`), rotary positions on
  part of each head (`partial_rotary_factor`) and `layer_types` other than `"full_attention"` and
  `"sliding_attention"`. The rotary frequencies that older checkpoints save (`rotary_emb.inv_freq`)
  are ignored. With random weights in small configurations, scaled rotary positions included, the
  logits agree with Transformers' to 1e-5, with and without padding and with a cache (for dynamic
  scaling and LongRoPE, whose frequencies change as a cache grows, step by step with Transformers'
  cache), greedy `generate` gives Transformers' tokens, compiled or not, and Transformers loads
  `llama_state_dict` and computes NEUBAU's logits.
- `CausalEncoderLayer` takes `sliding_window`, attention within a sliding window: each position sees
  itself and the `sliding_window - 1` positions before it, as Transformers' `sliding_window` does,
  in both padding sides, cached steps and compiled one-token steps on CUDA devices, where flex
  attention's decoding kernel reads only the window's blocks
  (`neubau.decode_attention.decode_block_mask` and `flex_decode_attention` take `window`). The cache
  holds every position unless made with `rolling_windows=True` (see below). `EncoderLayer` refuses
  the option, and saved layers record it as a requirement. `ModelFactorySpec` takes `sliding_window`
  for its text layers and `sliding_window_layers`, the indices of the layers that take it in the
  default family (default all), which `build_causal_encoder_nodes` and `build_causal_body` take as
  `windowed_layers`; the MoE family gives the window to every text layer and the population family
  refuses it. `neubau.factories.build_mistral_lm` builds Mistral's models from the values of
  `MistralConfig`, by default Mistral 7B v0.1's, whose layers attend within 4,096 positions, and
  `build_qwen2_lm` and `build_qwen3_lm` take `use_sliding_window`, `sliding_window`,
  `max_window_layers` and `layer_types` as their configurations do, where they refused windows
  before. With random weights in small configurations and windows shorter than the sequences, the
  logits agree with a plain PyTorch model and with Transformers' `MistralForCausalLM`,
  `Qwen2ForCausalLM` and `Qwen3ForCausalLM` to 1e-5, with padding on either side and with a cache,
  and greedy `generate` gives Transformers' tokens, compiled or not. The decoding kernel's windowed
  block mask is tested on the CPU against a dense mask, and on a CUDA device compiled cached steps
  with windows narrower than the prompts generate an uncompiled cache's tokens, with and without
  CUDA graphs.
- `KVCache` takes `rolling_windows`: with `True`, a layer whose `sliding_window` is shorter than
  `max_len` keeps only the positions its window reaches, in a rolling buffer of `sliding_window + 1`
  positions instead of `max_len`, so that Mistral's layers, for example, hold 4,097 positions
  however long the sequences grow. Position `p` takes the place of position `p - sliding_window`,
  which no later token sees, and the extra position takes what a call need not keep, such as its
  padding. A call of several tokens, such as a prompt longer than the window, attends to the buffer
  as it was and to its own keys and values before it keeps the last `sliding_window` of them. Layers
  with a rolling buffer attend with `scaled_dot_product_attention` in every call, compiled one-token
  steps on CUDA devices included; the other layers keep buffers of `max_len`. `KVCache.rolls(layer)`
  tells which layers roll. On the CPU, prompts longer and shorter than the window, calls of several
  tokens after the buffers have wrapped, single tokens, padding in each and a cache used again after
  `reset` compute what the whole sequence computes, and compiled steps generate the tokens of a
  cache without rolling buffers, on a CUDA device too, with and without CUDA graphs. On an RTX 4070,
  for a 12-layer model of width 768 with 4 key-value heads and windows of 256 positions, in bfloat16
  and compiled with CUDA graphs, with prompts of 1,024 tokens and 512 new ones, eight sequences
  generated 6,470 tokens per second with rolling buffers against 5,740 with full ones, in 1.03 GB
  instead of 1.19, and one sequence 1,010 against 1,040.
- `KVCache` takes `block_size` and `num_blocks` for a paged cache, whose sequences share the memory
  of the keys and values. Every layer without a rolling buffer keeps a pool of `num_blocks` blocks
  of `block_size` positions, and `cache.block_table` says which block holds each sequence's
  positions from `j * block_size` on. A call hands each sequence the free blocks that its new
  positions need, worked out on the device so that compiled steps keep their shapes, and `reset`
  takes them all back, so the pools need room for the positions the sequences hold together rather
  than for `batch_size * max_len`. `cache.free_blocks` counts the blocks left, and in eager mode a
  call for which too few are free raises `ValueError`. Each layer attends to its sequences' blocks
  gathered into the layout of an unpaged buffer, so the outputs are those of an unpaged cache: on
  the CPU, prompts with padding, single tokens, sliding windows, grouped heads and rolling buffers
  in other layers give an unpaged cache's logits, and mixtures and compiled steps its tokens. The
  gather copies all `max_len` positions of every sequence in every layer and step, which a decoding
  kernel that reads the blocks through the table would save. On a CUDA device, compiled paged caches
  generate an unpaged cache's tokens, with and without CUDA graphs. On an RTX 4070, in GPT-2 small's
  shape in bfloat16 compiled with CUDA graphs, with prompts of 128 tokens and 256 new ones, paging
  cost 3 % of the tokens per second for one sequence with blocks of 16 positions and 5 % with blocks
  of 128, and 24 and 28 % for sixteen sequences.
- `neubau.factories.build_phi3_lm` builds Phi-3's and Phi-4-mini's models from the values of
  Transformers' `Phi3Config`, by default Phi-3-mini's, and loads `Phi3ForCausalLM`'s weights into
  it: Llama's layout without biases, whose fused `qkv_proj` and `gate_up_proj` are NEUBAU's fused
  projections as they are. `phi3_state_dict` returns a network's weights under these names.
  `partial_rotary_factor`, with which Phi-4-mini turns half of each head, gives the layers'
  `rotary_dim`; LongRoPE (`rope_type` `"longrope"`, or `"su"` and `"yarn"`, which Transformers reads
  as LongRoPE for Phi-3) takes its original context from the `original_max_position_embeddings`
  beside the rotary parameters, as `Phi3Config` does; `sliding_window` applies to every layer;
  `resid_pdrop` becomes `residual_dropout_p`, and `embd_pdrop` changes nothing, as in Transformers.
  Other scalings, and a `partial_rotary_factor` that turns an odd number of features, raise a
  `ValueError`. With random weights in small configurations, the logits agree with a plain PyTorch
  model and with `Phi3ForCausalLM` to 1e-5, with padding on either side and with a cache, greedy
  `generate` gives Transformers' tokens, compiled or not, and Transformers loads `phi3_state_dict`
  and computes NEUBAU's logits. With LongRoPE a cache keeps the keys of earlier calls with their
  frequencies, which agrees with Transformers' cache step by step; `Phi3ForCausalLM.generate`
  instead computes the whole sequence again once it outgrows the original context, so its tokens may
  differ from there on.
- `gpt2_state_dict` refuses networks whose layers use the options of open models.
- Networks that share nodes can run in several threads at once, each with its own run settings,
  and a network wrapped with `torch.compile(network)` runs with its own. The outermost network
  keeps the settings of its forward pass in state of the running thread, its network-wide values
  and a key, and each node it holds keeps the values the network sets for that node alone under
  the key, which depends only on the network's structure and settings. In a forward pass a node
  runs with its value under the running key, or else the network-wide value, or else its own; a
  node that the running network does not hold runs with the values it holds. `torch.compile`
  traces the thread's state into the graph without a graph break, also with `fullgraph=True`,
  guards on the key and the values and compiles again once when they change. Setting them back
  reuses the earlier graph, other threads reuse the graphs, and separately built networks of the
  same structure and settings still share theirs. Outside forward passes a node runs with, and
  its properties return, the values it holds, which a network sets when its settings are set,
  when nodes are added, on loading and when it runs in eager mode, unless they are its values
  already; a wrapped network leaves them as they are. A checkpointed layer recomputes in backward
  with the values of its forward pass, also in another thread or after the settings changed.
  `torch.compile(cache.network)` still raises a `ValueError` while PyTorch traces it, now with a
  message that points to `cache.compile()`. Saved files and state IDs are unchanged. Reading a
  setting inside a forward pass takes about 0.1 µs longer, 1 to 2 % of the eager forward pass of
  a 12-layer language model with `d_model=32` on one CPU thread; compiled calls take as long as
  before.
- In eager mode `Network.forward` works out the device it checks its inputs against once and
  keeps it, where 0.2.0 walked every parameter and buffer of every node on every call. It works
  the device out again after any network or node moves, through `Module._apply` (`to`, `cuda`,
  `cpu`, `half`, `to_empty` and the others) or `Node.to`, also when a move fails part of the way;
  after any network's nodes change; in copies and unpickled networks; and before it reports an
  input on another device, so a device it kept never gives a false error. One mark for the whole
  process tells it that something moved, since nodes are shared between networks and nested in
  composite nodes. On one CPU thread, the forward pass without gradients of a 12-layer tiny
  language model takes 1.65 ms instead of 2.00 ms (17 % less), and a training step 5.70 ms
  instead of 6.01 ms (5 % less). Error messages are unchanged; "Upgrading from 0.2.0" describes
  tensors moved directly. `Network.device` still walks on every read.
- `neubau.transformations` changes trained nodes and says whether each change keeps the node's
  function. Each operation returns a `Transformation`: a new node built from a copy, with the
  original's name, `exact` and a `note`, while the original stays as it was. `exact` means the
  same outputs in evaluation mode, up to rounding, at every position that is not padding.
  `widen_feed_forward` adds hidden units whose output weights are zero (exact).
  `prune_feed_forward` removes given hidden units, or keeps the `d_ff` units with the largest
  weight norms; it is exact only when the removed units add nothing. `zero_output_layer` builds a
  layer like a template whose attention and feed-forward branches start at zero output, exact in
  a pre-norm stack. `dense_to_moe` turns a dense feed-forward layer into a
  `SparseTopKMoELayerNode` of copies of it, exact without noise and without a capacity limit, or
  on inputs from which the limit drops no pair (`dropped_pairs` counts them); its router starts
  from random weights, so that the experts can grow apart. `split_expert` splits an expert in
  two, each with half its router probability, exact in a `MoELayerNode` without noise.
  `post_norm_to_pre_norm` and `learned_to_rotary` convert stacks of layers approximately; they
  need a short repair by training. `replace_node` and `insert_node` put nodes into a network in
  place: they keep its connections, carry the run settings set for the old node over to the new
  one, give it the network's training mode, and leave the network unchanged when a node does not
  fit. `output_drift` gives the largest difference between the outputs of two nodes or networks
  in evaluation mode. The operations take the layer options of open models, gated and bias-free
  feed-forward layers included, which `dense_to_moe` turns into gated and bias-free experts. All but
  `post_norm_to_pre_norm` raise a `ValueError` for a node that has quantised layers, or whose child
  nodes have: transform a network before quantising it. Transformed nodes save, load and compile
  like any node of their type. On trained 3-layer language models with `d_model=32`, whose logits
  reach about 13, widening a feed-forward layer and deepening a pre-norm stack left the logits as
  they were, turning a feed-forward layer into four experts moved them by 4e-6, and converting
  post-norm to pre-norm layers moved them by up to 11.7, after which 100 optimiser steps brought the
  loss from 2.746 to 1.963, against 1.949 before the conversion.
- `dense_to_shared_moe(layers, experts_per_layer=...)` turns several dense encoder layers into
  copies that share one `SparseTopKMoELayerNode`, an expert pool of `experts_per_layer` copies of
  each layer's feed-forward layers under one new router, as causal population layers share theirs.
  With two layers or more it is approximate, since the router does not know a token's layer, and
  needs repair by training; with one it is as exact as `dense_to_moe`.
  `replace_ffn_node(network, old, new)` gives every layer of a network that holds the `ffn_node`
  `old` the node `new` instead, all at once, so that a pool stays shared when `widen_feed_forward`,
  `prune_feed_forward` or `split_expert` transform it; transforming one of its layers gives that
  layer a pool of its own.
- `neubau.growing` grows trained networks in place, applying the node transformations to the encoder
  and causal encoder layers among a network's top-level nodes (`stack_layers`).
  `widen_network(network, d_ff=..., num_heads=..., num_kv_heads=...)` widens every layer's
  feed-forward layers, a shared expert pool once, its attention to more heads
  (`add_attention_heads`, below), or both, and keeps the function exactly.
  `widen_residual(network, factor=2, split_std=None)` widens the residual stream, `d_model`, by a
  whole factor and keeps the function exactly too: each feature becomes `factor` copies of itself,
  which layer and RMS norms treat as the feature itself, weights that write the stream copy their
  rows, and weights that read it split their columns into parts that add up to them, with noise that
  sums to zero over the parts so that the copies can learn apart, as in Net2Net. The heads, their
  size and the hidden units stay as they are. A sinusoidal positional encoding becomes a learned one
  that holds copies of its table, an embedding scaled by `sqrt(d_model)` divides its copies by
  `sqrt(factor)`, and the norm before a tied head divides its outputs by what the embedding's copies
  multiply the logits by. Population layers, quantised nodes and node types it does not know are
  refused before anything changes.
  `deepen_network(network, after=None, init="zero")` inserts a layer after each layer that `after`
  names, every layer by default: one that starts at zero output, exact in a pre-norm network, or
  with `init="copy"` a copy of the layer before it, which is not.
  `grow(network, steps, repair=..., inputs=...)` runs such steps in turn, each followed by
  `repair(network, record)`, the caller's own training, and returns a `GrowthRecord` per step: what
  it changed, the parameter counts before and after it, whether it was exact, and, given `inputs`,
  how far it moved the outputs. `merge_networks(networks, top_k=2)` builds from trained networks of
  one structure, such as branches trained from one base on different data, one whose stack layers
  have mixtures as their `ffn_node`, with expert `i` holding the feed-forward weights of
  `networks[i]` and a new router, and the mean of their other weights; merging equal networks keeps
  their function, merging branches needs repair by training.
- `add_attention_heads(layer, num_heads=..., num_kv_heads=None)` returns a copy of an encoder or
  causal encoder layer with more attention heads of the same size, whose output projection's columns
  are zero, so the layer keeps its function. The new heads' query, key and value weights are drawn
  with the standard deviation of the trained ones. With grouped key and value heads, the new query
  heads of each old group follow its old ones and new key and value heads serve new query heads
  alone, so the old heads keep theirs. A layer that attended with `torch.nn.MultiheadAttention`
  attends with `GroupedQueryAttention` afterwards, which computes the same up to rounding.
  Population layers, whose attention has no head size of its own, are refused.
- `quantize(network, bits=8, group_size=None, nodes=None, tied_heads=False, copy=False)` stores
  the linear weights of a trained network for inference in `QuantizedLinear` modules, in 8 bits
  (symmetric, one scale per output feature) or 4 bits (two to a byte, with a scale and zero point
  per `group_size` input features, 128 by default), and dequantises them in each matrix
  multiplication. It quantises the attention projections of encoder layers, causal and
  population layers included, whose `MultiheadAttention` then gives way to an equivalent
  `GroupedQueryAttention`, those of decoder layers and attention nodes, whose `MultiheadAttention`
  gives way to a `SplitProjectionAttention` with a module for each projection, and every
  `torch.nn.Linear` of the nodes: dense and gated feed-forward layers, experts, fully connected
  nodes such as an untied head, and adapters. Routers, embeddings, norms, convolutions and biases
  stay as they are, and so do tied heads, unless `tied_heads=True` gives each a quantised copy of
  the embedding: an output head as its model, a multi-token head beside its adapter, in an
  `AdapterWithTiedHead`. `nodes` limits a call to some nodes and their child nodes, and modules that
  are quantised already stay as they are, so the head can take 8 bits and the layers 4. The call
  checks every module before it changes any: unsupported bits or group sizes, layers whose input
  size is not a multiple of the group size, and unknown nodes raise a `ValueError`. The modules
  change in place, by class, unless `copy=True`. On CUDA in bfloat16, with compute capability 8.0
  or newer, 4-bit layers whose sizes suit it multiply with PyTorch's int4 kernel
  (`aten._weight_int4pack_mm`). Mixtures run quantised experts with their own modules rather
  than over stacked weights. Quantised networks generate with compiled caches, compile into one
  graph with `fullgraph=True`, and save and load: a quantised node's configuration records its
  quantised modules and their schemes under `"quantization"`, which enters its state ID with the
  integer weights, while the other nodes keep theirs. The weights cannot be trained, and
  `gpt2_state_dict` and `llama_state_dict` do not take quantised networks, so load weights first
  and quantise afterwards. The node transformations other than `post_norm_to_pre_norm` refuse
  quantised nodes too, so transform a network before quantising it. On an RTX 4070, over 256
  LAMBADA passages, GPT-2 (124M parameters) with 8-bit layers kept the most likely token of its
  bfloat16 model at 91.7 % of positions (mean KL divergence 0.025). Quantising its tied output
  head as well costs more: in 8 bits it kept 77.9 %, and in 4 bits 18 %, which breaks the model,
  since a few features of GPT-2's final hidden states reach about 300, where the others stay
  below 2, and magnify the head's rounding. On a CPU, over 8 passages, 4-bit layers kept 77.7 %
  in groups of 128 and 81.0 % in groups of 32, against 91.6 % with 8-bit layers. On the RTX 4070,
  with the steps as CUDA graphs and Inductor's coordinate-descent tuning, one sequence generated
  1,628 tokens per second with 8-bit layers and head and 2,005 with 4-bit layers and an 8-bit
  head, against 1,115 in bfloat16. The 8-bit figure needs the tuning, which fuses one row's
  cast, product and scaling into one kernel. Compiled without it, or for more than one row,
  Inductor turns that form into PyTorch's int8 matrix multiplication, which is several times
  slower (407 tokens per second for one sequence, 1,543 for 16), so there 8-bit layers multiply
  with their scaled weight instead. With the blocks' layers quantised, that form generated 1,051
  tokens per second for one sequence and 10,793 for 16, against 11,394 in bfloat16 and 11,982
  with 4-bit layers.
- `quantize(..., outlier_features=k, calibration=inputs)` keeps the weights of the `k` input
  features of each quantised layer with the largest magnitudes in its inputs unquantised: `quantize`
  runs the network on the calibration batches in evaluation mode, through the quantised layers, and
  quantises each layer it reaches again from its original weight, with zeros in place of those
  columns, while the layer's `outlier_indices` and `outlier_weight` give back the difference to the
  original columns in every form of its product. A layer that no batch reaches keeps all its
  features quantised. The quantisation scheme saves them as `"outliers"`, which enters the state ID.
  In a test with two input features of a small model's output head 50 times larger than the others,
  keeping them cut the largest error of the logits with a 4-bit head from 4.3 to 0.19. The next item
  gives its measurement on GPT-2 and Qwen3.
- `quantize(..., fit_scales=True, calibration=inputs)` fits the scales to calibration inputs rather
  than to the weights alone: each scale, of a row for 8 bits and of a group for 4, keeps the
  fraction of its weights' range, from 1 down to 0.5 in steps of 0.05 (`FIT_CLIP_RATIOS`), under
  which its share of the error of the layer's outputs on the inputs it gets in the calibration run
  is least, and the weights beyond the clipped range take the largest integer, as AWQ (Lin et al.,
  2023) clips them. `fit_clip` runs the search for one weight, and `QuantizedLinear.from_weight`
  takes the fractions as `clip`. Each layer keeps at most 512 rows of its calibration inputs, spread
  over the batches and their rows. Fitted scales save and load as any others. In tests on the CPU
  the search gives every scale the least error among the fractions, and with a few loud weight
  columns whose inputs are quiet it cuts a layer's error by more than a quarter; on a small model
  with random weights it lowered the error of the feed-forward layers' outputs, and that of the
  logits fell by 5 % with 4-bit layers but rose by 2 % with 8-bit ones. On 32 LAMBADA passages,
  calibrated on 16 others, with 16 outlier features per layer and 4-bit groups of 128, against the
  unquantised model (in float32; Qwen3 4B in bfloat16), the two together cut the mean KL divergence
  of 4-bit layers from 0.097 to 0.037 in GPT-2 small, from 0.58 to 0.12 in Qwen3 0.6B, from 0.84 to
  0.11 in 1.7B and from 0.28 to 0.075 in 4B, and raised the share of positions with the reference's
  most likely token from 80 to 88 %, 60 to 77 %, 58 to 83 % and 77 to 87 %; the mean loss of 4-bit
  Qwen3 1.7B fell from 4.45 to 3.73, against 3.70 unquantised. Outlier features alone did more than
  fitted scales alone in every model. With 8-bit layers the two brought Qwen3's divergence from
  0.007 to 0.014 down to 0.002 to 0.004, near what computing in bfloat16 alone gives (0.0008 and
  0.002 for 0.6B and 1.7B). The outlier features add 1 to 3 % to the size of 4-bit weights.
- `export_network(network, inputs, path=None, any_batch=False, any_length=False)` exports a network,
  quantised or not, with `torch.export` for inputs shaped like the example `inputs`, in evaluation
  mode, and saves the program to `path` with `torch.export.save`. The program holds the weights,
  those of quantised layers as their integers, scales and outlier weights, and runs where PyTorch
  runs without NEUBAU: `torch.export.load(path).module()(**inputs)` gives the network's outputs by
  name, and AOTInductor and ExecuTorch take it. It takes inputs of the example's shapes, or with
  `any_batch=True` any number of sequences and with `any_length=True` sequences of any length up to
  the network's own, as a network with a key-value cache does; it holds no cache. For these the
  layers' input checks compare sizes instead of reading them as Python integers, which fixed them in
  the program, and the fixed dispatch concatenates its blocks while exporting. The examples need at
  least two sequences and positions, since `torch.export` fixes sizes of 1. Tests export dense,
  windowed, post-norm, mixture, population and 4-bit networks for any batch and length and compare
  each program, saved and loaded, with the network at five shapes, from one sequence of one position
  to five of the full length. Mixtures need `dispatch="fixed"`; a `ValueError` names those that
  dispatch otherwise. A test loads an exported 4-bit network with outlier features in a Python
  process that never imports NEUBAU and gets the network's logits. Exports on a CUDA device have not
  been run.
- `KVCache.compile` compiles networks with 8-bit layers with Inductor's coordinate-descent tuning,
  which it turns on for the duration of the cache's calls and leaves as it was outside them;
  `cache.tunes_steps` tells whether it does. Other backends than Inductor, and Inductor options
  that set `coordinate_descent_tuning`, leave it to the caller. On an RTX 4070 one sequence of
  Qwen3 4B with 8-bit layers generated 72.7 tokens per second with the tuning and 26.8 without
  it, against 54.4 in bfloat16, and 0.6B 407 against 292 in bfloat16. The first step takes
  longer to compile, as the tuning times variants of each kernel.
- `SparseTopKMoELayerNode.place_experts(devices)` places a mixture's experts on devices of their
  own, such as other GPUs: one device per expert, or None for an expert that stays with the
  router; `place_experts(None)` brings them all back. Each placed expert's rows go to its device
  and its outputs come back to the input's device, where routing, the capacity limit and the
  combination of the outputs stay, and autograd sends the gradients the same way. All three
  dispatches take placed experts; the grouped and fixed dispatches form their classes per
  device, and an expert on a device of another type computes under the autocast settings of the
  input's device. The transfers run eagerly, also in a compiled network, so the loop and fixed
  dispatches break the graph around each expert or class on another device, and
  `torch.compile(..., fullgraph=True)` refuses a fixed mixture with placed experts.
  `neubau.spread_experts(network, devices)` spreads the experts of every mixture of a network over
  `devices` in contiguous shares. `Network.device` is now the device of everything but placed
  experts, which the network's inputs must be on. Moving the network (`to`, `cuda`, `cpu`) or the
  mixture (`to`) leaves placed experts on their devices, where a network's `to` changes only their
  dtype and memory format, so they never pass through the network's device; an expert moved by
  itself raises a `ValueError` until it is placed again. A network saves the placement of its
  mixtures with its state, under the format marker `neubau.network.v3`, which NEUBAU 0.2.0 refuses,
  and `load_network`, `Network.load` and `load_checkpoint` place the experts again unless
  `place_experts=False`; a placement on a device the machine lacks is refused before any expert
  moves. The placement is part of no node's state ID, but of the network's, as its run settings are;
  a network without placed experts keeps its state ID and the marker `neubau.network.v2`.
  `Node.placed_child_nodes()` lists a node's placed children. Placed experts are tested on one GPU
  with experts on the CPU, not across GPUs.
- `neubau.shard_network(network, mesh=None, *, reshard_after_forward=True, mp_policy=None)` shards a
  network's weights across processes with PyTorch's FSDP (`fully_shard`), node by node: each node,
  with its child nodes, holds a shard of its weights and gathers them for its calls, and weights
  that several nodes use, such as a token embedding tied to the output head, are sharded with the
  network as a whole. The network is sharded in place and returned; call it, not its `forward`,
  build the optimiser afterwards and leave its nodes as they are. Each process feeds its own batch,
  and the gradients are averaged as with `DistributedDataParallel`. A mixture's experts get other
  tokens on each process, so sharding a network with sparse mixtures needs
  `FSDPModule.set_reduce_scatter_unused_params`, which PyTorch 2.10 lacks: there it raises a
  `ValueError`, and dense networks shard. Saving a node or network, or working out a state ID, while
  its weights are sharded raises a `ValueError`: `neubau.gathered_weights(network)` gives the nodes
  their full weights while it lasts, so that they save as usual, on one process. To continue, load
  the network on every process and shard it again. In tests with two CPU processes, three optimiser
  steps of dense, mixture-of-experts and population language models gave the weights of training in
  one process up to 1e-5. A network with placed experts cannot be sharded. A `KVCache` made after
  sharding runs the nodes through their FSDP units, and gathers the weights the network shards
  itself around each of its calls, so each process extends its own prompts with `generate`; every
  process must make the same number of calls, so a `stop_token` that ends one process's sequences
  before the others' would leave them waiting. In tests with two CPU processes, a sharded network
  compiled in place (`network.compile()`) trained as the uncompiled one did, and generation with a
  cache, eagerly and compiled, gave the tokens of one process with the whole network; these compiled
  with PyTorch's `aot_eager` backend, not with Inductor. Sharding is tested only with gloo on CPU
  processes so far, not with NCCL on GPUs.
- `neubau.save_optimizer_state(network, optimizer, path)` saves the state of an optimiser that
  trains a network's weights, such as AdamW's step counts and moments and each parameter group's
  settings, in a directory, with `torch.distributed.checkpoint`, keyed by the names of the network's
  weights, which sharding leaves as they are. Each process of a sharded network writes its own
  shards, and nothing is gathered. `neubau.load_optimizer_state(network, optimizer, path)` loads the
  state into the optimiser of the same network on any number of processes, sharded or not, each
  reading the shards its weights need; an unsharded network in one process saves and loads the same
  way. Both raise a `ValueError` for an optimiser that trains weights the network does not hold. In
  tests with two CPU processes, fresh sharded networks and AdamW optimisers loaded from the saved
  weights and state continued training as the saved ones did, and one process loaded the two
  processes' shards into exactly the state they held. A learning-rate scheduler's state is not part
  of it.
- Saved node states carry a history: the state they were trained from, and what trained them
  since. `Node.record_training(tokens, *, sources=(), tasks=(), steps=1)` and
  `Network.record_training(...)` add a record to every node that trains, child nodes and the
  nodes of composite nodes included, once each; a node trains if it or one of its child nodes
  has a parameter that requires gradients. Records of the same sources and tasks add up.
  `Node.history` returns the `NodeHistory` that saving would write: the parent state, the
  records since then, running totals and a snapshot of the node's statistics. Saving a node as a
  new state writes its history into the state's manifest, and that state becomes the parent of
  later records; saving unchanged weights again keeps the state's history, and the records wait
  for the next new state. Loading restores the history. `load_node_history` reads a saved
  state's history, and `node_lineage` follows the parents until one is missing, as after
  pruning, while the totals still cover the whole lineage. The history is no part of the state
  ID, so equal weights keep sharing one state, and states saved without one load with an empty
  history.
- Node files name what they require of the version that loads them. A node whose configuration
  holds an option or a value that NEUBAU 0.2.0 does not have is saved in the format
  `neubau.node.v3`, with a sorted `requires` list such as `["activation:silu",
  "layer_option:rotary"]` (`neubau.persistence.requirements.node_requirements`). Loading refuses
  a `neubau.node.v3` file that requires something the version does not know, with a
  `ValueError` that names it, so a version that adds an option makes the versions before it
  refuse the nodes that use it rather than load them as something else. A node class that a
  version lacks needs no requirement, since loading it there fails on the class. The list is no
  part of the state ID, which the configuration already decides.
- Nodes can count statistics while they train. A node type lists them in `STATISTICS`;
  `node.statistics_enabled` turns counting on (off by default; a `ValueError` for a type without
  statistics), and `node.statistics()` and `node.reset_statistics()` read and clear the counts.
  `Network.enable_statistics()`, `Network.statistics()`, by node name, and
  `Network.reset_statistics()` do the same for every node of a network that counts statistics, child
  nodes included; `enable_statistics(types=...)` only for the nodes of the given types, and
  `statistics()` lists the nodes whose statistics are enabled or were since they were made or
  loaded. `SparseTopKMoELayerNode` counts the tokens it routes (`tokens`), and per expert the tokens
  it kept (`expert_tokens`) and those it dropped over the capacity limit (`dropped_tokens`), padding
  excluded; the three dispatches count alike. The population layers count the same, a
  sequence-routed layer the tokens of the sequences routed to each expert. Counting runs in training
  mode only and adds in place on the device, without a copy to the host or a graph break, also with
  `fullgraph=True`; a forward pass recomputed by activation checkpointing counts once. The counters
  are made on the node's device when statistics are enabled, so enable them after moving the
  network. They are no part of the weights, the state dict or the state ID; each saved history holds
  the statistics since its parent state.
- Encoder layers, causal ones and causal population layers included, count statistics of the real
  tokens they encode: `tokens`; `attention_entropy`, each query head's mean entropy in nats of a
  token's attention weights before dropout; and `attention_rms` and `feed_forward_rms`, the root
  mean square of the features of the updates the attention and feed-forward sub-layers add to the
  residual stream. The fused attention kernels never hold the weights, so counting computes them
  once more, without gradients, in chunks of at most 2**24 scores, about as much work again as the
  attention's scores: `network.enable_statistics(types=SparseTopKMoELayerNode)` counts the routing
  of the mixtures alone. The counts are sums in double precision on the device, so counting still
  copies nothing to the host and breaks no graph. They match attention weights worked out apart from
  the layers, through `MultiheadAttention`'s own weights and, for grouped-query attention with
  rotary positions, scaled dot-product attention of identity values, for every padding side, sliding
  windows and the attention with a module per projection; a network compiled with `fullgraph=True`
  counts what eager mode counts. Calls with a key-value cache count nothing, and the sequence-routed
  population layer counts its routing only, its expert layers their own statistics.
- Encoder layers with feed-forward layers of their own also count `unit_activity`, for each hidden
  unit the share of the real tokens for which its activation, of the gate in a gated layer, is above
  zero, so that units never active can be found and pruned; it is empty for a layer with an
  `ffn_node`. Decoder layers count `tokens`, `attention_entropy` and `cross_attention_entropy`,
  `attention_rms`, `cross_attention_rms` and `feed_forward_rms`, and `unit_activity`, for the real
  target tokens. `FeedForwardBlock` counts `tokens`, `output_rms` and `unit_activity` of every
  token, as it takes no pad mask, and the attention nodes (`MultiHeadAttentionNode`,
  `SelfAttentionNode` and `CrossAttentionNode`) `tokens`, `attention_entropy` and `output_rms` of
  their queries, those of a self-attention node that its pad mask leaves. The counts match those
  worked out apart from the nodes, through `MultiheadAttention`'s own attention weights and the
  feed-forward layers' activations, also with a module per projection, as quantisation gives the
  attention; a compiled sequence-to-sequence network counts what eager mode counts.

### Fixed

- A node whose weight was replaced by another tensor of the same shape, dtype and version, such as
  a new parameter, an assignment to `.data` or `torch.utils.swap_tensors`, kept the state ID and
  saved digest of the old weight until a weight changed in place, since the cache of weight
  digests went by shape, dtype and version alone. The cache now also goes by each weight's
  storage, through a weak reference that keeps no data alive.

### Packaging, CI and documentation

- A CI job installs Transformers, pinned, and compares NEUBAU's GPT-2 with `GPT2LMHeadModel`: the
  logits, with and without padding, and where the dropout acts. Transformers is no dependency of
  NEUBAU, not even a development one, so the other jobs skip that comparison; they check the
  logits against GPT-2's forward pass written out in plain PyTorch in the tests.
- The README shows how to load GPT-2's weights. The architecture notes map GPT-2's parameter
  names to NEUBAU's nodes.
- A speed test to run before each release, `benchmarks/speed.py`, in the repository but not in
  the package. `python -m benchmarks.speed run` builds a dense, two mixture-of-experts (grouped
  and fixed dispatch) and a population language model in GPT-2's layout, and the first three
  again in plain PyTorch with the same weights, whose logits it checks against NEUBAU's in
  float32. For each it records the median time of a forward pass without gradients and of a
  training step, the two implementations' calls alternating, the peak memory of a training step,
  and the graphs and graph breaks of `torch.compile`, and writes them with the machine, the
  versions and the NEUBAU commit to a JSON file under `benchmarks/results/`. `python -m
  benchmarks.speed compare OLD NEW` lists the changes and exits with status 1 when NEUBAU got
  slower than `--threshold` (10 % by default) allows, relative to the plain models where both
  files have them, used more memory, broke the graph more often or failed to compile. With
  `--compile` it also times both implementations wrapped with `torch.compile`, Inductor by default
  or the backend given, and records the seconds the first calls take to compile; on an RTX 4070, at
  the `medium` size in bfloat16, compiled NEUBAU's dense model came within 1.4 % of compiled plain
  PyTorch, the grouped mixture ran 20 % faster for a forward pass and 11 % for a training step than
  the plain one compiled, and the fixed dispatch 42 % and 58 % slower. Compiling takes minutes
  per model on a CPU and is off by default. The first result, on one CPU thread in float32, is
  recorded: NEUBAU's dense model took 1.5 % longer for a forward pass and 0.6 % for a training step
  than plain PyTorch, the grouped mixture 3 % and 7 % with 9 graph breaks, and the fixed mixture
  60 % and 74 % with one graph.
- Tests compare the Llama and Qwen3 layouts with `LlamaForCausalLM` and `Qwen3ForCausalLM` where
  Transformers is installed, and otherwise with a Llama written in plain PyTorch.
- The README shows how to load Llama's and Qwen3's weights, quantise a model for generation and
  record training history, and the architecture notes describe the new parts. They also give a
  measurement of GPT-2 in bfloat16 against float32 (see "Published weights" there). The roadmap
  marks the work done since 0.2.0 and lists new items.

## 0.2.0 (2026-12-15)

### Upgrading from 0.1.0

- Node files are now written with the format marker `neubau.node.v2`, because a node may save
  options that 0.1.0 does not know: `norm_first`, `residual_dropout_p`, a positional `encoding`,
  or a `padding_idx` of `None`. NEUBAU 0.1.0 refuses these files with a format mismatch; it would
  otherwise ignore the options and load a model that computes something else, or fail with an
  unrelated error. 0.2.0 still reads `neubau.node.v1` files. Network files are written as
  `neubau.network.v2` for the same reason, as a network may save run settings (see "New"); 0.2.0
  still reads `neubau.network.v1` files. Checkpoint files keep their marker.
- Four node types save more settings than in 0.1.0: `EncoderLayer`, `CausalEncoderLayer`,
  `PositionalEncodingNode` and `SparseTopKCausalEncoderPopulationLayerNode`. Their content-derived
  state IDs therefore change: a network or checkpoint saved by 0.1.0 counts as changed as soon as it
  loads, and saving it again writes new states, although its weights and outputs are the same. The
  options that only choose how a layer computes, `padding_side`, `right_padding_check`,
  `activation_checkpointing` and `dispatch`, are run settings: the network saves them, not the node,
  so changing one gives the network a new state ID and leaves its nodes' state IDs as they are.
- Token embeddings no longer treat token 0 as padding by default. `EmbeddingNode`,
  `build_text_input_nodes`, `build_text_input_group` and the seq2seq builders default to
  `padding_idx=None`, and the factories, which used 0 without a way to change it, take
  `ModelFactorySpec.padding_idx` (default `None`). With 0, token 0's input embedding started at zero
  and never trained, although in many vocabularies, GPT-2's among them, token 0 is a real token.
  NEUBAU marks padding with the pad mask, so a model needs no padding row. Pass `padding_idx=0` for
  the previous behaviour. Saved embeddings record their `padding_idx`, so nodes saved by 0.1.0 load
  with 0.
- New token embeddings start smaller. `EmbeddingNode` draws its weights with standard deviation
  `d_model ** -0.5` instead of 1, so a token's vector starts with length about 1. The language
  model factories tie their output head to the embedding, and its scores grew with `d_model`: with
  GPT-2's vocabulary and `d_model=768`, the first loss of an untrained 4-layer `build_default_lm`
  was 640, and is now 20 (a uniform guess costs 10.8). In the GPT-2 layout (see
  `embedding_scale` under "New") it goes from 693 to 11.3. The random numbers drawn are the same,
  so every other weight starts as before for a given seed. Saved weights load unchanged. Call
  `torch.nn.init.normal_(node.model.weight)` for the previous start, and set a `padding_idx` row
  back to zero after it.
- `SparseTopKMoELayerNode` takes `dispatch`, which is validated also when set later. The new default
  `"grouped"` sorts the token-expert pairs by expert, so each expert's tokens form one block, and
  runs each expert's module on its block, with one host synchronisation per call instead of one per
  expert. When the computation runs in bfloat16 (CPU, or CUDA on compute capability 8.0 or newer),
  plain `FFNExpertNode` experts with the same settings (`d_model` and `d_ff` multiples of 8, the
  same activation and dropout, train or eval mode included) form a class, and the experts of each
  class of two or more run in two grouped matrix multiplications (`torch.nn.functional.grouped_mm`)
  on their stacked weights. That path computes the experts' layers itself, so it takes only experts
  whose modules run their own class's `forward` without module hooks; the others run their own
  modules. Each class's weights are stacked once per forward pass of the outermost network, cast to
  bfloat16 as they are copied, and every call of the pass shares the stack, so a mixture that
  several layers share keeps one bfloat16 copy for backward, as the loop does under autocast. A
  network compiled in place with `network.compile()` shares the stacks too; a mixture called outside
  a network, or in a network wrapped with `torch.compile`, stacks in each call. Everything that
  depends on the block sizes, from the dispatch's one host synchronisation on, runs eagerly, also in
  a compiled network, which would otherwise be compiled again for most batches. Under forward-mode
  automatic differentiation or a `torch.func` transform, which the grouped path does not support,
  every expert runs its own module. Each expert keeps
  its own parameters and gradients, so saving, loading, freezing, adding experts and per-expert
  optimiser settings are unchanged. `"loop"` keeps 0.1.0's dispatch. The two select the same pairs,
  also at capacity, and agree up to rounding; experts that receive no tokens in a forward pass get
  no gradient in either. With dropout in training they draw different masks. `dispatch`
  is a run setting; layers saved by 0.1.0 load with `"grouped"`. `build_sparse_top2_moe_ffn_node`,
  `build_sparse_top2_moe_ffn_nodes`, `build_sparse_topk_causal_encoder_population_nodes`,
  `SparseTopKCausalEncoderPopulationLayerNode`, `MoeFactorySpec` and `PopulationFactorySpec` take
  `dispatch` too.
- Encoder layers require `pad_mask` to be a boolean `(batch, seq_len)` tensor.
- Options are checked instead of converted. `norm_first` and `activation_checkpointing` must be
  `True` or `False`, and `residual_dropout_p` `None` or a number in [0, 1]; the layers raise a
  `ValueError` for other values, so the string `"false"` is no longer read as `True`. The same holds
  for the `attention_dropout_p` of `SparseTopKCausalEncoderPopulationLayerNode`. `EmbeddingNode`
  raises a `ValueError` for a `padding_idx` that is not an integer in `[-vocab_size, vocab_size)`,
  where 0.1.0 read `True` as 1 and let values out of range fail in PyTorch with an `AssertionError`;
  a negative `padding_idx` counts from the end, as in PyTorch. In the factory specs, an unhashable
  value in a field with fixed choices, such as `activation=["gelu"]`, raises a `ValueError` that
  names the field instead of a `TypeError`.

### New

- Run settings. `activation_checkpointing`, `padding_side`, `right_padding_check` and `dispatch`
  choose how a node computes, not what it computes, and are no part of a node's state ID. A node
  has its own value of each setting it takes, from its constructor or an assignment, which
  validates it. `Network.set_run_settings(**settings)` sets them for every node of the network that
  takes them, child nodes included; with `nodes=[...]` for those nodes and their children only.
  `Network(..., run_settings={...})` sets them network-wide too, and `Network.run_settings` returns
  the network-wide values. The network saves them in its manifest, with its nodes' own values where
  they differ from the defaults. It sets the values its nodes run with when they are set, when
  nodes are added, on loading and whenever it runs as the outermost network: its own, and a node's
  own value where it sets none. Networks that share nodes can therefore run them with different
  settings, for example a training network with activation checkpointing and an evaluation
  network without, and a checkpointed layer recomputes in backward with the settings of its
  forward pass, whichever network ran it in between. A network compiled in place with
  `network.compile()` sets them on every call too. One wrapped with `torch.compile(network)` does not
  run the Python code that sets them, so its nodes run with the values they hold;
  `Network.apply_run_settings()` sets them before such a call. Networks that share nodes must not
  run in several threads at once. Node types list the settings they take, with their defaults, in
  `RUN_SETTINGS`, and `neubau.run_settings` validates them.
- `EncoderLayer`, `CausalEncoderLayer` and `SparseTopKCausalEncoderPopulationLayerNode` take
  `norm_first`. The default `False` keeps the post-norm layout of the original Transformer; `True`
  gives pre-norm residual blocks as in GPT-2: `x + dropout(attn(norm1(x)))`, then
  `x + dropout(ffn(norm2(x)))`.
- The same layers take `residual_dropout_p`, the dropout on the attention and FFN outputs before
  they are added to the residual stream. The default `None` uses `ffn_dropout_p`, as before. The
  `EncoderLayer` docstring lists which dropout applies where.
- Both options are saved with the layer. Layers saved by 0.1.0 have neither field and load as
  post-norm with residual dropout equal to `ffn_dropout_p`, so they compute what they did before.
- `CausalEncoderLayer` and `SparseTopKCausalEncoderPopulationLayerNode` take `padding_side`. The
  default `"any"` keeps the merged pad and causal mask. `"right"` is for batches in which every
  sequence is right-padded, as in language-model training: the layer leaves the pad mask out of
  attention and calls `scaled_dot_product_attention` with `is_causal=True` and no mask tensor, so
  PyTorch can use its flash and memory-efficient kernels. Real positions compute the same values as
  with `"any"`, up to rounding, in evaluation mode or in training without dropout; in
  training with dropout they draw other dropout masks. Padded positions get
  other, finite values. In eager mode the layer raises `ValueError` for a causal mask that blocks
  more than the future positions, and for a pad mask with a real token after padding in the batches
  that `right_padding_check` names: `"first"` (default) the first batches of each network that runs
  the layer, in training and in evaluation mode, until one with a partly padded sequence has passed
  (at most eight without one), `"always"` every batch, `"off"` none. The code that builds the batches decides
  how they are padded, so checking a few batches catches a wrong collator without a host
  synchronisation in every step. Both padding sides use the same weights. Both options are run
  settings; layers saved by 0.1.0 load as `"any"` and `"first"`.
- `validate_right_padded` in `neubau.node_types.base_node` checks that a pad mask is right-padded
  and returns whether it has any padding, once per mask tensor and version.
  `validate_causal_mask(..., exact=True)` also requires that the mask blocks only future positions.
- `EncoderLayer`, `CausalEncoderLayer` and `SparseTopKCausalEncoderPopulationLayerNode` take
  `activation_checkpointing`. When True, in training mode with gradients enabled, the layer keeps no
  activations of its sub-layers and recomputes them in backward (`torch.utils.checkpoint` with
  `use_reentrant=False`), trading compute for activation memory. Outputs, dropout masks and
  gradients are unchanged, and no weights are added. The option is a run setting; layers saved by
  0.1.0 load with it off.
- `build_causal_body`, `build_encoder_body`, `build_causal_encoder_nodes`,
  `build_shared_encoder_nodes` and the two population builders take `norm_first`,
  `residual_dropout_p` and `activation_checkpointing`, and those that build causal layers also
  `padding_side` and `right_padding_check`; they pass them to their layers. The bodies keep their
  trailing `LayerNormNode`, which is the final norm a pre-norm stack needs. Defaults are unchanged.
- `ModelFactorySpec` takes `norm_first`, `padding_side`, `right_padding_check` and
  `activation_checkpointing`. The default, MoE and population factories pass `norm_first` to the
  encoder layers they build, and set the other three, and the `dispatch` of `MoeFactorySpec` and
  `PopulationFactorySpec`, as run settings on each network they build, where nodes of the network
  take them: `padding_side` and `right_padding_check` reach the causal layers, `dispatch` the
  mixtures, `activation_checkpointing` every encoder layer. `MoeFactorySpec` and
  `PopulationFactorySpec` take `residual_dropout_p`. Defaults are unchanged.
- `SparseTopKEncoderPopulationLayerNode`, the non-causal population layer, is an `EncoderLayer`
  without attention or norms of its own: its encoder-layer experts carry them. Its `norm_first`,
  `residual_dropout_p` and `activation_checkpointing` now give the value its experts share, instead
  of raising an `AttributeError`, so code that reads them from every encoder layer works on it too.
  They cannot be set on the population layer; set them on its experts.
- Dense networks such as `build_default_lm` compile with `torch.compile(..., fullgraph=True)` to a
  single graph, forward and backward, with either padding side and with activation checkpointing.
  While `torch.compile` traces a network, `Network.forward` skips its input-device check and
  `validate_causal_mask` and `validate_right_padded` skip their content checks; all three still run
  in eager mode, and structural checks always run. Token-routed MoE and population layers still
  break the graph, since they gather a data-dependent number of tokens per expert.
- New activation `"gelu_tanh"`, the tanh approximation of GELU that GPT-2 uses
  (`torch.nn.GELU(approximate="tanh")`), next to `"relu"` and `"gelu"`. Every node, builder and
  factory spec that takes an activation accepts it; `neubau.utils.ActivationName` names the choices.
- `PositionalEncodingNode` takes `encoding`. The default `"sinusoidal"` is the fixed table as
  before, with no parameters and nothing in its state dict. `"learned"` adds a trainable
  `(max_len, d_model)` table looked up by position, like GPT-2's `wpe`, initialised from a normal
  distribution with std 0.02 as in GPT-2; its weights are saved with the node. Dropout follows the
  addition in both cases. Nodes saved by 0.1.0 have no `encoding` field and load as sinusoidal.
- `build_text_input_nodes` and `build_text_input_group` take `positional_encoding` and
  `embedding_scale` (multiply token embeddings by `sqrt(d_model)`; GPT-2 does not). The defaults,
  sinusoidal and scaled, are unchanged.
- `ModelFactorySpec` takes `positional_encoding` and `embedding_scale` for the token inputs of the
  default, MoE and population factories, and `activation` for the encoder layers of every family
  (default `"gelu"`, as before). `MoeFactorySpec.activation` and `PopulationFactorySpec.activation`
  now default to `None`, which uses the base activation; set them to give a family its own.
  `effective_activation()` returns the activation in use. The spec validates all three. With
  `norm_first=True`, `activation="gelu_tanh"`, `positional_encoding="learned"`,
  `embedding_scale=False` and `d_ff = 4 * d_model`, `build_default_lm` builds a language model with
  GPT-2's layout and parameter count. Its dropout differs, and the spec has no setting for it: 0.1
  on the attention weights, on the residual branches and between the feed-forward layers, none on
  the embeddings, where GPT-2 has 0.1 on the embeddings and none between the feed-forward layers.
- A strict node can be reused where its schemas differ from its first configuration only by a
  wildcard dimension (`-1`), in either direction. A network with inputs of any length can now share
  the nodes of a fixed-length network, such as a language model's embedding, positions and head;
  this raised "reused with incompatible schemas" before. Concrete sizes and ranks must still agree.
  The node keeps its first interface, so it saves with one state ID and a checkpoint of both
  networks reloads it as one shared node, in whichever order it loads them.
- `CompositeNode` takes an outer input of fixed length where its internal network takes any length
  (a wildcard dimension); it required equal schemas before. An outer wildcard still needs a wildcard
  inside.
- The save and load functions of `neubau.persistence`, and its store path helpers, take `parts_dir`
  as a `str` or any `os.PathLike`, not only as a `Path`.
- The builders annotate `activation` as `ActivationName`, `router_dtype` as `RouterDType`, and
  `padding_side` and `right_padding_check` as `PaddingSide` and `RightPaddingCheck`, as the node
  types do. `RouterDType` moved to `neubau.node_types.moe` and is still importable from
  `neubau.node_types.population`; `neubau.node_types.transformer_blocks` adds `PADDING_SIDES`.
- A causal encoder layer, population layers included, warns when `right_padding_check` is
  `"always"` or `"off"` while `padding_side` is `"any"`, since no right-padding check runs then, and
  so does `Network.set_run_settings` when it leaves a layer in that state.
- `build_sparse_topk_causal_encoder_population_nodes` and `PopulationFactorySpec` take
  `capacity_factor`; the builder used 1.25 without a way to change it, and stays at 1.25 by
  default. `MoeFactorySpec` and `PopulationFactorySpec` accept 0, which turns the capacity limit
  off, as the layers already did: then no later token can decide whether an earlier one is
  dropped, so a causal model's earlier outputs never depend on later tokens.

### Fixed

- A query position whose keys are all masked, such as padding in a left-padded or fully padded
  sequence, now gets a zero attention output on every attention path: in encoder, causal encoder,
  population and decoder layers, and in `MultiHeadAttentionNode`, `SelfAttentionNode` and
  `CrossAttentionNode`. The fast path of PyTorch's `MultiheadAttention` (self-attention in eval mode
  without gradients) returned NaN there, and the next layer spread it to every position of that
  sequence; the other paths gave such positions the attention output bias. Positions with at least one visible key compute what they did before, up to
  rounding, and draw the same dropout masks for a given seed.
- `PositionalEncodingNode` called with an input longer than its `max_len` now raises a `ValueError`
  naming the node, `max_len` and the input's length. It failed with a PyTorch broadcast error
  before, for example with a wildcard sequence length. Schema validation of a too-long sequence
  gives the same message. Under `torch.compile(..., fullgraph=True)` PyTorch raises
  `torch._dynamo.exc.Unsupported` with this error inside, which `except ValueError` does not catch.
- An expert at capacity keeps the tokens with the highest combine weight, then the highest router
  probability, then the earliest. With `top_k=1` every combine weight is 1, so 0.1.0 kept an
  arbitrary set of tokens.
- `SparseTopKMoELayerNode` failed under bfloat16 autocast. Expert outputs came back in bfloat16 and
  were added into a float32 buffer, which `index_add_` refuses.
- The causal population layers that `build_sparse_topk_causal_encoder_population_nodes` and the
  population factories build used `ffn_dropout_p` as their attention dropout and ignored
  `attention_dropout_p`. `SparseTopKCausalEncoderPopulationLayerNode` takes `attention_dropout_p`;
  the default `None` uses `dropout_p`, as before, and layers saved without it load that way.
- `validate_causal_mask` caches which masks passed its content check by `id` and version. A new mask
  that got the `id` of a freed, already checked mask skipped the check. Cache entries now hold a
  weak reference, and only the same tensor object counts as checked.
- A causal mask created under `torch.inference_mode` made causal layers raise "Inference tensors do
  not track version counter", since the mask checks cache their results by the tensor's version.
  Such masks are now checked every time, and masks on the meta device skip the content checks.
- `Network.lock` derives the schemas of the composite's inputs from the locking network, not from
  the attributes of the nodes feeding it, which a shared node keeps from its first network.
- The factory specs accepted NumPy integers and floats, and building from such a spec then failed
  with a `TypeError` while its fingerprint was written as JSON. The specs now store them as Python
  numbers.
- `SparseTopKMoELayerNode` returned NaN for `z_loss` and `entropy` when its input had no tokens,
  an empty batch or sequence without a pad mask; it now returns zero output and statistics, as
  for a fully padded batch. `SparseTopKEncoderPopulationLayerNode` does the same for an empty
  batch.
- Attention failed with a reshape error from PyTorch on an input without positions, an empty batch
  or a zero-length sequence: encoder, causal encoder, population and decoder layers, and
  `MultiHeadAttentionNode`, `SelfAttentionNode` and `CrossAttentionNode`. Such an input now gives
  an empty output, and a query without any key, such as cross-attention to a memory without
  positions, gives zeros, as a query whose keys are all masked does. `make_causal_mask(0)` returns
  an empty mask instead of raising a `ValueError`.
- A node with child nodes, such as a population layer, now gets a new state ID as soon as a child's
  weights change. It kept the state ID from its children's last save until it was saved again, so
  `Network.state_id` missed changes to experts between saves; saving itself wrote the right states.

### Packaging, CI and documentation

- Published on PyPI as `neubau`, so `pip install neubau` installs it. Earlier versions were
  installed from GitHub.
- Package metadata lists the homepage, repository, changelog and issue tracker URLs and the
  `Typing :: Typed` classifier; the wheel ships `py.typed`.
- CI builds the wheel and sdist, runs `twine check` on them, installs the wheel into a fresh virtual
  environment and imports `neubau` from it.
- CI also runs the tests with the oldest supported PyTorch (2.10.0) and NumPy (2.5.1), on Python
  3.12.
- A release workflow publishes to PyPI through trusted publishing when a `v*` tag is pushed, after
  checking that the tag matches the version in `pyproject.toml`. A manual run publishes to TestPyPI.
- The README starts with two networks that share a node and are saved in one checkpoint, says when
  to use NEUBAU and when to use something else, and uses absolute links so that it also works on
  PyPI. The development notes moved to `CONTRIBUTING.md`.
- The test suite runs every python example in the README and compares its printed output with the
  README.
- `llms.txt` indexes the documentation for language models and coding agents.
- The architecture notes moved to `docs/architecture.md`. They give the memory the grouped expert
  dispatch keeps for backward, measured, and the place where experts on several devices would plug
  into it.
- `docs/roadmap.md` lists the work planned after this release.

## 0.1.0 (2026-12-09)

First public release.

- Graph runtime: `Network` built from named nodes and explicit port connections, as a `torch.nn.Module`.
- Node types for dense, convolutional, attention, transformer, mixture-of-experts and population models.
- Builders and model factories, including `build_default_lm`, `build_moe_lm` and `build_population_lm`.
- Persistence of nodes, networks and multi-network checkpoints with shared state, content-derived state IDs,
  bounded state history and format markers (`neubau.node.v1` and others).
- Terminal visualisation of network structure and saved parts.
- Supports Python 3.12, 3.13 and 3.14.

The package was developed as `baukasten_core` before this release and renamed to `neubau` for it.
Files saved under the old name do not load.
