# Changelog

Notable changes to NEUBAU. Versions follow [semantic versioning](https://semver.org/); while the
version is below 1.0, minor versions may change the public API and the save format.

## Unreleased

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
  the filler rows after the expert's own ones. With a pad mask, input jitter and noisy gating draw
  other noise than in the other dispatches, as dropout does. The default stays `"grouped"`, which
  computes no filler. `dispatch` is a run setting, so saved nodes and their state IDs are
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
  passed to it is reset and reused, compiled step included, and the prompts run eagerly, so
  prompts of any length reuse one compiled step.
- The cache is a run setting, `kv_cache`, which `CausalEncoderLayer`,
  `SparseTopKCausalEncoderPopulationLayerNode`, `PositionalEncodingNode` and
  `SparseTopKMoELayerNode` take. Unlike the other run settings it holds an object of one session,
  so no network saves it (`neubau.run_settings.UNSAVED_RUN_SETTINGS`), and saved files and state IDs
  stay as they are. `cache.network` sets it before each call and afterwards leaves every node with
  the values it held, so networks that share the nodes run as before, also when wrapped with
  `torch.compile`. Without a cache every node computes as before.

### Packaging, CI and documentation

- A CI job installs Transformers, pinned, and compares NEUBAU's GPT-2 with `GPT2LMHeadModel`: the
  logits, with and without padding, and where the dropout acts. Transformers is no dependency of
  NEUBAU, not even a development one, so the other jobs skip that comparison; they check the
  logits against GPT-2's forward pass written out in plain PyTorch in the tests.
- The README shows how to load GPT-2's weights. The architecture notes map GPT-2's parameter
  names to NEUBAU's nodes.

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
