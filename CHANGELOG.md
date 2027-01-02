# Changelog

Notable changes to neubau. Versions follow [semantic versioning](https://semver.org/); while the
version is below 1.0, minor versions may change the public API and the save format.

## Unreleased

### Upgrading from 0.3.0

- Saved weights carry a digest of their contents (see "Fixed"), and the state ID of a node with
  weights changes with it. Files of 0.3.0 and earlier load as before on the kind of machine that
  wrote them: the same operating system, and a PyTorch that serialises alike. To move saved
  networks or checkpoints from Linux to macOS or Windows, or the other way, load them with this
  version where they were written and save them again. 0.3.0 does not read the files this version
  writes and refuses them with `weight path must be 'weights.pt'`.
- Saved weights lie in `.weights` of the persistence root, one file for each set of values (see
  "Changed"), and no longer as `weights.pt` in a node state's directory. A tool that read or copied
  that file gets a state's file from `neubau.persistence.node_weights_file`; a directory of saved
  parts is copied or uploaded whole, with `.weights`. States written by 0.3.0 and earlier keep
  their `weights.pt` and load from it.
- Sampling with one generator per prompt draws other tokens than 0.3.0 for the same seeds (see
  "Changed"). Whatever recorded such tokens, a test's expected values or a logged run, has to be
  recorded again.

### New

- **A variable-length kernel for packed documents.** `attention_kernel="varlen"` lets causal layers
  attend with PyTorch's variable-length flash kernel (`torch.nn.attention.varlen.varlen_attn`)
  where a call carries a document index: the kernel takes the tokens of all rows and where each
  document starts among them, the new `neubau.utils.document_boundaries`, and attends causally
  within each document, with no mask, no scores between documents and no compiling, so rows whose
  length changes from batch to batch need no new graph. It runs on a CUDA device in float16 or
  bfloat16, as under bfloat16 autocast, with `padding_side="right"`, without attention dropout and
  with heads of at most 256 dimensions; sliding windows and fewer key and value heads need
  PyTorch 2.13 or later. A real token gets the outputs and gradients of the dense mask, up to
  rounding. Elsewhere a call with a document index attends under the dense mask and says why with
  the new `VarlenAttentionFallbackWarning`; calls without a document index or with a key-value
  cache attend as with `"sdpa"`. `AttentionKernelFallbackWarning` is the new class of this warning
  and of `FlexAttentionFallbackWarning`, to filter both. In a compiled network the boundaries are
  computed in the graph, and one graph serves any number of documents. `python -m
  benchmarks.attention run --cases documents` measures the kernel beside flex attention and the
  dense mask (`varlen`, `varlen_compiled`). PyTorch has no CPU version of the kernel: the tests
  run a stand-in in its place. On an RTX 4070 the tests on a CUDA device pass, and the kernel
  trained 1.14 to 1.70 times the tokens per second of the dense mask without compiling and as
  many as flex attention when compiled (see the speed report).
- **Prompts shared by several continuations.** A row can hold a prompt once and its replies after
  it, as the pairs of preference training and sampled groups of replies have them. Language models
  built with `continuations=True` beside `documents=True` (`ModelFactorySpec`,
  `build_text_input_group`) take an optional `continuations` input, an integer `(batch, seq_len)`
  index with 0 for the tokens that the continuations of a document share and the continuation's
  number elsewhere; it goes to a fifth port of the causal layers, population layers included, and
  a third port of `PositionalEncodingNode`. A token sees the shared tokens of its document and its
  own continuation, and its position, which sliding windows compare, is the number of tokens before
  it that it sees (`document_positions` and `document_mask` take the index as a second argument),
  so each continuation gets the outputs and gradients of a row that holds the shared tokens and
  itself. Flex attention's block mask skips the blocks between continuations
  (`sequence_block_mask(..., continuations=..., positions=...)`); under `attention_kernel="varlen"`
  such rows attend under the dense mask with a fallback warning, and a key-value cache refuses the
  input. `python -m benchmarks.attention run --cases continuations` times shared prompts against
  one row per reply: on an RTX 4070 with flex attention the shared rows trained 1.7 to 2.2 times the
  reply tokens per second for pairs and 2.7 to 3.9 times for groups of 8, and the tests on a CUDA
  device pass (see the speed report).
- **Low-rank adapters as nodes.** `add_lora_adapters(network, rank=..., alpha=...)` gives the layers
  of a network LoRA adapters: each adapted weight `W` is used as `W + (alpha / rank) B A`, with `B`
  zero at first, so the network computes what it did. A layer's factors live in a `LoRANode` beside
  the layer, named `<layer>_<adapter>` and unlinked; the layer's parameters, their names and its
  state ID stay as they are. Every layer built with `EncoderLayer` or `CausalEncoderLayer` takes
  them, in slots of one projection each (`lora_slots`): the query, key, value and output
  projections of attention, grouped-query attention with fewer key and value heads included, the
  two linear layers of a dense feed-forward part, and the gate, up and down projections of a gated
  one. `layers` and `slots` (names, or the groups `"attention"` and `"ffn"`) choose among them,
  and `adapter` names the set, of which a layer can carry several. A call of an adapted layer adds
  the updates to each weight once, however often it reads the weight. The adapters work in compiled
  and exported networks, under autocast and with the key-value cache. `merge_lora_adapters` folds
  them into the weights, `remove_lora_adapters` takes them out, `adapters_disabled` switches them
  off for a block, `lora_nodes` lists them and `adapter_parameter_count` counts their weights. A
  network saved with adapters loads with them attached; a set saved on its own, as a network of
  its nodes, goes onto a loaded model with `attach_lora_adapters`, so several sets are kept beside
  one copy of a published model. Quantised layers, sharded networks and layers copied or moved
  apart from their adapter nodes are refused with the reason, and `llama_state_dict`,
  `phi3_state_dict` and `gpt2_state_dict` refuse adapters that are not folded in. Which weights
  train stays with the training code. The architecture notes describe it ("Low-rank adapters").
- **A network's outputs at chosen positions.** `network.outputs_at(positions, **inputs)` returns the
  outputs at some positions of each sequence, `(batch,)` or `(batch, count)` of them, and computes
  the end of the network for these alone: it picks the positions before the last nodes that work
  position by position, such as the final norm and the projection onto the vocabulary, not after
  them. A node says which inputs it maps along the last dimension only with the new
  `Node.per_position_inputs`; the norms, `FullyConnectedNode`, `ReLUNode`, `LogSoftmaxNode` over the
  last dimension, `TiedTokenProjectionNode`, `MultiTokenPredictionHeadNode` and an `OutputNode`
  without a schema do, and a node of your own can. Other outputs are computed whole and picked
  afterwards, so the result is that of a call for every network. A network compiled in place
  compiles such a call apart, with the picking in its graph. `generate` uses it for every call
  that reads one position per sequence: the prompts, also those of continuous batching and of
  compiled prompts, the calls after a continuation, and each call of decoding without a cache. The
  logits of the other prompt positions, the whole vocabulary for each, are no longer computed: for
  32 prompts of 128 tokens and GPT-2's vocabulary, 32 rows of logits and not 4,096. On one CPU
  thread that call took 911 ms instead of 2,109 ms in a model 384 wide with six layers, and
  allocated 66 MiB instead of 791 MiB (`python -m benchmarks.prompts run`).
- **A network without links saves as its nodes.** `Network.save` refused a network whose nodes
  were never linked. It now saves and loads such a network as the nodes it holds, which is how an
  adapter set is saved on its own; a network without nodes is refused as before.
- **Rows of a key-value cache copied to other rows.** `KVCache.copy_rows(sources, targets)` gives
  row `targets[i]` the keys and values, the length and, with `documents=True`, the documents of row
  `sources[i]`, so that several continuations of one context share its pass: the context runs in one
  row (`for_rows`), each further continuation gets a copy, and one call of all rows takes the
  continuations. A source may come several times; every row is read before any is written, so
  `copy_rows(parents, range(batch_size))` reorders the rows as beam search does. It serves unpaged,
  paged, rolling and 8-bit caches. In a paged cache each target gives back its blocks and takes free
  ones for copies of its source's, and too few free blocks raise `ValueError` before any row
  changes. The buffers are written in place, so compiled steps keep their graphs. The architecture
  notes describe it ("Rows copied to other rows").
- **A node's history continued in another node.** `Node.continue_history(source)` gives a node that
  was built on its own and then took the weights of `source`, with `load_state_dict` for instance,
  the history a copy of `source` would hold: its parent state, the history saved with that state
  and the records since. Until now a history reached a node only through saving, loading or
  copying it, so a script that builds its network and then loads a checkpoint's weights into it
  trained nodes without the checkpoint's history, and the states it saved started a new lineage.
  Child nodes take the histories of the child nodes of `source` in the same places, and nodes of
  other classes or with other child nodes are refused before anything changes.
- **A published model extended beside one copy of it.** A model from `build_llama_lm` is frozen
  and saved, and each extension of it is a network of its own over the model's node objects that
  takes layers from `zero_output_layer`, which keep its logits exactly, or mixtures from
  `dense_to_moe`, whose experts start as copies of its feed-forward layers and keep the logits up
  to rounding. Saved into the model's directory, an extension writes its new nodes beside the
  model's node states and refers to those, and extensions loaded with one `node_cache` hold the
  model's nodes once. Only the new nodes train, and the next save writes new states of those
  alone. `generate` gives an extension the same tokens with its key-value cache as without. A
  deepened extension exports with `llama_state_dict` as a Llama with more layers, and one with
  mixtures is refused as no longer in Llama's layout. Integration tests walk the whole of it on a
  small random model, the user guide has an example, and the architecture notes describe it
  ("Extensions beside one copy of a model"), with what costs more than it might: a model frozen
  after its first save is saved a second time, and a layer from `dense_to_moe` holds a copy of
  its attention and norms unless it shares them (below). Two additions make the workflow possible:
  - `Network(name, nodes=..., connections=...)` links a network at once, from connections by
    source key as `network.connections` holds them, in any order. `Network("second",
    nodes=first.nodes, connections=first.connections)` is a second network over the node objects
    of `first`, which `insert_node` and `replace_node` then change alone. Connections that name
    missing nodes, repeat one another or make no whole graph that the nodes fit raise
    `ValueError`, and the nodes keep the schemas they had.
  - `Network.load(..., node_cache=...)` takes the dict that `load_network` takes: networks loaded
    with one dict share the node objects of the saved node states they have in common.

- **New nodes from a generator.** `zero_output_layer(template, name=..., generator=...)` draws
  the new layer's initial weights from the generator, and the `generator` of `dense_to_moe` and
  `dense_to_shared_moe` now gives the new router its initial weights as well as the experts their
  noise. PyTorch initialises modules from its global stream; with a generator these
  transformations, and `split_expert`, draw from it alone and leave the global stream as it was,
  so the same generator gives the same node in every process, whatever was drawn before. Without
  one they draw from the global stream, as before. With a generator and `noise_std` above zero,
  the experts' noise is other numbers than in 0.3.0, since the generator now also draws the
  weights of the modules built before it.

- **Layers that share another layer's attention and norms.** `EncoderLayer` and
  `CausalEncoderLayer` take a `shared_layer`, another encoder layer built with the same attention
  and norm options. Such a layer has no attention and norms of its own: `self_attn`, `norm1` and
  `norm2` are the shared layer's modules, and the shared layer is its last child node, so its
  weights are collected, moved, frozen and saved once. `dense_to_moe(layer, ..., share_layer=True)`
  returns such a layer around the mixture, where the default stays a copy of the layer's attention
  and norms. Saved beside the layer, as an extension is saved into a published model's
  directory, it writes the mixture's weights and a layer state without weights that refers to the
  mixture's state and to the layer's, which keeps the state it was saved in; loaded with the
  model in one `node_cache`, it holds the model's layer once. On the small model of the
  integration tests an extension with two mixtures writes 107,432 bytes of weights this way and
  136,930 with copies.
  - The weights are shared, not copied. Training them, folding adapters into them or quantising
    them changes them for every layer that computes with them, low-rank adapters added to a
    sharing layer attach to the shared modules, and `clone()` of a sharing layer shares the same
    layer. Freeze the shared layer to train the mixture alone.
  - The shared layer stays whole in memory, its own feed-forward weights included, which the
    sharing layer never runs, and a sharing layer loaded on its own loads that layer with it.
  - Assigning `self_attn`, `norm1` or `norm2` on a sharing layer raises a `ValueError`.
    `layer.unshare_layer()` gives it copies of its own, and `layer.share_layer(other)` makes a
    layer give up its own for another's. Transformations that change the feed-forward part
    (`split_expert`, `replace_ffn_node`, `widen_feed_forward` and the like) keep a layer sharing;
    `add_attention_heads`, `post_norm_to_pre_norm` and `learned_to_rotary` return a layer with
    its own attention and norms and leave the shared layer as it was.
  - A sharing layer is saved with `"shares_layer": true` in its configuration and requires
    `shared_layer`, so 0.3.0 and earlier refuse its file instead of loading it as a layer with
    fresh attention. Other layers are saved as before, with the state IDs they had.
  - `generate` and `KVCache` cache the layers a network runs, not a shared layer that only stands
    behind one, and a network's statistics (`enable_statistics`, `statistics`) count and list
    those layers alone: a node names the child nodes it holds without running them with
    `idle_child_nodes()`. Population layers keep their own attention and cannot share.

### Changed

- **A generator per prompt draws all rows in one call.** With `generate(..., generator=[...])`,
  each sequence takes one number per token from its prompt's generator, and its token is the one
  at which the cumulative probabilities pass that number. The numbers go to the logits' device
  together, so the logits of a step stay where the network is; before, they moved to the
  generators' device on every step, and `torch.multinomial` drew for each row alone. A sequence's
  tokens still depend only on its prompt and its generator, and the generators may be on another
  device than the network, such as the CPU. The tokens differ from those of 0.3.0 for the same
  seeds. `python -m benchmarks.sampling run` times a step's draw in both ways and with one
  generator for all rows.

- **Weights are saved once, under the digest of their contents.** Each node state held a file of
  its weights, so a state that differed in anything but the weights wrote them again: a model
  frozen after its first save was saved a second time in full, since which weights train is part
  of a node's state, and so was an untrained copy of a node. A node's weights now lie
  in `.weights/<digest>.pt` of the persistence root, and a node state is its manifest, which
  names that file. States with equal weights share it: freezing a saved model writes manifests,
  and the experts that `dense_to_moe` copies from one feed-forward layer take the space of one
  until they train. Saving a new state whose weights are there checks the file's digest first and
  writes it again if it is damaged; garbage collection removes a file once no retained node state
  refers to it. State IDs are as before. The new `neubau.persistence.node_weights_file` gives the
  file of a saved state.

### Fixed

- **Flex attention for sequences whose length changes from call to call.** A network compiled
  under `attention_kernel="flex"` on a CUDA device took the first sequence length and stopped at
  the next with `InductorError: CantSplit`: PyTorch's `create_block_mask` counts each row's
  blocks with a reduction that Inductor cannot fuse when the number of blocks follows a length
  the compiler keeps symbolic. neubau now builds the block mask's lists itself, counted along a
  running sum (the new `neubau.sequence_attention.block_mask_of`); the block mask holds the same
  tensors as before. A compiled network takes all lengths in three graphs: that of the first
  length, one for all other lengths of several blocks and one for those of a single block.
- **The fallback warning of flex attention under PyTorch 2.10.** In a compiled network under
  PyTorch 2.10 the `FlexAttentionFallbackWarning` named the layer without its quotes,
  `CausalEncoderLayer text_encoder_0` instead of `CausalEncoderLayer 'text_encoder_0'`, because
  Dynamo of that release drops the `!r` of an f-string it traces. The name is now put together
  outside the traced code.
- **Memory of key-value caches that are no longer used.** A `KVCache` and its network refer to each
  other, so a cache that nothing else held kept its buffers until Python's cycle collector next ran,
  and caches made one after the other added up. `KVCache.release()` gives the buffers back at once,
  the cache is a context manager that releases at the end of its `with` block, and `generate`
  releases the caches it makes itself. A released cache refuses calls.
- **Linking a node before its source had inputs raised `KeyError`.** `Network.link` configures
  schemas as far as the graph allows, and failed with a bare `KeyError` of the source's key when
  a node that is no input node fed another before anything fed it, so a graph could only be
  linked from its inputs on. Nodes now link in any order, and a call or a save of a network in
  which such a node still lacks its inputs raises a `ValueError` that names both nodes.
- **Saved weights did not load on another operating system.** The digest that a node's manifest
  records of its weights, and that loading checks, hashed each tensor as `torch.save` serialises
  it. That holds PyTorch's `serialization_id`, and half of it is a hash from the C++ standard
  library PyTorch was built with. One tensor therefore hashed differently on Linux and on macOS at
  the same version of PyTorch, and a network saved on one failed on the other with `weight digest
  mismatch`, as a published model would for anyone on another system. The state ID, which covers
  the digest, differed in the same way. The digest is now of the tensors' contents: each tensor's
  name, dtype, shape and layout, and its elements as little-endian bytes in row-major order. It is
  the same on every platform and for every build of PyTorch, whatever storage a tensor lies in,
  and a test holds it to a fixed value. Hashing no longer serialises each tensor into a buffer
  first. Manifests name the digest by the weights' format, `torch.state_dict.v2`; files of
  `torch.state_dict.v1` are still checked as they were written, and a mismatch there says what
  that digest depends on.

### Packaging, CI and documentation

- A measurement of flex attention under block masks, `benchmarks/attention.py`, in the repository
  but not in the package. `python -m benchmarks.attention run` builds a causal language model of
  GPT-2 small's shape and measures left-padded batches, sliding windows and rows that pack several
  documents, at 1,024, 2,048 and 4,096 positions: how far the gradients of one training step with
  `attention_kernel="flex"` lie from those of scaled dot-product attention with a dense mask, as the
  largest relative difference of a parameter, and the tokens per second of a forward pass and of a
  training step and the peak memory under each kernel, with packed rows also compared with the same
  documents padded one per row, in real tokens. It writes a JSON file under `benchmarks/results/`
  and needs a CUDA device; `--device cpu --size tiny` checks its plumbing. On an RTX 4090 with
  PyTorch 2.13.0 (24 December 2026) flex attention was the fastest kernel of every case: 1.10 to
  1.14 times the tokens per second of compiled scaled dot-product attention with a dense mask at
  1,024 positions and 1.47 to 1.60 times at 4,096, in no more memory, with gradients within 0.66 %
  of the uncompiled ones, where the compiled dense mask's lie within 0.65 %. Packed rows trained
  at 1.83 to 1.89 times the real tokens per second of the same documents padded one per row. The
  results and what stays open are in
  [`benchmarks/results/`](https://github.com/scidax/neubau/blob/main/benchmarks/results/README.md);
  `attention_kernel` keeps its default, `"sdpa"`.
- Continuous batching timed on a GPU, in neubau-lm's rollouts on an RTX 4090: the 128 episodes of
  an update, of a model of 30 million parameters, took as long generated in batches of 32 or 64
  rows as all at once (290.9 s and 290.0 s against 292.1 s for 100 updates, of which generating is
  a part), in 8 % more memory. So it gains no time where the sequences fit in one batch, and costs
  none: it is for the sequences that do not fit.
- The two-process tests of sharded networks also run with NCCL on two CUDA devices, compiled by
  Inductor, on machines that have them. They passed on two RTX 4090 with PyTorch 2.13.0 and CUDA
  13.0 on 24 December 2026: `tests/unit/test_sharding.py` ran 44 tests there, 18 of them with NCCL
  on the two cards, and skipped the two that describe a PyTorch which cannot shard sparse
  mixtures, as this one can. Until then they had run only with gloo between CPU processes,
  compiled with the `aot_eager` backend.
- The docs have a new structure and a website. `docs/guides` explains how to use neubau: first steps,
  a guide for every other feature, troubleshooting, and a reference built from the docstrings.
  `docs/architecture` holds the principles, the structure, the core concepts of each part, how to work
  with the repository, and reports on speed, published models, transformations and several devices.
  `docs/planning` holds the roadmap, ideas and an archive. The user guide also covers the settings of
  single nodes and how to inspect a network. The README presents neubau as a toolkit, with its
  features, a quickstart and links to the guides. The tests run the examples of the guides as well as those of the README. The website is built
  with Sphinx, an optional dependency group (`poetry install --with docs`), and published from `main`
  by a workflow. `docs/architecture.md`, `docs/roadmap.md` and `CONTRIBUTING.md` say where their
  contents went, since the README of 0.3.0 on PyPI links to them.
- neubau has a logo, an N whose diagonal is the part that two networks share, and the website a look of
  its own. The name is written in lower case in all texts, docstrings and messages.

## 0.3.0 (2026-12-23)

### Upgrading from 0.2.0

- A network wrapped with `torch.compile(network)` runs its nodes with its own run settings. In 0.2.0
  its compiled calls ran them with the values the nodes held, which another network that shares them
  may have set, unless `Network.apply_run_settings()` set them before the call. Its graph now reads
  the settings and is compiled again when they change (see "Run settings in threads and compiled
  wrappers" under "New"). A wrapped network whose nodes no other network runs with other settings
  computes as before.
- In eager mode a network works out the device it checks its inputs against once, and again only
  after a move or a change of nodes that neubau notices (see "The device check" under "New"). It
  does not notice tensors moved or replaced directly through PyTorch, such as with
  `node.model.to(...)`, by assigning parameters or with `load_state_dict(assign=True)`. Inputs on
  the device those tensors left then meet PyTorch's own device check, a `RuntimeError`, where 0.2.0
  raised neubau's `ValueError`; inputs on their new device run.
- With a pad mask, `dispatch="grouped"` routes every row and marks the padding, as
  `dispatch="fixed"` does, instead of gathering the tokens first, so it no longer reads the number
  of tokens on the host and a compiled network no longer breaks its graph there. Training with input
  jitter (`input_jitter_eps`) or noisy gating and a pad mask therefore draws that noise for every
  row: the noise that reaches the tokens and the random state after the layer differ from 0.2.0's
  when padding comes before a token. The outputs, gradients and statistics are otherwise the same up
  to rounding.
- A `CompositeNode` lists its child nodes sorted by key, where 0.2.0 listed them in the order its
  inner network held them, which loading sorts. The parameters a network registers for a composite
  are named by that order, so they kept their names in 0.2.0 only once the network was loaded. A
  composite whose inner nodes were added out of the order of their keys, as by `Network.lock`, now
  names them as a loaded one does from the start: a `state_dict` or optimiser state that 0.2.0 took
  from it before saving and loading has other names. Files saved with `save` are unaffected.
- Files saved by 0.2.0 load, and their networks and nodes keep their state IDs. A node that uses
  something 0.2.0 does not have is saved with the format marker `neubau.node.v3` and a list of what
  it requires (see "Node requirements" under "New"): a layer or expert with an option of open
  models, a layer or expert with the activation `"silu"`, a positional encoding `"none"` (the token
  positions of factory networks with rotary positions) and a quantised node. neubau 0.2.0 refuses
  these files with a format mismatch; it used to load a layer whose only such options were
  `rotary=True` or a `norm_eps` of its own as a layer without them, which computes something else
  there. Every other node keeps the marker `neubau.node.v2`, which 0.2.0 loads; it ignores the
  history that node states now carry. Networks keep `neubau.network.v2` unless they save experts
  placed on devices of their own (`neubau.network.v3`, which 0.2.0 refuses). Networks saved with
  `dispatch="fixed"` or with the run setting `attention_kernel` keep `neubau.network.v2`, but 0.2.0
  refuses them with a `ValueError` for the unknown setting or value. Checked with 0.2.0 itself:
  language models in GPT-2's layout saved with this version, dense or with mixtures of experts, load
  there and give the same logits.

### New

- **Text generation.** `KVCache` and `generate`, in the new module `neubau.generation` and
  importable from `neubau`, extend a batch of prompts while the network computes only new tokens:
  the prompts once, then one token per sequence and call, instead of the whole sequence again for
  every token. The architecture notes describe the cache ("Key-value cache").
  - `KVCache(network, batch_size=..., max_len=..., dtype=None)` allocates at full size a key and a
    value buffer of `(batch_size, num_kv_heads, max_len, head_dim)` per `CausalEncoderLayer`,
    population layers included, in the layers' dtype unless `dtype` is given: a floating dtype, or
    `torch.int8` (see "Keys and values in 8 bits"), and any other raises a `ValueError`.
    `cache.network` runs the network's nodes with the cache, with inputs of any length, and gives
    the outputs of the whole sequence up to rounding, for the language models of every factory
    family. Prompts of different lengths form one right-padded batch; each sequence's positions
    continue from its own length, and a sequence that has stopped keeps its row and feeds padding,
    so every call keeps its shapes. On a CPU, a 4-layer `build_default_lm` with `d_model=128`
    extended 4 prompts of 32 tokens by 128 tokens each in 0.13 s, against 2.9 s computing the whole
    sequence for every token.
  - The cache is a run setting, `kv_cache`, of `CausalEncoderLayer`,
    `SparseTopKCausalEncoderPopulationLayerNode`, `PositionalEncodingNode` and
    `SparseTopKMoELayerNode`. No network saves it (`neubau.run_settings.UNSAVED_RUN_SETTINGS`), so
    saved files and state IDs stay as they are, and `cache.network` leaves the values the nodes hold
    as they are, so networks that share the nodes run as before. A mixture applies no capacity limit
    while it runs with a cache, since the limit counts the tokens of one call: a mixture with a
    limit generates what the whole sequence computes with `capacity_factor=0`, whatever the batch.
  - `generate(network, input_ids, max_new_tokens=..., pad_mask=...)` picks the most likely token, or
    with a positive `temperature` samples, optionally from the `top_k` most likely tokens, with a
    `generator`. It stops a sequence after an optional `stop_token` and returns the new tokens and a
    pad mask marking the positions after each sequence's stop. A `cache` passed to it is reset and
    reused, compiled step included; the prompts run eagerly unless the cache compiles them. It
    raises a `ValueError` for a cache made before the network changed its nodes or connections, as
    `deepen_network` and `replace_node` change them, since the cache would run the old network.
  - `cache.compile(**options)` compiles `cache.network` in place. Every one-token step has the same
    shapes, so it compiles once, as one graph with `fullgraph=True`, writes the buffers in place and
    runs as a CUDA graph with `mode="reduce-overhead"`. A compiled cache runs the one-token calls of
    mixture and population models with `dispatch="fixed"`, which keeps the step in one graph and,
    without a capacity limit, gives the same outputs; an uncompiled cache on a CUDA device does the
    same for up to 128 sequences. Prompts keep each mixture's own dispatch. All caches share
    PyTorch's limit of compiled shapes (`torch._dynamo.config.recompile_limit`, 8 by default),
    beyond which their steps run uncompiled.
  - `cache.compile(prompts=True)` compiles the calls of more than one token per sequence as well,
    apart from the steps and with dynamic shapes, so that prompts of every length share one graph
    (`cache.compiles_prompts`); a mapping gives their `torch.compile` options instead, and of the
    steps' options they take only `backend`. It is off by default, as the first prompt waits seconds
    for the compilation. Without it, a compiled cache runs calls of several tokens per sequence,
    prompts and direct calls alike, eagerly through its own module call, so other compiled code, in
    other threads too, stays compiled.
  - `cache.compile(decode_attention="flex")`, the default, has compiled one-token steps on a CUDA
    device attend with flex attention's decoding kernel (`neubau.decode_attention`), which reads
    only the blocks of 128 positions that each sequence holds; `"sdpa"` keeps scaled dot-product
    attention over the whole buffer, and other values raise a `ValueError`. Uncompiled calls,
    prompts, the CPU, layers with attention dropout and heads whose size is not a power of two of at
    least 16 always use scaled dot-product attention. On an RTX 4070, GPT-2 in bfloat16 generated
    for 16 sequences in a cache of 384 positions 10,815 tokens per second with flex attention
    against 8,192.
  - `KVCache(..., rolling_windows=True)` gives each layer whose `sliding_window` is shorter than
    `max_len` a rolling buffer of `sliding_window + 1` positions, so that Mistral 7B's layers hold
    4,097 positions however long the sequences grow; `cache.rolls(layer)` tells which layers roll.
    Layers with a rolling buffer attend with scaled dot-product attention in every call. On an RTX
    4070, eight sequences of a 12-layer model with windows of 256 positions generated 6,470 tokens
    per second with rolling buffers against 5,740 with full ones, while one sequence ran 3 % slower.
  - `KVCache(..., block_size=..., num_blocks=None)` pages the cache: every layer without a rolling
    buffer keeps a pool of `num_blocks` blocks of `block_size` positions, by default as many as
    `batch_size` sequences of `max_len` positions need, which the sequences share. A call hands each
    sequence the free blocks its real tokens need, on the device, so compiled steps keep their
    shapes; its padding goes to a block that no sequence holds, so a short prompt in a batch of
    longer ones, or a sequence that stopped and feeds padding, takes no blocks it does not fill.
    `reset` takes them all back (`cache.block_table`, `cache.free_blocks`). In eager mode a call for
    which too few blocks are free raises a `ValueError` before any layer writes. A compiled call is
    not checked: one that runs out of blocks overwrites blocks of other sequences and leaves
    `free_blocks` negative, and the next eager call raises a `ValueError` until `reset`; `generate`
    counts the blocks on the host, so its steps never run out (see "Continuous batching"). The
    outputs at real tokens are those of an unpaged cache, but each layer gathers its sequences'
    blocks into an unpaged buffer in every step: on an RTX 4070 paging cost 3 to 5 % of the tokens
    per second for one sequence and 24 to 28 % for sixteen.
  - Cached calls must run without gradients, and padding must be on the right. `cache.network`
    called inside another network's forward pass raises a `ValueError`, and
    `torch.compile(cache.network)` raises a `ValueError` that points to `cache.compile()` while
    PyTorch traces it: with `fullgraph=True` PyTorch reports it, and otherwise it runs those frames
    uncompiled. A cache refuses networks without a causal layer, with another node that combines
    positions, such as a non-causal encoder layer, a decoder layer or an attention node, with a
    causal layer that runs twice, with two causal layers of one object ID, as a layer and its deep
    copy have, or with a `PositionalEncodingNode` shorter than `max_len`.
- **Continuous batching.** `generate(..., max_batch_size=...)`, or a cache with fewer rows than
  prompts, extends that many sequences at a time, and a row whose sequence stops takes the next
  prompt at once, instead of feeding padding until the longest sequence of its batch ends. Greedy
  tokens are those of one batch of all prompts; sampling stays reproducible with a generator but
  draws in another order. A cache with more rows than prompts leaves the extra rows idle, so a
  compiled cache of one size serves any number of prompts. On a CPU, 64 prompts with replies of 1
  to 32 tokens (12.6 on average) in rows of 8 left 9.8 % of the row-steps idle instead of 60.5 %
  in batches of 8, with 111 instead of 248 one-token calls. The architecture notes describe it
  ("Continuous batching").
  - `KVCache.reset(rows=...)` empties some rows: their lengths become 0, and a paged cache takes
    back their blocks, onto a stack of free blocks from which the next calls take them.
  - `KVCache.for_rows(rows)` runs the calls of `cache.network` inside it for those rows only,
    such as the prompts of new sequences while the others go on. These calls run as prompts do,
    eagerly or with the compiled prompts, so a compiled step keeps its shape; compiled prompts take
    one more graph for calls for several rows and one for a single row.
  - `KVCache.call_lengths()` gives the lengths of the rows a call runs for, which the causal
    layers' flex attention masks read.
  - With a paged cache too small for every sequence at its longest, its prompt and `max_new_tokens -
    1` positions more (`draft_tokens` more with a draft), `generate` batches continuously, also with
    a row for every prompt, and counts the blocks on the host. A sequence starts once the free
    blocks hold its prompt and its next call, and takes blocks as it grows; where a call's new
    positions do not fit, `generate` preempts the sequence that started last, as vLLM does: its
    blocks go back, and it starts again later with its prompt and all its tokens so far in one call
    and goes on as before, with the tokens it would have had otherwise, greedily and with a
    generator per prompt. So a sequence that stops early never holds blocks for positions it does
    not reach, and only a sequence that alone needs more blocks than the cache has raises a
    `ValueError`, when it needs them. Compiled steps never run out of blocks. On a CPU, 64 prompts
    with replies of 1 to 32 tokens that a `stop` ended, in 8 rows with 24 blocks of 16 positions,
    took 137 steps instead of the 200 that admitting each sequence at its longest took, and computed
    7.9 % more positions, those of preempted sequences again.
- **Speculative decoding.** `generate(..., draft=small_lm, draft_tokens=4, draft_cache=None)` lets
  a draft network with the same inputs and vocabulary propose `draft_tokens` tokens per sequence in
  as many calls, which the network checks in one call of `draft_tokens + 1` tokens (Leviathan et
  al., 2023; Chen et al., 2023). Greedy tokens are those of `generate` without a draft; sampling
  keeps a proposal with probability `min(1, p / q)` and draws the next token from `max(0, p - q)`,
  so the tokens follow the network's distribution. A compiled cache runs the checks as steps of
  that length, in a graph of their own with the fixed dispatch, rather than as prompts. Both caches
  need `draft_tokens` more positions and no rolling buffers, and `draft_cache` must be another
  cache than `cache`, also when the network drafts for itself. With fewer rows than prompts
  (`max_batch_size`, or caches with fewer rows) it batches continuously, a row taking the next
  prompt in both caches once its sequence stops. With `draft_statistics=DraftStatistics()`,
  `generate` adds up the rounds, the proposals checked and those kept (`acceptance_rate`). On a
  CPU, a network of 4 layers with a copy of itself as draft generated 48 tokens for 16 prompts in
  17, 11 and 7 of its calls instead of 48 with 2, 4 and 8 proposals per round; with noise of 2 % of
  each weight's standard deviation on the draft in 19, 16 and 12, and with 5 % in 39, 37 and 37. In
  rows of 8, 64 prompts with replies of 1 to 32 tokens (16.7 on average) took 73 rounds instead of
  165 in batches of 8, with 17.0 % of the row-rounds idle instead of 63.3 %, for a draft proposing
  2 tokens of which the network kept 57.6 %. The architecture notes describe it ("Speculative
  decoding").
  - `KVCache.truncate(lengths)` shortens the sequences to the given lengths, which drops the
    proposals the network does not keep; a paged cache keeps their blocks for the sequence.
- **Control over each sequence.** `generate` takes options for each sequence that reinforcement
  learning with environments needs. The architecture notes describe them ("Sequences that stop and
  go on").
  - `generator` may be a sequence of generators, one per prompt: each sequence draws its tokens
    from its own, so that they depend only on its prompt and its generator, whatever the batch, the
    rows and continuous batching, with a draft too.
  - `top_p` samples from the nucleus, the most likely tokens whose probabilities add up to it,
    after `top_k`, with a draft too.
  - `max_new_tokens` may be one number per prompt. A cache then needs as many positions as the
    longest sequence, its prompt and `max_new_tokens - 1` positions more, and at least as many as
    the padded prompts, which `generate` asks for whatever the numbers of tokens: for prompts
    of different lengths that is fewer than `prompt_len + max_new_tokens - 1` where the longest
    prompts take fewer tokens.
  - `stop(index, segment)` sees the tokens a sequence generated since its prompt, or since it last
    went on, and ends the sequence where it returns True, such as where its text ends a turn.
  - `continuation(index, segment)`, called whenever a sequence stops, may return tokens to feed
    it, such as an environment's answer: the sequence takes them in, in its own row, and goes on
    generating, without the other rows waiting for it and without its context computed again. The
    returned tokens are those that follow each prompt, generated and fed; `max_new_tokens` counts
    the generated ones. It needs a given cache, whose `max_len` bounds each sequence; in a paged
    cache the fed tokens take blocks as they run, as other tokens do. On a CPU, 32
    episodes of 4 turns in 8 rows computed 2,456 positions instead of 6,436 with a call per turn
    that runs each context again, and took 1.00 instead of 1.23 s with a network of 4 layers of
    width 256. A draft takes neither `stop` nor `continuation`.
  - `return_log_probs=True` makes `generate` return `(tokens, pad_mask, log_probs)`: the
    log-probability of each new token under the network's distribution at its position, the
    log-softmax of the logits over `temperature` (1 when greedy), before `top_k` and `top_p`, which
    objectives that weigh a sample by the probability of the policy that drew it, such as PPO's,
    need. With a draft it is the network's, not the draft's. It is 0 where `pad_mask` is True and
    NaN at the tokens a continuation fed, and is worked out on the device, without reading more on
    the host.
- **Generation without a cache.** `generate(..., use_cache=False)` runs the network over each
  context again for every new token, for networks a cache cannot run and for contexts longer than
  the network takes, which keep their last `window` tokens: by default as many as an `input_ids`
  input of fixed length holds, or the positional encodings. Sampling, `max_new_tokens`, `stop`,
  `continuation` (without a cache and without `max_len`), `max_batch_size`, which batches
  continuously, and `return_log_probs` work as with a cache, whose tokens it gives up to rounding
  while the contexts fit, and mixtures of experts run without their capacity limit here too, in the
  generating thread alone. Where `generate` cannot make a cache, its error points to
  `use_cache=False`. The architecture notes describe it ("Generation without a cache").
- **Keys and values in 8 bits.** `KVCache(..., dtype=torch.int8)` stores keys and values as
  `int8` with a symmetric scale per position and head in the weights' dtype, for paged, rolling
  and unpaged buffers, compiled or not. A vector of `head_dim` values takes `head_dim + 2` bytes
  instead of `2 * head_dim` in bfloat16: a GPT-2-sized cache of 8 sequences of 1024 positions
  takes 148.5 instead of 288 MiB. The logits move by less than 1 % of their range in the tests.
  Layers attend to a copy multiplied back by the scales, so the cache saves memory, not time.
  `KVCache.nbytes` gives the bytes of a cache's keys and values, and `cache.quantized` whether it
  keeps them in 8 bits.
- **Packed documents.** A row can hold several documents one after another, as packed training
  batches do, instead of one and its padding. An integer document index, `(batch, seq_len)`, on
  an optional fourth port of `CausalEncoderLayer` and `SparseTopKCausalEncoderPopulationLayerNode`
  keeps each token's attention within its own document and starts rotary positions again at each
  document's first token; on an optional second port of `PositionalEncodingNode` it does the same
  for learned and sinusoidal positions. Each document then gets the logits and gradients it would
  get alone, up to rounding, with either `padding_side`, sliding windows, activation
  checkpointing, statistics and `torch.compile`, except under the rotary scalings `"dynamic"` and
  `"longrope"`, whose frequencies follow a call's longest document once it passes
  `original_max_position_embeddings` (see "Layers of open models" below). The masks combine in
  one mask per row: flex attention's block mask under `attention_kernel="flex"`, which skips the
  blocks between documents, and otherwise a dense mask, with which PyTorch takes its
  memory-efficient kernel rather than flash attention.
  - `InputNode(..., optional=True)` makes an input a call may leave out or give as None; the
    ports it links to then receive None. An input that is not optional saves as before.
  - `build_text_input_group(..., documents=True)` adds an optional `documents` input, which
    `build_lm_network` and `build_multi_token_lm_network` link to the positional encoding and the
    causal layers. A network built with it and called without it computes as one built without.
  - `neubau.utils.document_positions(documents)` gives each token's position in its document,
    and `document_mask(documents)` the `(batch, seq_len, seq_len)` mask that blocks the keys of
    other documents.
  - `KVCache(..., documents=True)` takes a document index in its calls, so a cached row can hold
    several documents too. It keeps each position's document and where that document starts: a
    call's first token continues its row's last document if its index is that document's, later
    tokens start one where the index changes, and a call without an index continues each row's
    last document. Each new token attends within its document and its positions count from the
    document's start, so the outputs are those of the whole packed row without a cache, with
    paged and rolling buffers, `truncate`, `reset` and `for_rows` too. Cached prompts attend with
    flex attention under `attention_kernel="flex"` as before; one-token steps attend with scaled
    dot-product attention rather than the flex decoding kernel. Other caches refuse a document
    index with a `ValueError`. `KVCache.document_starts` gives where the documents of a call's
    new tokens start.
  - `ModelFactorySpec(documents=True)` gives the language models of every family, multi-token
    models included, the optional `documents` input. It counts in `spec_fingerprint` only where
    set, and the population family, which refuses the layer options of open models, takes it.
  - A node that only one network uses takes the interface of that network's current links when
    they change, such as an optional port linked after the others. A node shared with another
    network still raises `ValueError` for an incompatible interface.

- **Layers of open models, and their published weights.**
  - `EncoderLayer` and `CausalEncoderLayer` take the layer options of open models such as Llama,
    Mistral, Qwen and Phi, each off by default: `num_kv_heads`, grouped-query attention, in which
    each key and value head serves `num_heads // num_kv_heads` consecutive query heads; `head_dim`,
    a head size of its own, so that the heads together may be wider than `d_model`, as in Qwen3;
    `qk_norm`, RMS normalisation of each query and key head with learned scales, before the rotary
    positions; `rotary` and `rotary_base` (default 10000), rotary positions of queries and keys in
    the "rotate half" convention of Transformers' Llama, with `rotary_dim`, the number of each
    head's first features that turn (default all), and `rotary_scaling` (below); `attention_bias`,
    and `attention_out_bias`, which gives the output projection a bias of its own, as Qwen2's query,
    key and value projections alone have biases; `norm`, `"layer"` or `"rms"`, with `norm_eps`
    (default 1e-5); `gated_ffn`, a feed-forward layer `down(act(gate(x)) * up(x))` with the dropout
    on the product, which is SwiGLU with the new activation `"silu"`; and `ffn_bias`. Every option
    works in bidirectional and causal layers.
  - A layer keeps `torch.nn.MultiheadAttention` whenever its options allow it, so existing layers
    keep their modules, state-dict keys and outputs. Otherwise its attention is the new
    `GroupedQueryAttention`, with `MultiheadAttention`'s parameter names and `q_norm` and `k_norm`,
    and with `gated_ffn=True` its `ffn` is the new `GatedFeedForward`, whose fused `gate_up_proj`
    holds the gate's rows first. A layer saves an option only where it differs from its default, so
    layers saved before load unchanged and keep their state IDs. Language models with these options
    compile into one graph with `fullgraph=True`, for training with either padding side and as
    compiled cache steps.
  - Rotary positions count from the start of the input, and with a key-value cache from each
    sequence's own length (`KVCache.new_positions`). Since rotary attention depends only on how far
    apart two positions are, left padding changes no output at a token, except with dynamic scaling
    and LongRoPE (below). `rotary_scaling`, a `RotaryScaling` or a mapping of its fields, lowers the
    rotary frequencies for contexts longer than a model first trained on, as Transformers does:
    `"llama3"` (Llama 3.1's), `"linear"`, `"dynamic"` (dynamic NTK scaling), `"yarn"` and
    `"longrope"`, each with Transformers' fields. Dynamic scaling and LongRoPE choose their
    frequencies by the largest position of a call, padding included: padding on either side that
    takes a call past `original_max_position_embeddings` changes a sequence's outputs, which can
    thus depend on the other sequences of its batch, and a cache's keys keep the frequencies of the
    call that computed them. Dynamic scaling works its frequencies out from each call alone, where
    Transformers keeps those of its longest call until a call falls below the original context.
  - `CausalEncoderLayer` takes `sliding_window`: each position sees itself and the
    `sliding_window - 1` positions before it, as Transformers' `sliding_window` does, with either
    padding side, with a cache and in compiled one-token steps on CUDA devices, where the decoding
    kernel reads only the window's blocks (`decode_block_mask` and `flex_decode_attention` take
    `window`). `EncoderLayer` refuses the option.
  - Causal layers take the run setting `attention_kernel`, `"sdpa"` (the default) or `"flex"`. With
    `"flex"`, calls of several tokens that run compiled on a CUDA device, without attention dropout
    and with heads of a power of two of at least 16 features, attend with flex attention under a
    block mask (`neubau.sequence_attention`) that skips the blocks no query sees: batches with
    `padding_side="any"`, sliding windows and the prompts of a cache. The outputs and gradients are
    those of `"sdpa"` up to rounding, but on an RTX 4070, in training steps of GPT-2 small's shape
    at 1,024 positions in bfloat16, flex attention ran at 22,200 tokens per second against 38,300
    with left padding, so `"sdpa"` stays the default.
  - A causal layer under `attention_kernel="flex"` that attends with scaled dot-product attention in
    a call of several tokens says so with the new `FlexAttentionFallbackWarning`, instead of falling
    back silently. The warning names the layer and the reasons: not compiled, a device other than
    CUDA, attention dropout in training, heads that are not a power of two of at least 16
    dimensions, a causal mask that is not a boolean `(T, T)` mask, or a cache's rolling buffers. A
    network warns once per reasons, a layer run on its own too, and while `torch.compile` traces a
    layer the warning comes as it traces, without breaking the graph. One-token steps never warn.
    `warnings.filterwarnings("ignore", category=neubau.FlexAttentionFallbackWarning)` silences it,
    and `neubau.sequence_attention.flex_attention_obstacles` lists the reasons for a call.
  - The RMS norms of the layers, QK-norm and the new `RMSNormNode` are
    `neubau.node_types.layer_modules.LlamaRMSNorm`, a `torch.nn.RMSNorm` that casts back to the
    input's dtype before it multiplies by its weight, as Transformers' `LlamaRMSNorm` does: in
    bfloat16, SmolLM2-135M gives the logits of Transformers' model exactly. `RMSNormNode` normalises
    with RMS norm and learned scales, and `neubau.builders.build_norm_node` builds it for
    `norm="rms"`, otherwise a `LayerNormNode`. `PositionalEncodingNode` takes `encoding="none"`,
    which adds no positions and keeps the dropout and the length check. The builders of encoder
    bodies take the layer options, pass them to every layer and build their trailing norm with
    `build_norm_node`; `build_causal_encoder_nodes` and `build_causal_body` take `windowed_layers`.
  - `ModelFactorySpec` takes the layer options; `positional_encoding="rotary"` with `rotary_base`,
    `rotary_scaling` and `rotary_dim`, which turns the queries and keys of the text layers while
    vision inputs keep sinusoidal patch positions, and `"none"`, which gives the token inputs no
    positions; `tie_embeddings=False`, an output head of the language model's own (`lm_head`, a
    bias-free `FullyConnectedNode` that the models built with one `FactoryState` share), while
    multi-token heads stay tied; and `sliding_window` for the text layers, with
    `sliding_window_layers` naming the layers that take it in the default family (default all). The
    default and MoE families pass the layer options to every encoder layer, text and vision, and the
    norm options to the trailing norms; the MoE family gives `gated_ffn` and `ffn_bias` to its
    experts instead of its layers, and the population family refuses the layer options and the
    window. A `rotary_base` without `positional_encoding="rotary"` raises a `ValueError`.
  - `ModelFactorySpec` also takes the dropout of its models: `embedding_dropout_p` on the token and
    position embeddings of every family (GPT-2's `embd_pdrop`), and `attention_dropout_p`,
    `ffn_dropout_p` and `residual_dropout_p` for the encoder layers of the default family; the MoE
    and population families keep taking those three from their own specs. The defaults, 0, 0.1, 0.1
    and `None` (which uses `ffn_dropout_p`), are what the factories used before, so default models
    are unchanged; GPT-2 has 0.1, 0.1, 0 and 0.1. The new fields, the dropout rates included, count
    in `spec_fingerprint` only where they differ from their defaults, so specs that leave them alone
    keep their 0.2.0 fingerprints.
  - `neubau.factories.build_gpt2_lm` builds a language model in GPT-2's layout, dropout included,
    from the values of Transformers' `GPT2Config` (by default those of GPT-2's 124M model) and loads
    GPT-2's weights into it: a mapping of GPT-2's parameter names to tensors, as
    `GPT2LMHeadModel.state_dict()` and the published `model.safetensors` hold them, with or without
    the `transformer.` prefix and `lm_head.weight`; the attention-mask buffers of older Transformers
    versions are ignored. Missing, unexpected or mis-shaped tensors, an `lm_head.weight` that
    differs from `wte.weight`, and a `layer_norm_epsilon` other than 1e-5 raise a `ValueError`
    before any weight changes. The network takes inputs of any length up to `n_positions` and in
    evaluation mode gives the logits of `GPT2LMHeadModel` up to float32 rounding, with right and
    left padding too. `gpt2_state_dict` returns its weights under GPT-2's names and refuses networks
    whose layers use the options of open models. neubau reads no weight files and depends on no
    Hugging Face package.
  - `build_llama_lm`, `build_mistral_lm`, `build_qwen2_lm`, `build_qwen3_lm` and `build_phi3_lm`
    build language models in Llama's layout from the values of Transformers' `LlamaConfig` (by
    default of Llama 2 7B's sizes), `MistralConfig` (of Mistral 7B v0.1's, which attends within
    windows of 4,096 positions), `Qwen2Config`, `Qwen3Config` and `Phi3Config` (of Phi-3-mini's),
    and load the weights of Transformers' matching models, such as `LlamaForCausalLM`, into them.
    Llama takes optional attention and MLP biases, Qwen2's query, key and value projections alone
    have biases, Qwen3 adds QK-norm, and Phi-3's fused projections load as they are.
    `build_qwen2_lm` and `build_qwen3_lm` take `use_sliding_window`, `sliding_window`,
    `max_window_layers` and `layer_types`, and `build_phi3_lm` a `sliding_window` for every layer.
    `build_phi3_lm` turns `partial_rotary_factor` into the layers' `rotary_dim`, so that Phi-4-mini,
    with 0.75, turns three quarters of each head. `max_seq_len`, neubau's own and by default
    `max_position_embeddings`, is the longest input, so that a model can run past the context its
    configuration names. `llama_state_dict` and `phi3_state_dict` return a network's weights under
    these names; `llama_state_dict` refuses layers whose heads turn only in part, which
    `phi3_state_dict` takes.
  - These builders read the rotary scalings above from `rope_parameters` or `rope_scaling`, with
    Transformers' defaults; `build_phi3_lm` reads `"su"` and `"yarn"` as LongRoPE, as `Phi3Config`
    does. The weights are checked before anything is copied: missing, unexpected or mis-shaped
    tensors raise a `ValueError`, and so do a `hidden_act` other than `"silu"`, `"swish"`, `"gelu"`,
    `"gelu_pytorch_tanh"` and `"relu"`, other scalings (such as `"proportional"`, and for Phi-3 any
    but LongRoPE), a `partial_rotary_factor` in the other builders or one that turns an odd number
    of features in `build_phi3_lm`, and `layer_types` other than `"full_attention"` and
    `"sliding_attention"`. With random weights in small configurations, scaled rotary positions,
    partly turned heads and windows included, the logits agree with Transformers' to 1e-5, with
    padding on either side and with a cache, greedy `generate` gives Transformers' tokens, and
    Transformers loads `llama_state_dict` and `phi3_state_dict`. With dynamic scaling and LongRoPE a
    cache keeps the keys of earlier calls with their frequencies, as Transformers' cache does;
    `Phi3ForCausalLM.generate` computes the whole sequence again once it outgrows the original
    context, so its tokens may differ from there on.
- **Mixtures of experts.**
  - `SparseTopKMoELayerNode` takes `dispatch="fixed"`, which compiles into the graph around the
    layer: `torch.compile(network, fullgraph=True)` traces a language model with mixture or causal
    population layers into one graph, forward and backward, which batches of the same shape reuse.
    Each expert runs on a block of a fixed size, the capacity limit for all rows of the input,
    filled up with zero rows, so nothing is read on the host, also with a pad mask. It keeps the
    pairs `"grouped"` and `"loop"` keep and gives their outputs and gradients up to rounding, except
    that every expert gets a gradient, zero for an expert without tokens, so optimisers such as
    AdamW update it as in a dense model; with a pad mask, input jitter and noisy gating draw other
    noise than in `"loop"`. The filler costs compute and memory: about `capacity_factor` times the
    routed rows, more with padding, and without a limit (`capacity_factor=0`) as much as a dense
    mixture of all experts. Experts that form one class of the grouped dispatch in bfloat16, on a
    CPU or a CUDA GPU of compute capability 9.x or 10.x, compute no filler. An expert whose modules
    have hooks runs its own module, and its hooks see the filler rows. No output of a filler row
    reaches a token, but an expert that is not finite on a zero row gets non-finite gradients there,
    and needs another dispatch. The default stays `"grouped"`; the builders, layers and factory
    specs that take `dispatch` take `"fixed"` too, and since it is a run setting, saved nodes and
    their state IDs are unchanged.
  - `FFNExpertNode` takes `gated_ffn` and `ffn_bias`, as `EncoderLayer` does, so experts can be
    SwiGLU (with `activation="silu"`) and bias-free. `build_sparse_top2_moe_ffn_node` and
    `build_sparse_top2_moe_ffn_nodes` pass them to every expert, the MoE family passes
    `base.gated_ffn` and `base.ffn_bias`, and `dense_to_moe` gives gated or bias-free layers such
    experts. The grouped and fixed dispatches run them as they run dense experts. An expert saves
    the options only where they are set, so experts saved before load unchanged. Gated experts have
    run on the CPU only.
  - `SparseTopKMoELayerNode.place_experts(devices)` places a mixture's experts on devices of their
    own, one per expert or `None` for one that stays; `place_experts(None)` brings them back, and
    `neubau.spread_experts(network, devices)` spreads every mixture's experts over `devices` in
    contiguous shares; both raise a `ValueError` for a device the machine lacks before any expert
    moves. Routing, the capacity limit and the combination of the outputs stay on the input's
    device, and an expert on a device of another type computes under the autocast settings of the
    input's device. The transfers run eagerly, so the loop and fixed dispatches break the graph
    around each placed expert or class, and `torch.compile(..., fullgraph=True)` refuses a fixed
    mixture with placed experts. `Network.device` is now the device of everything but placed
    experts. Moving the network, the mixture or a module that holds the network, such as
    `torch.compile(network)`, leaves placed experts on their devices, changing only their dtype (and
    with `Network.to` their memory format); an expert moved by itself raises a `ValueError` until it
    is placed again. A network saves the placement with its state and state ID, as
    `neubau.network.v3`, and `load_network`, `Network.load` and `load_checkpoint` place the experts
    again unless `place_experts=False`, refusing devices the machine lacks before any expert moves.
    `Node.placed_child_nodes()` lists a node's placed children. Placed experts are tested on one GPU
    with experts on the CPU, not across GPUs.
- **Quantisation and export.**
  - `quantize(network, *, bits=8, group_size=None, nodes=None, tied_heads=False, copy=False)` stores
    the linear weights of a trained network for inference in `QuantizedLinear` modules, in 8 bits
    (symmetric, one scale per output feature) or 4 bits (with a scale and zero point per
    `group_size` input features, 128 by default), dequantised in each matrix multiplication. It
    quantises the attention projections of encoder layers, causal and population layers included,
    decoder layers and attention nodes, and every `torch.nn.Linear` of the nodes, such as
    feed-forward layers, experts, untied heads and adapters. Routers, embeddings, norms,
    convolutions and biases stay as they are, and so do tied heads, unless `tied_heads=True` gives
    them a quantised copy of the embedding. `nodes` limits a call to some nodes, and quantised
    modules stay as they are, so the head can take 8 bits and the layers 4. Unsupported bits or
    group sizes, layers whose input size is not a multiple of the group size, and unknown nodes
    raise a `ValueError` before any module changes. The modules change in place unless `copy=True`.
    On CUDA in bfloat16, with compute capability 8.0 or newer, 4-bit layers multiply with PyTorch's
    int4 kernel.
  - Quantised networks generate with compiled caches, compile into one graph with `fullgraph=True`,
    and save and load: a quantised node records its quantised modules under `"quantization"`, which
    enters its state ID, while the other nodes keep theirs. Quantised attention and tied heads get
    new modules, in the training mode of the modules they join, which `network` and the composite
    nodes in it hold afterwards, through the new `CompositeNode.refresh_model()`; another network
    that shares such a node keeps registering the old module, in `parameters()`, `state_dict()`
    and `to()`, until `quantize` is called on it too.
    A linear module that several nodes share is quantised once, and a `MultiheadAttention` that
    several nodes share is refused.
    The weights cannot be trained, `gpt2_state_dict`, `llama_state_dict` and `phi3_state_dict`
    refuse quantised networks with a `ValueError` (a tied head quantised with `tied_heads=True`
    exports the embedding its copy was made from), and the node transformations other than
    `post_norm_to_pre_norm` refuse quantised nodes: load weights and transform first, and quantise
    last. On an RTX 4070, over 256 LAMBADA passages, GPT-2 with 8-bit layers kept the most likely
    token of its bfloat16 model at 91.7 % of positions; quantising its tied head costs much more
    ("Weight-only quantisation" in the architecture notes).
  - `quantize(..., outlier_features=k, calibration=inputs)` keeps unquantised the weights of the `k`
    input features of each layer with the largest magnitudes in its inputs when the network runs on
    `calibration`, a batch of inputs or a sequence of them. `fit_scales=True` fits each scale to the
    calibration inputs: it keeps the fraction of its weights' range, from 1 down to 0.5 in steps of
    0.05 (`FIT_CLIP_RATIOS`), under which its share of the error of the layer's outputs is least, as
    AWQ clips them; `fit_clip` runs the search for one weight, and `QuantizedLinear.from_weight`
    takes the fractions as `clip`. A layer that no calibration batch reaches stays as it was
    quantised; under the fixed dispatch, filler rows reach every expert, so calibrate mixtures
    under the grouped or loop dispatch. When calibration fails, such as on inputs the network
    refuses, `quantize` gives the nodes their modules back and the network stays as it was; a call
    with `outlier_features` or `fit_scales` that finds no module left to quantise raises a
    `ValueError`, since quantised modules stay as they are. Both save and load with the layer and
    enter its state ID. On 32 LAMBADA passages, with 16 outlier features per layer and 4-bit groups
    of 128, the two together cut the mean KL divergence of 4-bit Qwen3 1.7B from the unquantised
    model from 0.84 to 0.11; outlier features did more than fitted scales in every model measured,
    and add 1 to 3 % to the size of 4-bit weights.
  - `KVCache.compile` turns on Inductor's coordinate-descent tuning for networks with 8-bit layers
    during the cache's calls (`cache.tunes_steps`), unless another backend or the caller's options
    set it; the flag is global, so code compiling in another thread meanwhile sees it too. Without
    the tuning, and for several rows, 8-bit layers multiply with their dequantised weight. On an RTX
    4070 one sequence of Qwen3 4B with 8-bit layers generated 72.7 tokens per second with the tuning
    and 26.8 without it, against 54.4 in bfloat16; the first step takes longer to compile.
  - `export_network(network, inputs, path=None, *, any_batch=False, any_length=False)` exports a
    network, quantised or not, with `torch.export` in evaluation mode for inputs shaped like the
    example `inputs`, and saves the program to `path`. The program holds the weights, quantised ones
    as their integers and scales, and runs where PyTorch runs, without neubau:
    `torch.export.load(path).module()(**inputs)` gives the network's outputs by name, and
    AOTInductor and ExecuTorch take it. With `any_batch=True` it takes any number of sequences, and
    with `any_length=True` sequences of any length up to the network's own; it holds no key-value
    cache. `any_length=True` needs a network with causal layers and PyTorch 2.13 or newer, and
    raises a `ValueError` on older versions, and for composite nodes whose inner inputs have a fixed
    length, as those of `Network.lock` in a network of fixed length do. Programs for several shapes
    need examples of at least two sequences and positions and input names that are Python
    identifiers other than keywords. Mixtures need `dispatch="fixed"`, and a `ValueError` names
    those that dispatch otherwise, as it does population layers that route whole sequences, which
    pick each expert's sequences on the host.
    Export traces attention through PyTorch's math kernel, a choice that holds in every thread while
    it runs; the program keeps `scaled_dot_product_attention` and picks its kernel when it runs.
    (Traced through the memory-efficient kernel, which CUDA may pick for masked attention, the mask
    is padded to a multiple of 8 positions, and `torch.export` cannot prove the guard that adds for
    every length: on an RTX 4090, quantised networks did not export for any length.) Programs
    exported on a CUDA device, dense and 4-bit with outlier features, take any batch and length and
    give the network's logits there; these CUDA tests passed on an RTX 4070 and an RTX 4090.
- **Transformations and growing.**
  - `neubau.transformations` changes trained nodes and says whether each change keeps the node's
    function. Each operation returns a `Transformation`: a new node built from a copy, with `exact`
    and a `note`, while the original stays as it was. The new node keeps the original's description,
    metadata, training history, training mode and frozen parameters, leaves placed experts on their
    devices and carries the statistics it counted over to the units it keeps; `exact` means the same
    outputs in evaluation mode, up to rounding, at every position that is not padding.
    `widen_feed_forward` adds hidden units whose output weights are zero (exact).
    `prune_feed_forward` removes given hidden units, or keeps the `d_ff` units with the largest
    weight norms. `zero_output_layer` builds a layer that starts at zero output, exact in a pre-norm
    stack. `dense_to_moe` turns a dense feed-forward layer into a `SparseTopKMoELayerNode` of copies
    of it, exact without noise and without a capacity limit, or where the limit drops no pair
    (`dropped_pairs`); its router starts from random weights. `split_expert` splits an expert in
    two, each with half its router probability, exact in a `MoELayerNode` without noise.
    `post_norm_to_pre_norm` and `learned_to_rotary` convert stacks of layers approximately and need
    a short repair by training; the norms that `post_norm_to_pre_norm` moves keep their frozen
    weights frozen. The architecture notes measure each operation on small trained models
    ("Transforming trained nodes").
  - `replace_node` and `insert_node` put nodes into a network in place: they keep its connections,
    carry the run settings set for the old node over to the new one, give it the network's training
    mode, and leave the network unchanged when a node does not fit. They refuse a sharded network,
    whose FSDP units would keep running the old nodes, and so do the growth steps,
    `merge_networks` and `Network.lock`, so transform before `shard_network`.
    `output_drift` gives the largest difference between the outputs of two nodes or networks in
    evaluation mode. All operations but `post_norm_to_pre_norm` raise a `ValueError` for a node with
    quantised layers, its child nodes' included. Transformed nodes save, load and compile like any
    node of their type.
  - `dense_to_shared_moe(layers, experts_per_layer=...)` turns several dense encoder layers into
    copies that share one expert pool, `experts_per_layer` copies of each layer's feed-forward
    layers under one new router; with two layers or more it is approximate and needs repair by
    training. `replace_ffn_node(network, old, new)` gives every layer of a network that holds the
    `ffn_node` `old` the node `new`, so that a pool stays shared when it is transformed;
    transforming one of its layers gives that layer a pool of its own.
  - `add_attention_heads(layer, num_heads=..., num_kv_heads=None)` returns a copy of an encoder or
    causal encoder layer with more heads of the same size, whose output projection's columns are
    zero, so the layer keeps its function, also with grouped key and value heads; the new weights
    are drawn with the standard deviation of the trained ones unless `init_std` is given. A layer
    that attended with `torch.nn.MultiheadAttention` attends with `GroupedQueryAttention`
    afterwards. Population layers are refused.
  - `neubau.growing` grows trained networks in place, applying the transformations to the encoder
    layers among a network's top-level nodes (`stack_layers`). `widen_network(network, d_ff=None,
    num_heads=None, num_kv_heads=None)` widens every layer's feed-forward layers, a shared pool
    once, its attention, or both, exactly; it builds every new layer before it changes the network,
    so a failure leaves the network as it was. `widen_residual(network, factor=2, split_std=None)`
    widens `d_model` by a whole factor, exactly too, by copying features and splitting the weights
    that read them with noise that sums to zero, as in Net2Net; it refuses population layers,
    quantised nodes and node types it does not know before anything changes.
    `deepen_network(network, after=None, init="zero")` inserts a layer after each named layer, every
    layer by default, at zero output (exact in a pre-norm network) or with `init="copy"` as a copy.
    `grow(network, steps, repair=None, inputs=None)` runs such steps, each followed by the caller's
    `repair(network, record)`, and returns a `GrowthRecord` per step: what changed, the parameter
    counts, whether it was exact and, given `inputs`, how far the outputs moved.
    `merge_networks(networks, top_k=2)` turns trained networks of one structure, such as branches of
    one base, into one whose layers have mixtures with expert `i` holding the feed-forward weights
    of `networks[i]`, a new router and the mean of the other weights; merging branches needs repair
    by training, merging equal networks keeps their function. Networks that differ in more than
    their weights, such as in node types, saved options like `norm_first`, connections or the
    shapes, dtypes and devices of parameters, raise a `ValueError` that names the first difference.
    A step replaces parameters, so build the optimiser again after it.
- **Sharding and optimiser state.**
  - `neubau.shard_network(network, mesh=None, *, reshard_after_forward=True, mp_policy=None)` shards
    a network's weights across processes with PyTorch's FSDP (`fully_shard`), node by node: each
    node, with its child nodes, holds a shard of its weights and gathers them for its calls, and
    weights that several nodes use, such as a tied token embedding, are sharded with the network as
    a whole. The network is sharded in place and returned; call it, not its `forward`, build the
    optimiser afterwards and leave its nodes as they are. Each process feeds its own batch, and the
    gradients are averaged as with `DistributedDataParallel`. A mixture's experts get other tokens
    on each process, so sharding a network with sparse mixtures needs PyTorch 2.13 or newer, whose
    `FSDPModule.set_reduce_scatter_unused_params` has every process reduce every expert's weights;
    older versions raise a `ValueError` for such networks and shard dense ones. A network with
    placed experts cannot be sharded, and `spread_experts` and `quantize` refuse a sharded network:
    place experts and quantise before sharding.
  - Saving a node or network, or working out a state ID, while its weights are sharded raises a
    `ValueError`; inside `neubau.gathered_weights(network)` the nodes hold their full weights and
    save as usual, on one process. To continue, load the network on every process and shard it
    again. A `KVCache` made after sharding runs the nodes through their FSDP units, so each process
    extends its own prompts with `generate`; every process must make the same number of calls, so a
    `stop_token` that ends one process's sequences early leaves the others waiting.
  - `neubau.save_optimizer_state(network, optimizer, path)` saves an optimiser's state, such as
    AdamW's moments and each parameter group's settings, in a directory with
    `torch.distributed.checkpoint`, keyed by the names of the network's weights, which sharding
    leaves as they are; each process writes its own shards.
    `neubau.load_optimizer_state(network, optimizer, path)` loads it into the optimiser of the same
    network on any number of processes, sharded or not. Both raise a `ValueError` for an optimiser
    that trains weights the network does not hold, and leave the weights' gradients as they are;
    saving, or a load that fails, leaves an optimiser that has not stepped yet without state. A
    learning-rate scheduler's state is not part of it.
  - These are tested with gloo on two CPU processes, compiled with PyTorch's `aot_eager` backend,
    not yet with NCCL on GPUs or with Inductor.
- **Training history and statistics.**
  - Saved node states carry a history: the state they were trained from, and what trained them
    since. `Node.record_training(tokens, *, sources=(), tasks=(), steps=1)` and
    `Network.record_training(...)` add a record to every node that trains, child nodes and composite
    nodes' nodes included: one that has, or whose child nodes have, a parameter that requires
    gradients. Records of the same sources and tasks add up. `Node.history` returns the
    `NodeHistory` that saving would write, with running totals and a snapshot of the node's
    statistics. Saving a node as a new state writes its history, saving unchanged weights again
    keeps the state's history, and loading restores it. `load_node_history` reads a saved state's
    history, and `node_lineage` follows the parent states until one is missing. The history is no
    part of the state ID, and states saved without one load with an empty history.
  - Nodes can count statistics while they train. A node type lists them in `STATISTICS`;
    `node.statistics_enabled` turns counting on (off by default; a `ValueError` for a type without
    statistics), and `node.statistics()` and `node.reset_statistics()` read and clear the counts.
    `Network.enable_statistics()`, `Network.statistics()` and `Network.reset_statistics()` do the
    same for every node of a network, or with `enable_statistics(types=...)` for the nodes of some
    types. Counting runs in training mode only and adds in place on the device, without a copy to
    the host or a graph break, also with `fullgraph=True`, unless a feed-forward stack has hooks or
    a replaced `forward`: such a stack is called as a module, so that its hooks run and the counts
    follow what it computes, which breaks the graph; calls with a key-value cache and the calls of
    `generate`, with a cache or without one, count nothing. The
    counters are made on the node's device when counting is enabled, so enable it after moving the
    network. They are no part of the weights, the state dict or the state ID.
  - Mixtures count the tokens they route (`tokens`), and per expert the tokens kept
    (`expert_tokens`) and dropped over the capacity limit (`dropped_tokens`), padding excluded;
    population layers count the same. Encoder layers, causal and population ones included, count for
    their real tokens `tokens`, `attention_entropy` (each query head's mean entropy in nats of a
    token's attention weights), `attention_rms` and `feed_forward_rms` (the root mean square of the
    updates the two sub-layers add to the residual stream) and `unit_activity` (each hidden unit's
    share of the tokens for which its activation, of the gate in a gated layer, is above zero).
    Decoder layers count these and `cross_attention_entropy` and `cross_attention_rms`,
    `FeedForwardBlock` counts `tokens`, `output_rms` and `unit_activity`, and
    `MultiHeadAttentionNode`, `SelfAttentionNode` and `CrossAttentionNode` count `tokens`,
    `attention_entropy` and `output_rms`. The entropy costs about as much work again as the
    attention's scores, so `network.enable_statistics(types=SparseTopKMoELayerNode)` counts the
    routing of the mixtures alone.
- **Run settings in threads and compiled wrappers.** Networks that share nodes can run in several
  threads at once, each with its own run settings, and a network wrapped with
  `torch.compile(network)` runs with its own. The outermost network keeps the settings of its
  forward pass in state of the running thread, which `torch.compile` traces into the graph without a
  graph break, also with `fullgraph=True`: the graph compiles again once when the settings change,
  and setting them back, other threads and separately built networks of the same structure and
  settings reuse the graphs. Outside forward passes a node runs with the values it holds, which a
  network sets as before, but a wrapped network leaves them as they are. A checkpointed layer
  recomputes in backward with the values of its forward pass, also in another thread or after the
  settings changed. Saved files and state IDs are unchanged. Reading a setting inside a forward pass
  takes about 0.1 µs longer, 1 to 2 % of the eager forward pass of a 12-layer language model with
  `d_model=32` on one CPU thread.
- **The device check.** In eager mode `Network.forward` works out the device it checks its inputs
  against once and keeps it, where 0.2.0 walked every parameter and buffer of every node on every
  call. It works the device out again after any move or change of nodes that neubau notices (`to`,
  `cuda`, `cpu`, `half` and the other `Module._apply` moves, `Node.to`, a change of a network's
  nodes, `place_experts`, `shard_network`, copying and unpickling), and before it reports an input
  on another device, so a kept device never gives a false error. Error messages are unchanged, and
  `Network.device` still walks on every read. On one CPU thread, the forward pass without gradients
  of a 12-layer tiny language model takes 1.65 ms instead of 2.00 ms.
- **Node requirements.** A node whose configuration holds an option or a value that neubau 0.2.0
  does not have is saved in the format `neubau.node.v3`, with a sorted `requires` list such as
  `["activation:silu", "layer_option:rotary"]`
  (`neubau.persistence.requirements.node_requirements`). Loading refuses a `neubau.node.v3` file
  that requires something the version does not know, with a `ValueError` that names it, so a version
  that adds an option makes the versions before it refuse the nodes that use it rather than load
  them as something else. The list is no part of the state ID. The architecture notes list the
  requirements ("What a node file requires").

### Fixed

- A node whose weight was replaced by another tensor of the same shape, dtype and version, such as a
  new parameter, an assignment to `.data` or `torch.utils.swap_tensors`, kept the state ID and saved
  digest of the old weight until a weight changed in place, since the cache of weight digests went
  by shape, dtype and version alone. The cache now also goes by each weight's storage, through a
  weak reference that keeps no data alive.
- Eager calls skipped their checks while another thread traced. neubau told traced code from eager
  code by `torch.compiler.is_compiling()`, which reads a process-wide flag that `torch.export`, and
  `torch.compile` from PyTorch 2.13 on, set while any thread traces; meanwhile eager calls in every
  other thread skipped their checks of masks and devices and took the forms meant for traced code.
  neubau now reads the calling thread's own state, Dynamo's `torch.compiler.is_dynamo_compiling()`
  and the fake and proxy dispatch modes, and mixtures take their forms for `torch.export` only in
  traced code. `is_exporting()` stays process-wide, so a graph that `torch.compile` traces while
  another thread exports may take them too, and under PyTorch 2.10, whose `is_exporting()` is True
  wherever Dynamo traces, every compiled graph does; they compute the same but for the rounding of
  an expert's capacity where the exact quotient lies just below a whole number. Eager code run under
  a `FakeTensorMode` of the caller's own counts as traced as well, so its forward passes skip the
  checks that read values, where they failed before.
- Loading a network or node with `map_location` on another device than the CPU, such as `"mps"`,
  left the tensors that saving leaves out, the table of sinusoidal positions, on the CPU, so the
  network's first call raised a `ValueError` for nodes on several devices. They now move to
  `map_location` with the weights.
- Saving did not record which weights were frozen, so they trained again after loading. A node now
  saves the names of its frozen parameters in its configuration, under `frozen` and only when there
  are any, and loading freezes them again. The list enters the state ID, so freezing a weight gives
  its node a new state; nodes without frozen weights keep theirs. neubau 0.2.0 loads such files with
  every weight trainable.
- `Network.lock` refused a selection in which a node takes some ports from inside it and others
  from outside, such as two consecutive causal layers, with a `ValueError` saying the ports must be
  contiguous. It now links the composite's nodes in the order they run, each node's ports in order.
- `Network.lock` changed the network before it found that a path left the selection and came
  back into it, and then raised with the network half locked. It now raises the `ValueError` before
  any change. A locked node's inputs that were optional, such as `documents`, became required, and
  after saving and loading, the parameters of a composite took other names, which an optimiser's
  state and `state_dict` keys go by (see "Upgrading from 0.2.0"); both now stay as they were. A
  locked node keyed or named like one of the composite's ports, such as `__in_0`, raised an
  unrelated `ValueError` after its schemas were cleared, and now raises one that names it before any
  change. The composite's inner network started in training mode whatever the network's mode, so a
  node `insert_node` put into it trained in an evaluated network; it now takes the network's mode.
- `state_id`, saving, `Node.clone` and `deepcopy_network` put mixtures of experts and population
  layers in evaluation mode back into training mode, as each rebuilt its container of experts, so
  routers jittered their inputs and statistics were counted. The container now keeps its mode.
- `Node.clone` set the original nodes' shared attributes, such as `ffn_node` and `embedding_node`,
  to `None` while it copied: a call in another thread meanwhile could run without them, and two
  clones at once could leave them unset for good. Cloning now changes no original node.
- Weights written through `.data` in place, which the version counter does not see, kept the digest
  of the weights before them, so saving wrote the old weights, or a file that would not load. Saving
  now hashes every weight afresh; `state_id` read between such a write and a save stays as it was.

### Packaging, CI and documentation

- neubau still supports PyTorch 2.10, which a CI job tests. Two features need PyTorch 2.13 or newer
  and raise a `ValueError` on older versions: exporting a network for sequences of any length
  (`export_network(..., any_length=True)`) and sharding a network with sparse mixtures of experts
  (`shard_network`).
- A CI job installs Transformers 5.27.1 and compares neubau's GPT-2, Llama, Mistral, Qwen2, Qwen3
  and Phi-3 with Transformers' models (`tests/integration/test_gpt2_transformers.py` and
  `tests/integration/test_llama_transformers.py`): the logits, with and without padding, and the
  weights each loads from the other; for GPT-2 where the dropout acts, and for the others the logits
  with a cache and greedy generation. Transformers is no dependency of neubau, not even a
  development one, so the other jobs skip these comparisons; they check the logits against GPT-2 and
  Llama written out in plain PyTorch in the tests.
- A speed test to run before each release, `benchmarks/speed.py`, in the repository but not in the
  package; running it is the first of the release steps in `CONTRIBUTING.md`.
  `python -m benchmarks.speed run` builds a dense, two mixture-of-experts (grouped and fixed
  dispatch) and a population language model in GPT-2's layout, and the first three again in plain
  PyTorch with the same weights, whose logits it checks against neubau's. It records the median
  times of a forward pass and a training step, the peak memory and the graphs and graph breaks of
  `torch.compile` in a JSON file under `benchmarks/results/`, and
  `python -m benchmarks.speed compare OLD NEW` exits with status 1 when neubau got slower than
  `--threshold` (10 % by default) allows, relative to the plain models, used more memory, broke the
  graph more often or failed to compile. `--compile` also times both implementations compiled; it
  takes minutes per model on a CPU and is off by default. `benchmarks/results/` holds runs on one
  CPU thread, on an RTX 4070 and on rented RTX 4090s and their CPUs (see its README). In the first
  CPU run neubau's dense model took 1.5 % longer for a forward pass than plain PyTorch, and the
  fixed mixture 60 % longer; in the release candidate's, on another CPU, 2.6 % and 74 %.
- The README shows how to load the weights of GPT-2, Llama and the other open models, generate text,
  quantise a model for generation and record training history, and says how to export a network. The
  architecture notes describe the new parts, map GPT-2's and Llama's parameter names to neubau's
  nodes, and give a measurement of GPT-2 in bfloat16 against float32 (see "Published weights"
  there). `llms.txt` names the new models, text generation, quantisation and export,
  transformations, sharding and training history, and
  `docs/roadmap.md` lists the work planned after this release.

## 0.2.0 (2026-12-15)

### Upgrading from 0.1.0

- Node files are now written with the format marker `neubau.node.v2`, because a node may save
  options that 0.1.0 does not know: `norm_first`, `residual_dropout_p`, a positional `encoding`,
  or a `padding_idx` of `None`. neubau 0.1.0 refuses these files with a format mismatch; it would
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
  neubau marks padding with the pad mask, so a model needs no padding row. Pass `padding_idx=0` for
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
  to use neubau and when to use something else, and uses absolute links so that it also works on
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
