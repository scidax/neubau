# Roadmap
What comes next for neubau, and in which order. It gives no dates. Every item keeps its number. An item leaves this page
once it's built, the [archive](archive.md) then keeps it with its result, and the
[changelog](../../CHANGELOG.md) has the details. Topics without a place in the order are in the [ideas](ideas.md).

While the version is below 1.0, planned work may change the API and the save format.

- [Order of work](#order-of-work)
- [Published models as graphs of nodes](#published-models-as-graphs-of-nodes)
- [Generation and the key-value cache](#generation-and-the-key-value-cache)
- [Long contexts and packed rows](#long-contexts-and-packed-rows)
- [Growing models from trained ones](#growing-models-from-trained-ones)
- [Mixtures as fast as dense models](#mixtures-as-fast-as-dense-models)
- [Docs](#docs)

## Order of work
neubau is developed beside neubau-lm, a language-model project built on it, and what that project needs next comes first.
A measurement comes before the kernel it would justify, and the measurements share a rented GPU.

1. **What the last measurements justify.** Flex attention where it's the faster kernel (10), on a second card first. The
   variable-length kernel (12), timed against flex attention's 95,000 real tokens per second on packed rows, and a block
   mask that Inductor compiles for rows of varying length, which neubau-lm's packed fine-tuning needs. Prompts shared by
   several continuations (13). Then speculative decoding with stop conditions (4), fewer host synchronisations (5), the
   kernel of the 8-bit cache (8) and the paged decoding kernel (14), each once a measurement shows that it pays
2. **Growth and mixtures.** Grown models measured (15), together with neubau-lm's research on the structure of models, and
   the fixed dispatch on GPUs (17)

The two steps before these, published models as graphs of nodes and the first measurements on a rented GPU, are
[done](archive.md). What they left open is item 19.

## Published models as graphs of nodes
neubau builds GPT-2 and the models in Llama's layout from their published weights. What a graph adds to a model class is
that the parts of the model are nodes, which can be frozen, extended, shared and saved one by one.

- **19. Extensions that cost no second copy.** `dense_to_moe(..., share_layer=True)` now gives the mixture to a layer
  that computes with the attention and norms of the layer it came from, held as a child node, so an extension with
  mixtures writes and holds them once. Two things remain. Whether a weight trains is part of a node's saved state, so a
  model frozen after its first save is saved again in full; [freeze it
  first](../architecture/core_concepts/transformations.md#extensions-beside-one-copy-of-a-model). It needs a
  decision on the save format: weights addressed by their content, or the frozen flag kept outside the node's state. And
  the shared layer stays whole in memory, with dense feed-forward weights that the layer around the mixture never runs;
  a layer whose feed-forward part is a node of its own would let a sharing layer leave them out. Low-rank adapters leave
  two cases out as well: a sharded network, whose FSDP units would have to gather a layer's factors with it, and
  quantised layers, which keep no weight to add to.

## Generation and the key-value cache
- **4. Speculative decoding with stop conditions and continuations.** `generate` refuses a draft together with `stop` or
  `continuation`: a draft round adds several tokens to a sequence at once, so a stop among the tokens kept has to cut
  both caches back to it (`KVCache.truncate` can), and a continuation's tokens have to reach the draft's cache as well.
  Worth building once speculative decoding shows a gain on a GPU for the sequences that need them, such as an agent's
  turns.
- **5. Fewer host synchronisations with callbacks.** With `stop`, `continuation`, `max_new_tokens` per prompt or a
  generator per prompt, each step copies its new tokens to the host, so the host waits for every step instead of
  queueing the next. Without them `generate` makes no such copy, unless it batches continuously, as with fewer rows than
  prompts. How much of a GPU decoding step this costs has to be measured first; then stop sequences matched on the GPU
  or callbacks every few steps could remove it. A generator per prompt no longer samples row by row on the host: all
  rows draw in one call on the logits' device.
- **8. An 8-bit key-value cache that saves time.** `KVCache(dtype=torch.int8)` keeps each vector of keys or values in 8
  bits with one scale, about half the memory of bfloat16. PyTorch's attention takes floating-point inputs only, so every
  call turns the whole buffer back into floating point, positions no sequence has reached included, and writes and reads
  that copy. Decoding, which memory reads limit, then runs slower than with a bfloat16 cache, the more so the larger
  `max_len`. Converting only the positions in use would break the fixed shapes of compiled steps and CUDA graphs. An
  attention kernel that reads the 8-bit values and their scales directly would fix this; it has to be written and timed
  on a GPU.
- **14. A paged decoding kernel.** A paged cache (`KVCache(..., block_size=...)`) gathers each layer's blocks into the
  layout of an unpaged buffer in every step, a copy of all `max_len` positions of every sequence. Flex attention could
  read the pools through the block table instead, with a block mask translated into the pools' blocks, which needs
  blocks of 128 positions. On an RTX 4070, in GPT-2 small's shape in bfloat16 compiled with CUDA graphs, paging cost 3
  to 5 % of the tokens per second for one sequence and 24 to 28 % for sixteen, which such a kernel could win back.

## Long contexts and packed rows
- **10. Flex attention where it is the faster kernel.** With `attention_kernel="flex"`, prompts, batches with
  `padding_side="any"`, sliding windows and rows that pack documents attend with flex attention under a block mask that
  skips the blocks no query sees. On an RTX 4090 it was the fastest kernel in every case `python -m benchmarks.attention
  run` measures, in training steps of GPT-2 small's shape in bfloat16: 1.10 to 1.14 times the tokens per second of
  compiled scaled dot-product attention with a dense mask at 1,024 positions, 1.26 at 2,048 and 1.47 to 1.60 at 4,096,
  in no more memory, with gradients as close to the uncompiled ones as the compiled dense mask's (see the [speed
  report](../architecture/reports/speed.md#attention-kernels)). It stays opt-in until three things are settled. An RTX
  4070 gave the opposite order at 1,024 positions earlier, 22,200 tokens per second against 38,300 with left padding,
  before the script existed: the script runs on that card next. Rows whose length varies from call to call did not
  compile under PyTorch 2.15: Inductor stopped with `CantSplit` on the block mask's number of blocks, `(length + 127)
  // 128`, which neubau-lm's fine-tuning met at 1,024 positions. The cause was the reduction with which PyTorch's
  `create_block_mask` counts each row's blocks; neubau now builds the block mask's lists itself, counted along a
  running sum (`neubau.sequence_attention.block_mask_of`), and Inductor's code generation for GPUs, run on a CPU
  without Triton, takes rows of every length under PyTorch 2.13 and 2.15. The test on a CUDA device
  (`test_flex_attention_on_cuda_compiles_three_graphs_for_sequences_of_any_length`) and neubau-lm's packed fine-tuning
  with it are still to run. And in a smaller model with rows of 512 positions, neubau-lm's, it
  gained nothing on full rows (449,600 against 450,500 tokens per second), so the default would depend on the rows'
  length.
- **11. A cache that keeps documents, on the flex decoding kernel.** A cache that keeps documents (`KVCache(...,
  documents=True)`) runs its one-token steps with scaled dot-product attention, not the flex decoding kernel, whose
  block mask lowers only for graph inputs while the documents' starts are computed in the graph; a block mask for them
  is to be built and timed on a GPU. Its training counterpart is measured: packed rows trained with flex attention at
  1.83 to 1.89 times the real tokens per second of the same documents padded one per row.
- **12. Packed documents with a variable-length kernel.** A variable-length flash kernel attends within each document
  from the documents' boundaries alone: no scores between documents, no blocks that documents share in part, which flex
  attention computes in full, no mask and no compiling. Frameworks that pack documents for fine-tuning mostly use one;
  Hugging Face [reports](https://huggingface.co/blog/packing-with-FA2) up to twice the throughput of padded rows with
  FlashAttention-2's for models of 7 to 8 billion parameters on FLAN. PyTorch has one,
  `torch.nn.attention.varlen.varlen_attn`, in every version neubau supports, though its arguments changed between 2.10
  (`is_causal`) and 2.13 (`window_size`, which also gives sliding windows). It takes no dropout, and neither does flex
  attention: its `score_mod` and `mask_mod` act before the softmax and dropout after it
  ([pytorch/pytorch#141784](https://github.com/pytorch/pytorch/issues/141784) asks for it), so a layer with attention
  dropout attends with scaled dot-product attention and a dense mask while it trains (see
  [Retired](archive.md#retired)). It is built as `attention_kernel="varlen"`: causal layers with a document index take
  it on CUDA in half precision, with padding on the right and without attention dropout
  ([decisions](../architecture/core_concepts/attention.md#packed-documents)), and tests compare its outputs
  and gradients with the dense mask's through a stand-in on the CPU. Timed on an RTX 4070 at GPT-2 small's shape with
  documents of 16 to 512 tokens ([speed report](../architecture/reports/speed.md#packed-documents)): 38,500 real tokens
  per second without compiling and 41,600 to 41,700 compiled at every row length, against 41,100 to 41,300 with flex
  attention, 37,000 to 24,400 with a compiled dense mask at 1,024 to 4,096 positions, and 21,900 to 22,800 for rows
  padded one document each. Open: the tests on a CUDA device, which also check that the kernel refuses float32 and what
  its window counts. It needs no compiling, so rows of varying length (see 10) do not stop it.
- **13. Prompts shared by several continuations.** The replies of a preference pair, as DPO trains on, or of a group, as
  GRPO samples them, follow the same prompt. A row could hold the prompt once and each reply after it: a reply attends
  to the prompt and to itself, not to the other replies, and its positions go on from the prompt's end, so the prompt is
  computed once. That needs an input that says which prompt and which reply each token belongs to, positions that do not
  count along the row, and a mask that the variable-length kernel cannot express; flex attention's block mask skips the
  blocks between the replies. [Wang and Hegde (2024)](https://arxiv.org/abs/2410.20305) report 1.1 to 1.5 times the DPO
  training throughput this way with flex attention, and 1.3 to 1.6 together with packing. The outputs and gradients have
  to match those of separate rows, and the gain has to be timed on a GPU.

  Built: the optional `continuations` input beside the document index
  ([guide](../guides/advanced/packed_documents.md#one-prompt-several-replies),
  [decisions](../architecture/core_concepts/attention.md#prompts-shared-by-several-continuations)). Tests
  show on a CPU that each reply gets the logits and gradients of a row of its own, under the dense mask and under flex
  attention's block mask. Timed on an RTX 4070 against one row per reply
  ([speed report](../architecture/reports/speed.md#shared-prompts)): 1.7 to 2.2 times the reply tokens per second for
  pairs and 2.7 to 3.9 times for groups of 8 with flex attention, 1.3 to 1.6 and 2.3 to 2.5 times with a compiled dense
  mask. Open: the tests that need a CUDA device.

## Growing models from trained ones
- **15. Grown models, measured.** The recipes of `neubau.growing` widen feed-forward layers, attention and the residual
  stream, deepen stacks and merge branches into experts. Not there yet: a measurement of how a model grown step by step
  trains against one of its final size trained from the start, of how far a repair brings merged branches, and of how a
  widened residual stream learns.

## Mixtures as fast as dense models
The dense language model runs as fast as plain PyTorch, and so does the grouped mixture in training. What's left:

- **17. The fixed dispatch on GPUs.** `dispatch="fixed"` is the one that compiles into one graph. It takes 1.5 to 2.4
  times as long as the plain mixture on an RTX 4090 and an RTX 4070 (see the
  [speed report](../architecture/reports/speed.md#next-to-plain-pytorch)), since it computes filler rows there. On GPUs of
  compute capability 9.x and 10.x it computes only the pairs that the experts keep, as on a CPU in bfloat16, where a
  forward pass took 10.4 instead of 15.3 ms and a training step 36.9 instead of 43.6 ms, about as long as with the grouped
  dispatch. That has to be measured on such a GPU. For the others it needs a grouped kernel of neubau's own, in Triton
- **Fewer graph breaks of the grouped dispatch.** It reads the block sizes on the host by design, once per mixture. Each
  of these breaks splits every function on the way to it into graphs of their own, 26 for the forward pass of the
  mixture of the speed test. PyTorch's `torch._dynamo.config.nested_graph_breaks`, off by default, halves that to 14

## Docs
- **The website** goes online with the first push to `main` after GitHub Pages is switched on (see
  [releases](../architecture/contributing/releases.md#set-up-once))
- **One version of the docs per release**, with a switch between them. Today the website shows `main`, which can be ahead
  of the version on PyPI
- **The short notes** at `docs/architecture.md`, `docs/roadmap.md` and `CONTRIBUTING.md` go once the README on PyPI no
  longer links to them
