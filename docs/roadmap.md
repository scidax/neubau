# Roadmap

Work planned for NEUBAU after 0.3.0, and the order it is taken up in. The roadmap gives no dates.
Every item has a number, which it keeps; an item leaves the roadmap for the
[changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) once it is built, as item 3,
the cache's row copy, item 6, the timing of continuous batching, and item 16, the tests of sharded
networks with NCCL, have. While the version is below 1.0, planned work may change the API and the
save format.

## Order of work

NEUBAU is developed beside neubau-lm, a language-model project built on it, and what that project
needs next comes first. A measurement comes before the kernel it would justify, and the measurements
share a rented GPU.

1. **Published models as graphs of nodes, without a GPU.** A published model extended, saved and
   loaded again (1), and low-rank adapters as nodes (2). The cache's row copy came first, since
   neubau-lm scores a benchmark with it and then gives up a cache of its own.
2. **Measurements on a rented GPU.** Done on 24 December 2026, on one RTX 4090 and on two: the
   gradients and the speed of packed documents under flex attention and block masks on longer
   sequences (see 10 and 11), continuous batching in neubau-lm's rollouts, and the tests of sharded
   networks with NCCL. The last two left the roadmap for the changelog.
3. **What the measurements justify.** Flex attention where it is the faster kernel (10), on a
   second card first. The variable-length kernel (12), timed against flex attention's 95,000 real
   tokens per second on packed rows, and a block mask that Inductor compiles for rows of varying
   length, which neubau-lm's packed fine-tuning needs. Prompts shared by several continuations
   (13). Then speculative decoding with stop conditions (4), fewer host synchronisations (5), the
   8-bit cache's kernel (8) and the paged decoding kernel (14), each once a measurement shows that
   it pays.
4. **Growth and mixtures.** Grown models measured (15), with neubau-lm's research on model
   structure, and the fixed dispatch on GPUs (17).

Not ordered: fast 8-bit generation of several sequences (7), which needs a larger GPU or a kernel of
its own; export to other runtimes' formats (9); and a data source's share of a node's gradient (18),
which waits for the experiment that needs it.

## Planned

### Published models as graphs of nodes

NEUBAU builds GPT-2 and the models in Llama's layout from their published weights. What a graph adds
to a model class is that the model's parts are nodes, which can be frozen, extended, shared and
saved one by one.

- **1. A published model extended, saved and loaded again.** `zero_output_layer` and `dense_to_moe`
  take the layer options of Llama's layout (RMS norms, rotary positions, grouped-query attention and
  SwiGLU), and in a pre-norm stack a layer inserted at zero output keeps the network's function
  exactly. The tests cover a loaded model that is saved and loaded, and one that is deepened and
  exported, but not the whole of what a user would do: a model from `build_llama_lm` gets such
  layers, or mixtures whose experts start as copies of its feed-forward layers, keeps its outputs,
  saves its new nodes beside one copy of the model's own, loads again with that copy shared by
  several extensions, and still exports with `llama_state_dict` where its layout allows. With an
  example in the README.
- **2. Low-rank adapters as nodes.** neubau-lm has them for the layers of its own models: a layer's
  factors live in a node of their own, start at zero output, are saved apart from the layer's
  weights and can be folded into them. Moved here, they get the slots of every layer NEUBAU builds,
  the projections of grouped-query attention and SwiGLU's among them, so that several adapters are
  kept beside one copy of a published model. Which adapters train, and when they are folded in,
  stays with the training code.

### Generation and the key-value cache

- **4. Speculative decoding with stop conditions and continuations.** `generate` refuses a draft
  together with `stop` or `continuation`: a draft round adds several tokens to a sequence at once,
  so a stop among the tokens kept has to cut both caches back to it (`KVCache.truncate` can), and a
  continuation's tokens have to reach the draft's cache as well. Worth building once speculative
  decoding shows a gain on a GPU for the sequences that need them, such as an agent's turns.
- **5. Fewer host synchronisations with callbacks.** With `stop`, `continuation`, `max_new_tokens`
  per prompt or a generator per prompt, each step copies its new tokens to the host, so the host
  waits for every step instead of queueing the next; a generator per prompt also samples row by row.
  Without them `generate` makes no such copy, unless it batches continuously, as with fewer rows
  than prompts. How much of a GPU decoding step this costs has to be measured first; then stop
  sequences matched on the GPU, callbacks every few steps, or all rows drawn at once from a seed per
  row could remove it.
### Quantised generation and export

- **7. Fast 8-bit generation of several sequences.** 8-bit layers multiply with their dequantised
  weight unless Inductor's coordinate-descent tuning fuses one row's product: for several rows
  always, and for one row compiled without the tuning. Each step then reads the 8-bit weight and
  writes and reads a bfloat16 copy, about 5 bytes per weight against bfloat16's 2. In GPT-2 small,
  where launching kernels takes most of a step, this hardly shows; Qwen3 4B on an RTX 4070 generated
  at half its bfloat16 speed (26.8 against 53.9 tokens per second for one sequence without the
  tuning, 389 against 763 for sixteen). With the tuning one sequence runs faster than in bfloat16:
  72.7 tokens per second for Qwen3 4B, against 54.4 in bfloat16 in that run, and 407 against 292 for
  0.6B, and `KVCache.compile` now turns the tuning on for networks with 8-bit layers. For several
  rows, a kernel that reads the 8-bit weight, such as Inductor's matrix multiplication template with
  the cast fused into it, would fix this. Compiled with `mode="max-autotune"` and prologue fusion,
  sixteen sequences still ran at 388 tokens per second: Inductor uses its matrix multiplication
  templates only on GPUs with at least 68 streaming multiprocessors, and the RTX 4070 has 46. The
  fused kernel needs a larger GPU or its own kernel.
- **8. An 8-bit key-value cache that saves time.** `KVCache(dtype=torch.int8)` keeps each vector of
  keys or values in 8 bits with one scale, about half the memory of bfloat16. PyTorch's attention
  takes floating-point inputs only, so every call turns the whole buffer back into floating point,
  positions no sequence has reached included, and writes and reads that copy. Decoding, which memory
  reads limit, then runs slower than with a bfloat16 cache, the more so the larger `max_len`.
  Converting only the positions in use would break the fixed shapes of compiled steps and CUDA
  graphs. An attention kernel that reads the 8-bit values and their scales directly would fix this;
  it has to be written and timed on a GPU.
- **9. Export to other runtimes' formats.** `export_network` gives a `torch.export` program, which
  runs where PyTorch runs, for inputs of one shape or of any batch size and length (PyTorch 2.13 or
  newer for any length), on the CPU or a CUDA device, without a key-value cache. Formats such as
  GGUF for llama.cpp and the quantised checkpoints vLLM loads, and programs that keep a key-value
  cache, are not there.

### Long-context attention

- **10. Flex attention where it is the faster kernel.** With `attention_kernel="flex"`, prompts,
  batches with `padding_side="any"`, sliding windows and rows that pack documents attend with flex
  attention under a block mask that skips the blocks no query sees. On an RTX 4090 it was the
  fastest kernel in every case `python -m benchmarks.attention run` measures, in training steps of
  GPT-2 small's shape in bfloat16: 1.10 to 1.14 times the tokens per second of compiled scaled
  dot-product attention with a dense mask at 1,024 positions, 1.26 at 2,048 and 1.47 to 1.60 at
  4,096, in no more memory, with gradients as close to the uncompiled ones as the compiled dense
  mask's (see [`benchmarks/results/`](../benchmarks/results/README.md)). It stays opt-in until
  three things are settled. An RTX 4070 gave the opposite order at 1,024 positions earlier, 22,200
  tokens per second against 38,300 with left padding, before the script existed: the script runs
  on that card next. Rows whose length varies from call to call do not compile under PyTorch 2.15:
  Inductor stops with `CantSplit` on the block mask's number of blocks, `(length + 127) // 128`,
  which neubau-lm's fine-tuning met at 1,024 positions; the mask needs a number of blocks that the
  compiler can handle, or to be built outside the compiled graph. And in a smaller model with rows
  of 512 positions, neubau-lm's, it gained nothing on full rows (449,600 against 450,500 tokens per
  second), so the default would depend on the rows' length.
- **11. A cache that keeps documents, on the flex decoding kernel.** A cache that keeps documents
  (`KVCache(..., documents=True)`) runs its one-token steps with scaled dot-product attention, not
  the flex decoding kernel, whose block mask lowers only for graph inputs while the documents'
  starts are computed in the graph; a block mask for them is to be built and timed on a GPU. Its
  training counterpart is measured: packed rows trained with flex attention at 1.83 to 1.89 times
  the real tokens per second of the same documents padded one per row.
- **12. Packed documents with a variable-length kernel.** A variable-length flash kernel attends
  within each document from the documents' boundaries alone: no scores between documents, no blocks
  that documents share in part, which flex attention computes in full, no mask and no compiling.
  Frameworks that pack documents for fine-tuning mostly use one; Hugging Face
  [reports](https://huggingface.co/blog/packing-with-FA2) up to twice the throughput of padded rows
  with FlashAttention-2's for models of 7 to 8 billion parameters on FLAN. PyTorch has one,
  `torch.nn.attention.varlen.varlen_attn`, in every version NEUBAU supports, though its arguments
  changed between 2.10 (`is_causal`) and 2.13 (`window_size`, which also gives sliding windows). It
  takes no dropout, and neither does flex attention: its `score_mod` and `mask_mod` act before the
  softmax and dropout after it
  ([pytorch/pytorch#141784](https://github.com/pytorch/pytorch/issues/141784) asks for it), so a
  layer with attention dropout attends with scaled dot-product attention and a dense mask while it
  trains (see [Retired](#retired)). Causal layers with a document index could take it on CUDA
  without attention dropout; it is to be built and timed on a GPU against flex attention and a dense
  mask. What it has to beat on an RTX 4090, at GPT-2 small's shape with documents of 16 to 512
  tokens: 95,000 real tokens per second with flex attention at every row length, 86,800 to 59,400
  with a compiled dense mask at 1,024 to 4,096 positions, and 52,000 for rows padded one document
  each. It needs no compiling, so rows of varying length (see 10) do not stop it.
- **13. Prompts shared by several continuations.** The replies of a preference pair, as DPO trains
  on, or of a group, as GRPO samples them, follow the same prompt. A row could hold the prompt once
  and each reply after it: a reply attends to the prompt and to itself, not to the other replies,
  and its positions go on from the prompt's end, so the prompt is computed once. That needs an input
  that says which prompt and which reply each token belongs to, positions that do not count along
  the row, and a mask that the variable-length kernel cannot express; flex attention's block mask
  skips the blocks between the replies. [Wang and Hegde (2024)](https://arxiv.org/abs/2410.20305)
  report 1.1 to 1.5 times the DPO training throughput this way with flex attention, and 1.3 to 1.6
  together with packing. The outputs and gradients have to match those of separate rows, and the
  gain has to be timed on a GPU.
- **14. A paged decoding kernel.** A paged cache (`KVCache(..., block_size=...)`) gathers each
  layer's blocks into the layout of an unpaged buffer in every step, a copy of all `max_len`
  positions of every sequence. Flex attention could read the pools through the block table instead,
  with a block mask translated into the pools' blocks, which needs blocks of 128 positions. On an
  RTX 4070, in GPT-2 small's shape in bfloat16 compiled with CUDA graphs, paging cost 3 to 5 % of
  the tokens per second for one sequence and 24 to 28 % for sixteen, which such a kernel could win
  back.

### Growing models from trained ones

- **15. Grown models, measured.** The recipes of `neubau.growing` widen feed-forward layers,
  attention and the residual stream, deepen stacks and merge branches into experts. Not there yet: a
  measurement of how a model grown step by step trains against one of its final size trained from
  the start, of how far a repair brings merged branches, and of how a widened residual stream
  learns.

### Mixtures as fast as dense models

The speed test's first result, on one CPU thread, puts NEUBAU's dense language model within 2 % of
the same model in plain PyTorch, but the fixed dispatch 60 % above it for a forward pass and 74 %
for a training step, and the grouped mixture and population models at 9 graph breaks each. The
second, on an RTX 4070 in bfloat16 at the `medium` size, agrees: the dense model within 0.2 % of
plain PyTorch, the grouped mixture 4 % faster for a forward pass but 10 % slower for a training
step, in 19 % more memory, and the fixed dispatch 49 % and 80 % slower, in 2.6 times the memory.
The grouped mixture's and the population's graph breaks came from an operator with a
data-dependent output shape and a function excluded from compiling (`torch.compiler.disable`).
The first, the gather of the tokens a pad mask leaves, is gone: the grouped dispatch marks the
padding instead, so a compiled forward pass of the mixture model runs 26 graphs instead of 30.
The second is the eager part of the grouped dispatch, which reads the block sizes on the host
by design. Each of its breaks splits every function on the way to it, the layer and the
mixture among them, into graphs of their own; PyTorch's
`torch._dynamo.config.nested_graph_breaks`, off by default, halves that, to 14 graphs. The fixed dispatch,
which compiles into one graph, now computes only the pairs its experts keep when they form one
class of the grouped dispatch, in bfloat16: on a CPU, at the `small` size, its forward pass
took 10.4 ms instead of 15.3 and its training step 36.9 ms instead of 43.6, against the grouped
mixture's 10.4 and 35.8. On GPUs it does so only where PyTorch's grouped matrix
multiplications read nothing on the host, compute capability 9.x and 10.x; it is not measured
there. On others, such as the RTX 4070, A100 and RTX 3090, the blocks stay, 49 and 80 % slower
than plain PyTorch on the RTX 4070 without a capacity limit; a grouped kernel of NEUBAU's own,
in Triton, would serve them. A second CUDA run of the speed test, before these two changes, put
the grouped mixture's training step at 47.0 ms (54.9 at 0.2.0), 4 % slower than plain PyTorch, and
the population's at 46.4 ms (50.7). A third, after them, put it at 44.4 ms, 2 % faster than plain
PyTorch, with a forward pass of 16.6 ms (18.6 in the second run), 13 % faster, and the population's
training step at 43.9 ms, in 2 % less memory than the second run; the dense and fixed models were
unchanged. The speed test now also times compiled models (`--compile`). Its first such run on a
GPU, on the RTX 4070 with Inductor, put NEUBAU's compiled dense model within 1.4 % of compiled plain
PyTorch, the grouped mixture 20 % faster for a forward pass and 11 % for a training step than the
plain one compiled, and the fixed dispatch 42 % and 58 % slower.

- **17. The fixed dispatch on GPUs.** What the measurements above leave open: the fixed dispatch,
  the one that compiles into one graph, measured on a GPU of compute capability 9.x or 10.x, where
  it computes only the pairs its experts keep; and for the others a grouped kernel of NEUBAU's own,
  in Triton.

### Node histories

- **18. A data source's share of a node's gradient.** `record_training` keeps, with each saved node
  state, the tokens and steps of every combination of data sources and tasks that trained it. An
  experiment planned in neubau-lm routes each source's gradients to nodes of its own and removes a
  source by removing them; it also needs each source's share of a node's gradient in that history.

## Retired

Dropout stays supported as it is: the rates, the layers' dropout and the fallback from flex
attention for a layer with attention dropout in training, with their tests. New work does not
build on it. Large language models have mostly given it up in pretraining, and attention dropout
above all, since the fastest attention kernels take none.

- **Packed documents with attention dropout.** Scaled dot-product attention on nested tensors
  with a jagged layout runs a variable-length kernel with dropout, so causal layers with a
  document index could have kept attention dropout without a dense mask. Retired with the
  policy above: such a layer attends with scaled dot-product attention and a dense mask while it
  trains.
