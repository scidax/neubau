# Roadmap

Work planned for NEUBAU after 0.2.0. The roadmap says what is planned, not when. An item moves to
the [changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) once a release contains
it. While the version is below 1.0, planned work may change the API and the save format.

## Planned

### Quantisation beyond rounding to nearest

`quantize` rounds each weight to the nearest step of its scale.

- **Measurements of outlier features and fitted scales.** `quantize` keeps the input features with
  the largest values in calibration inputs unquantised (`outlier_features`) and fits each scale's
  range to them (`fit_scales`), which no GPT-2 or Qwen3 evaluation has measured yet. Each layer's
  fit is local: on a small model with random weights it lowered the error of the feed-forward
  layers' outputs, and that of the logits fell by 5 % with 4-bit layers but rose by 2 % with 8-bit
  ones. A few features of GPT-2's final hidden states reach about 300, where the others stay below
  2, and magnify the rounding of the output head: with the head in 4 bits the model keeps bfloat16's
  most likely token at only 18 % of positions, and with it in 8 bits at 77.9 %, against 91.7 % with
  the head left as it is. In a test on a CPU, keeping the five outlier input features of the head
  unquantised brought a 4-bit head back to 78 %. Rounding hurts Qwen3's smaller models even with the
  head left as it is: with 4-bit layers in groups of 128, Qwen3 0.6B and 1.7B keep float32's most
  likely token at only 59 and 57 % of LAMBADA positions (8-bit layers: 94 and 95 %), and 4B keeps
  bfloat16's at 77 %.
- **Fast 8-bit generation of several sequences.** 8-bit layers multiply with their dequantised
  weight unless Inductor's coordinate-descent tuning fuses one row's product: for several rows
  always, and for one row compiled without the tuning. Each step then reads the 8-bit weight and
  writes and reads a bfloat16 copy, about 5 bytes per weight against bfloat16's 2. In GPT-2 small,
  where launching kernels takes most of a step, this hardly shows; Qwen3 4B on an RTX 4070 generated
  at half its bfloat16 speed (26.8 against 53.9 tokens per second for one sequence without the
  tuning, 389 against 763 for sixteen). With the tuning one sequence runs faster than in bfloat16:
  72.7 against 54.4 tokens per second for Qwen3 4B, and 407 against 292 for 0.6B, and
  `KVCache.compile` now turns the tuning on for networks with 8-bit layers. For several rows, a
  kernel that reads the 8-bit weight, such as Inductor's matrix multiplication template with the
  cast fused into it, would fix this. Compiled with `mode="max-autotune"` and prologue fusion,
  sixteen sequences still ran at 388 tokens per second: Inductor uses its matrix multiplication
  templates only on GPUs with at least 68 streaming multiprocessors, and the RTX 4070 has 46. The
  fused kernel needs a larger GPU or its own kernel.
- **Export to other runtimes' formats.** `export_network` gives a `torch.export` program, which runs
  where PyTorch runs, for inputs of one shape or of any batch size and length, without a key-value
  cache. Formats such as GGUF for llama.cpp and the quantised checkpoints vLLM loads, programs that
  keep a key-value cache, and exports on a CUDA device are not there.

### Long-context attention

- **A GPU test of block masks for padded prompts and training.** With
  `attention_kernel="flex"`, prompts, batches with `padding_side="any"` and sliding windows
  attend with flex attention under a block mask that skips the blocks no query sees. Its
  outputs match scaled dot-product attention's on the CPU; its speed on a GPU, and its
  gradients, which flex attention computes only on GPUs, have not been measured, so it stays
  opt-in.
- **A paged decoding kernel.** A paged cache (`KVCache(..., block_size=...)`) gathers each
  layer's blocks into the layout of an unpaged buffer in every step, a copy of all `max_len`
  positions of every sequence. Flex attention could read the pools through the block table
  instead, with a block mask translated into the pools' blocks, which needs blocks of 128
  positions; whether that pays, and what paging costs on a GPU, has not been measured.

### Sliding windows

- **A GPU test of windowed decoding.** The block mask that lets flex attention's decoding
  kernel read only a window's blocks is tested on the CPU against a dense mask, and a cache's
  rolling buffers (`rolling_windows=True`) only on the CPU; compiled steps on a CUDA device
  have run neither.

### Growing models from trained ones

The recipes of `neubau.growing` widen feed-forward layers, attention and the residual stream,
deepen stacks and merge branches into experts. Not there yet: a measurement of how a model grown
step by step trains against one of its final size trained from the start, of how far a repair
brings merged branches, and of how a widened residual stream learns.

### Sharded networks

- **Tests of sharded networks with NCCL on several GPUs, and compiled by Inductor**, which
  have run only with gloo on CPU processes, compiled with the `aot_eager` backend, so far.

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
in Triton, would serve them. The speed test now also times compiled models (`--compile`), which take
minutes each on a CPU; no GPU has run it yet. A second CUDA run of the speed test, before these two
changes, put the grouped mixture's training step at 47.0 ms (54.9 at 0.2.0), 4 % slower than plain
PyTorch, and the population's at 46.4 ms (50.7). A third, after them, put it at 44.4 ms, 2 % faster
than plain PyTorch, with a forward pass of 16.6 ms (18.6 in the second run), 13 % faster, and the
population's training step at 43.9 ms, in 2 % less memory than the second run; the dense and fixed
models were unchanged.

## Done since 0.2.0

These items are done and described under "Unreleased" in the changelog. They leave this list with
the next release.

- **Models on several devices:** experts of a mixture on devices of their own (`place_experts`,
  `spread_experts`), which stay there when the network moves and which networks save, and
  weights sharded node by node with FSDP (`shard_network`), with checkpoints of their optimiser
  state (`save_optimizer_state`), and key-value caches and compiling that work on them.
- **Run settings in threads and in compiled wrappers:** networks that share nodes run in several
  threads at once with their own settings, and `torch.compile(network)` runs with its own.
- **Layer types of open models, and their weights:** grouped-query attention, head sizes of their
  own, QK-norm, rotary positions, RMS norms and SwiGLU as layer options; GPT-2's, Llama's and
  Qwen3's published weights; rotary positions scaled as in Llama 3.1, linearly, dynamically, with
  YaRN and with LongRoPE, and Qwen2's biases on the query, key and value projections alone, with
  Qwen2's weights; sliding-window attention, with Mistral's weights and Qwen's windowed layers;
  rotary positions on part of each head, with Phi-3's and Phi-4-mini's weights.
- **Text generation:** `KVCache` and `generate`, with compiled steps and flex attention's decoding
  kernel on CUDA devices, rolling buffers that keep only a sliding window's positions, and paged
  caches whose sequences share blocks of memory.
- **Speed:** the device check worked out once rather than on every call, and a speed test per
  release (`benchmarks/speed.py`).
- **Node transformations:** `neubau.transformations`, with expert pools that several layers
  share: `dense_to_shared_moe` builds one from dense layers, and `replace_ffn_node` keeps one
  shared when it is transformed.
- **Gated experts:** SwiGLU experts in the MoE family and from `dense_to_moe`, and experts without
  biases.
- **Per-node statistics and history:** the routing of mixtures; the attention entropy, updates
  and active hidden units of encoder and decoder layers; and the statistics of attention nodes
  and feed-forward blocks.
- **Mixture-of-experts layers in one compiled graph:** `dispatch="fixed"`.
- **Block masks for padded prompts and training:** flex attention for calls of several tokens
  (`attention_kernel="flex"`).
- **Growing recipes:** `widen_network`, for more hidden units or attention heads
  (`add_attention_heads`), `widen_residual`, for a wider residual stream (`d_model`),
  `deepen_network` and `grow`, with repairs in between, and `merge_networks`, larger models from
  trained branches.
- **Files that older versions would misread:** a node that needs something NEUBAU 0.2.0 does not
  have is saved as `neubau.node.v3` with a list of what it requires, which 0.2.0 refuses and
  later versions check.
- **Digests of replaced weights:** the cache of weight digests goes by each weight's storage as
  well as its version, so a weight replaced by another tensor changes the node's state ID.
- **Weight-only quantisation** to 8 or 4 bits (`quantize`), which was not on this list, with
  Inductor's coordinate-descent tuning in compiled caches of 8-bit networks, of the attention of
  every layer and attention node and, with `tied_heads=True`, of tied output and multi-token heads,
  with outlier features kept unquantised (`outlier_features`), scales fitted to calibration inputs
  (`fit_scales`), and export with `torch.export` (`export_network`), for inputs of one shape or of
  any batch size and length.
