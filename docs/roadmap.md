# Roadmap

Work planned for NEUBAU after 0.2.0. The roadmap says what is planned, not when. An item moves to
the [changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) once a release contains
it. While the version is below 1.0, planned work may change the API and the save format.

## Planned

### Quantisation beyond rounding to nearest

`quantize` rounds each weight to the nearest step of its scale, and leaves the attention of
decoder layers and attention nodes as it is.

- **Calibrated scales, or outlier features kept in higher precision.** A few features of GPT-2's
  final hidden states reach about 300, where the others stay below 2, and magnify the rounding of
  the output head: with the head in 4 bits the model keeps bfloat16's most likely token at only
  18 % of positions, and with it in 8 bits at 77.9 %, against 91.7 % with the head left as it
  is. In a test on a CPU, keeping the five outlier input features of the head unquantised brought
  a 4-bit head back to 78 %. Rounding hurts Qwen3's smaller models even with the head left as it
  is: with 4-bit layers in groups of 128, Qwen3 0.6B and 1.7B keep float32's most likely token at
  only 59 and 57 % of LAMBADA positions (8-bit layers: 94 and 95 %), and 4B keeps bfloat16's at
  77 %.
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
- **Quantised attention of decoder layers and attention nodes**, and of the tied heads of
  multi-token models, which keep their weights today.
- **Export of quantised networks**, so that a network quantised in NEUBAU runs elsewhere.

### Long-context attention

- **Block masks for padded prompts and training.** Flex attention's decoding kernel made cached
  steps faster than scaled dot-product attention by skipping the positions a sequence does not
  hold, more so in longer caches. Prompts, padded batches with `padding_side="any"` and training
  still attend through a dense boolean mask, which computes the masked blocks too.
- **A paged cache.** A `KVCache` reserves `max_len` positions for every sequence, however long it
  grows. Blocks handed out as sequences grow would let sequences of different lengths share the
  memory.

### Sliding windows

- **A cache that keeps only a sliding window's positions.** Layers with `sliding_window` attend
  within it, but a `KVCache` still holds every position, so the window saves no memory. A
  rolling buffer per windowed layer would hold `sliding_window` positions instead.
- **A GPU test of windowed decoding.** The block mask that lets flex attention's decoding
  kernel read only a window's blocks is tested on the CPU against a dense mask; compiled steps
  on a CUDA device have not run it.

### More open models

- **Phi-3 and Phi-4-mini.** They scale their rotary positions with LongRoPE, which the layers
  now compute, and fuse their query, key and value projections and their gate and up
  projections in NEUBAU's order, but under names of their own (`qkv_proj`, `gate_up_proj`).
  Phi-4-mini also turns only part of each head (`partial_rotary_factor`), which the layers do
  not.

### Growing models from trained ones

The node transformations change one node at a time. Built on them:

- recipes that widen and deepen a model step by step, with repairs by training in between;
- growing a larger model from smaller trained ones;
- turning a whole dense model into a mixture of experts, including an expert pool that several
  layers share: `split_expert` and `widen_feed_forward` applied to one layer of the MoE language
  model give that layer a mixture of its own, which ends the sharing;
- gated experts, so that the MoE family and `dense_to_moe` take the SwiGLU layers of Llama-style
  models, which they refuse today.

### Sharded networks and placed experts

- **Saving the expert placement**, or offering it as a run setting. A loaded network has its
  experts on one device, and moving a network moves placed experts too, so the placement must be
  made again by hand.
- **Checkpoints of a sharded network's optimiser state.** NEUBAU saves the weights of a sharded
  network inside `gathered_weights`, but each process holds only its shard of the optimiser's
  state, so `torch.save` of it is no checkpoint (`torch.distributed.checkpoint` is one way).
- **Tests of sharded networks under `torch.compile`, with key-value caches, and with NCCL on
  several GPUs**, which have run only with gloo on CPU processes so far.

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

### Persistence

**The weight digest cache** goes by a tensor's shape, dtype and version, so a node whose tensors
are replaced by others with the same version can report a stale digest; `gathered_weights`
clears it for sharded networks.

### Statistics of more node types

Mixtures count how they route their tokens. Attention and feed-forward layers could count
statistics of their own, such as the entropy of the attention weights or the norms of their
activations.

## Done since 0.2.0

These items are done and described under "Unreleased" in the changelog. They leave this list with
the next release.

- **Models on several devices:** experts of a mixture on devices of their own (`place_experts`,
  `spread_experts`), and weights sharded node by node with FSDP (`shard_network`).
- **Run settings in threads and in compiled wrappers:** networks that share nodes run in several
  threads at once with their own settings, and `torch.compile(network)` runs with its own.
- **Layer types of open models, and their weights:** grouped-query attention, head sizes of their
  own, QK-norm, rotary positions, RMS norms and SwiGLU as layer options; GPT-2's, Llama's and
  Qwen3's published weights; rotary positions scaled as in Llama 3.1, linearly, dynamically, with
  YaRN and with LongRoPE, and Qwen2's biases on the query, key and value projections alone, with
  Qwen2's weights; sliding-window attention, with Mistral's weights and Qwen's windowed layers.
- **Text generation:** `KVCache` and `generate`, with compiled steps and flex attention's decoding
  kernel on CUDA devices.
- **Speed:** the device check worked out once rather than on every call, and a speed test per
  release (`benchmarks/speed.py`).
- **Node transformations:** `neubau.transformations`.
- **Per-node statistics and history.**
- **Mixture-of-experts layers in one compiled graph:** `dispatch="fixed"`.
- **Files that older versions would misread:** a node that needs something NEUBAU 0.2.0 does not
  have is saved as `neubau.node.v3` with a list of what it requires, which 0.2.0 refuses and
  later versions check.
- **Weight-only quantisation** to 8 or 4 bits (`quantize`), which was not on this list, with
  Inductor's coordinate-descent tuning in compiled caches of 8-bit networks.
