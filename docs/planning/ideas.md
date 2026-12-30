# Ideas
Topics that are worth a look but have no place in the order of the [roadmap](roadmap.md) yet. They keep the numbers they
had there.

- **7. Fast 8-bit generation of several sequences.** 8-bit layers multiply with their dequantised weight unless
  Inductor's coordinate-descent tuning fuses one row's product: for several rows always, and for one row compiled
  without the tuning. Each step then reads the 8-bit weight and writes and reads a bfloat16 copy, about 5 bytes per
  weight against bfloat16's 2. In GPT-2 small, where launching kernels takes most of a step, this hardly shows; Qwen3 4B
  on an RTX 4070 generated at half its bfloat16 speed (26.8 against 53.9 tokens per second for one sequence without the
  tuning, 389 against 763 for sixteen). With the tuning one sequence runs faster than in bfloat16: 72.7 tokens per
  second for Qwen3 4B, against 54.4 in bfloat16 in that run, and 407 against 292 for 0.6B, and `KVCache.compile` now
  turns the tuning on for networks with 8-bit layers. For several rows, a kernel that reads the 8-bit weight, such as
  Inductor's matrix multiplication template with the cast fused into it, would fix this. Compiled with
  `mode="max-autotune"` and prologue fusion, sixteen sequences still ran at 388 tokens per second: Inductor uses its
  matrix multiplication templates only on GPUs with at least 68 streaming multiprocessors, and the RTX 4070 has 46. The
  fused kernel needs a larger GPU or its own kernel.
- **9. Export to other runtimes' formats.** `export_network` gives a `torch.export` program, which runs where PyTorch
  runs, for inputs of one shape or of any batch size and length (PyTorch 2.13 or newer for any length), on the CPU or a
  CUDA device, without a key-value cache. Formats such as GGUF for llama.cpp and the quantised checkpoints vLLM loads,
  and programs that keep a key-value cache, are not there.
- **18. A data source's share of a node's gradient.** `record_training` keeps, with each saved node state, the tokens
  and steps of every combination of data sources and tasks that trained it. An experiment planned in neubau-lm routes
  each source's gradients to nodes of its own and removes a source by removing them; it also needs each source's share
  of a node's gradient in that history.
