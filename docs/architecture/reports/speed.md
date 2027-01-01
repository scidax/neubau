# Speed
What neubau's graph costs next to plain PyTorch, which attention kernel is the fastest, and how fast it generates. What
makes your own networks faster is in [optimisation and speed](../../guides/advanced/performance.md).

- [Setup](#setup)
- [Next to plain PyTorch](#next-to-plain-pytorch)
- [Attention kernels](#attention-kernels)
- [Packed documents](#packed-documents)
- [Shared prompts](#shared-prompts)
- [Generation](#generation)
- [Measure it yourself](#measure-it-yourself)

## Setup
| Measurement | Hardware | Software | Date |
|---|---|---|---|
| Next to plain PyTorch, GPU | Rented NVIDIA RTX 4090, AMD Ryzen 9 9900X | Python 3.14.10, PyTorch 2.13.0, CUDA 13.0, neubau `fdc32d1` | 21 December 2026 |
| Next to plain PyTorch, CPU | One thread of the same Ryzen 9 9900X | The same | 21 December 2026 |
| Attention kernels, packed documents | Rented NVIDIA RTX 4090, AMD Ryzen 9 9950X | Python 3.14.10, PyTorch 2.13.0, CUDA 13.0, neubau `562e656` | 24 December 2026 |
| Packed documents and shared prompts on an RTX 4070 | NVIDIA RTX 4070 with 12 GB, AMD Ryzen 9 7900X, under WSL2 | Python 3.14.10, PyTorch 2.13.0, CUDA 13.0, neubau `f625275` | 31 December 2026 |
| Generation | NVIDIA RTX 4070 | neubau before 0.3.0 | 17 and 18 December 2026 |

The files with all values, and what the runs before them gave, are in
[`benchmarks/results/`](../../../benchmarks/results/README.md).

## Next to plain PyTorch
**A dense language model runs as fast in neubau as the same model written by hand in PyTorch.** The graph is walked in
Python, but each node does so much work that this doesn't show.

The models have GPT-2's layout. Each has a counterpart in plain PyTorch with the same weights, whose logits agree. Times
are medians in milliseconds, for a forward pass without gradients and for a training step (forward pass, loss and
backward pass), not compiled:

**On the RTX 4090**, in bfloat16, 6 layers with `d_model=512`, 8 sequences of 512 tokens, 8 experts:

| Model | Forward | Plain PyTorch | Ratio | Training step | Plain PyTorch | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1.72 | 1.70 | 1.01 | 7.27 | 7.27 | 1.00 |
| Mixture of experts, `dispatch="grouped"` | 6.44 | 5.66 | 1.14 | 18.11 | 17.76 | 1.02 |
| Mixture of experts, `dispatch="fixed"` | 13.52 | 5.64 | 2.40 | 37.31 | 18.04 | 2.07 |
| Population | 8.40 | | | 19.90 | | |

**On one CPU thread**, in float32, 4 layers with `d_model=128`, 4 sequences of 128 tokens, 4 experts:

| Model | Forward | Plain PyTorch | Ratio | Training step | Plain PyTorch | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 12.90 | 12.79 | 1.01 | 44.67 | 44.27 | 1.01 |
| Mixture of experts, `dispatch="grouped"` | 20.84 | 20.10 | 1.04 | 68.67 | 67.09 | 1.02 |
| Mixture of experts, `dispatch="fixed"` | 39.04 | 20.34 | 1.92 | 113.25 | 66.64 | 1.70 |
| Population | 21.55 | | | 66.45 | | |

- **Memory** of a training step is the same for the dense model (777 MB on the GPU). The grouped mixture takes 17 % more
  than the plain one (1,315 against 1,123 MB), the fixed one 2.6 times as much (2,902 MB)
- **`dispatch="fixed"` is slow here** because it computes filler rows, so that its shapes never change. It's for networks
  that are compiled whole, where the grouped dispatch breaks the graph
- **How far to trust it:** on the GPU two runs of the same code lay within 1.3 % of each other. On the CPU the forward
  pass of the fixed dispatch varied by 13 % between runs, the others by less than 4 %
- The release candidate of 0.3.0 was checked again on another machine, whose host was noisy: the dense model and the
  grouped mixture lay within 8 % of the earlier code there, relative to plain PyTorch

## Attention kernels
**Flex attention was the fastest kernel in every case on an RTX 4090, and its lead grows with the length of the rows.** It
stays an option, since an RTX 4070 gave the opposite order (see below).

Training steps of a model of GPT-2 small's shape in bfloat16, in real tokens per second. A step has 4,096 positions, as 4,
2 or 1 rows. `sdpa` is PyTorch's `scaled_dot_product_attention` with a dense mask, `flex` is
`attention_kernel="flex"`, which only runs compiled:

| Case | Positions per row | `sdpa` | `sdpa`, compiled | `flex` | `flex` / compiled `sdpa` |
|---|---:|---:|---:|---:|---:|
| Left padding, a quarter of each row | 1,024 | 46,949 | 63,457 | 72,120 | 1.14 |
| | 2,048 | 35,718 | 55,028 | 69,259 | 1.26 |
| | 4,096 | 24,510 | 43,798 | 64,490 | 1.47 |
| Sliding window of 256 positions | 1,024 | 83,403 | 86,857 | 96,618 | 1.11 |
| | 2,048 | 72,685 | 75,863 | 96,377 | 1.27 |
| | 4,096 | 53,573 | 60,278 | 96,010 | 1.59 |
| Packed documents of 16 to 512 tokens | 1,024 | 81,671 | 86,771 | 95,421 | 1.10 |
| | 2,048 | 71,252 | 75,459 | 95,252 | 1.26 |
| | 4,096 | 56,542 | 59,424 | 94,879 | 1.60 |

- **Forward passes gain more:** 9.6 instead of 23.8 ms with left padding at 1,024 positions, and 9.7 instead of 15.9 ms
  within windows at 4,096, both against compiled `sdpa`
- **Memory is no higher:** 3.8 GiB in every case. A dense mask for left padding takes 5.0, 6.2 and 8.3 GiB uncompiled and
  4.0 to 4.2 GiB compiled
- **The gradients agree as far as bfloat16 allows.** The largest relative difference of a parameter's gradient from
  uncompiled `sdpa` is 0.62 to 0.66 % with flex attention and 0.62 to 0.65 % with compiled `sdpa`
- **Shorter windows don't help:** windows of 128 and 64 positions run about as fast as those of 256, as the kernel reads
  blocks of 128 positions
- **Compiling takes longer:** 21 to 25 s for the first calls, against 6 to 15 s
- **On an RTX 4070** flex attention was the slower kernel at 1,024 positions: 22,200 against 38,300 tokens per second with
  left padding, 33,900 against 39,000 within windows of 256. That was measured before this script existed, and it isn't
  known whether the card, the version of PyTorch or the measurement makes the difference. With this script the card has
  run packed documents and shared prompts only, and flex attention was the faster kernel in both (see the next two
  sections)

## Packed documents
**Rows that pack several documents train at 1.8 to 1.9 times the real tokens per second** of the same documents one per
row, padded to the longest. Padded rows held 53 to 54 % real tokens here, and nothing is computed for the others in packed
ones:

| Positions per row | Padded, compiled | Packed, compiled `sdpa` | Packed, `flex` | `flex` / padded |
|---:|---:|---:|---:|---:|
| 1,024 | 50,504 | 86,771 | 95,421 | 1.89 |
| 2,048 | 52,007 | 75,459 | 95,252 | 1.83 |
| 4,096 | 51,982 | 59,424 | 94,879 | 1.83 |

An RTX 4070 gave the same ratio, 1.80 to 1.88, and has also run the variable-length kernel,
`attention_kernel="varlen"`, which takes where each document starts and needs no compiling:

| Positions per row | Padded, compiled | Packed, `sdpa` | Packed, compiled `sdpa` | Packed, `varlen` | Packed, compiled `varlen` | Packed, `flex` | `flex` / padded |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 21,902 | 33,924 | 36,953 | 38,538 | 41,698 | 41,280 | 1.88 |
| 2,048 | 22,784 | 29,192 | 31,623 | 38,538 | 41,655 | 41,066 | 1.80 |
| 4,096 | 22,789 | 22,604 | 24,352 | 38,457 | 41,610 | 41,292 | 1.81 |

- **Without compiling, the variable-length kernel is 1.14 to 1.70 times as fast as the dense mask**, and 1.04 to 1.58
  times as fast as the compiled dense mask
- **Compiled, it is level with flex attention:** 41,610 to 41,698 against 41,066 to 41,292 tokens per second
- **Both keep their speed as the rows grow.** The compiled dense mask loses a third from 1,024 to 4,096 positions
- **Memory is no higher:** 3,917 to 3,922 MiB with either kernel, against 4,020 to 4,305 MiB with the dense mask
- **The gradients agree as far as bfloat16 allows:** the largest relative difference of a parameter's gradient from
  uncompiled `sdpa` is 0.66 to 0.71 % with every kernel
- **Compiling takes 17 to 19 s** with the variable-length kernel, 35 to 36 s with flex attention and 15 to 22 s with
  the dense mask

## Shared prompts
**A row that holds a prompt once before its replies trained at 1.7 to 2.2 times the reply tokens per second for pairs,
and at 2.7 to 3.9 times for groups of 8**, against one row per reply with its prompt. Measured on an RTX 4070 with
prompts of 32 to 256 tokens and replies of 16 to 96; only the replies' tokens count, in the loss and in the numbers.
A row of its own holds a prompt and one reply and is padded to the longest, 281 to 283 positions:

| Replies per prompt | Positions per row | One row per reply, compiled | Shared, compiled `sdpa` | Shared, `flex` | `flex` / one row per reply |
|---:|---:|---:|---:|---:|---:|
| 2 | 1,024 | 8,840 | 13,600 | 15,304 | 1.73 |
| | 2,048 | 8,531 | 13,332 | 17,327 | 2.03 |
| | 4,096 | 8,612 | 10,882 | 18,527 | 2.15 |
| 8 | 1,024 | 9,028 | 21,502 | 24,202 | 2.68 |
| | 2,048 | 8,569 | 21,196 | 27,373 | 3.19 |
| | 4,096 | 8,218 | 18,870 | 31,628 | 3.85 |

- **The dense mask gains as well:** 1.26 to 1.56 times for pairs and 2.30 to 2.47 times for groups of 8
- **The gain follows the lengths.** A prompt here is 2.6 times as long as a reply on average. For DPO with flex
  attention, [Wang and Hegde (2024)](https://arxiv.org/abs/2410.20305) report 1.1 to 1.5 times the throughput
- **Memory:** 3,917 to 3,922 MiB with flex attention, 4,014 to 4,310 MiB with the dense mask and 3,770 to 3,802 MiB
  with one row per reply
- **The gradients agree as far as bfloat16 allows:** 0.65 to 0.68 % from uncompiled `sdpa`
- **The variable-length kernel can't share a prompt**, so it has no numbers here

## Generation
Tokens per second of GPT-2 (124M parameters) in bfloat16 on an RTX 4070, with compiled steps as CUDA graphs. Prompts of
64 tokens were extended by 128:

| Sequences | Positions in the cache | Flex attention, the default | `decode_attention="sdpa"` |
|---:|---:|---:|---:|
| 1 | 192 | 1,079 | 1,024 |
| 1 | 384 | 1,115 | 914 |
| 16 | 192 | 11,083 | 10,192 |
| 16 | 384 | 10,815 | 8,192 |

What else was measured on this card:

| What | Result |
|---|---|
| Compiled prompts of 64 tokens | 1.9 instead of 6.9 ms per prompt, after a first one that waits for the compilation |
| Paged cache | 3 to 5 % slower for one sequence, 24 to 28 % for sixteen, as each step gathers the blocks |
| Rolling buffers, windows of 256 positions | 6,470 instead of 5,740 tokens per second for eight sequences, 3 % slower for one |
| 8-bit weights, one sequence | GPT-2 with its head: 1,628 instead of 1,115 tokens per second. Qwen3 4B: 72.7 instead of 54.4 |
| 8-bit weights, sixteen sequences | GPT-2 without its head: 10,793 instead of 11,394 tokens per second |
| 4-bit weights, one sequence | GPT-2 with its head in 8 bits: 2,005 instead of 1,115 tokens per second. Qwen3 4B: 139 instead of 54.4 |
| 4-bit weights, sixteen sequences | GPT-2 without its head: 11,982 instead of 11,394 tokens per second |

**A prompt's logits** are computed after its last token only, not at every position. On one CPU thread, 32 prompts of
up to 128 tokens took 911 instead of 2,109 ms in a model 384 wide with six layers and GPT-2's vocabulary, and the call
allocated 66 instead of 791 MiB at its peak. On an RTX 4070 in bfloat16 the same call took 4.3 instead of 7.8 ms and
allocated 33 instead of 396 MiB, and in GPT-2's shape 18.1 instead of 25.1 ms and 66 instead of 399 MiB.

**A generator per prompt** draws all rows' tokens in one call on the logits' device, from one number of each
generator. On one CPU thread, 32 rows over GPT-2's vocabulary drew in 11.7 instead of 39.3 ms, which `torch.multinomial`
took row by row; one generator for all rows took 38.7 ms. On an RTX 4070 in bfloat16, where the logits of every step
moved to the host before, the 32 rows drew in 0.60 instead of 31.7 ms, and with a `top_p` of 0.95 in 1.20 instead of
110.3 ms; one generator for all rows took 0.28 and 0.86 ms.

**Continuous batching** costs no time where all sequences would fit into one batch, and gains none there: 100 updates of
neubau-lm's reinforcement learning, with 128 episodes each, took 290.9 and 290.0 s in 32 and 64 rows and 292.1 s all at
once, on an RTX 4090. It pays off where they don't fit. On a CPU, 64 prompts with replies of 1 to 32 tokens in 8 rows
needed 111 instead of 248 steps.

## Measure it yourself
The scripts are in the repo and not in the package. From its root:
```bash
python -m benchmarks.speed run
```
```bash
python -m benchmarks.speed run --device cuda --size medium --dtype bfloat16
```
```bash
python -m benchmarks.attention run
```
```bash
python -m benchmarks.prompts run
```
```bash
python -m benchmarks.sampling run
```
The first two compare neubau with plain PyTorch in about a minute, `--compile` adds compiled models and takes minutes per
model. The third needs a CUDA device and took 14 minutes; `--cases documents` and `--cases continuations` took 7 and 9 minutes
on an RTX 4070. The fourth measures the call that reads a batch of prompts,
with the logits of every position and with those after the last token alone, in about a minute; `--device cuda
--dtype bfloat16 --size gpt2` runs it for GPT-2 on a GPU. The fifth times a step's draw with a generator per prompt in
seconds; `--device cuda --dtype bfloat16` puts the logits on a GPU. Each writes a file to `benchmarks/results/`, and
`python -m benchmarks.speed compare OLD NEW` compares two of the speed test's.

Only compare numbers of the same machine. Across machines, the ratio to plain PyTorch says more than the time.
