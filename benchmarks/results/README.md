# Speed test results

`python -m benchmarks.speed run` writes one file here per run, named after the NEUBAU version and
the commit it measured, the device and the size, and `python -m benchmarks.speed compare OLD NEW`
compares two of them (see `benchmarks/speed.py`).

Two files name commits that are not in this repository's history:

- `0.2.0-879f5fa-cpu-small.json`, the first result, on one CPU thread;
- `0.2.0-3cf8485-cuda-medium-bfloat16.json`, the first on an RTX 4070.

They were measured on a branch that ended with the speed test's commits. Those commits were later
applied again here after more work, under new hashes, and that branch was not kept. The code they
measured is commit `9efd8d3` with the following commits on top, given with their hashes in this
history:

1. "Work out a network's device once, not on every call" (`8d7164f`);
2. "Add a speed test of the language models per release" (`27f6bb2`): the CPU result measured
   this commit;
3. "Record the speed test of the current code on a CPU" (`521a557`);
4. "Free the gradients before the speed test measures peak memory" (`b1ff6ac`): the RTX 4070
   result measured this commit.

Neither contains the three commits between `9efd8d3` and `8d7164f`: routing statistics of mixture
layers, training history with saved node states, and flex attention's decoding kernel in compiled
cached steps. The other files name commits in this history.

`0.3.0-fdc32d1-cuda-medium-bfloat16.json` and `0.3.0-fdc32d1-cpu-small.json` come from a rented
RTX 4090 and its CPU, an AMD Ryzen 9 9900X on one thread, on 21 December 2026. On the same machine
the speed test also ran at `edbd2d2`, the code of the newest earlier CUDA result, and a second time
at `fdc32d1`, since a number from one card compares only with numbers from the same card; the RTX
4070's results are not compared with these.

On the GPU every time lies within 2 % of `edbd2d2`'s, and the candidate's two runs within 1.3 % of
each other. On the CPU every time lies within 3.4 % of `edbd2d2`'s except the fixed dispatch's
forward pass (`moe_fixed`), which was 16.3 % slower relative to plain PyTorch: 39.0 ms against
33.5 ms. The candidate's second run measured 34.0 ms there, 12.8 % less than its first, so that
slowdown lies within the noise between two runs of the same code. In the check of `4579eb1` on
another rented RTX 4090 the first CPU run of this time was the slow one as well: 65.3 ms, against
47.4 ms in the second run and 46.8 ms at `edbd2d2`.

`0.3.0-d114e34-cuda-medium-bfloat16.json` and `0.3.0-d114e34-cpu-small.json` measure the release
candidate on another rented RTX 4090 and its CPU, an AMD EPYC 7642 on one thread, on 23 December
2026, again with `edbd2d2` and a second run of the candidate on the same machine.

On the CPU every time lies within 4 % of `edbd2d2`'s relative to plain PyTorch, except the fixed
dispatch's forward pass in the candidate's second run, 28 % slower than in its first: the noise of
the earlier checks again.

The GPU's times varied far more than on the earlier machines. Plain PyTorch's own training step took
11.8 to 14.9 ms for the dense model and 58 to 82 ms for the mixture across the three runs, where in
the check of `fdc32d1` every time lay within 2 %. Relative to plain PyTorch the candidate's dense
model and grouped mixture lie within 8 % of `edbd2d2`'s. The fixed dispatch's forward pass was 9 %
and 12 % slower, its training step 19 % and 3 %; without the plain models, its own times lie within
3 % of `edbd2d2`'s. The population model has no plain counterpart: its forward pass lies within 5 %
of `edbd2d2`'s, but its training step took 56.2 and 51.2 ms against 39.4 ms, 43 % and 30 % longer.
That was not seen elsewhere. On the same machine's CPU the population model's training step lies
within 0.4 % of `edbd2d2`'s, and in the check of `fdc32d1` it lay within 0.2 % on the GPU. On an
Apple M1 Pro's GPU (MPS), at the `medium` size and at a batch of one sequence of 16 positions, where
the host's work dominates a step, and on its CPU at that batch, `d114e34`'s training step lies
within 2 % of `edbd2d2`'s; those runs are not recorded here.

A rerun on another rented RTX 4090, with an AMD EPYC 7C13 host, timed the dense model, the grouped
mixture and the population model again on the same day: four runs at each commit, in the order ABBA
ABBA with `d114e34` as A and `edbd2d2` as B. The population model's training step took 31.6 to 33.6
ms at `d114e34`, 32.8 ms on average, and 32.7 to 34.5 ms at `edbd2d2`, 33.7 ms on average. Its
forward pass took 15.5 and 15.3 ms on average. The profiler counted the same calls per step at both
commits, the ones that wait for the GPU included, and the same GPU time, 28.5 ms. The slower
training steps of the check above came from its host, not from the code. The rerun's runs are not
recorded here.

## Flex attention under block masks

`python -m benchmarks.attention run` measures, on a CUDA device, flex attention under block masks
(`attention_kernel="flex"`) against scaled dot-product attention with dense masks, in language
models of GPT-2 small's shape in bfloat16 autocast: batches padded on the left and sliding windows
of 256, 128 and 64 positions (roadmap item 10) and rows that pack several documents, also against
the same documents one per row, padded to the longest (item 11), each at 1,024, 2,048 and 4,096
positions. For each it records how far flex attention's gradients lie from those of scaled
dot-product attention, the real tokens per second of a forward pass and of a training step, and
the peak memory of a training step (see `benchmarks/attention.py`). It writes one file here per
run, named as the speed test's files are with `attention-` before the name, and after it the cases
of a run that measures some of them only:

    python -m benchmarks.attention run --cases padding,windows
    python -m benchmarks.attention run --cases documents
    python -m benchmarks.attention run --device cpu --size tiny

The last checks on a CPU that the script runs. There flex attention computes every score and no
gradients, so its numbers say nothing about the kernel's speed. No result is recorded here yet.

## Attention under block masks

`python -m benchmarks.attention run` writes the files whose names start with `attention-` (see
`benchmarks/attention.py`). The two of `562e656` come from a rented RTX 4090 beside an AMD Ryzen 9
9950X, with PyTorch 2.13.0 and CUDA 13.0, on 24 December 2026: models of GPT-2 small's shape in
bfloat16, batches of 4,096 positions as 4, 2 and 1 rows, 10 rounds per run. No run failed and no
layer fell back to scaled dot-product attention.

Training steps in real tokens per second, with scaled dot-product attention and a dense mask
(`sdpa`), the same compiled, and flex attention under a block mask, which is always compiled:

| Case | Positions per row | `sdpa` | `sdpa`, compiled | flex | flex over compiled `sdpa` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left padding, a quarter of each row | 1,024 | 46,949 | 63,457 | 72,120 | 1.14x |
| | 2,048 | 35,718 | 55,028 | 69,259 | 1.26x |
| | 4,096 | 24,510 | 43,798 | 64,490 | 1.47x |
| Sliding window of 256 positions | 1,024 | 83,403 | 86,857 | 96,618 | 1.11x |
| | 2,048 | 72,685 | 75,863 | 96,377 | 1.27x |
| | 4,096 | 53,573 | 60,278 | 96,010 | 1.59x |
| Packed documents of 16 to 512 tokens | 1,024 | 81,671 | 86,771 | 95,421 | 1.10x |
| | 2,048 | 71,252 | 75,459 | 95,252 | 1.26x |
| | 4,096 | 56,542 | 59,424 | 94,879 | 1.60x |

- **Flex attention was the fastest run of every case,** and its lead grows with the rows' length:
  a dense mask is as large as the row squared, while the block mask leaves out what no query sees.
  Its speed hardly depends on the row's length, 94,900 to 97,800 tokens per second without padding.
- **Windows of 128 and 64 positions run as fast as windows of 256** under both kernels (97,800 and
  97,800 tokens per second against 96,600 at 1,024 positions with flex attention): a block is 128
  positions, and the attention is a small part of a step by then.
- **Forward passes gain more:** 9.6 ms against 23.8 ms compiled with left padding at 1,024
  positions and 11.1 ms against 22.8 ms at 4,096; 9.7 ms against 15.9 ms within windows at 4,096.
- **Memory is no higher with flex attention:** 3.8 GiB in every case, where a dense mask for left
  padding takes 5.0, 6.2 and 8.3 GiB uncompiled and 4.0 to 4.2 GiB compiled.
- **The gradients agree as far as bfloat16 lets two runs agree.** The largest relative difference
  of a parameter's gradient from uncompiled `sdpa`'s is 0.62 % to 0.66 % with flex attention and
  0.62 % to 0.65 % with compiled `sdpa`, in every case, packed documents included; the logits lie
  0.45 % to 0.49 % apart under both.
- **Packing nearly doubles the real tokens per second.** The same documents one per row, padded to
  the longest, hold 53 to 54 % real tokens and train at 50,500, 52,000 and 52,000 tokens per second
  compiled (48,700 to 50,100 uncompiled). Packed rows with flex attention are 1.89, 1.83 and 1.83
  times as fast, packed rows with a dense mask 1.72, 1.45 and 1.14 times.
- **Compiling takes longer with flex attention:** 21 to 25 s for the first calls against 6 to 15 s.

An RTX 4070 gave the opposite order earlier, at 1,024 positions: 22,200 tokens per second with flex
attention against 38,300 with left padding, and 33,900 against 39,000 within windows of 256. That
was measured before this script existed, and it is not known whether the card, the PyTorch version
or the measurement makes the difference; the script has not run on that card.
