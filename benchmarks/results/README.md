# Benchmark results

The files of the speed test, of the attention kernels, of the prompts' call and of a step's draw,
with the commits
and machines they come from. What the newest of them show is in the
[speed report](../../docs/architecture/reports/speed.md).

## Speed test

`python -m benchmarks.speed run` writes one file here per run, named after the neubau version and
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

## Attention kernels

`python -m benchmarks.attention run` writes the files whose names start with `attention-`, with the
measured cases at the end of the name where a run measures only some of them (see
`benchmarks/attention.py`). The two of `562e656` come from a rented RTX 4090 beside an AMD Ryzen 9
9950X, with PyTorch 2.13.0 and CUDA 13.0, on 24 December 2026: 10 rounds per run, in which no run
failed and no layer fell back to scaled dot-product attention.

The two of `f625275` come from an RTX 4070 with 12 GB beside an AMD Ryzen 9 7900X under WSL2, with
PyTorch 2.13.0 and CUDA 13.0, on 31 December 2026: the cases `documents` and `continuations`, which
had not been measured on a GPU before, with 10 rounds per run. The process was limited to the
11,092 MiB that were free on the card, so that a run too large for it would have failed and not
gone on into the host's memory. No run failed, no layer fell back to scaled dot-product attention,
and the highest peak of a training step was 4,310 MiB.

`--device cpu --size tiny` only checks that the script runs, and its numbers say nothing about the
kernels.

## Prompts

`python -m benchmarks.prompts run` writes the files whose names start with `prompts-` (see
`benchmarks/prompts.py`): the call in which a key-value cache reads a batch of prompts, with the
logits of every position and with those after each prompt's last token alone.

`prompts-0.3.0-16714b1-cpu-small.json` comes from one thread of an Intel Xeon at 2.1 GHz in a cloud
container, with PyTorch 2.13.0, on 1 January 2027: 32 prompts of 64 to 128 tokens and a model 384
wide with six layers and GPT-2's vocabulary, in float32. The call took 911 ms instead of 2,109 ms
and allocated 66 MiB instead of 791 MiB at its peak, with the same logits.

`prompts-0.3.0-2c85761-cuda-small-bfloat16.json` and `prompts-0.3.0-2c85761-cuda-gpt2-bfloat16.json`
come from an RTX 4070 under WSL2, with PyTorch 2.13.0, on 1 January 2027: the same 32 prompts, in
bfloat16. In the model 384 wide with six layers the call took 4.3 ms instead of 7.8 ms and
allocated 33 MiB instead of 396 MiB at its peak; in GPT-2's shape, 768 wide with twelve layers, it
took 18.1 ms instead of 25.1 ms and allocated 66 MiB instead of 399 MiB. The logits are the same.

## Sampling

`python -m benchmarks.sampling run` writes the files whose names start with `sampling-` (see
`benchmarks/sampling.py`): the draw of every row's next token from one batch of logits, with a
generator per prompt as neubau drew up to 0.3.0 (the logits on the generators' device, and
`torch.multinomial` for each row alone), with a generator per prompt as it draws now (one number
from each generator, and all rows' tokens in one call on the logits' device), and with one
generator for all rows.

`sampling-0.3.0-c689de0-cpu-gpt2.json` comes from one thread of an Intel Xeon at 2.1 GHz in a cloud
container, with PyTorch 2.13.0, on 1 January 2027: 32 rows over GPT-2's vocabulary of 50,257 tokens
at a temperature of 1, in float32. A step's draw took 11.7 ms in one call where it took 39.3 ms row
by row, and 38.7 ms with one generator for all rows.

`sampling-0.3.0-9cca51d-cuda-gpt2-bfloat16.json` and
`sampling-0.3.0-9cca51d-cuda-gpt2-bfloat16-top-p.json` come from an RTX 4070 under WSL2, with
PyTorch 2.13.0, on 1 January 2027: the same 32 rows with the logits on the GPU, in bfloat16. A
step's draw took 0.60 ms in one call where it took 31.7 ms row by row, with the logits moved to
the host, and 0.28 ms with one generator for all rows. With `--top-p 0.95` it took 1.20 ms where
it took 110.3 ms, and 0.86 ms with one generator.
