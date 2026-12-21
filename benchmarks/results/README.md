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
