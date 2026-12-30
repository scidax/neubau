# Several devices
Whether a network with sharded weights, or with experts on devices of their own, computes, trains and saves as it does on
one device, and where that was tested. How to use both is in
[several devices](../../guides/advanced/several_devices.md).

## Setup
| Machine | Hardware | Software | Date |
|---|---|---|---|
| Two GPUs | Two rented NVIDIA RTX 4090 | PyTorch 2.13.0, CUDA 13.0, NCCL, networks compiled by Inductor | 24 December 2026 |
| CPU | Two processes on a GitHub runner and on an Apple M1 Pro | PyTorch 2.10.0 and 2.13.0, gloo, compiled with the backend `aot_eager` | 26 and 30 December 2026 |

## Sharded weights
**Two processes with a sharded network give the results of one process with the whole network.** All 44 tests of
`tests/unit/test_sharding.py` passed on the two GPUs, 18 of them with NCCL between the cards. The other two are for older
versions of PyTorch and were skipped.

| Compared with one process | Result |
|---|---|
| The training of dense models, mixtures and models whose layers share attention | The same up to rounding |
| Compiled and uncompiled training | The same up to rounding |
| Generation with a key-value cache | The same tokens |
| Saved files | Those of an unsharded network, and they load into both |
| The state of an optimiser | Training goes on, with as many processes or with one |
| The weights of a node | Full only while the node runs |

Mixtures of experts need PyTorch 2.13 or newer to be sharded. With PyTorch 2.10 `shard_network` refuses them.

## Experts on devices of their own
**Placed experts give the outputs and gradients of experts on one device.** `tests/unit/test_expert_devices.py` compares
all three dispatches, compiled and not. In float32 the results agree to 1e-4, under bfloat16 autocast to 5 %, as a CPU and
a GPU round differently there. So far the experts were on a GPU and the CPU of one machine, not on two GPUs.

## Not measured yet
- How much faster training gets with more GPUs
- More than two processes, and more than one machine
