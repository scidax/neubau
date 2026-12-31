# Several devices
How to train a network that doesn't fit onto one GPU: by spreading its weights over several, or by putting the experts of a
mixture on GPUs of their own.

- [Which one do I need?](#which-one-do-i-need)
- [Spread the weights](#spread-the-weights)
- [Save and load](#save-and-load)
- [Experts on devices of their own](#experts-on-devices-of-their-own)
- [What was tested](#what-was-tested)

## Which one do I need?
| Situation | Use |
|---|---|
| The model fits onto one GPU, and I want to use several | `torch.nn.parallel.DistributedDataParallel`, as for every PyTorch module |
| The model is too large for one GPU | [`shard_network`](#spread-the-weights), one process per GPU |
| One process should use several GPUs for a mixture of experts | [`spread_experts`](#experts-on-devices-of-their-own) |

First check whether the model fits with the [settings that save memory](performance.md#less-memory).

## Spread the weights
Each GPU keeps a part of every weight, and a node gathers its weights only while it runs (PyTorch's FSDP). Write a script
that builds the same network in every process, then shard it and build the optimiser after that:
```python no-run
# train.py
import os

import torch
import torch.distributed as dist

from neubau import shard_network
from neubau.factories import ModelFactorySpec, build_default_lm

dist.init_process_group("nccl")
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

torch.manual_seed(0)  # the same weights in every process
lm = shard_network(build_default_lm(ModelFactorySpec(...)))  # moves it to the GPU as well
optimizer = torch.optim.AdamW(lm.parameters(), lr=3e-4)

for batch in batches_of_this_process:  # each process trains on data of its own
    ...  # the usual training step

dist.destroy_process_group()
```
Start it with as many processes as GPUs:
```bash
torchrun --nproc_per_node=2 train.py
```
- The gradients are averaged over the processes
- Networks with sparse mixtures need PyTorch 2.13 or newer
- Change, [quantise](quantisation.md) or lock a network before you shard it. [Adapters](low_rank_adapters.md) have to be
  merged and removed first

## Save and load
Save inside `gathered_weights`. The files are the same as those of a network on one GPU, so they load everywhere:
```python no-run
from neubau import Network, gathered_weights, load_optimizer_state, save_optimizer_state

with gathered_weights(lm):  # every process enters it
    if dist.get_rank() == 0:
        network_id = lm.save()
save_optimizer_state(lm, optimizer, "optimizer")  # every process calls it
```
To go on, load the network in every process, shard it, build the optimiser and call `load_optimizer_state`. The number of
processes may be another one than before.

## Experts on devices of their own
`spread_experts` distributes the experts of all mixtures evenly over the devices, within one process. The rest of the
network stays on the first one:
```python no-run
from neubau import spread_experts

lm.to("cuda:0")
spread_experts(lm, ["cuda:0", "cuda:1"])
```
For one mixture, `mixture.place_experts(["cuda:0", "cuda:0", "cuda:1", "cuda:1"])` names the device of each expert, and
`place_experts(None)` takes them back. The placement is saved with the network. Load it with `place_experts=False` on a
machine that has other devices.

Tokens travel between the devices, so this saves memory and not time. A network has either placed experts or sharded
weights, not both.

## What was tested
Sharding with two processes, on two RTX 4090 and on the CPU, and placed experts on a GPU and the CPU of one machine. The
[report](../../architecture/reports/several_devices.md) has the details. More processes and several machines use the same
parts of PyTorch, but weren't tried yet.

**Next:** [optimisation and speed](performance.md) for what makes a single device fast.
