# Transform and grow networks
Make a trained model wider, deeper or smaller, or turn it into a mixture, without starting from zero.

- [What you can do](#what-you-can-do)
- [Change one layer](#change-one-layer)
- [Grow a whole network](#grow-a-whole-network)
- [Merge trained networks](#merge-trained-networks)
- [Good to know](#good-to-know)

## What you can do
| I want to ... | Function | Same outputs afterwards? |
|---|---|---|
| Add hidden units | `widen_feed_forward`, `widen_network(d_ff=...)` | Yes |
| Add attention heads | `add_attention_heads`, `widen_network(num_heads=...)` | Yes |
| Widen the whole model, `d_model` | `widen_residual` | Yes |
| Add layers | `zero_output_layer` and `insert_node`, `deepen_network` | Yes, if the norms come first |
| Turn a layer into a mixture | `dense_to_moe` | Yes |
| Give layers a common pool of experts | `dense_to_shared_moe` | No |
| Split an expert into two | `split_expert` | No, but they change little |
| Remove hidden units | `prune_feed_forward` | No |
| Move the norms before the layers | `post_norm_to_pre_norm` | No |
| Change learned into rotary positions | `learned_to_rotary` | No |
| Merge networks trained on different data | `merge_networks` | No |

"Yes" means up to rounding, in evaluation mode, and for mixtures without a limit of tokens per expert, which is the default
here. After a "No" train the network a little longer. The [report](../../architecture/reports/transformations.md) shows how
much each one changes and how fast a short training makes up for it.

## Change one layer
The functions for layers return a changed copy and leave the original alone. Put the copy into the network with
`replace_node`:
```python
import torch

from neubau import output_drift, replace_node, widen_feed_forward
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

lm = build_default_lm(
    ModelFactorySpec(
        vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16, norm_first=True
    )
).eval()
inputs = {
    "input_ids": torch.randint(0, 100, (2, 16)),
    "pad_mask": torch.zeros(2, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
before = lm(**inputs)["logits"]

wider = widen_feed_forward(lm.nodes["text_encoder_0"], d_ff=128)
print(wider.exact)
replace_node(lm, "text_encoder_0", wider.node)
print(torch.allclose(lm(**inputs)["logits"], before, atol=1e-5))
```
```text
True
True
```
`wider.exact` tells whether the outputs stay the same, and `wider.note` explains it. `output_drift(original, changed, ...)`
measures it for two nodes or networks.

## Grow a whole network
`grow` takes a list of steps and changes the network in place. After each one it can call your own function, for example a
short training:
```python
from functools import partial

from neubau.growing import deepen_network, grow, widen_network


def repair(network, record):
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)  # new weights need a new optimiser
    # ... train for some steps


records = grow(
    lm,
    [partial(widen_network, d_ff=256), partial(deepen_network, init="zero")],
    repair=repair,
    inputs=inputs,  # measures how much each step changes the outputs
)
for record in records:
    print(record.step, record.exact, record.drift < 1e-4)
print(len([key for key in lm.nodes if key.startswith("text_encoder") and key != "text_encoder_ln"]), "layers")
```
```text
widen_network(d_ff=256) True True
deepen_network(init='zero') True True
4 layers
```

## Merge trained networks
Train copies of one model on different data, then merge them. Each layer gets a mixture with the feed-forward layers of all
of them as experts, and everything else is averaged (Branch-Train-MiX):
```python
from neubau import merge_networks
from neubau.utils import deepcopy_network

branches = [deepcopy_network(lm) for _ in range(3)]  # train each on its own data
merged = merge_networks(branches)
print(merged(**inputs)["logits"].shape)
```
```text
torch.Size([2, 16, 100])
```
Train the result afterwards, so that its new routers learn which expert suits which token.

## Good to know
- **Build the optimiser again** after each change, as there are new weights
- **Transform before you [quantise](quantisation.md) or [shard](several_devices.md)**
- **Other networks that share the node** keep the old one. `replace_ffn_node` changes a feed-forward part that several
  layers of a network share
- **Compare several candidates** by making a second network over the same nodes, see
  [shared nodes](../getting_started/shared_nodes.md#a-second-network-over-all-nodes)

**Next:** the [report on transformations](../../architecture/reports/transformations.md) measures how far each change moves
the outputs of a trained model.
