# Composite nodes
A composite node wraps a part of a graph, so that it looks and behaves like one node. You can share it, save it, and put it
into other networks.

- [Lock a part of a network](#lock-a-part-of-a-network)
- [Use it elsewhere](#use-it-elsewhere)
- [Limits](#limits)

## Lock a part of a network
`lock` turns connected nodes of a network into one:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

lm = build_default_lm(
    ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=3, max_seq_len=16)
).eval()
inputs = {
    "input_ids": torch.randint(0, 100, (2, 16)),
    "pad_mask": torch.zeros(2, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
before = lm(**inputs)["logits"]

body = lm.lock("body", ["text_encoder_0", "text_encoder_1", "text_encoder_2"])
print(lm.execution_order)
print(torch.equal(lm(**inputs)["logits"], before))
```
```text
['causal_mask', 'input_ids', 'pad_mask', 'text_embed', 'text_pos', 'body', 'text_encoder_ln', 'lm_head', 'logits']
True
```
The network computes the same as before. The nodes moved into the composite as they are, with their weights.
`body.network` is the network inside, and its inputs and outputs are the ports of the node.

## Use it elsewhere
A composite is a node like any other: link it, [share it](../getting_started/shared_nodes.md), freeze it or save it alone:
```python
from neubau import CompositeNode

body_id = body.save()
loaded = CompositeNode.load(body_id)
print([node.type for node in body.child_nodes()] == [node.type for node in loaded.child_nodes()])
```
```text
True
```

## Limits
- The nodes have to be connected, and no path may leave the group and come back into it
- Lock a network before you [shard](several_devices.md) it
- [Adapters](low_rank_adapters.md) inside a composite are added through `body.network`

**Next:** [node settings](node_settings.md) for what you can set for a single node, composites included.
