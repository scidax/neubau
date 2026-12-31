# Training history and statistics
neubau can record what each part of a model was trained on, and count how its experts and attention heads are used.

- [Record the training](#record-the-training)
- [Read the history](#read-the-history)
- [Statistics](#statistics)
- [Weights from elsewhere](#weights-from-elsewhere)

## Record the training
Call `record_training` once per batch, on the network that trained on it:
```python
import torch

from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_lm
from neubau.utils import make_causal_mask

base = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)
lm = build_moe_lm(MoeFactorySpec(base=base, num_experts=4)).train()
lm.enable_statistics()
optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-3)

input_ids = torch.randint(0, 100, (8, 16))
pad_mask = torch.zeros(8, 16, dtype=torch.bool)
logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(16))["logits"]
loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 100), input_ids[:, 1:].reshape(-1))
loss.backward()
optimizer.step()
lm.record_training(input_ids.numel(), sources="wikipedia", tasks="next_token")
```
Every node that trains gets the record, frozen ones don't. `sources` and `tasks` are names of your choice, one or several.

## Read the history
The records are saved with each node, together with the state it was trained from:
```python
from neubau import load_node_history

lm.save()
mixture = lm.nodes["text_core_processing_encoder_encoder_0"].child_nodes()[0]
history = load_node_history(mixture.object_id)
print(history.total_tokens, history.total[0].sources, history.statistics["tokens"])
```
```text
128 ('wikipedia',) 128
```
- `history.training` is what happened since the last saved state, `history.total` everything since the beginning
- `node_lineage` follows the saved states back to the first one that's still there
- The history follows a node through saving, loading and copying, also into other networks

## Statistics
`enable_statistics()` makes the nodes count while they train. It costs time for the attention, so switch on only the types
of nodes you need, for example `types=SparseTopKMoELayerNode`:

| Node | What it counts |
|---|---|
| Mixtures of experts | The tokens, the tokens per expert, and those an expert had no room for |
| Encoder layers | The tokens, how spread out the attention of each head is (its entropy), the size of the outputs, and how often each hidden unit is active |
| Decoder layers, feed-forward and attention nodes | The same, as far as it applies |

```python
statistics = lm.statistics()
print(sorted(statistics["text_core_processing_encoder_encoder_0"]))
lm.reset_statistics()
```
`statistics()` returns a dict per node, `reset_statistics()` starts from zero. A saved node keeps the statistics since its
last state. Nothing is counted while the network generates or is in evaluation mode.

## Weights from elsewhere
If you build a model and copy weights into it with `load_state_dict`, neubau can't know where they come from. Hand the
history over yourself with `node.continue_history(source)`, where `source` is the node the weights came from.

**Next:** [inspect a network](inspect_networks.md#saved-nodes) to list the saved nodes whose histories you can read.
