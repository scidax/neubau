# Low-rank adapters
Fine-tune a large model by training a few small weights beside it (LoRA). The model itself stays as it is, so one copy
serves many tasks.

- [Fine-tune with adapters](#fine-tune-with-adapters)
- [Save and use them](#save-and-use-them)
- [Choose the layers and the size](#choose-the-layers-and-the-size)
- [Several sets of adapters](#several-sets-of-adapters)
- [What doesn't work](#what-doesnt-work)

## Fine-tune with adapters
```python
import torch

from neubau import Network
from neubau.factories import build_llama_lm
from neubau.lora import adapter_parameter_count, add_lora_adapters
from neubau.utils import make_causal_mask

torch.manual_seed(0)
# A small random model stands in for a published one
model = build_llama_lm(
    vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, max_position_embeddings=16,
)
model_id = model.save()

# Freeze the model first, then add the adapters, which alone train
model.requires_grad_(False)
adapters = add_lora_adapters(model, rank=4, alpha=8.0, slots="attention")
optimizer = torch.optim.AdamW([weight for weight in model.parameters() if weight.requires_grad], lr=1e-2)
print(adapter_parameter_count(model), "of", sum(weight.numel() for weight in model.parameters()), "weights train")

input_ids = torch.randint(0, 100, (8, 16))
inputs = {
    "input_ids": input_ids,
    "pad_mask": torch.zeros(8, 16, dtype=torch.bool),
    "causal_mask": make_causal_mask(16),
}
for _ in range(3):
    logits = model(**inputs)["logits"]
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 100), input_ids[:, 1:].reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```
A new adapter changes nothing, as one of its two factors starts at zero. The training moves it away from there.

## Save and use them
The adapters are nodes, so save them as a small network of their own. Later, load the model once and attach them:
```python
from neubau.lora import attach_lora_adapters, merge_lora_adapters

adapters_id = Network("task", nodes={node.name: node for node in adapters}).save()

served = Network.load(model_id)
attach_lora_adapters(served, Network.load(adapters_id).nodes.values())
adapted = served(**inputs)["logits"]

merge_lora_adapters(served)  # optional: fold them into the weights
print(torch.allclose(served(**inputs)["logits"], adapted, atol=1e-5))
```
```text
True
```
After merging the model is as fast as without adapters. Merge if you serve one task, and keep them apart if you serve
several. A model saved with its adapters also loads with them.

## Choose the layers and the size
| Argument | Meaning |
|---|---|
| `rank` | The size of the factors. 8 to 64 is common, a larger rank can learn more and has more weights |
| `alpha` | The strength of the update, which is scaled by `alpha / rank` |
| `slots` | Which projections: `"attention"`, `"ffn"`, or single ones by name. All by default |
| `layers` | Which layers, by their keys. All by default |
| `adapter` | The name of the set |

`lora_slots` lists what a layer has:
```python
from neubau.lora import lora_slots

print(list(lora_slots(model.nodes["text_encoder_0"])))
```
```text
['attention_query', 'attention_key', 'attention_value', 'attention_out', 'ffn_gate', 'ffn_up', 'ffn_down']
```

## Several sets of adapters
Give each set a name. All sets that are switched on add up:
```python
from neubau.lora import adapters_disabled, lora_nodes, remove_lora_adapters

add_lora_adapters(model, rank=2, alpha=4.0, adapter="style")
print([node.name for node in lora_nodes(model, "style")])

with adapters_disabled(model):  # the model without any of them, for example as the reference of DPO
    reference = model(**inputs)["logits"]

remove_lora_adapters(model, "style")
```
```text
['text_encoder_0_style', 'text_encoder_1_style']
```

## What doesn't work
- **Quantised layers** take no adapters, as they keep no weight to add to. Merge the adapters, remove them, then
  [quantise](quantisation.md)
- **[Sharded](several_devices.md) networks** take none either
- **Mixtures of experts** only get adapters for their attention, not for the experts
- **[Transforming](transform_and_grow.md) an adapted layer** needs the adapters merged and removed first

[Low-rank adapters](../../architecture/core_concepts/low_rank_adapters.md) explains how it works inside.

**Next:** [extend a model](extend_a_model.md) to add whole layers or experts instead of adapters.
