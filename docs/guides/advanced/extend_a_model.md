# Extend a model
Add layers or experts to a trained model without touching it. One copy of the model serves several extensions, on the disk
and in memory.

- [Prepare the model](#prepare-the-model)
- [Add layers](#add-layers)
- [Add experts](#add-experts)
- [Train and save](#train-and-save)
- [Load several extensions](#load-several-extensions)

For fine-tuning without new layers, [low-rank adapters](low_rank_adapters.md) are simpler.

## Prepare the model
Freeze the model and save it. Whether a weight trains is part of what's saved, so a model that's frozen after a save gets
new states. They cost next to nothing: weights are stored once, whichever states refer to them.
```python
import torch

from neubau import Network, insert_node, zero_output_layer
from neubau.factories import build_llama_lm, llama_state_dict
from neubau.utils import freeze_network, make_causal_mask
from neubau.visualization import list_saved_nodes

config = dict(
    vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, max_position_embeddings=64,
)
llama = freeze_network(build_llama_lm(**config)).eval()  # a small random model in place of a published one
llama.save()
print(len(list_saved_nodes()), "nodes saved")
```
```text
10 nodes saved
```

## Add layers
An extension is a second network over the same nodes, which gets new ones. `zero_output_layer` makes a layer that starts
without an effect, so the extended model begins with exactly the outputs of the original:
```python
def extend(name: str, after: str) -> Network:
    """A network over the model's own nodes with one new layer."""
    extension = Network(name, nodes=llama.nodes, connections=llama.connections, run_settings=llama.run_settings)
    layer = zero_output_layer(extension.nodes[after], name=f"{name}_layer").node
    insert_node(extension, layer.name, layer, after=after)
    return extension.eval()


early, late = extend("early", after="text_encoder_0"), extend("late", after="text_encoder_1")
inputs = {
    "input_ids": torch.randint(0, 100, (2, 8)),
    "pad_mask": torch.zeros(2, 8, dtype=torch.bool),
    "causal_mask": make_causal_mask(8),
}
logits = llama(**inputs)["logits"]
print(torch.equal(early(**inputs)["logits"], logits), torch.equal(late(**inputs)["logits"], logits))
```
```text
True True
```
The start is exact in models whose norms come first (`norm_first=True`), such as Llama and GPT-2.

## Add experts
`dense_to_moe` replaces the feed-forward part of a layer with a [mixture](mixtures_of_experts.md) whose experts start as
copies of it. The outputs stay the same up to rounding:
```python
from neubau import dense_to_moe, replace_node

experts = Network("experts", nodes=llama.nodes, connections=llama.connections, run_settings=llama.run_settings)
for key in ("text_encoder_0", "text_encoder_1"):
    layer = dense_to_moe(experts.nodes[key], num_experts=4, share_layer=True).node
    layer.ffn_node.model.requires_grad_(True)  # train the experts, and not only the router
    replace_node(experts, key, layer)
experts.eval()
print(torch.allclose(experts(**inputs)["logits"], logits, atol=1e-5))
```
```text
True
```
With `share_layer=True` the new layers use the attention and norms of the model's own layers. Without it they get copies.

## Train and save
Only what's new trains, as the model is frozen. Saving writes the new nodes and refers to the model for the rest:
```python
trainable = [weight for weight in early.parameters() if weight.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-3)

early.save()
late.save()
print(len(list_saved_nodes()), "nodes saved")
```
```text
12 nodes saved
```

## Load several extensions
Load them with one `node_cache`, and they share the model in memory as well:
```python
node_cache = {}
base, first, second = (Network.load(network.object_id, node_cache=node_cache) for network in (llama, early, late))
print(sum(first.nodes[key] is second.nodes[key] is node for key, node in base.nodes.items()), "nodes shared")

# A model with more layers is still a Llama
deeper = build_llama_lm(llama_state_dict(first), **{**config, "num_hidden_layers": 3}).eval()
print(torch.equal(deeper(**inputs)["logits"], logits))
```
```text
10 nodes shared
True
```
A model with experts is no longer in Llama's layout, so `llama_state_dict` refuses it.

**Next:** [transform and grow networks](transform_and_grow.md) to change the model itself.
