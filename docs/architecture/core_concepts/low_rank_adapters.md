# Low-rank adapters

How LoRA adapters live beside the layers they change.

## Factors as a node

A low-rank adapter (LoRA) gives a projection with the weight `W` an update of rank `r` that trains
in its place: the layer computes with `W + (alpha / r) B A`, where `A` is `(r, in)` and `B`
`(out, r)`. `B` starts at zero, so a new adapter changes nothing. The two factors of a projection
are a `LoRAWeight`, and the adapters of one layer a `LoRANode`, which joins the network unlinked:
it is never called, it only holds the factors, so they train, move, save and load as any node's
weights do, apart from the layer's.

## Slots

A slot names one projection of a layer built with `EncoderLayer` or `CausalEncoderLayer`
(`lora_slots(layer)` lists a layer's slots with their shapes). The projections that a layer computes
with one fused weight are slots of their own, each with its factors and its rows of that weight:

| Layer part | Slots |
| --- | --- |
| Attention, `MultiheadAttention` or `GroupedQueryAttention` | `attention_query`, `attention_key`, `attention_value` (rows of `self_attn.in_proj_weight`; with fewer key and value heads their slots have fewer rows), `attention_out` |
| Dense feed-forward part | `ffn_in`, `ffn_out` |
| Gated feed-forward part (SwiGLU, GeGLU) | `ffn_gate`, `ffn_up` (rows of `ffn.gate_up_proj.weight`), `ffn_down` |

That covers the layers of the default builders and of GPT-2's, Llama's and Phi-3's layouts. A layer
whose feed-forward part is a child node, such as a mixture of experts, has the slots of its
attention only, since the child holds those weights.

## How a layer uses its adapters

The layer keeps its weights where they are. A module with an adapted weight gets a class of its own,
derived from its class, in which reading the weight returns the stored parameter plus the updates of
the adapters that are switched on. Everything that reads the weight therefore computes with the
adapters: the module's `forward`, PyTorch's attention, the layers' own projections for
`padding_side="right"` and the key-value cache, the statistics, and a compiled or exported network.
The module's parameters, their names and the layer's state ID stay as they are, so `state_dict`,
`load_state_dict` and assigning a new `Parameter` work as before, and the layer is saved as it is
without adapters. A call of an adapted module adds the updates once, however often the module reads
a weight (PyTorch's attention reads its fused weight up to five times), which costs a product of the
two factors per adapted weight and call; folding the adapters in removes it. A read outside such a
call adds them anew. An adapter's switch (`enabled`) is its own, shared by every thread and network
that runs the layer, and `torch.compile` guards on it: a compiled network compiles once more for the
other setting.

## Adapters of a network

`neubau.lora` works on a network. `add_lora_adapters(network, rank=..., alpha=...)` adds a node
named `<layer>_<adapter>` per layer, for the layers and the slots or slot groups (`"attention"`,
`"ffn"`) it is given, by default all; `adapter` names the adapter set, and a layer can carry
several sets, whose updates add up. `lora_nodes` lists them and `adapter_parameter_count` counts
their weights. `merge_lora_adapters` folds the adapters that are switched on into the stored
weights, then zeroes `B` and switches them off, so that the network computes the same from its
weights alone; `remove_lora_adapters` takes the nodes out and gives the modules their classes back;
`adapters_disabled` switches them off for a block. The functions see the nodes of the network they
are given: the layers inside a composite are adapted through its inner network
(`composite.network`). Which weights train stays with the training code: new factors require
gradients, and `network.requires_grad_(False)` before adding them freezes the rest.

## Saving adapters

Persistence needs nothing of its own. A network saved with adapters holds their nodes like any
others, and loading it attaches them again, for the adapter nodes whose target, the layer's name,
the network holds; `enabled` is saved when it is False. An adapter set is saved apart from its model
as a network of its nodes alone, `Network("task", nodes={node.name: node for node in adapters})`
(a network without links saves as its nodes), and `attach_lora_adapters(network, nodes)` puts a
loaded set onto a model, so several sets are kept beside one copy of a model's weights.

## What is refused

What the mechanism cannot serve raises a `ValueError` that names the node and the reason:

- A quantised layer keeps no weight to add to, so it takes no adapters, and `quantize` refuses a
  layer that has them. Fold them in and take them out first.
- A layer without attention of its own (`SparseTopKEncoderPopulationLayerNode`, whose experts are
  the layers) and every other node type take none.
- `shard_network` refuses a network with adapters, and the functions above a sharded network: FSDP
  gathers a node's weights around the node's call, and an adapter node is never called.
- A layer is not copied or moved apart from its adapter nodes: `Node.clone()` of such a layer, and
  with it the transformations and the growing that copy layers, a structural change that replaces
  one of the two, and `Network.lock` of one without the other are refused. Copying the whole
  network copies both, and new layers go in beside adapted ones (`deepen_network`).
- `llama_state_dict`, `phi3_state_dict` and `gpt2_state_dict` refuse layers whose adapters are
  switched on, since they give the stored weights, which are not what the layer computes with.
  After folding they hold the folded weights; with the adapters switched off, the stored ones.

Two things to know: `torch.nn.MultiheadAttention` takes its fast path only in evaluation mode
while no tensor requires gradients, which new factors do, so outputs before and after adding
adapters are equal to the bit under `torch.no_grad()`, and otherwise as close as PyTorch's two
paths are. And a module with adapters cannot be pickled, as one changed by
`torch.nn.utils.parametrize` cannot; persistence saves weights, not modules, and is unaffected.
