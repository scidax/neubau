# NEUBAU

[![CI](https://github.com/scidax/neubau/actions/workflows/ci.yml/badge.svg)](https://github.com/scidax/neubau/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/neubau)](https://pypi.org/project/neubau/)
[![Python versions](https://img.shields.io/pypi/pyversions/neubau)](https://pypi.org/project/neubau/)
[![Licence](https://img.shields.io/github/license/scidax/neubau?label=licence)](https://github.com/scidax/neubau/blob/main/LICENSE)

**Build PyTorch models from parts you can name, share between models and save on their own.**

NEUBAU describes a model as a graph of named nodes. Put the same node object into two networks and both use
the same parameters. Save the networks together and that node is stored once, as a part of its own; load them
and both networks share one node object again. Networks are `torch.nn.Module`s, so PyTorch optimisers, devices
and `state_dict()` work as usual.

```python
import torch

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, ReLUNode, load_checkpoint, save_checkpoint
from neubau.visualization import render_graph_tree

encoder = FullyConnectedNode(name="encoder", in_features=16, out_features=32)  # the shared part


def build_network(name: str, num_outputs: int) -> Network:
    network = Network(
        name=name,
        nodes={
            "features": InputNode(name="features", schema=[16]),  # one sample, without the batch dimension
            "encoder": encoder,
            "relu": ReLUNode(name="relu"),
            "head": FullyConnectedNode(name="head", in_features=32, out_features=num_outputs),
            "output": OutputNode(name="output"),
        },
    )
    network.link("features", "encoder")
    network.link("encoder", "relu")
    network.link("relu", "head")
    network.link("head", "output")
    return network


classifier = build_network("classifier", num_outputs=10)
regressor = build_network("regressor", num_outputs=1)

# One checkpoint under .parts/: the encoder is written once, and both network manifests refer to it.
checkpoint_id = save_checkpoint(name="two_heads", networks={"classifier": classifier, "regressor": regressor})
networks = load_checkpoint(checkpoint_id).networks
assert networks["classifier"].nodes["encoder"] is networks["regressor"].nodes["encoder"]

logits = networks["classifier"](features=torch.randn(8, 16))["output"]  # shape (8, 10)
print(render_graph_tree(networks["regressor"].export_graph_repr()))
```

```text
Network graph (inputs -> outputs):

node: features (#0 features)
↓ edge: features.out0 -> encoder.in0
└─ node: encoder (#1 encoder)
   ↓ edge: encoder.out0 -> relu.in0
   └─ node: relu (#2 relu)
      ↓ edge: relu.out0 -> head.in0
      └─ node: head (#3 head)
         ↓ edge: head.out0 -> output.in0
         └─ node: output (#4 output)
```

NEUBAU is pre-alpha: the API and the save format may still change between versions (see
[Status](https://github.com/scidax/neubau/blob/main/README.md#status)).

## Install

```bash
pip install neubau
```

NEUBAU supports Python 3.12, 3.13 and 3.14 and needs PyTorch 2.10 or newer, below 3.0. Two features need
PyTorch 2.13 or newer and raise a `ValueError` with older versions: exporting a network for sequences of any length
(`export_network(..., any_length=True)`) and sharding a network with sparse mixtures of experts. pip installs PyTorch
from PyPI if it is missing; for a CPU-only or a specific CUDA build, install PyTorch first with the command from
[pytorch.org](https://pytorch.org/get-started/locally/). With Poetry or uv, run `poetry add neubau` or
`uv add neubau`.

## Why NEUBAU

### Graphs you can read and change

Every node has a key and a name, every connection names its source and target ports, and the execution order
follows from the connections. A dense Transformer language model from the default factory is nine named nodes:

```python
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.visualization import render_network_summary, summarize_network

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16))
print(render_network_summary(summarize_network(lm)))
```

```text
Network Architecture: lm
Nodes: 9
Parameters: 11,808 total, 11,808 trainable

Inputs:
  input_ids    [16]
  pad_mask     [16]
  causal_mask  [16, 16]

Outputs:
  logits  [16, 100]

Nodes:
  name            | type                  | parameters | trainable | input                      | output
  ----------------+-----------------------+------------+-----------+----------------------------+------------
  input_ids       | input_node            | 0          | False     | [[16]]                     | [[16]]
  pad_mask        | input_node            | 0          | False     | [[16]]                     | [[16]]
  causal_mask     | input_node            | 0          | False     | [[16, 16]]                 | [[16, 16]]
  text_embed      | embedding             | 3,200      | True      | [[16]]                     | [[16, 32]]
  text_pos        | positional_encoding   | 0          | False     | [[16, 32]]                 | [[16, 32]]
  text_encoder_0  | causal_encoder_layer  | 8,544      | True      | [[16, 32], [16], [16, 16]] | [[16, 32]]
  text_encoder_ln | layer_norm            | 64         | True      | [[16, 32]]                 | [[16, 32]]
  lm_head         | tied_token_projection | 3,200      | False     | [[16, 32]]                 | [[16, 100]]
  logits          | output_node           | 0          | False     | [[16, 100]]                | [[16, 100]]

Execution order:
  0. causal_mask
  1. input_ids
  2. pad_mask
  3. text_embed
  4. text_pos
  5. text_encoder_0
  6. text_encoder_ln
  7. lm_head
  8. logits
```

The graph is data: `network.nodes`, `network.connections`, `network.execution_order` and
`network.export_graph_json()` expose it, and `link`, `unlink`, `add_node` and `lock` change it. `lock` collapses
connected nodes into one `CompositeNode`. Per-sample shapes are propagated along the edges before a forward pass
runs any node, so a shape mismatch raises a `ValueError` that names the node and both shapes.

Trained nodes can change too. `neubau.transformations` widens or prunes a feed-forward layer, adds a layer that starts
at zero output, turns a feed-forward layer into a mixture of experts, or those of several layers into one expert pool
that they share, splits an expert or converts post-norm layers to pre-norm and learned positions to rotary ones. Each
operation returns a new node and says whether it computes exactly what the old one did; `replace_node` and `insert_node`
put it into the network, `replace_ffn_node` gives every layer that shares a transformed pool the new one, and
`output_drift` measures how far the outputs moved. `neubau.growing` applies them to whole stacks: `widen_network` adds
hidden units or attention heads, `widen_residual` widens the residual stream, `deepen_network` adds layers, `grow` runs
such steps with repairs by training in between, and `merge_networks` turns trained branches of one model into the
experts of a larger one.

### Parts shared across networks and saved once

Sharing is object identity: a node object placed in several networks gives them the same parameters, and an
optimiser step through one network changes the others. Factories share parts through a `FactoryState`:

```python
import torch

from neubau import save_checkpoint
from neubau.factories import FactoryState, ModelFactorySpec, build_default_lm, build_default_multi_token_lm
from neubau.utils import collect_unique_parameters
from neubau.visualization import list_saved_nodes

spec = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)
state = FactoryState()  # caches parts for later factory calls with the same spec
lm = build_default_lm(spec, state)
multi_token_lm = build_default_multi_token_lm(spec, state)
print("shared:", [key for key in lm.nodes if multi_token_lm.nodes.get(key) is lm.nodes[key]])

# One optimiser for both networks, with every shared tensor listed once.
optimizer = torch.optim.AdamW(collect_unique_parameters([lm, multi_token_lm]), lr=1e-3)

save_checkpoint(name="language_models", networks={"lm": lm, "multi_token_lm": multi_token_lm})
print(len(lm.nodes) + len(multi_token_lm.nodes), "nodes in two networks,", len(list_saved_nodes()), "nodes saved")
```

```text
shared: ['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_ln']
20 nodes in two networks, 13 nodes saved
```

Each node saves its own configuration and weights. A network saves its graph and the IDs of its nodes, and a
checkpoint saves the IDs of its networks. Nodes inside other nodes, such as the experts of a mixture-of-experts
layer, are saved as parts of their own too, so a parent's weight file never repeats its children's tensors.

![Two networks, classifier and regressor, use one shared encoder node; save_checkpoint stores it once.](https://raw.githubusercontent.com/scidax/neubau/main/docs/shared-node.svg)

### Still plain PyTorch

A `Network` is a `torch.nn.Module`, and every trainable node keeps its `torch.nn.Module` in `node.model`,
registered with the network. Optimisers, losses, `.to(device)`, `.train()`, `.eval()` and `state_dict()` are the
standard PyTorch ones:

```python
import torch

from neubau.factories import ModelFactorySpec, build_default_image_classifier

spec = ModelFactorySpec(image_size=(28, 28), patch_size=7, in_channels=1, num_classes=10, d_model=32, num_heads=4)
network = build_default_image_classifier(spec)
device = torch.device("cpu")  # or "cuda", "mps"
network.to(device).train()
optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)

images = torch.randn(8, 1, 28, 28, device=device)
pad_mask = torch.zeros(8, 16, dtype=torch.bool, device=device)  # 16 patches, none of them padding
labels = torch.randint(0, 10, (8,), device=device)

logits = network(image=images, pad_mask=pad_mask)["output"]
loss = torch.nn.functional.cross_entropy(logits, labels)
optimizer.zero_grad()
loss.backward()
optimizer.step()
torch.save(network.state_dict(), "image_classifier.pt")
```

## When to use something else

- **One model whose parts you will not share or save separately:** a plain `torch.nn.Module` subclass needs less
  code. NEUBAU's names, ports and schemas help once parts are shared, swapped or saved on their own.
- **Pretrained models:** use [Hugging Face Transformers](https://github.com/huggingface/transformers). NEUBAU ships
  no pretrained weights; it loads the published weights of GPT-2, and of Llama, Mistral, Qwen2, Qwen3, Phi-3 and
  other models in Llama's layout (see
  [Builders and factories](https://github.com/scidax/neubau/blob/main/README.md#builders-and-factories)), but no
  other checkpoints yet.
- **Training infrastructure:** NEUBAU has no training loop and does not save a learning-rate scheduler's state; it saves
  an optimiser's state with `save_optimizer_state`, sharded or not, outside its own files. Use plain PyTorch or a
  training library for loops, mixed precision and distributed training. NEUBAU's own parts there are
  `neubau.shard_network`, which shards a network's weights node by node with PyTorch's FSDP, and `place_experts`, which
  puts the experts of a mixture on devices of their own (`neubau.spread_experts` spreads those of every mixture of a
  network over several devices). Both are new and so far tested only on one machine: sharding
  with gloo on CPU processes, placed experts on a GPU and the CPU. A `Network` takes keyword inputs and returns a dict,
  so a tool that expects positional inputs or a single output tensor needs a small wrapper.
- **A stable file format:** the save format may still change before 1.0. Files saved by one version may not load
  with the next.

## Key conventions

- **Schemas describe one sample.** They never include the batch dimension: `InputNode(name="features", schema=[16])`
  accepts a tensor of shape `(16,)` or `(batch, 16)`. Images are `[channels, height, width]`, token IDs
  `[seq_len]` and hidden states `[seq_len, d_model]`.
- **Inputs by name.** Call `network(**inputs)` with one keyword argument per `InputNode`, named by
  `InputNode.name`. A missing input raises `ValueError`, unless its node was made with `optional=True`: then the ports
  it links to receive None.
- **Outputs as a dict.** `network(...)` returns a dict keyed by `OutputNode.name`.
- **Keys and names.** `link(source, target)` takes the keys of the `nodes` mapping. Names identify inputs and
  outputs and appear in error messages; they must be unique within a network. Most code uses the same string for
  both.
- **Ports.** A node returns a tuple, and position `i` is output port `i`.
  `link(source, target, output_index=i, input_index=j)` connects one output port to one input port; a node's input
  ports must be numbered from 0 without gaps.
- **Sharing is identity.** The same node object in two networks shares its parameters, and by default it must see
  the same input shapes in both, otherwise `ValueError`. To optimise several networks together, pass
  `neubau.utils.collect_unique_parameters([network_a, network_b])` to the optimiser so that shared tensors appear
  once.
- **Function nodes.** `Node(name=..., func=...)` wraps a plain function. Register the function with
  `register_callable("stable.id", func)` before saving and before loading; saving a node with an unregistered
  function raises `ValueError`.
- **Devices.** Inputs must be on the network's device, otherwise `ValueError` (checked in eager mode, not while
  `torch.compile` traces). Experts placed on devices of their own with `place_experts` do not count, and stay there when
  the network moves. Loading puts tensors on the CPU unless you pass `map_location`, except placed experts, which a
  network saves and loading places again (`place_experts=False` keeps them with the rest).
- **Load only trusted parts.** Weights are read with `torch.load(..., weights_only=True)` and loading accepts only
  `Node` subclasses, but a saved node names the module its class lives in, and loading imports that module.

## Builders and factories

**Builders** in `neubau.builders` create standard groups of nodes or wire supplied groups into a network, for
example `build_text_input_group`, `build_vision_input_group`, `build_causal_body`, `build_encoder_body`,
`build_image_classification_network`, `build_lm_network`, `build_seq2seq_transformer_network` and
`build_sparse_top2_moe_ffn_nodes`.

**Factories** in `neubau.factories` build complete networks from frozen dataclass specs: `ModelFactorySpec` for the
shared dimensions, `MoeFactorySpec` and `PopulationFactorySpec` for the expert settings. There are three families:
dense Transformers (`build_default_*`), sparse top-2 mixture of experts (`build_moe_*`) and sparse top-k
populations of encoder-layer experts (`build_population_*`). Each family builds a language model, a multi-token
language model, an image classifier, an image reconstruction autoencoder, an image-text contrastive model and an
RL policy. `build_default_networks`, `build_moe_networks` and `build_population_networks` build all six with one
`FactoryState`, so the networks share their common parts:

```python
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_networks

base = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)
networks = build_moe_networks(MoeFactorySpec(base=base, num_experts=4))
for slot, network in networks.items():
    print(f"{slot}: {len(network.nodes)} nodes")
```

```text
lm: 13 nodes
image_cls: 13 nodes
image_recon: 16 nodes
rl_policy: 14 nodes
image_text_contrastive: 27 nodes
multi_token_lm: 15 nodes
```

A `FactoryState` is bound to the first spec it is used with; passing it to a factory with a different spec raises
`ValueError`.

`ModelFactorySpec` also takes the layer options of open models, such as grouped-query attention (`num_kv_heads`),
rotary positions (`positional_encoding="rotary"`), RMS norms (`norm="rms"`), gated feed-forward layers (`gated_ffn`)
and sliding windows (`sliding_window`). The dense and mixture-of-experts families build their layers with them; the
population family refuses them. Mixtures route with `dispatch="grouped"` by default, which reads on the host how many
tokens each expert gets and so breaks a compiled graph there. With `dispatch="fixed"`, which `MoeFactorySpec`, the
builders and `network.set_run_settings` take, each expert runs on a block of a fixed size filled up with zero rows, so
`torch.compile(network, fullgraph=True)` traces a language model with mixtures into one graph, at the cost of computing
the filler (see the
[architecture notes](https://github.com/scidax/neubau/blob/main/docs/architecture.md#attention-expert-and-memory-options)).

A row of a training batch can hold several documents one after another instead of one and its padding.
`build_text_input_group(..., documents=True)` adds an optional `documents` input, an integer index of the document
each token belongs to, which `build_lm_network` links to the positional encoding and the causal layers. Positions
then start again at each document's first token, and each token attends only within its own document, so each
document gets the logits it would get alone, except under dynamic rotary scaling and LongRoPE, whose frequencies
follow a call's longest document. Calls that leave the input out, such as `generate`'s, run as before:

```python
import torch

from neubau.builders import build_causal_body, build_lm_network, build_text_input_group
from neubau.node_types import WILDCARD_DIM, OutputNode, TiedTokenProjectionNode
from neubau.utils import make_causal_mask

inputs = build_text_input_group(
    vocab_size=100, d_model=32, max_seq_len=16, seq_len=WILDCARD_DIM, positional_encoding="learned", documents=True
)
body = build_causal_body(d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2)
head = {
    "lm_head": TiedTokenProjectionNode(name="lm_head", embedding_node=inputs["text_embed"], d_model=32),
    "logits": OutputNode(name="logits"),
}
lm = build_lm_network(input_nodes=inputs, body_nodes=body, output_head_nodes=head).eval()

first, second = torch.randint(0, 100, (1, 6)), torch.randint(0, 100, (1, 10))
packed = lm(
    input_ids=torch.cat([first, second], dim=1),
    pad_mask=torch.zeros(1, 16, dtype=torch.bool),
    causal_mask=make_causal_mask(16),
    documents=torch.tensor([[0] * 6 + [1] * 10]),
)["logits"]
alone = lm(input_ids=second, pad_mask=torch.zeros(1, 10, dtype=torch.bool), causal_mask=make_causal_mask(10))["logits"]
print(torch.allclose(packed[:, 6:], alone, atol=1e-5))
```

```text
True
```

`ModelFactorySpec(documents=True)` gives the factories' language models the same input. A key-value cache made with
`KVCache(..., documents=True)` takes a document index in its calls too: it keeps where each row's documents start,
so a cached row can hold several documents, and a call continues each row's last document unless its index starts
a new one.

`build_gpt2_lm` builds the dense language model in GPT-2's layout, dropout included, from the values of a Hugging
Face `GPT2Config` (the defaults are those of GPT-2's 124M model) and loads GPT-2's published weights into it. In
evaluation mode it gives GPT-2's logits up to rounding. NEUBAU reads no weight files and depends on no Hugging Face
package, so read them yourself, for example with `safetensors`:

```python no-run
import torch
from safetensors.torch import load_file  # pip install safetensors

from neubau.factories import build_gpt2_lm, gpt2_state_dict
from neubau.utils import make_causal_mask

# model.safetensors from https://huggingface.co/openai-community/gpt2. For a larger GPT-2, pass its configuration,
# such as n_layer=24, n_head=16, n_embd=1024 for GPT-2 medium. With Transformers installed,
# GPT2LMHeadModel.from_pretrained("gpt2").state_dict() works too.
gpt2 = build_gpt2_lm(load_file("model.safetensors")).eval()

input_ids = torch.tensor([[15496, 11, 616, 3290, 318]])  # "Hello, my dog is"; any length up to 1024 tokens
pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)  # True marks padding
with torch.no_grad():
    logits = gpt2(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(5))["logits"]
print(logits.shape)  # torch.Size([1, 5, 50257])

weights = gpt2_state_dict(gpt2)  # back under GPT-2's names, for GPT2LMHeadModel.load_state_dict
```

`build_llama_lm`, `build_mistral_lm`, `build_qwen2_lm`, `build_qwen3_lm` and `build_phi3_lm` do the same for the weights
of Transformers' `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM` and `Phi3ForCausalLM`,
from the values of their configurations: the default language model with the layer options of these models, RMS norms,
rotary positions, grouped-query attention, SwiGLU feed-forward layers, for Mistral 7B v0.1 and windowed Qwen layers
attention within a sliding window, for Qwen2 biases in the query, key and value projections, for Qwen3 QK-norm, and for
Phi-3 fused projections under names of their own and, in Phi-4-mini, rotary positions on three quarters of each head.
Rotary positions scaled as in Llama 3.1 and later (`rope_type` `"llama3"`), linearly, by dynamic NTK scaling, YaRN or
LongRoPE are scaled as Transformers scales them, dynamic scaling from each call's positions alone; other scalings are
refused. `max_seq_len`, NEUBAU's own keyword, lets inputs run past `max_position_embeddings`, as dynamic scaling and
Qwen2.5's YaRN do. Read their weights as GPT-2's above; here a model with random weights stands in for the file:

```python
import torch

from neubau import generate
from neubau.factories import build_llama_lm, llama_state_dict

# The values of a LlamaConfig, as in a published model's config.json; these describe a tiny model
config = dict(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5)
weights = llama_state_dict(build_llama_lm(**config))  # stands in for load_file("model.safetensors")
llama = build_llama_lm(weights, **config).eval()
print(sorted(weights)[:3])

prompts = torch.tensor([[1, 15, 27]])
tokens, _ = generate(llama, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=4)
print(tokens.shape)  # 4 new tokens; the cache holds 2 key and value heads per layer, not 4
```

```text
['lm_head.weight', 'model.embed_tokens.weight', 'model.layers.0.input_layernorm.weight']
torch.Size([1, 4])
```

A model read this way can be extended without a second copy of it. Freeze it and save it once. An extension is another
network over the same node objects, `Network(name, nodes=llama.nodes, connections=llama.connections)`, which takes new
nodes with `insert_node` or `replace_node` and leaves the model's own network as it was. Saved into the same directory,
it adds its new nodes beside the model's, and networks loaded with one `node_cache` share the model's nodes in memory as
they do on disk. A layer from `zero_output_layer` keeps the outputs exactly, and the deepened model still exports with
`llama_state_dict`:

```python
import torch

from neubau import Network, insert_node, zero_output_layer
from neubau.factories import build_llama_lm, llama_state_dict
from neubau.utils import freeze_network, make_causal_mask
from neubau.visualization import list_saved_nodes

config = dict(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5)
weights = llama_state_dict(build_llama_lm(**config))  # stands in for load_file("model.safetensors")
# Frozen before its first save: whether a weight trains is part of a node's saved state
llama = freeze_network(build_llama_lm(weights, **config)).eval()
llama.save()
print(len(list_saved_nodes()), "nodes saved")


def extend(name: str, after: str) -> Network:
    """A network over the model's own node objects, with one new layer that starts at zero output."""
    extension = Network(name, nodes=llama.nodes, connections=llama.connections, run_settings=llama.run_settings)
    layer = zero_output_layer(extension.nodes[after], name=f"{name}_layer").node
    insert_node(extension, layer.name, layer, after=after)
    return extension.eval()


early, late = extend("early", after="text_encoder_0"), extend("late", after="text_encoder_1")
inputs = dict(input_ids=torch.randint(0, 100, (2, 8)), pad_mask=torch.zeros(2, 8, dtype=torch.bool),
              causal_mask=make_causal_mask(8))
logits = llama(**inputs)["logits"]
print("same logits:", torch.equal(early(**inputs)["logits"], logits), torch.equal(late(**inputs)["logits"], logits))

early.save()
late.save()
print(len(list_saved_nodes()), "nodes saved")

node_cache: dict = {}  # networks loaded with one cache share the node objects they have in common
base, first, second = (Network.load(network.object_id, node_cache=node_cache) for network in (llama, early, late))
print("nodes all three share:", sum(first.nodes[key] is second.nodes[key] is node for key, node in base.nodes.items()))
print("tensors that train:", [sum(p.requires_grad for p in network.parameters()) for network in (base, first, second)])

deeper = build_llama_lm(llama_state_dict(first), **{**config, "num_hidden_layers": 3}).eval()
print("exports as a Llama of three layers:", torch.equal(deeper(**inputs)["logits"], logits))
```

```text
10 nodes saved
same logits: True True
12 nodes saved
nodes all three share: 10
tensors that train: [0, 6, 6]
exports as a Llama of three layers: True
```

Only what is new trains: an optimiser over `first.parameters()` leaves the frozen weights as they are, and saving
`first` again writes a new state of its new layer alone. `dense_to_moe` extends a model the same way, with
`replace_node`: each layer gets a mixture whose experts start as copies of its feed-forward layers, which keeps the
outputs up to rounding at every position that is not padding. The copies of frozen weights start frozen, the routers
train, and `layer.ffn_node.model.requires_grad_(True)` lets the experts train as well. A model with mixtures is no
longer in Llama's layout, and `llama_state_dict` refuses it.

## Text generation

`generate` extends a batch of prompts with a causal language model, such as one from `build_default_lm`,
`build_moe_lm` or `build_population_lm`. Prompts of different lengths are right-padded, with a pad mask that marks
the padding. It picks the most likely token, or samples with `temperature`, `top_k` and `top_p`, and ends a sequence at
an optional `stop_token`:

```python
import torch

from neubau import generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
prompts = torch.tensor([[5, 8, 13, 21], [3, 4, 0, 0]])
pad_mask = torch.tensor([[False, False, False, False], [False, False, True, True]])  # the second prompt is 2 tokens

tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=8, temperature=0.8, top_k=20)
print(tokens.shape)  # 8 new tokens per prompt; stopped marks those after a stop_token
```

```text
torch.Size([2, 8])
```

`generate` runs the model with a `KVCache`, which keeps the keys and values of every causal attention layer, so
each step computes one new token per sequence instead of the whole sequence again. The cache has a fixed size, so
every step has the same shapes: compile it once and pass it to each call, which then reuses the compiled step. The
cache is a run setting of the network that runs with it and is never saved. Mixtures of experts apply no capacity
limit while they generate; the
[architecture notes](https://github.com/scidax/neubau/blob/main/docs/architecture.md#key-value-cache) explain why
and how the cache works.

```python no-run
from neubau import KVCache

cache = KVCache(lm, batch_size=2, max_len=16)  # room for prompt_len + max_new_tokens - 1 positions
cache.compile()  # torch.compile, once for every step
tokens, stopped = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=8, cache=cache)
```

On a CUDA device the compiled steps attend with flex attention's decoding kernel, which reads only the blocks of
positions that each sequence holds. On an RTX 4070 it generated faster than PyTorch's scaled dot-product attention over
the whole cache in every case measured, more so in longer caches; `cache.compile(decode_attention="sdpa")` keeps the
latter. `generate` runs the prompts eagerly; `cache.compile(prompts=True)` compiles them as well, with dynamic shapes so
that prompts of every length share one graph. The first prompt then waits seconds for the compilation, and each later
one runs faster: GPT-2's 64-token prompts took 1.9 instead of 6.9 ms on an RTX 4070. Layers that attend within a sliding
window, as Mistral 7B v0.1's do, keep every position unless you pass `KVCache(..., rolling_windows=True)`, which gives
each of them a rolling buffer of `sliding_window + 1` positions, attended to with scaled dot-product attention.
`KVCache(..., block_size=16, num_blocks=...)` pages the cache: sequences of different lengths share pools of blocks,
handed out as they grow, so the cache needs room for the positions they hold together rather than for `max_len` each;
where the blocks run out, `generate` preempts the sequence that started last, which starts again later with all its
tokens and goes on as before. `KVCache(..., dtype=torch.int8)`
keeps keys and values in 8 bits with a scale per position and head, which about halves the memory of a bfloat16 cache
with heads of 64 dimensions or more, and moved the logits by less than 1 % of their range in the tests.

With more prompts than rows, `generate` batches continuously: `generate(lm, prompts, ..., max_batch_size=32)`, or a
cache with fewer rows than prompts, extends 32 sequences at a time, and a row whose sequence stops takes the next prompt
at once instead of feeding padding until the longest sequence ends. Greedy tokens are those of one batch of all
prompts, and a compiled cache of one size serves any number of prompts. With a generator per prompt,
`generator=[torch.Generator().manual_seed(seed) for seed in seeds]`, sampled tokens are too: each sequence draws from
its own generator, so its tokens depend on its prompt and its generator alone, whatever the batch and the rows.

`cache.copy_rows(sources, targets)` gives rows the positions of other rows. Several continuations of one context then
share its pass, as when a multiple-choice benchmark scores the answers to a question: the context runs in one row inside
`cache.for_rows([row])`, each further continuation gets a copy of that row, and one call of `cache.network` for all rows
takes the continuations. A row may be a source and a target, so `cache.copy_rows(parents, range(batch_size))` reorders
the rows as beam search does.

`max_new_tokens` may give each prompt its own number of tokens, and two callbacks let the caller end sequences and carry
them on, as the turns of an agent with an environment need. `stop(index, segment)` sees the tokens a sequence generated
since its prompt, or since it last went on, and ends it by returning True. `continuation(index, segment)`, called
whenever a sequence stops, returns None to end it, or tokens to feed it, such as an environment's answer: the sequence
takes them in, in its own row of the cache, and goes on generating without the other rows waiting for it and without
computing its context again. The returned tokens are those that follow each prompt, generated and fed:

```python
import torch

from neubau import KVCache, generate
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
prompts = torch.tensor([[5, 8, 13, 21], [3, 4, 0, 0]])
pad_mask = torch.tensor([[False, False, False, False], [False, False, True, True]])
turns = [0, 0]


def turn_ends(index: int, segment: list[int]) -> bool:
    return len(segment) == 3  # or a test of the decoded text


def answer(index: int, segment: list[int]) -> list[int] | None:
    turns[index] += 1
    return [1, 2] if turns[index] == 1 else None  # an answer after the first turn, then the end


tokens, stopped = generate(
    lm,
    prompts,
    pad_mask=pad_mask,
    max_new_tokens=[6, 4],  # tokens generated, not those fed
    temperature=0.8,
    top_p=0.9,
    generator=[torch.Generator().manual_seed(seed) for seed in (0, 1)],
    stop=turn_ends,
    continuation=answer,
    cache=KVCache(lm, batch_size=2, max_len=16),  # max_len bounds each sequence, prompt and all
)
print(tokens[:, 3:5].tolist(), (~stopped).sum(dim=1).tolist())  # the answer fed after 3 tokens; 3 + 2 + 3 and 3 + 2 + 1
```

```text
[[1, 2], [1, 2]] [8, 6]
```

`generate(..., return_log_probs=True)` returns `(tokens, stopped, log_probs)`, with the log-probability of each new
token under the network's distribution after the temperature, before `top_k` and `top_p`, as policy-gradient objectives
need: 0 where `stopped` is True and NaN at the tokens a continuation fed. `generate(..., use_cache=False)` decodes
without a cache, running each context again for every token: for networks a cache cannot run, and for contexts longer
than the network takes, which keep their last `window` tokens.

With a smaller `draft` network of the same vocabulary, `generate(lm, prompts, ..., draft=small_lm, draft_tokens=4)`
decodes speculatively: the draft proposes 4 tokens per sequence and the network checks them in one call, keeping those
it would have chosen itself. Greedy tokens are those of `generate` without a draft, and sampled tokens follow the
network's distribution, so only the number of the network's calls changes: from one per token to as few as one per 5
tokens when the draft agrees with it. It batches continuously with `max_batch_size` as well, takes a generator and a
number of tokens per prompt, but neither `stop` nor `continuation`, and `generate(...,
draft_statistics=DraftStatistics())` counts the proposals checked and kept.

`quantize` stores the linear weights of a trained network in fewer bits, for inference: in 8 bits with a scale per
output feature, or in 4 bits with a scale and zero point per group of input features (128 by default). The network then
generates, compiles, saves and loads as before. Embeddings, norms and routers keep their weights, and so do output and
multi-token heads tied to the embedding unless you pass `tied_heads=True`. On an RTX 4070, GPT-2 with 8-bit weights, its
head included, generated one sequence about 1.5 times as fast as in bfloat16, with Inductor's coordinate-descent tuning,
which `KVCache.compile` turns on for networks with 8-bit layers (`cache.tunes_steps`); compiled without it, 8-bit layers
multiply with their dequantised weight, a little slower than bfloat16. Sixteen sequences generate about as fast
quantised as in bfloat16. In larger models, where reading the weights takes most of each step, the tuning matters more:
one sequence of Qwen3 4B with 8-bit layers generated 72.7 tokens per second with it and 26.8 without it, against 54.4 in
bfloat16, and with 4-bit layers, which PyTorch's int4 kernel multiplies without a dequantised copy, 139. Rounding to the
nearest 4-bit step costs small models much of their accuracy; the
[architecture notes](https://github.com/scidax/neubau/blob/main/docs/architecture.md#weight-only-quantisation) give the numbers. `outlier_features`, with
calibration inputs, keeps the few input features with the largest values unquantised, such as those of GPT-2's final
hidden states that magnify the rounding of its head, and `fit_scales` clips each scale's range where that lowers the
error of the layer's outputs on the calibration inputs. Quantising a network:

```python
import torch

from neubau import QuantizedLinear, generate, quantize
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)).eval()
quantize(lm, bits=8)  # in place; bits=4 needs layer inputs in multiples of group_size
print(sum(isinstance(module, QuantizedLinear) for module in lm.modules()), "linear layers in 8 bits")

prompts = torch.tensor([[5, 8, 13, 21]])
tokens, _ = generate(lm, prompts, pad_mask=torch.zeros_like(prompts, dtype=torch.bool), max_new_tokens=8)
```

```text
4 linear layers in 8 bits
```

`export_network(lm, inputs, "lm.pt2")` exports a network, quantised or not, with `torch.export` for inputs of the shapes
of `inputs`, or with `any_batch=True` and `any_length=True` for any number of sequences of any length up to the
network's, so that it runs where PyTorch runs, without NEUBAU: `torch.export.load("lm.pt2").module()(**inputs)`.
Mixtures of experts export with `dispatch="fixed"`.

## Persistence

Persistence follows ownership. A node saves its configuration and weights, a network saves its graph and
references to node states, and a checkpoint saves references to networks under slot names. Each object gets a
directory under `parts_dir`, which defaults to `.parts` in the working directory:

```text
.parts/
  .nodes/<object_id>/states/<state_id>/
  .networks/<object_id>/states/<state_id>/
  .checkpoints/<object_id>/states/<state_id>/
```

The `object_id` stays the same across saves of one object; the `state_id` is a SHA-256 hash of the saved content,
and `current.json` points to the current state. Saving unchanged content again adds no state. By default
(`keep_n_previous_states=2` in `save_node`, `save_network` and `save_checkpoint`), a save keeps the current state,
the two previous ones and every state that a kept network or checkpoint state refers to.

```python
from pathlib import Path

from neubau import FullyConnectedNode, InputNode, Network, OutputNode, load_checkpoint, save_checkpoint

network = Network(
    name="regressor",
    nodes={
        "features": InputNode(name="features", schema=[4]),
        "linear": FullyConnectedNode(name="linear", in_features=4, out_features=1),
        "output": OutputNode(name="output"),
    },
)
network.link("features", "linear")
network.link("linear", "output")
parts_dir = Path(".parts/regressor")

# A network: its nodes, then its graph. Loading returns a new Network.
network_id = network.save(parts_dir=parts_dir)
restored = Network.load(network_id, parts_dir=parts_dir, map_location="cpu")

# One node on its own.
linear_id = network.nodes["linear"].save(parts_dir=parts_dir)
linear = FullyConnectedNode.load(linear_id, parts_dir=parts_dir)

# A checkpoint: networks under slot names, with a phase and metadata.
checkpoint_id = save_checkpoint(
    name="run_1",
    networks={"regressor": network},
    parts_dir=parts_dir,
    phase="in_progress",
    metadata={"step": 100},
)
checkpoint = load_checkpoint(checkpoint_id, parts_dir=parts_dir)
print(checkpoint.phase, checkpoint.metadata, list(checkpoint.networks))
```

```text
in_progress {'step': 100} ['regressor']
```

Loading keeps the saved tensor dtypes. `neubau.visualization.list_saved_nodes` and `render_saved_nodes_table` list
the saved node states in a directory. NEUBAU saves nodes, networks and checkpoints; `save_optimizer_state` keeps an
optimiser's state in a directory of its own, and a learning-rate scheduler's state stays with your training code. Load
only parts you trust (see
[Key conventions](https://github.com/scidax/neubau/blob/main/README.md#key-conventions)).

Each saved node state can also say what trained it. `record_training` adds the tokens, data sources and tasks of a
batch to every node of a network that trains, and saving a node as a new state writes these records into its
history, with the state it was trained from, the totals of its whole lineage and the statistics it counted, such
as how many tokens each expert of a mixture received. The history and the statistics are no part of the state ID:

```python
import torch

from neubau import load_node_history
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_lm
from neubau.utils import make_causal_mask

base = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, max_seq_len=16)
lm = build_moe_lm(MoeFactorySpec(base=base, num_experts=4)).train()
lm.enable_statistics()  # the mixtures count how they route tokens, the layers their attention
optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-3)

input_ids = torch.randint(0, 100, (8, 16))
pad_mask = torch.zeros(8, 16, dtype=torch.bool)
logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(16))["logits"]
loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 100), input_ids[:, 1:].reshape(-1))
loss.backward()
optimizer.step()
lm.record_training(input_ids.numel(), sources="synthetic", tasks="next_token")

lm.save()
mixture = lm.nodes["text_core_processing_encoder_encoder_0"].child_nodes()[0]
history = load_node_history(mixture.object_id)
print(history.total_tokens, history.total[0].sources, history.statistics["tokens"])
```

```text
128 ('synthetic',) 128
```

A history follows a node through saving, loading and copying. A node that was built on its own and then given
another node's weights module to module, as a training script does that builds its model and then calls
`load_state_dict` with a checkpoint's weights, takes that node's history with `node.continue_history(source)`.

## Low-rank adapters

A low-rank adapter (LoRA) trains a small update of a weight in place of the weight: the layer computes with
`W + (alpha / rank) B A`, and `B` starts at zero, so a new adapter changes nothing. In NEUBAU the factors of a
layer are a node of their own beside the layer. The layer keeps its weights, their names and its saved state, and
the adapters train, save and load like any other node. A set of adapters saved on its own is a few small nodes, so
several sets are kept beside one copy of a model:

```python
import torch

from neubau import Network
from neubau.factories import build_llama_lm
from neubau.lora import adapter_parameter_count, add_lora_adapters, attach_lora_adapters, lora_slots, merge_lora_adapters
from neubau.utils import make_causal_mask

torch.manual_seed(0)
# A small random model in Llama's layout stands in for a published one; it is saved once.
model = build_llama_lm(
    vocab_size=100,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=16,
)
model_id = model.save()
print(list(lora_slots(model.nodes["text_encoder_0"])))

# Freeze the model and give the attention of every layer adapters, which alone train.
model.requires_grad_(False)
adapters = add_lora_adapters(model, rank=4, alpha=8.0, slots="attention")
optimizer = torch.optim.AdamW([weight for weight in model.parameters() if weight.requires_grad], lr=1e-2)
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

# The adapters are nodes: saved as a network of their own, beside the model.
adapters_id = Network("task", nodes={node.name: node for node in adapters}).save()

# Later: the one copy of the model takes the adapters, and can fold them into its weights.
served = Network.load(model_id)
attach_lora_adapters(served, Network.load(adapters_id).nodes.values())
adapted = served(**inputs)["logits"]
merge_lora_adapters(served)
print([node.name for node in adapters], adapter_parameter_count(model))
print(torch.allclose(served(**inputs)["logits"], adapted, atol=1e-5))
```

```text
['attention_query', 'attention_key', 'attention_value', 'attention_out', 'ffn_gate', 'ffn_up', 'ffn_down']
['text_encoder_0_lora', 'text_encoder_1_lora'] 1792
True
```

Every layer built with `EncoderLayer` or `CausalEncoderLayer` takes adapters, slot by slot: the query, key, value
and output projections of its attention, and the projections of its dense or gated feed-forward part. `slots`
chooses among them by name or by group (`"attention"`, `"ffn"`), `layers` chooses the layers, and `adapter` names
the set, of which a network can hold several. `adapters_disabled(network)` runs the model without them,
`remove_lora_adapters` takes them out, and a network saved with its adapters loads with them attached. Which
weights train, and when adapters are folded in, is up to your training code. The
[architecture notes](https://github.com/scidax/neubau/blob/main/docs/architecture.md#low-rank-adapters) describe
how a layer's weights use the factors and what is refused, such as quantised layers and sharded networks.

## Custom nodes

Every node type extends `Node`. A node can wrap a `torch.nn.Module`, call a plain function, coordinate child
nodes or run any other tensor computation. A custom class implements `__call__`, which returns a tuple with one
value per output port, and `to_persisted_config` and `from_persisted_config` when constructor arguments must be
saved:

```python
from typing import Any

import torch
from torch import Tensor

from neubau import InputNode, Network, Node, OutputNode


class ScaleNode(Node):
    """Multiply tensors by a fixed scalar."""

    def __init__(self, name: str, *, scale: float) -> None:
        super().__init__(name=name)
        self.type = "scale"
        self.scale = float(scale)

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        return (value * self.scale,)

    def to_persisted_config(self) -> dict[str, Any]:
        return {"scale": self.scale}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> "ScaleNode":
        return cls(name=name, scale=float(payload["scale"]))


network = Network(
    name="scaler",
    nodes={
        "x": InputNode(name="x", schema=[3]),
        "scale": ScaleNode(name="scale", scale=2.0),
        "output": OutputNode(name="output"),
    },
)
network.link("x", "scale")
network.link("scale", "output")
print(network(x=torch.ones(3))["output"])
```

```text
tensor([2., 2., 2.])
```

`ScaleNode` keeps the shape of its input, so the inherited `configure_from_schema` is enough; a node that changes
the shape overrides it and returns the output schema. A trainable node assigns its module to `self.model` and sets
`self.trainable = True`. Saved nodes record their class by module and name, so a persistable class must live in an
importable module. The [architecture docs](https://github.com/scidax/neubau/blob/main/docs/architecture.md#adding-a-node-type)
list everything a library node type provides.

A plain function becomes a node with `Node(name=..., func=...)`. Saved files refer to the function by the ID given
to `register_callable`:

```python
from pathlib import Path

import torch

from neubau import InputNode, Network, Node, OutputNode, register_callable


def double(value: torch.Tensor) -> torch.Tensor:
    return value * 2


register_callable("my_project.double", double)

network = Network(
    name="doubler",
    nodes={
        "x": InputNode(name="x", schema=[3]),
        "double": Node(name="double", func=double),
        "output": OutputNode(name="output"),
    },
)
network.link("x", "double")
network.link("double", "output")

network_id = network.save(parts_dir=Path(".parts/doubler"))
restored = Network.load(network_id, parts_dir=Path(".parts/doubler"))
print(restored(x=torch.ones(3))["output"])
```

```text
tensor([2., 2., 2.])
```

## Examples

[`examples/mnist_example.py`](https://github.com/scidax/neubau/blob/main/examples/mnist_example.py) trains a small
mixture-of-experts image classifier on MNIST for three epochs, prints its summary and graph, saves it, reloads it
and evaluates it again. It needs TorchVision. From a clone of the repository:

```bash
poetry install --with examples
poetry run python examples/mnist_example.py
```

MNIST data is cached in `.data/` and the saved parts go to `.parts/mnist_example/`, both in the repository root.

## Documentation

- [Architecture](https://github.com/scidax/neubau/blob/main/docs/architecture.md): design principles, and the
  internals and invariants of nodes, networks, persistence, builders and factories.
- [Changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md): notable changes per version.
- [Roadmap](https://github.com/scidax/neubau/blob/main/docs/roadmap.md): work planned after this release.
- [Contributing](https://github.com/scidax/neubau/blob/main/CONTRIBUTING.md): development setup, checks, tests and
  how to propose changes.
- [llms.txt](https://github.com/scidax/neubau/blob/main/llms.txt): an index of these documents and the key
  conventions for language models and coding agents.

## Status

NEUBAU is pre-alpha. The public API and the save format can change in any 0.x release, and nodes, networks and
checkpoints saved with one version may not load with the next. The
[changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) lists the changes.

## History

NEUBAU stands for *Neuronaler Baukasten*, German for "neural construction kit". It was first written by hand in a
private research repository and has been developed with the help of coding agents since early 2026. It was
extracted as a standalone package, then named `baukasten_core`, in July 2026. The commit history of this
repository starts with that extraction, so its first commit already contains most of the code, and earlier commits
use the old package name.

## Licence

NEUBAU is released under the [MIT License](https://github.com/scidax/neubau/blob/main/LICENSE).
