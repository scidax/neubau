# Ready-made networks
How to get a complete Transformer with one call, choose its size and layers, and build a family of networks that share
their parts.

- [A language model](#a-language-model)
- [The networks you can build](#the-networks-you-can-build)
- [Choose the layers](#choose-the-layers)
- [Networks that share their parts](#networks-that-share-their-parts)
- [Builders, for something in between](#builders-for-something-in-between)

## A language model
A **factory** takes a specification and returns a network with all nodes linked:
```python
import torch

from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

spec = ModelFactorySpec(vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16)
lm = build_default_lm(spec)

input_ids = torch.randint(0, 100, (4, 16))
pad_mask = torch.zeros(4, 16, dtype=torch.bool)  # True marks padding
logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(16))["logits"]
print(logits.shape)
```
```text
torch.Size([4, 16, 100])
```
The result is an ordinary network. You can print it, change its nodes and link more to it, as in
[build a network](build_a_network.md):
```python
from neubau.visualization import render_network_summary, summarize_network

print(render_network_summary(summarize_network(lm)))
```

- **The defaults are tiny,** made for trying things out. Set the sizes yourself
- **The inputs have exactly `max_seq_len` positions.** Fill shorter sequences up on the right and mark the filling in
  `pad_mask`. `generate` takes prompts of any length, and so do the functions for
  [published models](published_models.md)

## The networks you can build
There are three families:
- **default:** dense Transformers
- **moe:** each layer has a [mixture of experts](../advanced/mixtures_of_experts.md), of which every token uses two
- **population:** all layers share one pool of experts

Each of them has the same six networks:

| Network | Functions | Inputs | Output |
|---|---|---|---|
| Language model | `build_default_lm`, `build_moe_lm`, `build_population_lm` | `input_ids`, `pad_mask`, `causal_mask` | `logits` |
| Language model that predicts several tokens ahead | `build_..._multi_token_lm` | The same | One per head |
| Image classifier | `build_..._image_classifier` | `image`, `pad_mask` | `output` |
| Image autoencoder | `build_..._image_reconstruction` | `image`, `pad_mask` | The image and its embedding |
| Image and text encoder | `build_..._image_text_contrastive` | Those of images and texts | An embedding of each |
| Policy for reinforcement learning | `build_..._rl_policy` | The observation | The policy and the value |

`summarize_network` shows the exact names of a network, and [other networks](../advanced/other_networks.md) has an example
for each. For the two families with experts the specification goes into a second one:
```python
from neubau.factories import MoeFactorySpec, build_moe_lm

moe = build_moe_lm(MoeFactorySpec(base=spec, num_experts=4))
```

## Choose the layers
`ModelFactorySpec` has the sizes, the dropout and the options of the layers. These make the default language model one in
the style of Llama:
```python
llama_style = ModelFactorySpec(
    vocab_size=100,
    d_model=64,
    num_heads=4,
    d_ff=128,
    num_encoder_layers=2,
    max_seq_len=32,
    norm_first=True,
    norm="rms",
    positional_encoding="rotary",
    embedding_scale=False,
    activation="silu",
    gated_ffn=True,
    num_kv_heads=2,
    attention_bias=False,
    ffn_bias=False,
    tie_embeddings=False,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
print(sum(parameter.numel() for parameter in build_default_lm(llama_style).parameters()))
```
[Layer options](../advanced/layer_options.md) explains each of them. For a model with published weights use its own
function, see [published models](published_models.md).

## Networks that share their parts
Pass one `FactoryState` to several factories, and they share what they have in common:
```python
from neubau.factories import FactoryState, build_default_multi_token_lm

state = FactoryState()
lm = build_default_lm(spec, state)
multi_token_lm = build_default_multi_token_lm(spec, state)
print([key for key in lm.nodes if multi_token_lm.nodes.get(key) is lm.nodes[key]])
```
```text
['input_ids', 'pad_mask', 'causal_mask', 'text_embed', 'text_pos', 'text_encoder_0', 'text_encoder_1', 'text_encoder_ln']
```
Training one of them trains the shared parts of the other, see [share parts](share_parts.md). `build_default_networks`,
`build_moe_networks` and `build_population_networks` build all six networks of a family like this:
```python
from neubau.factories import build_moe_networks

networks = build_moe_networks(MoeFactorySpec(base=spec, num_experts=4))
print(list(networks))
```
```text
['lm', 'image_cls', 'image_recon', 'rl_policy', 'image_text_contrastive', 'multi_token_lm']
```
A `FactoryState` belongs to the first specification it's used with. Another one raises a `ValueError`.

## Builders, for something in between
If a factory doesn't fit, but you don't want to link every layer either, use the **builders**. They return groups of
nodes, and functions such as `build_lm_network` link the groups. Here is a language model with a head of its own:
```python
from neubau import FullyConnectedNode, OutputNode
from neubau.builders import build_causal_body, build_lm_network, build_text_input_group

custom_lm = build_lm_network(
    input_nodes=build_text_input_group(vocab_size=100, d_model=32, max_seq_len=16),
    body_nodes=build_causal_body(d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, norm_first=True),
    output_head_nodes={
        "lm_head": FullyConnectedNode(name="lm_head", in_features=32, out_features=100),
        "logits": OutputNode(name="logits"),
    },
)
```
The [reference of the builders](../reference/api/builders.md) lists them all.

**Next:** [train the network](train.md).
