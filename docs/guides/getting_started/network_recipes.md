# Network recipes
Complete networks from one call. A recipe takes a specification, the sizes and options you choose, and returns a network
with every node linked: language models, vision Transformers, networks for images with text and policies for
reinforcement learning. This page has an example for each, and shows how to choose their layers and let several of them
share parts.

- [The recipes](#the-recipes)
- [A language model](#a-language-model)
- [Classify images](#classify-images)
- [Reconstruct images](#reconstruct-images)
- [Images and text](#images-and-text)
- [Reinforcement learning](#reinforcement-learning)
- [Several tokens ahead](#several-tokens-ahead)
- [Sequence to sequence](#sequence-to-sequence)
- [Dense, with mixtures, or with a pool of experts](#dense-with-mixtures-or-with-a-pool-of-experts)
- [Choose the layers](#choose-the-layers)
- [Networks that share their parts](#networks-that-share-their-parts)
- [Builders, for something in between](#builders-for-something-in-between)

## The recipes
| Network | Recipe | Inputs | Output |
|---|---|---|---|
| [Language model](#a-language-model) | `build_default_lm` | `input_ids`, `pad_mask`, `causal_mask` | `logits` |
| [Several tokens ahead](#several-tokens-ahead) | `build_default_multi_token_lm` | The same | One per head |
| [Image classifier](#classify-images) | `build_default_image_classifier` | `image`, `pad_mask` | `output` |
| [Image autoencoder](#reconstruct-images) | `build_default_image_reconstruction` | `image`, `pad_mask` | The image and its embedding |
| [Images and text](#images-and-text) | `build_default_image_text_contrastive` | Those of images and texts | An embedding of each |
| [Policy](#reinforcement-learning) | `build_default_rl_policy` | `states` | The policy and the value |
| [Sequence to sequence](#sequence-to-sequence) | `build_seq2seq_transformer_network` | Groups of nodes | What its head returns |

Each of the first six comes in [three families](#dense-with-mixtures-or-with-a-pool-of-experts): dense, with a mixture
of experts in each layer, or with one pool of experts for all layers. To load GPT-2, Llama, Mistral, Qwen or Phi with
their weights, see [published models](published_models.md).

## A language model
A recipe is a function that takes a specification and returns a network with all nodes linked. neubau calls these
functions **factories**:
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

The other recipes read more of the specification: the size of the images and their patches, the number of classes, and
the observations and actions of a policy. The examples below share this one:
```python
spec = ModelFactorySpec(
    vocab_size=100, d_model=32, num_heads=4, d_ff=64, num_encoder_layers=2, max_seq_len=16,
    image_size=(32, 32), patch_size=8, in_channels=3, num_classes=10,
    rl_obs_dim=4, rl_num_actions=2, mtp_head_offsets=(1, 2, 3),
)
```

## Classify images
A vision Transformer cuts the image into patches and treats them like tokens. `pad_mask` can hide patches, here none of the
16:
```python
from neubau.factories import build_default_image_classifier

classifier = build_default_image_classifier(spec)
images, no_padding = torch.randn(2, 3, 32, 32), torch.zeros(2, 16, dtype=torch.bool)
print(classifier(image=images, pad_mask=no_padding)["output"].shape)
```
```text
torch.Size([2, 10])
```
For a convolutional network link the nodes yourself, as in [build a network](build_a_network.md#link-them)
or the [MNIST example](train.md#a-complete-example).

## Reconstruct images
An autoencoder returns the image and the embedding it squeezed it into:
```python
from neubau.factories import build_default_image_reconstruction

outputs = build_default_image_reconstruction(spec)(image=images, pad_mask=no_padding)
print({name: tuple(output.shape) for name, output in outputs.items()})
```
```text
{'reconstruction': (2, 3, 32, 32), 'image_embedding': (2, 32)}
```

## Images and text
This network embeds an image and a text into the same space, as CLIP does. Train it so that matching pairs are close:
```python
from neubau.factories import build_default_image_text_contrastive
from neubau.utils import make_causal_mask

model = build_default_image_text_contrastive(spec)
length = model.nodes["input_ids"].schema[0]
outputs = model(
    image=images,
    image_pad_mask=no_padding,
    input_ids=torch.randint(0, 100, (2, length)),
    text_pad_mask=torch.zeros(2, length, dtype=torch.bool),
    text_causal_mask=make_causal_mask(length),
)
similarity = outputs["image_embedding"] @ outputs["text_embedding"].T
print(similarity.shape)
```
```text
torch.Size([2, 2])
```
The texts are one token shorter than `max_seq_len`, since the network adds a token of its own that collects the meaning.

## Reinforcement learning
The policy takes observations and returns the log-probabilities of the actions:
```python
from neubau.factories import build_default_rl_policy

policy = build_default_rl_policy(spec)
log_probs = policy(states=torch.randn(8, 4))["log_probs"]
actions = torch.distributions.Categorical(logits=log_probs).sample()
print(log_probs.shape, actions.shape)
```
```text
torch.Size([8, 2]) torch.Size([8])
```

## Several tokens ahead
This language model has one head per distance in `mtp_head_offsets`. The first predicts the next token, the second the one
after it, and so on:
```python
from neubau.factories import build_default_multi_token_lm

outputs = build_default_multi_token_lm(spec)(
    input_ids=torch.randint(0, 100, (2, 16)),
    pad_mask=torch.zeros(2, 16, dtype=torch.bool),
    causal_mask=make_causal_mask(16),
)
print({name: tuple(output.shape) for name, output in outputs.items()})
```
```text
{'multi_token_logits_0': (2, 16, 100), 'multi_token_logits_1': (2, 16, 100), 'multi_token_logits_2': (2, 16, 100)}
```

## Sequence to sequence
An encoder reads the source, and a decoder writes the target, as in translation. `build_seq2seq_transformer_network` links
the two from groups of nodes, see [builders](#builders-for-something-in-between) below.

## Dense, with mixtures, or with a pool of experts
Every recipe above builds a dense Transformer. Two more families have the same six recipes:
- **moe:** each layer has a [mixture of experts](../advanced/mixtures_of_experts.md), of which every token uses two.
  The functions are `build_moe_lm`, `build_moe_image_classifier` and so on
- **population:** all layers share one pool of experts. The functions are `build_population_lm` and so on

Their specification wraps the one of the dense family:
```python
from neubau.factories import MoeFactorySpec, build_moe_lm

moe = build_moe_lm(MoeFactorySpec(base=spec, num_experts=4))
```
`summarize_network` shows the exact names of the nodes, inputs and outputs of any of them.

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
[Transformer layer options](../advanced/transformer_layer_options.md) explains each of them. For a model with published weights use its own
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
Training one of them trains the shared parts of the other, see [shared nodes](shared_nodes.md). `build_default_networks`,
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

**Next:** [train the network](train.md), or look up every recipe and specification in the
[reference of the factories](../reference/api/factories.md).
