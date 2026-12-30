# Other networks
neubau isn't only for language models. The factories also build networks for images, for images with text, for
reinforcement learning, and language models that predict several tokens ahead.

- [Classify images](#classify-images)
- [Reconstruct images](#reconstruct-images)
- [Images and text](#images-and-text)
- [Reinforcement learning](#reinforcement-learning)
- [Several tokens ahead](#several-tokens-ahead)
- [Sequence to sequence](#sequence-to-sequence)

All examples use the dense family. Those with [experts](mixtures_of_experts.md) have the same functions with `moe` or
`population` in the name. The examples share one specification:
```python
import torch

from neubau.factories import ModelFactorySpec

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
For a convolutional network link the nodes yourself, as in [build a network](../getting_started/build_a_network.md#link-them)
or the [MNIST example](../getting_started/train.md#a-complete-example).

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
the two from groups of nodes, see the [reference of the builders](../reference/api/builders.md).
