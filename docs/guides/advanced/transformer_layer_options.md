# Transformer layer options
The choices that make a Transformer a GPT-2, a Llama or a Qwen: how it knows the positions of its tokens, how its
attention works, which norms and feed-forward layers it has, and where it drops activations. This page says what each
option does, when to use it, and which published model uses what.

- [What do I set for ...](#what-do-i-set-for)
- [Where to set them](#where-to-set-them)
- [Which model uses what](#which-model-uses-what)
- [Positions](#positions)
- [Attention](#attention)
- [Norms](#norms)
- [Feed-forward layers](#feed-forward-layers)
- [Embeddings and the output](#embeddings-and-the-output)
- [Dropout](#dropout)
- [All options and their defaults](#all-options-and-their-defaults)

A Transformer layer has two parts. The **attention** lets every token read from other tokens, and the **feed-forward
layers** then work on each token alone. A **norm** keeps the numbers of each part in range, and the result of each part
is added to its input (the residual stream). The embeddings in front of the first layer turn tokens into vectors, and
the positions say where each token stands. Every option below changes one of these parts.

## What do I set for ...
| I want ... | Set | More |
|---|---|---|
| A layer like those of Llama, Mistral or Qwen | `norm_first=True`, `norm="rms"`, `positional_encoding="rotary"`, `activation="silu"`, `gated_ffn=True` and no biases | [Which model uses what](#which-model-uses-what) |
| A layer like GPT-2's | `norm_first=True`, `positional_encoding="learned"`, `activation="gelu_tanh"` | [Which model uses what](#which-model-uses-what) |
| Rotary positions (RoPE) | `positional_encoding="rotary"` | [Positions](#positions) |
| Contexts longer than those of the training | `rotary_scaling` | [Positions](#positions) |
| A smaller cache and fewer weights in the attention (grouped-query attention, GQA) | `num_kv_heads` | [Attention](#attention) |
| Cheaper long contexts (sliding-window attention) | `sliding_window` | [Attention](#attention) |
| Deep networks that train stably | `norm_first=True`, `qk_norm=True` | [Norms](#norms), [Attention](#attention) |
| RMS norms (RMSNorm) | `norm="rms"` | [Norms](#norms) |
| SwiGLU | `activation="silu"`, `gated_ffn=True` | [Feed-forward layers](#feed-forward-layers) |
| An output layer with its own weights | `tie_embeddings=False` | [Embeddings and the output](#embeddings-and-the-output) |
| Less overfitting on little data, or no dropout at all | The four dropout rates | [Dropout](#dropout) |

## Where to set them
In the specification of a [network recipe](../getting_started/network_recipes.md), which gives them to every layer it
builds, or directly at a layer you link yourself:
```python
import torch

from neubau import CausalEncoderLayer
from neubau.factories import ModelFactorySpec, build_default_lm

spec = ModelFactorySpec(
    vocab_size=100, d_model=64, num_heads=4, d_ff=128, max_seq_len=32,
    norm_first=True, norm="rms", positional_encoding="rotary", embedding_scale=False,
    activation="silu", gated_ffn=True, num_kv_heads=2, attention_bias=False, ffn_bias=False,
    attention_dropout_p=0.0, ffn_dropout_p=0.0,
)
lm = build_default_lm(spec)

layer = CausalEncoderLayer(
    name="layer", d_model=64, num_heads=4, d_ff=128, activation="silu", norm_first=True,
    norm="rms", rotary=True, gated_ffn=True, num_kv_heads=2, attention_bias=False, ffn_bias=False,
)
```
- **They belong to the node.** They change what a layer computes and which weights it has, so they are saved with it and
  can't change afterwards. To change how a layer computes without changing its results, see the
  [run settings](../reference/run_settings.md)
- **Layers of one network can differ.** Build them one by one, or swap one with
  [`replace_node`](../getting_started/build_a_network.md#change-a-network)
- **The dense family and the one with mixtures take them all.** The population family refuses those for attention, norms
  and gates
- **The defaults differ.** `ModelFactorySpec` has dropout and GELU by default, the layer classes no dropout and ReLU. The
  [table at the end](#all-options-and-their-defaults) has those of the specification

## Which model uses what
| Option | GPT-2 | Llama | Mistral | Qwen3 |
|---|---|---|---|---|
| `positional_encoding` | `"learned"` | `"rotary"` | `"rotary"` | `"rotary"` |
| `norm_first` | `True` | `True` | `True` | `True` |
| `norm` | `"layer"` | `"rms"` | `"rms"` | `"rms"` |
| `activation`, `gated_ffn` | `"gelu_tanh"`, `False` | `"silu"`, `True` | `"silu"`, `True` | `"silu"`, `True` |
| `num_kv_heads` | All heads | Fewer than `num_heads` | Fewer than `num_heads` | Fewer than `num_heads` |
| `qk_norm` | `False` | `False` | `False` | `True` |
| `sliding_window` | None | None | In the first version, 4096 | None |
| `attention_bias`, `ffn_bias` | `True` | `False` | `False` | `False` |
| `embedding_scale` | `False` | `False` | `False` | `False` |

To load one of these models with its weights, use its own function, which sets everything (see
[published models](../getting_started/published_models.md)).

## Positions
Attention alone doesn't know the order of the tokens. `positional_encoding` chooses how the network learns it:

| `positional_encoding` | What it does | When |
|---|---|---|
| `"sinusoidal"` | Adds a fixed table of waves to the embeddings. The default | Small models, nothing to train |
| `"learned"` | Adds a table that is trained, as in GPT-2 | To match GPT-2 |
| `"rotary"` | Turns the queries and keys by their position (RoPE). It adds nothing to the embeddings | Language models of today. Attention then depends on the distance between tokens |
| `"none"` | No positions at all | Inputs without an order, or positions of your own |

With rotary positions there are three more options:
- `rotary_base`: 10,000 by default. Larger values suit longer contexts
- `rotary_scaling`: stretches the positions for longer contexts than the model was trained on, for example
  `RotaryScaling("linear", factor=2.0)`. The kinds are `linear`, `llama3`, `dynamic`, `yarn` and `longrope`, as in
  Transformers
- `rotary_dim`: turns only the first features of each head, as Phi-4-mini does

A layer you build yourself takes `rotary=True` instead of `positional_encoding`, which belongs to the inputs.

## Attention
| Option | What it does | Why |
|---|---|---|
| `num_heads` | The number of heads, each of which reads from the other tokens in its own way | More heads look at more things at once, each with fewer features |
| `num_kv_heads` | Several query heads share one key and value head (grouped-query attention) | A smaller [cache](faster_generation.md) and fewer weights |
| `head_dim` | The size of a head, if it isn't `d_model / num_heads` | Qwen3 needs it |
| `qk_norm` | Normalises queries and keys before they are compared | More stable training |
| `sliding_window` | Each token sees only the last positions | Cheaper long contexts, with `attention_kernel="flex"` or a [rolling cache](faster_generation.md#long-contexts-with-sliding-windows) |
| `sliding_window_layers` | Which layers have the window, by index | Models that mix both kinds |
| `attention_bias`, `attention_out_bias` | Biases of the projections | Llama, Mistral and Qwen leave them out |

Which kernel computes the attention is a run setting and no option of the layer, see
[optimisation and speed](performance.md#attention).

## Norms
- `norm_first=True` puts the norms before the attention and the feed-forward layers (pre-norm) instead of after them.
  Deep networks train more stably that way, and [adding layers](transform_and_grow.md) later keeps the outputs exactly.
  All published models here use it. The default is `False`, the layout of the first Transformer
- `norm="rms"` uses RMS norms, which have no shift and no bias. They are cheaper than layer norms and work as well
- `norm_eps` is the small number that keeps the norm from dividing by zero. Change it only to match a published model

## Feed-forward layers
- `d_ff` is the number of hidden units. The usual size is 4 times `d_model`
- `activation` is `"relu"`, `"gelu"`, `"gelu_tanh"` (GPT-2's faster form of GELU) or `"silu"`
- `gated_ffn=True` multiplies the hidden units with a gate. With `activation="silu"` this is SwiGLU. The gate adds
  weights, so models with it usually choose a smaller `d_ff`: 8/3 instead of 4 times `d_model`
- `ffn_bias=False` leaves out the biases, as Llama, Mistral and Qwen do

For feed-forward layers of which each token uses only a few, see [mixtures of experts](mixtures_of_experts.md).

## Embeddings and the output
- `embedding_scale=True`, the default, multiplies the embeddings by the root of `d_model`, as the first Transformer
  did. GPT-2 and Llama don't
- `tie_embeddings=True`, the default, uses the embedding as the output layer too, which saves `vocab_size * d_model`
  weights. `False` gives the output its own weights
- `padding_idx` names a padding token whose embedding stays zero. The default trains every token, as the padding mask
  already hides padding

## Dropout
Dropout sets random activations to zero while training, which works against overfitting on little data.

| Option | Where | Default |
|---|---|---|
| `embedding_dropout_p` | On the embeddings | 0 |
| `attention_dropout_p` | On the attention weights | 0.1 |
| `ffn_dropout_p` | Between the two feed-forward layers | 0.1 |
| `residual_dropout_p` | On the outputs of attention and feed-forward layers | The value of `ffn_dropout_p` |

- **These are the defaults of `ModelFactorySpec`.** Mixtures and populations have 0 and set theirs in their own
  specification
- **Large language models of today train without dropout**
- **[Flex attention](performance.md#attention) needs** `attention_dropout_p=0`
- **Evaluation switches dropout off:** `network.eval()`, as with every PyTorch module

## All options and their defaults
The defaults are those of `ModelFactorySpec`, which build a small Transformer in the layout of the first one.

| Option | Default | Section |
|---|---|---|
| `positional_encoding` | `"sinusoidal"` | [Positions](#positions) |
| `rotary_base`, `rotary_scaling`, `rotary_dim` | 10,000, `None`, `None` | [Positions](#positions) |
| `num_heads`, `num_kv_heads`, `head_dim` | 2, `None`, `None` | [Attention](#attention) |
| `qk_norm` | `False` | [Attention](#attention) |
| `sliding_window`, `sliding_window_layers` | `None`, `None` | [Attention](#attention) |
| `attention_bias`, `attention_out_bias` | `True`, that of `attention_bias` | [Attention](#attention) |
| `norm_first`, `norm`, `norm_eps` | `False`, `"layer"`, 1e-5 | [Norms](#norms) |
| `d_ff`, `activation`, `gated_ffn`, `ffn_bias` | 16, `"gelu"`, `False`, `True` | [Feed-forward layers](#feed-forward-layers) |
| `embedding_scale`, `tie_embeddings`, `padding_idx` | `True`, `True`, `None` | [Embeddings and the output](#embeddings-and-the-output) |
| `embedding_dropout_p`, `attention_dropout_p`, `ffn_dropout_p`, `residual_dropout_p` | 0, 0.1, 0.1, `None` | [Dropout](#dropout) |

The [reference of the factories](../reference/api/factories.md) has every field of the specification, and the
[reference of the nodes](../reference/api/nodes.md) the arguments of the layers.

**Next:** [mixtures of experts](mixtures_of_experts.md) for the feed-forward layers, or [node settings](node_settings.md) for what
you can set for a single node after it's built.
