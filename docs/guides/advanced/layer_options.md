# Layer options
What the options of the Transformer layers do and when to use them. They are the building blocks of GPT-2, Llama, Mistral,
Qwen and Phi.

- [Where to set them](#where-to-set-them)
- [Which model uses what](#which-model-uses-what)
- [Positions](#positions)
- [Attention](#attention)
- [Norms and feed-forward layers](#norms-and-feed-forward-layers)
- [Dropout](#dropout)

## Where to set them
In the specification of a [factory](../getting_started/ready_made_networks.md), or directly at a layer:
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
The options change what a layer computes and which weights it has, so they are saved with it. The dense family and the
one with mixtures take them all. The population family refuses those for attention, norms and gates.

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

To load one of these models with its weights, use its own function, which sets everything (see
[published models](../getting_started/published_models.md)).

## Positions
| `positional_encoding` | What it does |
|---|---|
| `"sinusoidal"` | Adds a fixed table to the embeddings. The default |
| `"learned"` | Adds a table that is trained, as in GPT-2 |
| `"rotary"` | Turns the queries and keys by their position, as in most models of today. It adds nothing to the embeddings |
| `"none"` | No positions at all |

With rotary positions there are three more options:
- `rotary_base`: 10,000 by default. Larger values suit longer contexts
- `rotary_scaling`: stretches the positions for longer contexts than the model was trained on, for example
  `RotaryScaling("linear", factor=2.0)`. The kinds are `linear`, `llama3`, `dynamic`, `yarn` and `longrope`, as in
  Transformers
- `rotary_dim`: turns only the first features of each head, as Phi-4-mini does

`embedding_scale=True`, the default, multiplies the embeddings by the root of `d_model`. GPT-2 and Llama don't do that.

## Attention
| Option | What it does | Why |
|---|---|---|
| `num_kv_heads` | Several query heads share one key and value head (grouped-query attention) | A smaller [cache](faster_generation.md) and fewer weights |
| `head_dim` | The size of a head, if it isn't `d_model / num_heads` | Qwen3 needs it |
| `qk_norm` | Normalises queries and keys | More stable training |
| `sliding_window` | Each token sees only the last positions | Cheaper long contexts, with `attention_kernel="flex"` or a [rolling cache](faster_generation.md#long-contexts-with-sliding-windows) |
| `sliding_window_layers` | Which layers have the window, by index | Models that mix both kinds |
| `attention_bias`, `attention_out_bias` | Biases of the projections | |

## Norms and feed-forward layers
- `norm_first=True` puts the norms before the attention and the feed-forward layers (pre-norm). Deep networks train more
  stably that way, and [adding layers](transform_and_grow.md) later keeps the outputs exactly
- `norm="rms"` uses RMS norms, which are cheaper than layer norms and work as well
- `gated_ffn=True` multiplies the hidden units with a gate. With `activation="silu"` this is SwiGLU. The gate adds
  weights, so models with it usually choose a smaller `d_ff`: 8/3 instead of 4 times `d_model`
- `tie_embeddings=False` gives the output its own weights instead of those of the embedding

## Dropout
| Option | Where | Default |
|---|---|---|
| `embedding_dropout_p` | On the embeddings | 0 |
| `attention_dropout_p` | On the attention weights | 0.1 |
| `ffn_dropout_p` | Between the two feed-forward layers | 0.1 |
| `residual_dropout_p` | On the outputs of attention and feed-forward layers | The value of `ffn_dropout_p` |

These are the defaults of `ModelFactorySpec`. Mixtures and populations have 0 and set theirs in their own specification.
Large language models train without attention dropout, and [flex attention](performance.md#attention) needs it to be 0.
