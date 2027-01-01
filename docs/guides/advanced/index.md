# User guide
Everything neubau offers beyond the [first steps](../getting_started/index.md), by what you want to do. Every guide
starts with an example that runs, then explains the choices. The guides stand on their own, so start with the one you
need.

**Design a model**

| I want to ... | Guide |
|---|---|
| Choose the attention, positions, norms, feed-forward layers and dropout of a Transformer: rotary positions, grouped-query attention, RMS norms, SwiGLU, sliding windows | [Transformer layer options](transformer_layer_options.md) |
| Give each token only a few of many feed-forward experts, or let layers share a pool of experts | [Mixtures of experts](mixtures_of_experts.md) |
| Turn a part of a graph into one node that I can reuse | [Composite nodes](composite_nodes.md) |
| Freeze one node, give it its own learning rate, run setting, statistics or notes | [Node settings](node_settings.md) |
| See the nodes, shapes, links and saved parts of a network | [Inspect a network](inspect_networks.md) |

**Train**

| I want to ... | Guide |
|---|---|
| Train faster and with less memory: versions, compilation, attention kernels, checkpointed activations | [Optimisation and speed](performance.md) |
| Put several short documents into one row instead of padding, or one prompt for several replies | [Packed documents](packed_documents.md) |
| Spread the weights over several GPUs, or put experts on GPUs of their own | [Several devices](several_devices.md) |
| Record what each node was trained on, and see how its experts and heads are used | [Training history and statistics](training_history.md) |

**Change a trained model**

| I want to ... | Guide |
|---|---|
| Fine-tune with a few small weights beside the model (LoRA) | [Low-rank adapters](low_rank_adapters.md) |
| Add new layers or experts to a model and keep one copy of it | [Extend a model](extend_a_model.md) |
| Make a trained model wider, deeper or smaller, or turn it into a mixture, without starting from zero | [Transform and grow networks](transform_and_grow.md) |

**Generate and deploy**

| I want to ... | Guide |
|---|---|
| Generate faster with the key-value cache: compiled, paged, in 8 bits, with more prompts than rows | [Faster generation](faster_generation.md) |
| Stop at a condition, continue a conversation, read log-probabilities, get several answers to one prompt | [Control the generation](control_generation.md) |
| Let a small model draft for a large one | [Speculative decoding](speculative_decoding.md) |
| Store the weights in 8 or 4 bits | [Quantisation](quantisation.md) |
| Write a file that runs without neubau | [Export](export.md) |

## Where to go from here
| I want to ... | Go to |
|---|---|
| Start from GPT-2, Llama, Mistral, Qwen or Phi with their weights | [Published models](../getting_started/published_models.md) |
| Get a complete network for text, images or reinforcement learning with one call | [Network recipes](../getting_started/network_recipes.md) |
| Look up a class, a function or a run setting | [Reference API](../reference/index.md) |
| Understand an error message | [Troubleshooting](../troubleshooting.md) |
| Know how a part works inside and why | [Core concepts](../../architecture/core_concepts/index.md) |
| See how fast neubau is next to plain PyTorch | [Speed report](../../architecture/reports/speed.md) |
| See what is planned | [Roadmap](../../planning/roadmap.md) |
