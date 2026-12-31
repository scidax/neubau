# User guide
Everything neubau offers beyond the [first steps](../getting_started/index.md), by topic. Every guide starts with an
example that works, then explains the choices.

**Build**

| Guide | For |
|---|---|
| [Layer options](layer_options.md) | The parts of open models: rotary positions, grouped-query attention, RMS norms, SwiGLU, sliding windows |
| [Mixtures of experts](mixtures_of_experts.md) | Layers in which each token uses only a few experts, and pools of experts that layers share |
| [Other networks](other_networks.md) | Images, images with text, sequence to sequence, reinforcement learning, several tokens ahead |
| [Composite nodes](composite_nodes.md) | A part of a graph as one reusable node |

**Train**

| Guide | For |
|---|---|
| [Optimisation and speed](performance.md) | Versions, systems and settings that make a network fast and small |
| [Packed documents](packed_documents.md) | Several short documents in one row instead of padding, and one prompt for several replies |
| [Several devices](several_devices.md) | Weights spread over several GPUs, experts on GPUs of their own |
| [Training history and statistics](training_history.md) | What each part was trained on, and how its experts and heads are used |

**Change a trained model**

| Guide | For |
|---|---|
| [Low-rank adapters](low_rank_adapters.md) | Fine-tuning with a few small weights (LoRA) |
| [Extend a model](extend_a_model.md) | New layers or experts beside one copy of a model |
| [Transform and grow networks](transform_and_grow.md) | Wider, deeper, pruned, or turned into a mixture |

**Generate and deploy**

| Guide | For |
|---|---|
| [Faster generation](faster_generation.md) | The key-value cache: compiled, paged, in 8 bits, with more prompts than rows |
| [Control the generation](control_generation.md) | Stop conditions, conversations, log-probabilities, several answers to one prompt |
| [Speculative decoding](speculative_decoding.md) | A small model that drafts for a large one |
| [Quantisation](quantisation.md) | Weights in 8 or 4 bits |
| [Export](export.md) | A file that runs without neubau |
