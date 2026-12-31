# Core concepts
The concepts neubau is built on, one page per part: how it works inside, why it's implemented that way, what was tried
instead, and what it costs. These pages go into detail and are meant for reading up on one part, not from front to
back. The ideas behind all of them are in the [principles](../principles.md).

**The graph**

| Page | Explains |
|---|---|
| [Nodes](nodes.md) | The contract of a node, shapes and ports, nodes that hold other nodes, composite nodes |
| [Networks](networks.md) | The graph, shared nodes, `torch.compile`, devices, sharded weights |
| [Run settings](run_settings.md) | How a network runs its nodes with its own settings, also in several threads |
| [Builders, factories and published weights](factories.md) | How whole networks are put together, and where the weights of GPT-2, Llama and Phi-3 go |

**The layers**

| Page | Explains |
|---|---|
| [Attention and layers](attention.md) | Padding, checkpointing, packed documents, the options of open models |
| [Mixtures of experts](mixtures.md) | The three ways to send tokens to experts, and experts on devices of their own |

**Generation and inference**

| Page | Explains |
|---|---|
| [The key-value cache](key_value_cache.md) | Buffers, paging, compiled steps, attention kernels, 8 bits |
| [Generation](generation.md) | Continuous batching, stopping and going on, speculative decoding, generation without a cache |
| [Weight-only quantisation](quantisation.md) | The 8-bit and 4-bit formats, outlier features, fitted scales, export |

**Changing and saving models**

| Page | Explains |
|---|---|
| [Low-rank adapters](low_rank_adapters.md) | How adapters live beside a layer and what they refuse |
| [Transforming and growing trained networks](transformations.md) | Copies instead of edits, exact and approximate changes, extensions beside one copy of a model |
| [Persistence](persistence.md) | IDs, digests, file formats, histories, checkpoints |
