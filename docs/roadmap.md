# Roadmap

Work planned for NEUBAU after 0.2.0. The roadmap says what is planned, not when. An item moves to
the [changelog](https://github.com/scidax/neubau/blob/main/CHANGELOG.md) once a release contains
it. While the version is below 1.0, planned work may change the API and the save format.

## Planned

### Models on several devices

The nodes of a network share one device today, and `Network.device` checks this. Data parallelism
works through PyTorch's `DistributedDataParallel`, since a `Network` is a `torch.nn.Module`, but
then every process holds the whole model. Distributed computation is planned for an upcoming
release:

- **Experts on several devices.** The experts of one mixture are placed on different GPUs. Each
  block of tokens goes to the device that holds its expert, and the outputs come back. The grouped
  expert dispatch already has the place for this, `SparseTopKMoELayerNode._run_expert_class`.
  Routing, the capacity limit and the combination of the outputs stay as they are.
- **Sharded weights.** The weights are spread across processes and gathered for each forward pass,
  for models larger than one GPU's memory. Each node is still saved and loaded on its own.

The [architecture notes](architecture.md#attention-expert-and-memory-options) describe where both
plug into the grouped dispatch.

### Run settings in threads and in compiled wrappers

Before each call, the outermost network writes its run settings into its nodes (see
[Run settings](architecture.md#run-settings)). This has two limits today, and both apply only when
networks that share nodes run them with different settings:

- Such networks must not run in several threads at once, since one thread can replace the settings
  another one is running with.
- A network wrapped with `torch.compile(network)` does not set them on its compiled calls, so its
  nodes run with the values they last held. A network compiled in place with `network.compile()`
  sets them on every call, and `Network.apply_run_settings()` sets them by hand.

Planned: nodes read the settings of the running forward pass from state that belongs to the thread,
not from their own attributes. Networks that share nodes can then run in parallel threads with
different settings, and a wrapped network runs with its own. The first step is to check how
`torch.compile` handles that lookup inside a single compiled graph.

### Layer types of open models, and their weights

- **More layer types**, as options of the existing layers, builders and factories: rotary
  positions, SwiGLU feed-forward layers, QK-norm and grouped-query attention.
- **Published weights**, GPT-2's first. 0.2.0 builds GPT-2's layout and parameter count with
  `build_default_lm`; an option for GPT-2's dropout is still missing (0.1 on the embeddings, none
  between the feed-forward layers). A model loaded with GPT-2's weights should give GPT-2's outputs
  up to rounding, which tests the layout from end to end.

### Text generation

A key-value cache as a mode of causal attention, so that every causal NEUBAU model generates one
token per step without computing the whole sequence again. A cache of fixed size and one compiled
step per token keep generation fast. Mixtures whose capacity limit depends on how many tokens they
see need a rule of their own. Reinforcement learning, and evaluation that reads generated answers,
spend most of their time generating.

### Speed

- **The device check once, not on every call.** In eager mode, `Network.forward` checks that its
  inputs are on the network's device, and `Network.device` walks every parameter for it on each
  call. With tiny layers on one CPU thread, that is about 14 % of a 12-layer model's forward pass.
  Planned: work out the device when the structure changes or the network moves, and still catch a
  node moved on its own.
- **A speed test per release**: the time of a forward pass against the same model in plain PyTorch,
  graph breaks under `torch.compile` and peak memory, recorded for each version, so that a slowdown
  shows before a release.

### Node transformations

Operations that change a trained node: widen a layer, deepen a stack with blocks that start at zero
output, split an expert, turn a dense feed-forward layer into a mixture of experts, and prune groups
of neurons; and conversions between layer types, such as learned to rotary positions or post-norm to
pre-norm. Each says whether it keeps the node's function exactly, and comes with a test that
measures how far the outputs move. Approximate ones need a short repair by training. Growing a
model from smaller ones and turning a dense model into a mixture both build on them.

### Per-node statistics and history

For each saved node state: the state it was trained from, the data sources and tasks that trained
it, and how many tokens. NEUBAU's state IDs already identify each saved state, so the history can
refer to them. During training, statistics per node, such as how many tokens each expert received.

### Mixture-of-experts layers in one compiled graph

Token-routed mixture and population layers break the graph under `torch.compile`, since the number
of tokens per expert depends on the data; in a compiled network their dispatch runs eagerly.
Planned: these layers compile into the same graph as the rest of the model. One way is a dispatch
with blocks of a fixed size per expert, filled up to the capacity limit, at the cost of computing on
the filler.
