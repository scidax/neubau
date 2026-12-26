# NEUBAU architecture

This document describes the internal architecture of `neubau`. It is intended
for repository developers and coding agents extending or reviewing the framework.

The core abstraction stack is:

```text
Checkpoint
  -> references one or more Networks
Network
  -> connects and references Nodes
Node
  -> owns computation, parameters, and optional child Nodes
```

Builders assemble repeatable node groups and graph templates. Factories apply user-provided specifications to those builders and coordinate sharing across complete network families.

## Design principles

NEUBAU stands for *Neuronaler Baukasten*, German for "neural construction kit". It applies the
idea of a construction kit to model architecture: small, understandable components should
combine into larger systems without losing their identity. These principles shape the design,
and the [architectural invariants](#architectural-invariants) at the end of this document keep
changes in line with them:

- **PyTorch-native:** parameters, devices, training mode, forward execution, and optimisers use
  standard PyTorch behaviour.
- **Node-centric:** computation and parameter ownership live in self-contained nodes.
- **Explicit graphs:** connections, input ports, output ports, and execution order are
  inspectable rather than hidden in a monolithic forward method.
- **Composition over duplication:** nodes and subgraphs can be shared or nested to build larger
  architectures from existing parts.
- **Persistence by ownership:** each node stores its own configuration and weights; networks
  and checkpoints reference those persisted components.
- **Small reusable construction tools:** builders standardise graph assembly, while factories
  turn user-facing specifications into complete model families.

## Nodes

### Foundational building block

`Node` in `neubau.node_types.base_node` is the foundational computation unit; every core node type extends this contract.

A node has:

- A human-readable `name` used for graph inputs, outputs, and diagnostics.
- A stable `object_id` used by persistence to identify the logical object.
- An optional `torch.nn.Module` in `model`.
- A `trainable` flag describing whether the node owns trainable computation.
- Input and output schemas for graph validation.
- Optional callable behaviour or an overridden `__call__` implementation.
- Persistence configuration, metadata, and a content-derived state identity.
- Optional child nodes for hierarchical ownership.

Nodes return tuples. Tuple positions are output ports, which lets one node expose one or
many values to downstream connections. The base implementation either executes `func`
or passes one input through unchanged.

### Self-contained computation

A node is a self-contained computational block, not necessarily one neural-network
layer. Its scope can range from a small operation to a complete subsystem.

Common forms include:

- A wrapper around one PyTorch module, such as `FullyConnectedNode`.
- A larger module composed from attention, normalisation, and feed-forward layers, such
  as `EncoderLayer`.
- A parameter-free tensor transformation, such as `FlattenNode`.
- A plain function wrapped by `Node(name=..., func=...)`.
- A coordinator that delegates work to child routers or experts.
- A `CompositeNode` that exposes an entire internal `Network` as one outer graph node.

Trainable nodes assign their PyTorch module to `self.model` and set
`self.trainable = True`. `Network` recursively registers node and child-node modules so
standard PyTorch parameter discovery, device movement, and train/eval mode propagation
work across the hierarchy.

### Schemas and ports

Schemas describe one sample and omit the batch dimension. For example, an image input
schema is `[channels, height, width]`, while a sequence representation is
`[sequence_length, hidden_size]`.

When graph connections change, the network computes a topological order and configures
schemas from inputs to outputs. Nodes implement `configure_from_schema` for one input or
`configure_from_schemas` for multiple input ports. A node must validate the shape
contract it depends on and return one schema per output port.

Core nodes default to strict schema reuse. Reusing one node in incompatible graph
positions raises rather than silently reconfiguring it. This protects shared parameters
from being applied with conflicting interfaces.

A wildcard dimension (`WILDCARD_DIM`, `-1`) matches any size in this comparison, in
either direction: a node first configured with `[8, 16]` can be reused where its input is
`[-1, 16]`, and the other way round, so a fixed-length training network and an
any-length network can share the same nodes. Concrete sizes and ranks must still agree.
The node keeps the interface of its first configuration, so it persists with one state
ID in every network, and each network passes its own schemas downstream.

Schema propagation is transactional across each node hierarchy. Validation computes a
candidate interface and restores every affected node and child when configuration fails,
so rejected shared-node reuse cannot alter an already-valid network.

A node that only one network uses is no shared node: when that network's links change its
interface, such as an optional port linked after the others, the node takes the new interface.
The check above applies once another network uses the node too.

An `InputNode` made with `optional=True` may be left out of a call, or given as None. Its
schema is configured as any input's, but in a call without it the ports it links to receive
None, so only ports that take None may follow it: the document index of a causal layer and of a
positional encoding (see "Packed documents" below). An input that is not optional saves as
before, so its state ID does not change.

### Hierarchical composition

Nodes can own other nodes. This creates a hierarchy without requiring child nodes to
appear as independent vertices in the parent network graph.

Examples include:

- `EncoderLayer` owning an MoE feed-forward child.
- `EncoderLayer` holding the layer whose attention and norms it computes with (`shared_layer`).
- An MoE layer owning a gating node and expert nodes.
- A population layer owning shared routing and expert nodes.
- `CompositeNode` exposing the nodes of an internal network as children.

Causal encoder layers require explicit padding and causal-mask ports. Causal population
layers attend with the causal mask, then route each valid token on its own to feed-forward
experts of their shared pool, which see one token at a time. Routing and expert execution
therefore cannot use future token state for an earlier output, with one exception that
all token-routed mixtures share: with a capacity limit, an expert that is offered more
tokens than it takes drops those with the lowest combine weights in the whole batch, so a
later token can decide whether an earlier one is dropped. With `capacity_factor=0` a mixture
has no limit, and causality holds without exception; the builders, `MoeFactorySpec` and
`PopulationFactorySpec` take it (default 1.25).

The child-node contract consists of two methods:

- `child_nodes()` returns directly owned child nodes in deterministic order.
- `include_own_parameters_with_children()` states whether the parent has parameters in
  addition to its children.

This distinction prevents double-counting when a coordinator's `model` is only an
aggregate view over child modules. Recursive module registration, parameter collection,
freezing, device inspection, cloning, identity duplication, visualisation, and
persistence all depend on the same hierarchy. Runtime consumers use the shared,
identity-deduplicated `walk_child_nodes` traversal so shared or cyclic references do not
recurse indefinitely.

Persistence records direct children positionally rather than deduplicating them. If one
child occupies multiple slots, each slot is stored while the load cache restores every
repeated reference to the same in-memory object.

Child nodes retain independent object and state identities. They can therefore be saved,
loaded, shared, inspected, and versioned separately from their parent.

A child node need not run inside its parent: a parent may hold one for its weights alone, as a
tied output head holds its embedding node. An encoder layer built with a `shared_layer`, another
encoder layer with the same attention and norm options, is the second case. It has no attention
and no norms of its own: `self_attn`, `norm1` and `norm2` read the shared layer's modules at
every use, its own `model` holds none of their weights, and the shared layer is its last child
node, after an `ffn_node`. Parameter collection, module registration, devices, freezing and
persistence therefore reach those weights once, through the child, and a layer that differs from
another in its feed-forward part alone saves a reference to that layer's state in place of a
second copy of its attention and norms. The weights are shared, not copied: training them,
folding adapters into them or quantising them changes them for every layer that computes with
them, low-rank adapters added to a sharing layer attach to the shared modules, and `clone()` of
a sharing layer shares the same layer, as it shares an `ffn_node`. The shared layer stays whole
in memory, its own feed-forward weights included, which the sharing layer never runs. The shared
modules cannot be assigned on the sharing layer, which raises a `ValueError`; `unshare_layer()`
gives it copies of its own, and `share_layer(layer)` makes a layer give up its own for another's.
What the modules do not hold stays the sharing layer's own: `norm_first`, the feed-forward
options, the residual dropout, a sliding window. Population layers keep their own attention. A
node names the child nodes it holds without running them with `idle_child_nodes()`, and what
follows a forward pass leaves them out: the key-value cache holds keys and values for the layers
a network runs, and a network's statistics count and list those layers, so a shared layer that
only stands behind a sharing one gets no buffers and no counters, and does not take the name it
has in common with the layer made from it.

### Composite nodes

`CompositeNode` wraps an internal `Network` behind a node interface. Named internal
inputs and outputs become the composite's ordered ports. This allows a graph section to
be treated as one reusable component while retaining the internal network's structure.

`Network.lock()` can collapse an existing connected subgraph into a `CompositeNode`. It
derives boundary ports, creates the internal network, and rewires the outer graph. The
locked nodes move into the composite as they are, not copied, so modules they share with
nodes outside it stay shared. Boundary inputs that were optional, such as `documents`, stay
optional, and the internal network takes the network's training mode. A selection that a path
leaves and comes back into raises a `ValueError` before anything changes, since the composite
would have to run before and after itself, and so do a node keyed or named like one of the
composite's ports (`__in_0`, `__out_0` and so on) and a sharded network.

### Attention, expert and memory options

These options choose how a layer computes. They leave its weights unchanged, so a
checkpoint loads with any setting of them. They are run settings, which the network sets on
its nodes (see "Run settings" below).

`SparseTopKMoELayerNode` sorts its token-expert pairs by expert (`dispatch="grouped"`, the
default), so each expert's pairs form a contiguous block. In bfloat16, plain `FFNExpertNode`
experts whose modules run their own `forward` without hooks form classes by their settings: sizes,
activation, dropout, gating, biases, and train or eval mode. A gated expert's gate and up
projections are one weight, so its class runs in the same two multiplications as a dense one. The
experts of a class with two or more members run in two grouped matrix multiplications on their
stacked weights; every other expert runs its own module on its block. The weights stay owned by the
expert nodes, so the child-node contract above and per-node persistence are unchanged.
`dispatch="loop"` runs the experts in turn, as 0.1.0 did.

The grouped path stacks the weights of each class once per forward pass of the outermost
network, casting them to bfloat16 as it copies them: with float32 weights that reads 4 and
writes 2 bytes per expert parameter. The calls of the pass that run the same weights share
the stack, and backward keeps it: 2 × experts × `d_model` × expert `d_ff` × 2 bytes per class
and pass, however many layers call the mixture. Backward hands each expert its slice of the
stack's gradient, so each expert's parameters keep their own gradients, and an expert that no
call of the pass routed tokens to gets none. A shared stack sums the layers' gradients in
bfloat16 before casting them to the weights' dtype, as autocast's cast cache does for the
loop. Under autocast the loop likewise keeps one bfloat16 copy of each expert's weights per
forward pass, from that cache. A mixture called outside a network stacks the weights in each
call. Measured with float32 weights under bfloat16 autocast:

| Mixture | Experts | `d_model` | Expert `d_ff` | Layers | One copy | Grouped keeps | Loop keeps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| One per layer | 8 | 384 | 768 | 6 | 9.4 MB | 57 MB | 57 MB |
| One per layer | 8 | 768 | 1536 | 12 | 37.7 MB | 453 MB | 453 MB |
| Shared | 48 | 384 | 768 | 6 | 56.6 MB | 57 MB | 57 MB |
| Shared | 96 | 768 | 1536 | 12 | 453 MB | 453 MB | 453 MB |

The copies live through one forward and backward pass, so gradient accumulation does not add
to them. With `activation_checkpointing=True` the layers drop the stack after the forward
pass, and each layer builds its own again when backward recomputes it, so backward holds one
at a time, at the cost of one more forward pass of those layers, stacking included.

Everything that depends on the block sizes, from the grouped dispatch's one host
synchronisation on, runs eagerly, also in a compiled network: the experts, their stacking and
the combination of their outputs. Compiled code would be specialised to the block sizes, such
as which experts get no pairs, and compiled again for most batches. A network compiled in place
with `network.compile()` shares the stacks within a pass, as an eager one does; a network
wrapped with `torch.compile(network)` stacks in each call, as outside a network, since a traced
call opens no forward pass: `torch.compile` cannot trace the context variable that holds it.
Before that synchronisation nothing depends on the data, also with a pad mask: the grouped
dispatch routes every row and sends the padded rows' pairs to a bucket after the last expert,
which runs no expert and which the block sizes leave out, so a compiled network breaks its
graph only at the eager part.

A pass without gradients keeps a stack only while a call uses it, until a second call with the
same weights shows that later calls need it too, so layers with experts of their own free their
stacks as they go. Experts whose weights are inference tensors, which have no version to tell
changes by, stack in each call. Under forward-mode automatic differentiation or a `torch.func`
transform, which the grouped path does not support, every expert runs its own module.

`dispatch="fixed"` compiles into the graph around the layer. Each expert runs on a block of a
fixed size: the capacity limit for all rows of the input, padded ones included, or one row per
input row without a limit, and never more rows than the input has, since an expert takes at
most one pair per row. The pairs an expert keeps fill its block in the order in which it keeps
them, and zero rows with combine weight 0, the filler, complete it. Padded rows stay in place:
their pairs take no capacity, and the limit, which the dispatch compares with each pair's rank
on the device, counts the tokens alone, so the three dispatches keep the same pairs. No shape
depends on the data and nothing is read on the host, also with a pad mask, so
`torch.compile(network, fullgraph=True)` traces a language model with mixture or causal
population layers into one graph, forward and backward, which batches of the same shape reuse.
The plain `FFNExpertNode` experts of a class, with the same settings, parameter dtype and
device, in any dtype and size, run in two batched matrix multiplications (`torch.baddbmm`) over
their weights, stacked in each call. Every other expert runs its own module on its whole block:
one that is not a plain `FFNExpertNode`, one whose modules have hooks or run another `forward`,
and every expert while global module hooks are registered. Such an expert's hooks fire once per
call and see the filler rows after the expert's own ones; a hook that works on each row alone,
such as one that casts the output to another dtype, works as with the other dispatches, while
one that counts or summarises rows counts the filler too. The combination selects the outputs
of the kept pairs rather than weighting the filler's with 0, so the expert's outputs for the
filler reach no token even where they are not finite. Its gradients come from its whole block,
though: an expert whose output for a row of zeros is not finite, such as one that scales its
input rows to unit length without a floor, gets gradients that are not finite, and needs another
dispatch.

When all the experts form one class of the grouped dispatch, plain `FFNExpertNode` experts with
the same settings whose computation runs in bfloat16, none placed on another device, on a CPU
or on a CUDA GPU of compute capability 9.x or 10.x, the fixed dispatch runs no blocks. (On other
GPUs, such as 8.x, PyTorch 2.15's grouped matrix multiplications copy their offsets to the host
and loop over the blocks, which a step captured in CUDA graphs cannot do.)
The pairs are sorted again, so that each expert's kept pairs form one contiguous run and every
other pair, dropped at capacity or padded, follows in one last run. Two grouped matrix
multiplications (`torch.nn.functional.grouped_mm`) over the stacked weights then cover one row
per pair, the last run on weights of zeros. Their shapes depend only on the input's shape, and
the experts compute no filler. The last run cannot be left out: a grouped matrix multiplication
leaves the gradient of rows past its last run undefined. The biases are added through a one-hot
matrix of the runs, so their gradients sum over the rows with float32 accumulation, as in
`nn.Linear`.

Each expert keeps its own parameters, so persistence, freezing, adding experts and per-expert
optimiser settings work as with the grouped dispatch. Since every expert computes in every call,
every expert gets a gradient, zero for an expert without tokens, where the grouped and loop
dispatches give none. Optimisers that skip parameters without a gradient, such as Adam and AdamW
for their moments and weight decay, then update such an expert as in a dense model.

In the blocks, the filler costs compute and activation memory. The experts compute `num_experts`
times the block size in rows, where the other dispatches compute one row per kept pair, at most
`top_k` per token: with a `capacity_factor` of c and no padding, about c times as many (1.25 by
default), plus one row per expert, and more with padding, which counts towards the block size
but not towards the limit. Without a limit, `capacity_factor=0`, a block has one row per input
row, so the experts compute as much as a dense mixture of all experts, `num_experts / top_k`
times the routed work; that is the price of a compiled mixture whose causality holds without
exception (see "Hierarchical composition" above). Each call stacks its classes' weights, so a
mixture that several layers share keeps one copy per layer for backward, not one per forward
pass as the grouped dispatch does; the grouped matrix multiplications of the fixed dispatch
stack in each call too. Because of these copies, the filler of experts that cannot run in
grouped matrix multiplications and the different gradients of experts without tokens,
`"grouped"` stays the default; `"fixed"` is for networks that are compiled whole.

`SparseTopKMoELayerNode.place_experts` puts experts on devices of their own, such as other
GPUs (see "Devices and sharded weights" under "Networks"). Routing, the capacity limit and the
combination of the outputs stay on the input's device. Each placed expert's rows go to its
device and its outputs come back, in `_run_on_device`, and autograd sends the gradients the same
way. The device is part of a class's key in the grouped and fixed dispatches, so the experts of
a class share a device, and `_run_expert_class`, where a class of experts meets its tokens as
contiguous blocks, runs each device's experts together; the loop dispatch runs each expert where
it is. An expert on a device of another type computes under the autocast settings of the
input's device. The transfers run eagerly, also in a compiled network: with the grouped
dispatch they are part of its eager block dispatch, while the loop and fixed dispatches break
the graph around each expert or class on another device, so `torch.compile(..., fullgraph=True)`
refuses a fixed mixture with placed experts. Without placed experts every dispatch runs as
before. The placement is no run setting, which a network may set for one call and another
network for the next: it moves weights. The mixture records it in `expert_devices`, and networks
save it (see "Devices and sharded weights").

By default (`padding_side="any"`) causal layers merge the pad mask into the causal mask,
which allows padding anywhere but keeps PyTorch's fused flash attention kernel out of
reach. With `padding_side="right"` they assume right-padded sequences, in which no real
position can see a pad key under the causal mask, and attend with
`scaled_dot_product_attention(..., is_causal=True)` and no mask tensor. Attached FFN
children still receive the pad mask. In eager mode the layers check the causal mask once
per mask tensor and version. By default (`right_padding_check="first"`) they check the
right padding of the first batches only: for each network that runs the layer, in
training and in evaluation mode, until a batch with padding has passed, and at most eight
batches without padding. The code that builds the batches decides the padding, so a few
batches test that code without a host sync in every step. `"always"` checks every batch,
`"off"` none. This path projects with the `self_attn` weights itself, those of
`torch.nn.MultiheadAttention` directly and through the projection modules of
`GroupedQueryAttention`, which quantised layers keep (see "Weight-only quantisation" below), and
calls `scaled_dot_product_attention`. Forward hooks on `self_attn` and wrappers that replace its
forward are therefore bypassed; layers that use them need `padding_side="any"`. NEUBAU's own
low-rank adapters change what reading a weight returns, so this path computes with them (see
"Low-rank adapters").

Encoder layers with `activation_checkpointing=True` run their sub-layers (attention, the
FFN or MoE child, and for population layers the routing) under non-reentrant
`torch.utils.checkpoint` in training mode with gradients enabled. Backward recomputes them
with the forward pass's RNG state, so the option changes memory and compute but not
outputs, gradients or weights. Input checks run again in the recomputation; the mask
checks reuse their cached results there, so the repeat costs no host sync.

### Packed documents

A row can hold several documents one after another instead of one document and its padding.
A document index, an integer `(batch, seq_len)` tensor that gives the document each token
belongs to, then goes to an optional fourth port of the causal layers and an optional second
port of `PositionalEncodingNode`; `build_text_input_group(..., documents=True)` makes it an
optional input, which `build_lm_network` links. Learned, sinusoidal and rotary positions start
again at each document's first token (`neubau.utils.document_positions`), and a token sees only
the keys of its own document that the causal mask, the window and the padding leave visible.
Each document therefore gets the outputs and gradients it would get alone, up to rounding, except
under the rotary scalings `"dynamic"` and `"longrope"`, which choose a call's frequencies by its
largest position, that of its longest document. The documents' tokens must be consecutive in
their row: the positions restart wherever the index changes, while attention compares the
indices themselves.

With a document index the layer attends on one path, whatever `padding_side` says, which
projects with the `self_attn` weights itself, as the `padding_side="right"` path does, so the
remark above about hooks and wrappers on `self_attn` applies on both padding sides. The masks
combine into one per row. Under `attention_kernel="flex"`, where flex attention runs, it is a
block mask that reads the index and skips the blocks of keys that lie wholly in other documents;
elsewhere it is a dense boolean `(batch, 1, seq_len, seq_len)` mask, for which PyTorch picks its
memory-efficient kernel rather than flash attention. A `right_padding_check` still runs for
`padding_side="right"`. A row with no visible key, a padded position whose document holds no
real token before it, gets zeros, as with `padding_side="any"`. Statistics count the attention
within each document. Generation leaves the optional input out, and the network computes as one
built without it.

A key-value cache made with `KVCache(..., documents=True)` takes a document index too, so that a
cached row can hold several documents, such as prompts packed into one row. A one-token step cannot
compare its index with keys it no longer computes, so the cache keeps, for each position, its
document's index and the position where that document starts, two `(batch, max_len)` integer
tensors that no layer copies. A call's first token continues its row's last document if its index
equals that document's, and the row holds positions; any later token starts a document where its
index changes, as `document_positions` counts, and a call without an index continues each row's
last document. From these the call works out, on the device, where each new token's document
starts (`KVCache.document_starts`): its positions count from there, and it sees the positions
from there up to its own, a lower bound on the keys that combines with the causal order, the
window, the rolling buffers' slots and the paged blocks gathered into an unpaged layout as they
are. Each document's tokens being consecutive, that bound is exactly the keys whose index equals
its own, so the outputs are those of the whole packed row without a cache. The first layer of a
call writes the new tokens' indices and starts at their positions; the later ones read only the
positions before the call, so they work out the same starts, and `truncate`, `reset` and
`for_rows` need nothing of their own. Cached prompts under `attention_kernel="flex"` add the bound
to their block mask. One-token steps attend with scaled dot-product attention, not with the flex
decoding kernel: its block mask lists the blocks to read from the lengths, and PyTorch lowers it
only where it reads inputs of the graph (see `decode_block_mask`), not the starts the graph
computes, so a mask of its own for documents would have to be built and measured on a GPU.

### Layer options of open models

`EncoderLayer` and `CausalEncoderLayer` take the options that open models such as Llama, Mistral and
Qwen add to GPT-2's layer: `num_kv_heads`, `head_dim`, `qk_norm`, `rotary` with `rotary_base`,
`rotary_scaling` and `rotary_dim`, `attention_bias` with `attention_out_bias`, `norm` with
`norm_eps`, `gated_ffn`, `ffn_bias` and, for causal layers, `sliding_window`. They are options of
the existing layers rather than layer types of their own, so the builders, the mixture wiring, the
key-value cache and persistence serve them unchanged. Unlike the options above, they change what a
layer computes and which weights it has, so the layer saves them with its configuration, each only
where it differs from its default; layers that leave them alone save what they saved before and keep
their state IDs.

A layer keeps `torch.nn.MultiheadAttention` whenever its options allow it: as many key and value
heads as query heads, heads that together are `d_model` wide, no QK-norm and no rotary positions,
with biases in all four projections or in none. Existing layers therefore keep their modules, state-dict keys, outputs
and PyTorch's fast path. Otherwise the layer's `self_attn` is a `GroupedQueryAttention`, which
uses `MultiheadAttention`'s names: one fused `in_proj_weight` of
`(num_heads + 2 * num_kv_heads) * head_dim` rows computes the queries, then the keys, then the
values, and `out_proj` maps the merged heads back to `d_model`; `q_norm` and `k_norm` hold the
scales of QK-norm. The causal paths read both modules in the same way, and the layer attends in
one `scaled_dot_product_attention` call with `enable_gqa`, each key and value head serving
`num_heads // num_kv_heads` consecutive query heads. QK-norm normalises each query and key head
before the rotary positions turn it. The RMS norms, those of `norm="rms"`, QK-norm and
`RMSNormNode`, are `LlamaRMSNorm`, a `torch.nn.RMSNorm` that rounds as Transformers' `LlamaRMSNorm`
does: it normalises in float32, casts back to the input's dtype and only then multiplies by its
weight, where `torch.nn.RMSNorm` multiplies in float32 and casts once. The two orders are the same
in float32; in bfloat16 PyTorch's put the logits of SmolLM2-135M up to 1.6 away from those of
Transformers' model in bfloat16, and Transformers' order gives them exactly. The rotary angles
follow the "rotate half" convention of
Transformers' Llama and are computed in float32 from the positions in every call: a buffer of them
would be rounded when the network is cast to bfloat16, and would be state to save. With `rotary_dim`
only the first `rotary_dim` features of each head turn, with the frequencies spread over them as
over a head of that size, and the others pass unturned, as Phi-4-mini's `partial_rotary_factor` has
it. A `RotaryScaling` lowers the frequencies before they meet the positions, in Transformers'
operations and order: `"linear"` divides them all by its factor; `"llama3"`, Llama 3.1's, divides
only those whose wavelength is above the context the model first trained on, divided by
`low_freq_factor`, and moves those between that and the context divided by `high_freq_factor`
smoothly towards their divided value; `"dynamic"` raises the base once a call's largest position
passes that context, from that call alone, where Transformers' model keeps the base of its longest
call until a call stays below that context again; `"yarn"` divides the frequencies that turn few
times over that context, keeps
those that turn many times and ramps those between, and multiplies the cosine and sine, and so the
queries and keys, by its attention factor; and `"longrope"` divides each frequency by a factor of
its own, from one list within that context and another beyond it, with an attention factor too.
Dynamic scaling and LongRoPE thus depend on the largest position of a call, padding included, as in
Transformers: a sequence's outputs can depend on the other sequences of its batch, and a cache's
keys keep the frequencies of the call that computed them, which agrees with Transformers' cache but
not with one pass over the whole sequence. The layer saves the scaling as a mapping of its fields.
Positions count from the start of the input, or with a key-value cache from each sequence's own
length (`KVCache.new_positions`); since rotary attention depends only on how far apart two positions
are, left padding changes no output at a token, except with dynamic scaling and LongRoPE, which
choose their frequencies by the largest position, padding included. `GatedFeedForward` computes
`down(act(gate(x)) * up(x))` with one fused `gate_up_proj`, whose rows hold the gate first, and
drops out the product.

A causal layer with `sliding_window` lets each position see itself and the `sliding_window - 1`
positions before it, as Transformers' `sliding_window` does, with the positions counted as for
rotary positions. The window is a mask on every path: with `padding_side="any"` it joins the causal
mask, with `"right"` a `(T, T)` mask of the window takes the place of `is_causal=True`, which costs
the flash kernel, and with a key-value cache `KVCache.append` leaves out the cached positions before
the window. Compiled one-token steps on CUDA devices read only the window's blocks with flex
attention's decoding kernel: those wholly inside it in full, the one or two it cuts with the mask.
The cache holds every position unless made with `rolling_windows=True`, with which a layer whose
window is shorter than `max_len` keeps only the positions the window reaches, in a rolling buffer of
`sliding_window + 1` positions. Position `p` goes to `p % sliding_window`, in place of position
`p - sliding_window`, which no later token sees, so which positions the slots hold follows from each
sequence's length alone, and slots left from before a `reset` are masked rather than cleared. The
extra position takes what a call need not keep: its padding, and in a call of more than
`sliding_window` tokens the earlier ones. A one-token step writes first and attends to the buffer; a
call of several tokens could overwrite positions that its earlier tokens still see, so it attends to
the buffer as it was followed by its own keys and values, which it writes after. Layers with a
rolling buffer attend with `scaled_dot_product_attention` in every call: flex attention's decoding
kernel would need a block mask over the buffer's slots, and the buffer is as short as the window.
Bidirectional layers refuse the option. The factories give it to the text layers only: all of them,
or in the default family those whose indices `sliding_window_layers` lists, as Qwen2's
`max_window_layers` and `layer_types` do.

The factories apply the options to every encoder layer of the default and MoE families, text and
vision, and `norm` and `norm_eps` to the trailing norms of their bodies (`build_norm_node`). With
`positional_encoding="rotary"` the text layers turn their queries and keys, and the token inputs'
`PositionalEncodingNode` keeps only its dropout and length check (`encoding="none"`); vision
inputs keep their sinusoidal patch positions. The MoE family passes `gated_ffn` and `ffn_bias` to
its experts, `FFNExpertNode`s, rather than to its layers, whose feed-forward layers the mixtures
replace, and population layers take none of the options. The new spec fields, these options and
the dropout rates `embedding_dropout_p`, `attention_dropout_p`, `ffn_dropout_p` and
`residual_dropout_p`, count in `spec_fingerprint` only where they differ from their defaults, which
build the networks NEUBAU 0.2.0 built. Specs that leave them alone keep the fingerprints they had in
0.2.0, and with them the keys under which a `FactoryState` shares nodes; the fingerprints key only
these in-memory caches and enter no saved state.

### Run settings

`activation_checkpointing`, `padding_side`, `right_padding_check`, `dispatch`, `attention_kernel`
and `kv_cache` are run settings: they choose how a node computes, not what it computes, so they
describe how a network runs rather than what a node is. They are no part of a node's state ID; the network
saves them in its own manifest, except `kv_cache`, which holds a key-value cache of one session
(see "Key-value cache" below). A node type lists the run settings it takes, with their
defaults, in its `RUN_SETTINGS` class attribute, and makes each a property with
`base_node.run_setting`. A node keeps two values of each: its own, from its constructor or an
assignment to the property, which validates it, and the value it holds, which a network gives
it. The property returns the value the node runs with: in a forward pass the running network's
(see below), otherwise the value it holds.

`Network.set_run_settings(**settings)` sets a value network-wide: for every node that takes the
setting, child nodes included, replacing values set for single nodes.
`Network.set_run_settings(nodes=[...], **settings)` sets it for the nodes with those keys and
their children. Calls apply in order, as assignments do. Whenever a network runs as the
outermost network, its nodes run with its value for the node or network-wide, and otherwise
with their own value, so a node that several networks share runs with the settings of the
network that runs it, whichever network ran it before.

The network puts these values in state of the running thread (`base_node._RUN_STATE`, a
`threading.local`), in `Network.__call__`, before PyTorch's module call, and in
`Network.forward` called directly: its network-wide values and a key. Whenever its settings or
nodes change, the network works out the key, eagerly, and has each of its nodes that takes run
settings keep the values set for that node alone under the key (`Node._network_run_records`).
The key is a hash of the network's node keys, the positions, types and values of those nodes,
so networks of the same structure and settings get the same key; should a shared node keep
other values under it already, for another network that holds it elsewhere, the network takes
a key of its own. In a forward pass a node's property looks up the running key and returns the
node's value under it, or else the network-wide value, or else the node's own value; a node
without values under the key, which the running network does not hold, returns the value it
holds. Networks that share nodes therefore run them with their own settings in several threads
at once.

`torch.compile` traces the reads of the thread's state into the graph without a graph break,
also with `fullgraph=True`, both for a network compiled in place with `network.compile()` and
for one wrapped with `torch.compile(network)`, which thereby runs with its own settings. The
graph guards on the key, the network-wide values and the nodes' values under the key, not on
the nodes' identities: it compiles again once when the settings change, a change back reuses
the earlier graph, other threads reuse the graphs, and separately built networks of the same
structure and settings share them. Two alternatives did not work: a `contextvars.ContextVar`
breaks the graph at every read, and values kept by node object ID make the guards check every
node's ID, so that each network compiles graphs of its own, all within the recompile limit that
they share.

What NEUBAU does in eager mode only, such as its content checks, it skips while the running
thread is traced, which it reads from that thread's own state (`utils._is_traced`): Dynamo's
`torch.compiler.is_dynamo_compiling()`, true in the frames it traces, and the fake and proxy
dispatch modes, under which non-strict `torch.export`, AOTAutograd and `make_fx` run Python
code. `torch.compiler.is_compiling()` would not do: it reads a process-wide flag, which
`torch.export` and newer releases of `torch.compile` (PyTorch 2.13, not 2.10) set while they
trace in any thread, so eager calls in every other thread would skip their checks too, and a
key-value cache's call would refuse to run. Eager code run under a `FakeTensorMode` of the
caller's own counts as traced as well, so it skips the checks that read values its fake tensors
do not hold, as a traced call does. Only `torch.compiler.is_exporting()`, which mixtures read
while traced to choose forms that `torch.export` can save, stays process-wide: a graph that
`torch.compile` traces while another thread exports may take those forms, and under PyTorch 2.10,
whose `is_exporting()` is true in every frame Dynamo traces, every graph it traces takes them.
They compute the same but for the rounding of an expert's capacity where the exact quotient lies
just below a whole number.

Outside forward passes a node runs with, and its properties return, the values it holds. A
network sets them when its settings are set, when nodes are added, on loading and when it runs
in eager mode, unless the nodes hold its values already; `apply_run_settings()` sets them by
hand, and a wrapped network leaves them as they are. A node keeps its values for each key of a
network that held it; they are copied with the node, never saved and not pruned.

A checkpointed layer recomputes its activations in backward, possibly in another thread or
after the settings have changed. `torch.utils.checkpoint` then runs it with the values of its
forward pass, which it reads in the forward pass and puts under a key of their own for the
recomputation, inside the same outermost network, so its records per network, such as those of
the right-padding check, stay that network's. Those records hold the network weakly and go with
it.

Saving writes the network-wide values and, keyed by node object ID, every node value that
differs from what loading would give that node: the network-wide value, or the node type's
default where there is none. This covers values set for single nodes and the nodes' own
values, not values that other networks set. Loading refuses values for nodes the network lacks
and settings a node does not take. Copies made with `deepcopy_network` or by cloning nodes keep
the values set for single nodes, under the copies' object IDs. A network that sets no run
settings and whose nodes keep the defaults saves none, and its state ID is computed as in 0.1.0.
Settings in `run_settings.UNSAVED_RUN_SETTINGS`, `kv_cache` alone so far, are never saved, and
loading refuses them.

### Key-value cache

`neubau.generation.KVCache` makes a causal network compute new tokens only: a batch of prompts
once, then one token per sequence and call, where a network without it computes the whole
sequence again for every token. The cache is a mode of causal attention, set as the run setting
`kv_cache`, so the nodes stay the same objects with the same weights and only compute
differently while it is set:

- `CausalEncoderLayer`, population layers included, projects queries, keys and values for the
  new tokens only, with the `self_attn` weights as the `padding_side="right"` path does; a layer
  with rotary positions turns the queries and keys by their positions in the cache
  (`KVCache.new_positions`). It writes the keys and values into its own pair of cache buffers,
  `(batch, num_kv_heads, max_len, head_dim)`, or with `rolling_windows=True` and a sliding window
  shorter than `max_len` a rolling buffer of the window (see "Layer options of open models"), or in
  a paged cache into blocks of shared pools (see below),
  which hold the key and value heads only, at the tokens' positions, and attends with `scaled_dot_product_attention` from each new token to the
  cached positions up to its own, through a boolean mask built from the positions, or in a
  compiled step on a CUDA device with flex attention's decoding kernel (see below). The causal
  mask input must block exactly the future positions.
- `PositionalEncodingNode` takes each sequence's positions from the cache: its length, then one
  more for each further new token.
- `SparseTopKMoELayerNode` applies no capacity limit (see below).

The cache allocates every buffer at full size when it is made and keeps the lengths in a
`(batch,)` tensor, so positions, writes and masks are tensor operations of the same shapes in
every one-token call. A network compiled once therefore serves every step, without recompiling
as the sequences grow. A dense model's step has no graph break. The grouped and loop
dispatches of a mixture copy the number of tokens per expert to the host, which breaks the
graph. Once `cache.compile()` has compiled the cache network, it therefore runs every call of one
token per sequence with `dispatch="fixed"`, whose blocks of a fixed size keep the step in one
graph, on every node that takes the setting, the mixtures of population layers included.
Without a capacity limit the fixed dispatch selects the same experts and computes the same
outputs as the others. The choice depends only on whether the network is compiled and on the
call's length, both known before the call, so the compiled step sees the same value every time
and never recompiles for it. Calls of more tokens, such as prompts, keep each node's own
dispatch, since the fixed dispatch runs every expert on all tokens of the call. The cache
network has a second key of run settings (see "Run settings" above), under which every node
that takes `dispatch` keeps `"fixed"`, and it runs its one-token calls under that key, so the
nodes keep holding their own dispatch.

An uncompiled cache on a CUDA device takes the fixed dispatch for its one-token calls as well,
if it holds at most 128 sequences. Without a graph to keep whole, the reason is the host: the
grouped dispatch's copy to the host makes it wait until the device has run every kernel queued
so far before it can queue the mixture's next ones, so in each mixture of each step the device
idles while the host catches up, which the short kernels of a one-token step cannot hide. The
fixed dispatch runs each expert on one row per sequence rather than on its own tokens alone. For
128 rows or fewer, a matrix multiplication takes about as long as reading its weights, which
every dispatch does, so the extra rows cost little. With more sequences, where they would cost
more, and on the CPU, where the host runs the kernels itself and waits for nothing, uncompiled
caches keep each node's own dispatch in every call. On an RTX 4070, uncompiled one-token steps
of a 6-layer model with `d_model=384`, two of 8 or 32 experts per token and random weights took
1.2 to 1.9 times as long with the grouped dispatch as with the fixed one for 16 to 128
sequences, and about as long for one. With 32 experts, the fixed dispatch was the slower one
at 512 sequences, so the limit leaves room for larger models.

A paged cache (`block_size`) keeps the positions of the layers without a rolling buffer in pools
of blocks, `(num_blocks + 1, num_kv_heads, block_size, head_dim)`, which all sequences share, and
one block table for all layers, `(batch, ceil(max_len / block_size) + 1)`. The first layer of a
call hands out the blocks, with the checks that the call fits, before any layer writes, so that a
call refused for too few free blocks leaves rolling buffers as they were too: each sequence needs
those up to the one that holds the last position of its real tokens in the call. Its padding
needs none: a padded position beyond the sequence's blocks finds the extra block in the table,
which no sequence holds, and no real token reads it, since padding follows the real tokens and a
real token attends to the positions up to its own. So a sequence that stopped and feeds padding,
an idle row, or a short prompt in a batch of longer ones takes no blocks it does not fill; only
the outputs at padding positions differ from an unpaged cache's, since padding there attends to
what other sequences' padding wrote. The free blocks are the first `free_count` entries of a
stack, `(num_blocks + 1,)`, and the sequences take the top ones in turn, each below those of the
sequences before it, by a cumulative sum on the device. `reset` puts every block back in order;
`reset(rows=...)` pushes the blocks of those rows, the first entries of their rows of the table,
onto the stack, also by a cumulative sum, so a sequence that starts in an emptied row takes the
blocks that one which stopped gave back. Nothing is read on the host, so a compiled step keeps
its shapes and its graph and can run as a CUDA graph; only the eager check that enough blocks are
free reads the count. A compiled call that runs out of blocks hands out the block at the bottom
of the stack for each block it lacks, so sequences write over each other's blocks and the outputs
are wrong, and leaves the count negative: the next eager call and `generate`, after its last
step, read it and raise `ValueError`. The extra block, which no sequence holds, fills the table's
empty entries, and the table's extra column takes the writes of the entries that a call hands no
block, since `index_put_` writes every entry of its index. A layer writes the new keys and values
into the blocks that the table names, then gathers each sequence's blocks into the layout of an
unpaged buffer, `(batch, num_kv_heads, max_len, head_dim)`, and attends to it as before, with the
same masks and kernels. The gathered buffer is needed for one layer's attention only, so a paged
cache holds its pools and about one layer's unpaged buffer at a time rather than one buffer per
layer. The gather reads every position of every sequence in every step, where flex attention's
decoding kernel reads only the blocks that each sequence holds. A kernel that reads the pools
through the table, as vLLM's paged attention does, would save the copy: flex attention can do
that with a block mask translated into the pools' blocks (PyTorch's experimental
`PagedAttention`), which needs blocks of the mask's block size, 128 positions, and a GPU to
measure it.

The sizes of a cache enter its compiled step as constants: the checks read `batch_size` and
`max_len` on the host, and the buffers have them as their shapes. Every cache network runs the
same `forward`, which PyTorch compiles for at most `torch._dynamo.config.recompile_limit` shapes
(8 by default), shared by all caches. A new cache of a shape it has compiled, for the same
network, reuses that graph; caches of new shapes beyond the limit run their steps uncompiled,
after a warning. Marking the sizes dynamic would not help, since the checks turn them back into
constants, so callers that generate for batches of many sizes keep to a few cache sizes instead.

The checks that read tensors on the host, whether a call fits into the cache and whether its
padding is on the right, run in eager mode only, like NEUBAU's other content checks; `generate`
checks its prompts' padding itself and sizes its cache so that every step fits. A compiled cache
runs calls of several tokens per sequence, such as the prompts, eagerly, unless it compiles them
too (`cache.compile(prompts=True)`): apart from the steps and with dynamic shapes, so that
prompts of every length share one graph, while the steps keep their fixed shapes and CUDA graphs.
An eager call runs the module call of the cache's network itself, past its compiled one, and so
leaves other compiled code compiled, where a stance such as `force_eager` would hold in every
thread of the process. The check that every cached layer takes its turn
in a call runs in calls that run eagerly throughout, as a compiled call whose graph breaks, at a
mixture's dispatch, may run some layers eagerly and others compiled. Cached calls must run
without gradients, since the buffers are written in place.

The layers write their new keys and values with `index_put_`, at each sequence's own positions.
A compiled step writes an `index_put_` into the buffer itself, while it would compute a
`scatter_` into a new copy of the whole buffer, in every layer and step. On an RTX 4070, GPT-2
(124M parameters, float32) generated 5,540 instead of 3,723 tokens per second this way for 16
sequences, and 550 instead of 504 for one, with the step compiled. `cache.compile()`
also marks the buffers and the lengths as static inputs, whose addresses stay the same between
calls. CUDA graphs (`mode="reduce-overhead"`) need that to capture a step that writes into its
inputs, and skip it otherwise. The marks are unguarded, so a new cache of the same shape reuses
the compiled step, and the CUDA graphs are recorded again for its buffers.

A one-token step attends from one query per sequence to a buffer of `max_len` positions, of
which each sequence holds its own number. `scaled_dot_product_attention` with a boolean mask
over the whole buffer selects the memory-efficient kernel, which reads every position of the
buffer, whatever the sequences hold, and splits the work only among sequences and heads: for
one sequence, GPT-2's 12 heads leave most of a GPU idle. On an RTX 4070 the attention of
GPT-2's bfloat16 step took 125 µs per token this way, against 59 µs in gpt-fast's loop.
`neubau.decode_attention` therefore attends with flex attention's decoding kernel, which also
splits the positions among the GPU's units. Its block mask (`decode_block_mask`) has it read
the blocks of 128 positions wholly at or before each sequence's position in full, the block
the position falls in with the mask `position <= lengths[b]`, and the rest not at all, so a
step's attention takes time in proportion to the positions held rather than to `max_len`. The
mask reads `KVCache.lengths` itself, an input of the compiled step: with PyTorch 2.15 Inductor
failed to lower a mask that read a tensor computed in the graph. Since the last layer's append
would otherwise advance the lengths before the attention reads them, a layer that attends with
flex attention appends with `advance=False` and counts the new tokens with `KVCache.advance`
afterwards. Grouped-query layers pass `enable_gqa`.

The kernel serves only compiled one-token steps on a CUDA device, without dropout, with heads
of a power of two of at least 16 features (`use_flex_decoding`): uncompiled, flex attention
computes the whole score matrix, its compiled CPU path does not lower calls of one query, and
its blocks need such heads. Everything else, prompts included, keeps the boolean mask.
`cache.compile(decode_attention="sdpa")` keeps it for the compiled steps too. On an RTX 4070,
GPT-2 (124M parameters) in bfloat16, with the steps as CUDA graphs, extended 64-token prompts
by 128 tokens at these rates:

| Sequences | Cache positions | Flex attention | Scaled dot-product attention |
| ---: | ---: | ---: | ---: |
| 1 | 192 | 1,079 tokens/s | 1,024 tokens/s |
| 1 | 384 | 1,115 tokens/s | 914 tokens/s |
| 16 | 192 | 11,083 tokens/s | 10,192 tokens/s |
| 16 | 384 | 10,815 tokens/s | 8,192 tokens/s |

Flex attention was the faster kernel in every case measured, and more so in the longer cache,
whose unused positions it skips. In float32, 16 sequences generated 7,913 against 5,873 tokens
per second, with the same tokens in every row. In bfloat16, 3 of the 16 rows parted from scaled
dot-product attention's tokens from their third new token on: the kernels round differently,
and greedy decoding follows a different token as soon as two candidates swap places.

Calls of several tokens have the same trouble wherever their mask is dense. A batch with
`padding_side="any"` merges each sequence's padding into the causal mask, a sliding window
masks all but a band, and a cached prompt attends over the cache's whole buffers, so the
memory-efficient kernel computes the scores above the diagonal, those of padding, those
outside the window and those of unused positions, only to discard them. With the run setting
`attention_kernel="flex"`, causal layers attend in these calls with flex attention under a
block mask (`neubau.sequence_attention`) made with `create_block_mask` from the same masks,
which evaluates them once per call and keeps, per block of 128 queries, the key blocks to read
with the mask and those to read without it. As for the decoding kernel, the mask reads inputs
of the graph only: the pad mask and causal mask as the layer receives them, the cache's lengths,
and positions computed from the indices. A cached prompt likewise appends with
`advance=False`. Rows that see no key get zeros from flex attention and the output
projection's bias after it, so the layer zeroes them as `padding_side="any"` does. Flex
attention runs only compiled on a CUDA device (`use_flex_attention`): uncompiled it computes the
whole score matrix, and on the CPU it has no backward and its compiled form serves inference
only, which is why the tests let it run on the CPU without gradients
(`FLEX_ATTENTION_DEVICE_TYPES`). It applies no dropout to the attention weights, so a layer with
attention dropout attends as before in training. Wherever a call of several tokens falls back, the
layer warns (`FlexAttentionFallbackWarning`), once per network and reasons. While Dynamo traces the
layer, the warning goes through `torch._dynamo.comptime`, which runs it as Dynamo traces and adds
nothing to the graph: `warnings.warn` in traced code would break the graph in two. A network that
`torch.compile` wraps runs its outermost call inside the graph, so while it is traced no network is
known yet, and each layer warns once per compilation; Dynamo may trace a frame more than once in a
compilation, so the layers remember the compilation they warned in. Right-padded batches without a
window keep `is_causal=True`, whose flash and memory-efficient kernels skip the blocks above the
diagonal already. The setting stays opt-in, since two cards disagree. On an RTX 4070, in training
steps of GPT-2 small's shape at 1,024 positions in bfloat16, flex attention ran slower than scaled
dot-product attention with a dense mask, 22,200 tokens per second against 38,300 with left padding
and 33,900 against 39,000 within windows of 256 positions, with gradients within 0.7 % of scaled
dot-product attention's. On an RTX 4090 `benchmarks/attention.py` later measured it as the faster
kernel in every case, 72,100 against 63,500 with left padding and 96,600 against 86,900 within those
windows, and further ahead on longer rows (see `benchmarks/results/README.md`).

Padding is on the right, with a length per sequence. The new tokens of a sequence take the
positions from its length on, and padding in a call follows its real tokens, as in a
right-padded training batch, so the causal order keeps padding from every real token. After a
call each length grows by the sequence's real tokens, not its padding, and the next real token
overwrites the padded position. Prompts of different lengths therefore form one batch whose
positions match those of each prompt alone, and a sequence that has stopped keeps its row and
feeds padding, so the batch keeps its shapes. Left padding would give the shorter prompts'
tokens positions that the model never saw for them, which models with absolute positions cannot
take without per-sequence offsets. The pad mask keeps NEUBAU's meaning, True for padding, and the
causal mask stays the plain square mask of the call.

A mixture with a capacity limit drops the tokens an expert receives beyond its capacity, and
the capacity counts the tokens of one call: later tokens and the other sequences of the batch
decide which tokens are dropped. Run one token per call, the mixture would drop other tokens
than it does for the whole sequence, the keys and values cached from earlier calls would no
longer match the outputs the model computes for them, and a sequence's tokens would depend on
its neighbours in the batch. With a cache the mixture therefore applies no limit, in the prompt
call and in every step, and cached generation equals the whole sequence computed with
`capacity_factor=0`, whatever the batch. A model trained with a limit generates without one, also
without a cache (see "Generation without a cache"); called outside `generate` without a cache, it
still drops tokens at capacity, also in evaluation mode.

`cache.network` is a second network over the source network's node objects, with the same
connections and new input nodes whose sequence dimensions are wildcards. It copies the source's
run settings when the cache is made and adds `kv_cache`. Making it configures the nodes for any
length and then restores their schema state, so the source network, its summaries and every
state ID stay as they were. Each call runs the nodes with these settings, under its keys (see
"Run settings" above), and leaves the values the nodes hold as they are, so the nodes run as
before in other networks. `cache.compile()` compiles it in place with `dynamic=False`. Called
inside another network's forward pass, `cache.network` would run with that network's settings,
without the cache, so its forward pass checks that the cached layers hold the cache and raises
otherwise; the check reads Python attributes only, so the compiled step stays one graph.
Wrapped with `torch.compile(cache.network)`, it raises a `ValueError` while PyTorch traces it,
since the wrapper would compile prompts and steps alike and step with the mixtures' own
dispatch, which the cache network chooses in Python before each call: with `fullgraph=True`
PyTorch reports the error, and otherwise it runs the frames that raised it without compiling
them. Copies of `cache.network` raise as well, since the cache holds buffers for the original
layers only.

The cache numbers its layers in the order the network runs them, recursing into composite nodes
in the order their networks run their nodes. That order can differ from the order of a network's
`nodes`: a network saved and loaded lists them sorted by key. The cache refuses networks it
cannot run: without a causal layer, with another node that combines positions (a non-causal
encoder layer, a decoder layer, an attention or pooling node), with a causal layer that runs
twice, with two causal layers of one object ID, as a layer and its deep copy have, whose buffers
would be keyed alike, or with a `PositionalEncodingNode` shorter than the cache. A cache made
before its network changed its nodes or connections, such as with `replace_node`, still holds the
old ones, and `generate` refuses it.

`generate` is the loop on top: one eager call for the prompts, then greedy or sampled steps
with temperature, top-k and top-p, a stop token and a token limit, and the per-sequence control
that reinforcement learning with environments needs (see "Sequences that stop and go on"). NEUBAU
leaves training loops to its users, but a cache must be driven in a particular way, which this
loop shows and tests from end to end; callers who need other decoding, such as beam search, drive
`cache.network` the same way. For the networks the cache refuses, and contexts longer than a
network takes, `generate(..., use_cache=False)` decodes without one (see "Generation without a
cache").

### Continuous batching

A batch of one call per step keeps its rows until its longest sequence ends: a sequence that
stops after its stop token feeds padding from then on, and in reinforcement learning, where many
replies to the same prompts end at very different lengths, most rows of the last steps can be
padding. With more prompts than the cache has rows (`max_batch_size`, or a cache with fewer
rows), `generate` therefore gives a row the next prompt as soon as its sequence stops.

The cache supports this with two operations on rows. `reset(rows=...)` empties some rows: their
lengths become 0, and a paged cache pushes their blocks onto its stack of free blocks (see above).
`for_rows(rows)` is a context in which calls of `cache.network` run for those rows only: their
inputs hold one sequence per selected row, positions and pad masks are those rows', each layer
writes its keys and values into those rows of its buffers or their blocks, attends to them alone,
and the last layer advances their lengths alone, with `index_add_`. The selection lives on the
cache, and the cache's methods take it into account where the layers ask for positions and
lengths: `new_positions`, `positions`, `append`, `advance` and `call_lengths`, the lengths that
the flex attention masks read. Calls outside the context run for all rows exactly as before, so a
compiled step's graph does not change.

Each round of the loop chooses a token for every live row and reads the tokens on the host, the
one read per step, where it keeps each sequence and the positions each row holds, and finds the
rows whose sequence stopped. Those rows are reset, the rows that went on take their step in a call
of all rows, in which the new and the idle rows feed padding at their own positions, as stopped
sequences do in a batch of one call, and then the next prompts run together in one call for the
free rows, sliced to the longest of them. Since a row that stopped is emptied before that step,
its padding lands at position 0, and a sequence never needs more than its prompt and
`max_new_tokens - 1` positions, as alone.
The step is the same one-token call of all rows as in `generate`'s batch, so a compiled step serves
it without recompiling. The calls for some rows run as prompts do, eagerly or with the compiled
prompts, whatever their length: a one-token call for one row compiled as a step would compile a
step of another shape. Compiled with dynamic shapes, they take one graph for several rows and one
for a single row, since PyTorch specialises sizes of 1, and one-token prompts are padded to two
tokens so that they share the graph of longer ones.

A paged cache shares its blocks out as the sequences grow. Only real tokens take blocks, so a
sequence holds at most the blocks of its prompt and `max_new_tokens - 1` positions more, and
`draft_tokens` more with a draft. Where the blocks hold all sequences at their longest at once,
nothing can run out, and `generate` takes its one batch, or the loop of continuous batching
without counting blocks. Otherwise it takes this loop with a row for every prompt as well, and
counts the blocks on the host. A row takes the next prompt once the free blocks hold the prompt
and the positions of its next call, one more token, so that a prompt does not start only to stop
at once; and before every call the host checks that the free blocks hold the positions that the
call adds, which it knows from the positions each row holds, without reading the cache. Where
they do not, it preempts the sequence that started last, as vLLM does (Kwon et al., 2023): its
row is emptied, its blocks go back, and it waits ahead of the prompts that have not started.
Once the free blocks hold it, it starts again in a call for its row with its prompt and every
token after it, generated and fed, which gives the logits of its next token as the step it
missed would have, and it goes on from there. It draws its next token from those logits, so with
a generator per prompt it draws every number once, in order, and its tokens are those it gets
alone; one generator for all prompts gives its numbers out in another order, as with continuous
batching. The log-probabilities of its tokens (`return_log_probs`) were kept as it drew them, so
starting again neither drops one nor keeps one twice. Compiled steps, which hand out blocks unchecked, therefore never run out, and an eager
call never refuses. A sequence takes blocks only for the positions it reaches, so one that stops
early at its stop token never holds the blocks of its longest, and a prompt that would not fit
at its longest starts all the same; `generate` raises `ValueError` only for a sequence that alone
needs more blocks than the cache has, when it needs them, or for a prompt that takes more alone.
The cost is the preempted sequence's tokens, computed again; the round that preempts takes in no
waiting sequence, so that a sequence does not start again only to be preempted at once, and the
sequence that started first is never preempted while others run, so it always goes on. On a CPU,
64 prompts of 16 to 48 tokens, whose replies a `stop` ended after 1 to 32 tokens (15.8 on
average) of at most 32, in 8 rows with blocks of 16 positions, took 137 steps of all rows with 24
blocks instead of the 200 that admitting each sequence at its longest took, and computed 3,098
positions instead of 2,872, 7.9 % more, those of preempted sequences again; with 16 blocks, 202
steps instead of 310, and 18.4 % more positions. With 40 blocks, which hold 8 sequences at their
longest, nothing was preempted, and both took 132 steps.

Each sequence is computed as it would be alone, with masks that keep padding and other rows out,
so greedy tokens are those of one batch of all prompts, which the tests check for every layout,
paged or not. Sampling with one generator draws for all rows in every round, idle ones included,
so it is reproducible with a generator but draws other tokens than a batch of all prompts. With a
generator per prompt, each sequence draws its tokens from its own, so sampled tokens are those of
one batch of all prompts too (see below).

### Rows copied to other rows

Several continuations of one context need the context's keys and values once each, and a
multiple-choice benchmark scores four or more of them for every question. `copy_rows(sources,
targets)` gives row `targets[i]` what row `sources[i]` holds, in place of its own: the context runs
in one row inside `for_rows`, each further continuation gets a copy of that row, and one call of all
rows takes the continuations, each right-padded to the longest. A source may come several times and
the targets are distinct. The sources are gathered before the targets are written, so a row may be
both, and `copy_rows(parents, range(batch_size))` reorders the rows as beam search does after a
step.

What a row holds is its length, its row of each layer's buffers and, with `documents=True`, its rows
of the document indices and starts. A buffer of `max_len` positions is copied up to the longest
source only, since no call sees the positions past a row's length. A rolling buffer is copied whole:
which positions its slots hold follows from the sequence's length alone, which goes with it. In 8
bits the scales are copied with the keys and values. Everything is written in place with
`index_copy_`, so the buffers that compiled steps and CUDA graphs hold stay the same tensors. The
copy is no compiled call: it reads the lengths on the host.

A paged cache keeps blocks of its own for every row, so that a row which goes on never writes into a
block another row reads. Each target first gives back the blocks it holds, as `reset(rows=...)`
does, then takes one free block for every block that holds positions of its source, and those
blocks' contents are copied. A source that `truncate` shortened keeps more blocks than its length
needs, and only the needed ones are copied. The cache counts the blocks before it changes anything:
where the free blocks and those the targets give back hold fewer than the copies need, it raises
`ValueError` and stays as it was. Sharing the full blocks of a context between its copies, which
would save their memory, needs a count of the rows that hold each block and is not built.

### Sequences that stop and go on

Reinforcement learning samples many replies at once, each from a generator of its own so that a
run can be repeated whatever the batch, and an agent's episode alternates between the model's turn
and an environment's answer. `generate` takes options for each sequence that serve both:

- `generator` may be a sequence of generators, one per prompt. Each sequence then draws every
  token from its prompt's generator: the logits move to the generators' device, and each row
  draws from its own distribution with `torch.multinomial` on that row alone, in decoding with a
  draft as well. A sequence's tokens then depend only on its prompt and its generator, whatever
  the other prompts, the rows and the order in which rows take prompts, up to rounding of the
  logits, which the tests check for batches, rows from one to more than prompts, paged and
  compiled caches, each prompt alone and the prompts in another order.
- `top_p` samples from the nucleus (Holtzman et al., 2020) after `top_k`: the most likely tokens up
  to and with the first at which their probabilities, after the temperature, add up to `top_p`.
- `max_new_tokens` may be one number per prompt.
- `stop(index, segment)` sees the tokens a sequence generated since its prompt, or since it last
  went on, after each new token, and ends the sequence there if it returns True: a turn can end
  where its text says so.
- `continuation(index, segment)` is called whenever a sequence stops: at the stop token, after its
  `max_new_tokens`, by `stop`, or once its row is full. It returns None to end the sequence, or
  tokens to feed after its last one, such as an environment's answer. The row keeps its
  positions, and in the next step the sequence's last token and those tokens run in a call for
  the rows that take tokens in (`KVCache.for_rows`), the logits of the last of them giving the
  next token, while the other rows take their step as before. A sequence never waits for the
  others' turns, and its context is never computed again.
- `return_log_probs=True` returns the log-probability of each new token as well, under the
  network's distribution at its position: the log-softmax of the logits over `temperature` (1 when
  greedy), before `top_k` and `top_p`, by which objectives such as PPO's weigh a sample against
  the policy that drew it. Each step works it out on the device from the logits it chose from, so
  the one batch still reads nothing more on the host; with a draft it comes from the network's
  logits in the call that checks the proposals. Padding gets 0 and fed tokens NaN, which tells
  them from the generated ones.

The callbacks, numbers of tokens that differ between prompts and, in sampling, generators per
prompt need the tokens on the host, so with any of them, or with fewer rows than prompts,
`generate` takes the loop of continuous batching, which reads them once per step; the one batch
without them, also with `top_p` or `return_log_probs`, reads nothing on the host but whether
every sequence has stopped at a stop token. `max_new_tokens` counts the tokens a sequence
generates, not those fed to it, and `continuation` may not carry on a sequence that has none
left, so that the caller decides what happens at the budget, as at any other stop. The output
holds the tokens that follow each prompt, generated and fed, in order; the caller, who returned
the fed ones, knows where they are. Fed tokens make the positions a sequence needs depend on
the callbacks, so `continuation` needs a given cache, whose `max_len` bounds each sequence: a
sequence stops once its row holds `max_len` positions, which leaves no room for its last token,
and tokens that would not fit raise `ValueError`. The step of all rows runs before the calls for
rows that take tokens in, so that a row filled by its tokens never makes the step overflow, and
these calls run together where the longest fits after the fullest of their rows, and otherwise
one per row. In a paged cache the fed tokens take blocks when they run, as other tokens do, and
count in the check before each call, and
a sequence preempted after it took them in starts again with them. A draft takes neither callback: a round adds several
tokens at once, after which a stop could not take back the positions that the draft and the
network wrote for the tokens after it, and the rounds of all rows run together.

On a CPU, 32 episodes of 4 turns, with prompts of 8 to 24 tokens, turns of 4 to 16 tokens and
answers of 4 to 12, in 8 rows of a network of 4 layers, computed 2,456 positions in one call
with `continuation` instead of 6,436 with a call per turn that runs each context again, and took
0.42 instead of 0.45 s at width 64 and 1.00 instead of 1.23 s at width 256, with the same tokens:
small networks spend most of a step outside their layers, and the positions saved count for more
in wider ones.

### Speculative decoding

Each step of `generate` reads all of the network's weights for one token per sequence, and where
reading them takes most of the step, as on a GPU, a step of a few tokens takes about as long.
With a `draft` network, a smaller model with the same inputs and vocabulary, `generate` decodes
speculatively (Leviathan et al., 2023; Chen et al., 2023): the draft proposes `draft_tokens`
tokens per sequence in as many steps, and the network scores the last token it chose and all
proposals in one call of `draft_tokens + 1` tokens. Each sequence keeps the proposals up to the
first one the network rejects and adds the network's own token after them, so a round adds 1 to
`draft_tokens + 1` tokens for one call of the network and `draft_tokens` calls of the draft.

Both networks take the prompts first, and the first new token is the network's. At the start of a
round, the network's cache holds every token but the last one chosen, the pending token. The
draft takes the pending token and proposes `d1`, takes `d1` and proposes `d2`, and so on up to
`dk`, which it does not take in: a step only for that would cost a call of the draft per round.
The network's call takes `[pending, d1, ..., dk]` and gives the logits for `d1` to `dk` and for
the token after `dk`. Greedily, a sequence keeps `d1` to `dj` while each is the network's most
likely token, and adds the network's choice at `j + 1`; these are the tokens that greedy decoding
without a draft chooses. Sampling, `di` stays if `u * q(di) < p(di)` for a uniform `u`, for the
network's probability `p` and the draft's `q` after `temperature`, `top_k` and `top_p`, as long as all
proposals before it stayed; the token after them is drawn from `max(0, p - q)`, normalised, at
the first proposal not kept, or from `p` after the last one. Then each token follows the
network's distribution, whatever the draft proposes. Rows stop at a stop token or their
`max_new_tokens` within a round, and a row that stopped feeds padding, as in a batch of one call.
With a generator per prompt, each row draws its proposals, its uniform numbers and its next token
from its own, and idle rows draw nothing, so that sampled tokens do not depend on the rows.

Both caches then drop the positions of the proposals not kept with `KVCache.truncate`, which sets
the lengths of the sequences. Where the network kept every proposal, the draft's cache lacks
`dk`, so the draft's first call of the next round takes `[dk, pending]` for those rows and
`[pending]` followed by padding for the others, two tokens for all rows, and proposes from the
last real token of each row; in a round where no row lags it takes `[pending]` alone. A compiled
draft cache runs the calls of two tokens as steps of that length too. The positions past the
lengths stay in the buffers until the next calls write over them, and no call reads them
meanwhile, since a new token attends to the positions up to its own. A paged cache keeps the
blocks of those positions for the sequence, which writes them again in the next round. A rolling
buffer has written over positions a shorter sequence needs again, so decoding with a draft needs
caches without rolling buffers, and room for `draft_tokens` positions past the last token kept,
`prompt_len + max_new_tokens + draft_tokens - 1` in all. The draft's calls are steps of one or
two tokens, compiled if its cache compiles. The network's calls of `draft_tokens + 1` tokens for
all rows have a fixed shape too, so `generate` runs them as steps of that length
(`KVCache._steps_of`): compiled, they take a graph of their own beside the one-token step, with
the fixed dispatch, so that a mixture's check is one graph, rather than running eagerly as
prompts do or breaking at every mixture as compiled prompts do.

All rows of a batch take the same rounds, so in one batch of all prompts the row that keeps
fewest proposals sets the pace, and rows whose sequences stopped feed padding meanwhile. With
fewer rows than prompts `generate` batches continuously, as without a draft (see "Continuous
batching"): at the end of a round the rows of the sequences that stopped are emptied in both
caches, and before the next round the next prompts run in calls for those rows, in the network
and in the draft, while the rounds' calls of all rows keep their shapes. Whether a row's draft
lags, and its last proposal, belong to the row and start afresh with its prompt; a sequence whose
first token already ends it frees its row before any round. Paged caches count their blocks as
without a draft, in both caches: a round reaches `draft_tokens + 1` positions past the network's
length and `draft_tokens` past the draft's, one more where the draft lags, and the blocks of the
positions a truncation dropped stay with the sequence. The host reads the caches' lengths and
blocks once per round to check that the round fits, and preempts the sequence that started last
in both caches where it does not. A preempted sequence starts again with its prompt and its
tokens but the pending one, in both caches, which then hold what they held before but the draft's
lag, so its next round draws what it would have drawn: no number twice. `DraftStatistics` counts the rounds,
the proposals checked for the rows that were generating and those kept, on the device, read once
after the last round. On a CPU, 64 prompts with replies of 1 to 32 tokens (16.7 on average) and a
draft with noise of 2 % on the weights of a network of 4 layers of width 64, proposing 2 tokens
of which the network kept 57.6 %, took 73 rounds in rows of 8 instead of 165 in batches of 8
prompts, with 17.0 % of the row-rounds idle instead of 63.3 %; with 4 proposals, 64 instead of
149 rounds. The tests check greedy tokens against `generate` without a draft for several layouts,
paged and compiled caches, fewer rows than prompts and rows that keep different numbers of
proposals, and sampled tokens against the network's exact distribution over three tokens of a
vocabulary of 5 with a chi-square test, with top-k and top-p. On a CPU, a network of 4 layers of width 64 with a copy
of itself as draft generated 48 tokens for 16 prompts in 17 calls instead of 48 with
`draft_tokens=2`, 11 with 4 and 7 with 8 (the prompt call included). With noise of 2 % of each
weight's standard deviation added to the draft's weights it took 19, 16 and 12 calls, with 5 %
39, 37 and 37, and with 10 % or more 47 or 48: the draft has to agree with the network for most
tokens of every row. These counts do not depend on the hardware; the time saved does, and was not
measured on a GPU here.

### Generation without a cache

`generate(..., use_cache=False)` decodes without a `KVCache`: each step runs the network once over
the sequences that go on, each with its whole context, its prompt and every token after it,
generated and fed, right-padded, and takes the next token from the logits at the context's last
token. That serves what a cache cannot: the networks it refuses (see "Key-value cache"), and
contexts longer than the network takes. A context longer than `window` keeps its last `window`
tokens, which then take positions from 0, so a model with absolute positions sees each window as
it saw the sequences it trained on. `window` defaults to the longest input the network takes: the
length of an `input_ids` input of fixed length, to which every call is padded, or otherwise the
fewest positions its positional encodings hold. A network that takes any length runs each call
padded to its longest context only.

The loop is that of continuous batching without a cache: at most `max_batch_size` sequences per
call, a sequence that stops making room for the next prompt, and `stop_token`, `max_new_tokens`,
`stop`, `continuation` and `return_log_probs` as with a cache, with no `max_len` to bound what a
continuation feeds. Greedily or with a generator per prompt, the tokens are those of a cache up to
rounding while the contexts fit into the window, which the tests check for dense, grouped-query,
rotary, windowed, mixture and population layers; one generator for all prompts draws only for the
sequences in a call, so in another order than a cache's rows. A mixture of experts runs without
its capacity limit, as under a cache, so that a sequence's tokens do not depend on the others in its
call. `generate` runs each call in a block that lifts the limits in its thread alone
(`applying_no_capacity_limits`, a flag of the thread's run state) and changes no mixture's
`capacity_factor`, so other threads, and other networks that share the mixtures, keep their limits
meanwhile. Each new token costs a pass over the whole context instead of one
position per layer, so the cache stays the default.

### Keys and values in 8 bits

`KVCache(..., dtype=torch.int8)` stores keys and values in 8 bits, to fit more or longer
sequences into the same memory. Each vector of `head_dim` keys or values of one position and
head has its own symmetric scale, its largest magnitude over 127, kept in the dtype of the
layer's weights in a buffer of the same shape with a last dimension of 1; the values are
`round(x / scale)` against the scale as kept (rounded up to that dtype, so the largest magnitude
stays within 127 steps), within half a step of the vector. Multiplied back, the product is rounded
to the weights' dtype, as the keys and values were. Scales per position follow the tokens
wherever the cache moves them, since every write and read of a buffer applies the same index to
its scales: rows of a call for some rows, blocks of a paged cache and slots of a rolling buffer.
`KVCache.truncate` and `reset` only change lengths and block tables, so they need nothing more.
A call quantises the keys and values of its new tokens as it writes them, and the layers attend
to the buffers multiplied back by their scales. A call of several tokens with a rolling buffer,
which attends to its new keys before writing them, attends to them quantised and multiplied
back as well, so that every call sees the keys that later calls read.

A vector takes `head_dim + s` bytes, for scales of `s` bytes, instead of `head_dim * e` in a
dtype of `e` bytes: for a GPT-2-sized network in bfloat16 (12 layers of 12 heads of 64
dimensions), 8 sequences of 1024 positions take 148.5 MiB instead of 288 MiB, 51.6 %, which
`KVCache.nbytes` reports. In the tests the logits of every layout move by less than 1 % of their
range, about 0.1 % at initialisation, and each position's most likely token stays the same. The copy of each
layer's buffer multiplied back costs time in every call; reading 8-bit keys and values inside
the attention kernel would save it, which takes a kernel of its own that is not written here.

### Weight-only quantisation

`neubau.quantize` stores the linear weights of a trained network in fewer bits for inference,
in `QuantizedLinear` modules that dequantise in each matrix multiplication; activations stay in
the network's dtype. With 8 bits a weight is a symmetric `int8` value with one scale per output
feature, and the forward pass is `linear(x, weight.to(x.dtype)) * scales + bias`; in float16 or
under autocast the scales multiply the weight instead, where the product could overflow. With
4 bits two values share a byte, the even input feature in the high half, and each output
feature has a scale and a zero point per `group_size` input features, `(q - 8) * scale + zero`,
the layout of PyTorch's own int4 kernel. A group's zero point is rounded to the scales' dtype
first; where that moves it by more than half a scale, as bfloat16 can for a group far from zero,
the group's scale grows until the 16 values reach both ends of the group. Float16 scales may be
subnormal, down to 2^-17, so that small weights are not rounded more coarsely than their range
needs. On CUDA in bfloat16 with compute capability 8.0 or
newer, layers whose sizes it takes multiply with that kernel (`aten._weight_int4pack_mm`); its
packed copy of the weights depends on the device, so it lives in buffers that are not saved and
are built again on every move and load. Other 4-bit layers dequantise and then multiply.

Quantised are the attention projections of encoder layers, causal and population layers
included, of decoder layers and of attention nodes, and every `torch.nn.Linear` of the nodes:
dense and gated feed-forward layers, experts, fully connected nodes such as an untied head, and
adapters. Routers, embeddings, norms, convolutions and biases keep their weights. A module
changes its class in place, as `torch.nn.utils.parametrize` does, so the aggregate modules of
mixtures, populations and composites, the nodes' attributes and the network's module
registration keep referring to the same objects. A linear module that several nodes share is
quantised once, so that they all hold the quantised module. `MultiheadAttention` reads its
weights itself and cannot use a quantised module, so an encoder layer that has one gets an
equivalent `GroupedQueryAttention` over the same parameters, whose `in_proj` module then holds
the quantised fused projection; a `MultiheadAttention` that several nodes share is refused,
since each would get a module of its own, also when `nodes` selects only some of them, whose new
modules would quantise weights that the others still read. Decoder layers and attention nodes
get a `SplitProjectionAttention` instead, with a module for each of the query, key, value and output projections, since their
cross-attention projects the queries and the keys of different inputs; it computes what
`MultiheadAttention` computes, masks and dropout included, through scaled dot-product attention,
and quantising each part of the fused weight gives the integers of quantising it whole, as both
schemes quantise each output feature apart. `QuantizedLinear` is deliberately not a subclass of `Linear`: the
grouped and fixed dispatches would otherwise stack its integer weights as floats, so mixtures run
quantised experts with their own modules instead. A tied head projects with the token embedding,
which lookups still need in full; `tied_heads=True` gives it a quantised copy of the embedding
weight, which does not follow later changes of the embedding. An output head holds its copy as
its model; a multi-token head keeps its adapter as its model, as an `AdapterWithTiedHead` that
holds the copy as `head` beside the adapter layers, under their old names, and runs those layers
alone when called, so that the head projects after the residual connection. These new modules
are registered by the network passed to `quantize` and by the composite nodes in it
(`CompositeNode.refresh_model`); another network that shares such a node keeps registering the
old module, and so misses the new one in `parameters()`, `state_dict()` and `to()`, until
`quantize` is called on it too, which finds the node quantised and registers its modules.
Quantised weights cannot be trained, and the node transformations other than `post_norm_to_pre_norm` refuse quantised
nodes, so a network is trained and transformed first and quantised last.

A quantised node's configuration records each quantised module and its scheme under
`"quantization"`, so loading builds the quantised modules, the attention swaps and the heads'
copies included, before it loads the weights, and the record enters the state ID together with
the integer weights and scales. Quantisation is deterministic, so the same weights quantised the
same way give the same state ID, and nodes left as they were keep theirs.

Outlier features (`outlier_features`) keep a few input columns of a layer's weight in the scales'
dtype. Activations rather than weights are what is large there, so finding them takes inputs:
`quantize` holds the original weights, runs the network on the calibration batches through the
quantised layers, whose forward pre-hooks record the largest magnitude of each input feature,
and quantises the layers again with zeros in the chosen columns. A zero widens no 8-bit row's
range, which is symmetric about zero, nor that of a 4-bit group whose weights have both signs; in
a 4-bit group whose other weights all share a sign it stretches the range to zero, which rounds
them more coarsely. The layer keeps what the original columns differ from the dequantised zeros
by, not the columns themselves, so that every form of its product, the dequantised weight, the
scaled output of one 8-bit row and PyTorch's int4 kernel, adds them back exactly: `index_add` into
the dequantised weight, or a product with the outlier inputs added to the output.

Fitted scales (`fit_scales`) take inputs as well, from the same calibration run: the pre-hooks
also keep a few hundred rows of each layer's inputs, from each call up to an even share of 512,
spread evenly over the call's rows, so that the samples of a large layer fit into a GPU's memory.
`fit_clip` then rounds the weight once for each fraction of `FIT_CLIP_RATIOS` and keeps, for each
scale, the fraction with the least sum of squares of its weights' rounding errors multiplied with
their input features: the error that scale adds to the layer's outputs. The products go in chunks
of the weight's rows. A scale of 8 bits covers a row, so the shares add up to the outputs' error
and the search minimises it among the fractions; groups of 4 bits share their row's outputs, and
their errors can cancel, which the search leaves out, as AWQ's does. The fractions are the only
thing fitted: the clipped weights still round to nearest, and the stored scales and zero points
are those of the clipped ranges, so a fitted layer saves, loads and multiplies as any other. The
inputs come through the layers quantised to nearest, as in the run that finds outlier features,
not through layers already fitted, so one run serves every layer. Each layer's fit is a local
one: it need not lower the error of the network's outputs, which only a measurement shows.

Calibration runs the network after its modules have changed, so it can fail where the checks made
before any change cannot see, such as on a batch of the wrong shape. A call with calibration
therefore first notes what it may change: the class, parameters, buffers, submodules and other
attributes of each module of the selected nodes, and the modules the nodes hold. If anything
raises before the call returns, it puts these back and registers the modules again, so the
network is left as it was, with its original weights, which the call holds until then anyway, and
a second call quantises it anew. Since quantised modules stay as they are, `outlier_features` and
`fit_scales` apply only to the modules a call quantises, and a call with either that finds none
left to quantise raises a `ValueError` rather than return as if it had applied them.

The head costs the most accuracy. GPT-2's final hidden states have a few outlier features, at
most about 300 where the others stay below 2, which magnify every rounding of the head's
weights. On an RTX 4070, over 256 LAMBADA passages, GPT-2 with 8-bit layers kept the most likely
token of its bfloat16 model at 91.7 % of positions (mean KL divergence 0.025); with the head in
8 bits too, at 77.9 %, and with it in 4 bits at 18 %. On a CPU, over 8 passages, 4-bit layers
kept 77.7 % in groups of 128 and 81.0 % in groups of 32. On the RTX 4070, with the
steps as CUDA graphs and Inductor's coordinate-descent tuning, one sequence generated 1,115
tokens per second in bfloat16, 1,628 with 8-bit layers and head, and 2,005 with 4-bit layers and
an 8-bit head. The 8-bit figure needs the tuning, which fuses the cast, the multiplication and the
scaling of one row into a kernel that reads the 8-bit weight. Compiled without it, or for several
rows, Inductor turns that form into PyTorch's int8 matrix multiplication (`_weight_int8pack_mm`),
which is several times slower than a floating-point one: 407 tokens per second for one sequence
and 1,543 for 16. There 8-bit layers multiply with their scaled weight instead, which with the
blocks' layers quantised generated 1,051 tokens per second for one sequence and 10,793 for 16,
against 11,394 in bfloat16 and 11,982 with 4-bit layers. GPT-2 small hides the cost of the
dequantised weight behind kernel launches; in Qwen3 4B, where reading the weights takes most of a
step, 8-bit layers in this form generated at half the bfloat16 speed, and 4-bit layers, which the
int4 kernel multiplies without a dequantised copy, one sequence at 2.6 times it.

`KVCache.compile` therefore turns the tuning on for networks with 8-bit layers. A layer picks the
form of one row's product while `torch.compile` traces it, from
`torch._inductor.config.coordinate_descent_tuning`, so the cache's network sets that flag for the
duration of each call it compiles or runs compiled, other than compiled prompts, whose many rows
take the other form anyway, and restores it afterwards; Dynamo guards on the value it read, so
the steps compile once. The flag is global, so code compiling in another thread meanwhile sees it
too. With the tuning, one sequence of Qwen3 4B in 8 bits generated 72.7 tokens per second,
against 54.4 in bfloat16.

`export_network` runs quantised networks elsewhere through `torch.export` rather than a format of
NEUBAU's own: tracing a network calls its nodes' own code, so a program holds the quantised layers'
integer weights and the operators that dequantise them, and a runtime needs nothing beyond PyTorch's
operators to run it. It traces in non-strict mode, which runs the Python of the nodes, so a setting
or size read as a Python value is fixed at the example's. For programs of several shapes the layers'
input checks compare sizes as they are, which records that two inputs' sizes are equal rather than
what they are, and the program checks the shapes of each call against the ranges `torch.export`
derives. Sequences of any length run through the network that a key-value cache runs: the same nodes
behind inputs whose sequence dimensions take any size, up to the length the network's inputs
were built for, or, where they take any length already, as the open models' builders make them,
the length its positional encodings reach. Three things in PyTorch 2.13 needed working around.
`torch.export` cannot match dynamic shapes to a `forward` that takes only keyword arguments,
as a network's does, so it traces a module whose `forward` names the inputs. Merging two dimensions
of which one is symbolic branches on whether that one is 1, which would fix the block size of the
fixed dispatch, so while exporting the dispatch concatenates its blocks instead; `torch.arange`
branches on a size of 1 too, so there each block has at least two rows, the second filler where an
expert's capacity is one pair. And a program
cannot store the floor of a division of floats, so while exporting a mixture computes its capacity
by truncating the quotient, which gives the same for these positive values unless rounding puts the
exact quotient just below a whole number. An example size of 1 would be fixed too, so the examples
need two sequences and positions. The grouped and loop dispatches of a mixture read how many tokens
each expert gets on the host, which a graph cannot hold, so only the fixed dispatch exports.

### Low-rank adapters

A low-rank adapter (LoRA) gives a projection with the weight `W` an update of rank `r` that trains
in its place: the layer computes with `W + (alpha / r) B A`, where `A` is `(r, in)` and `B`
`(out, r)`. `B` starts at zero, so a new adapter changes nothing. The two factors of a projection
are a `LoRAWeight`, and the adapters of one layer a `LoRANode`, which joins the network unlinked:
it is never called, it only holds the factors, so they train, move, save and load as any node's
weights do, apart from the layer's.

A slot names one projection of a layer built with `EncoderLayer` or `CausalEncoderLayer`
(`lora_slots(layer)` lists a layer's slots with their shapes). The projections that a layer computes
with one fused weight are slots of their own, each with its factors and its rows of that weight:

| Layer part | Slots |
| --- | --- |
| Attention, `MultiheadAttention` or `GroupedQueryAttention` | `attention_query`, `attention_key`, `attention_value` (rows of `self_attn.in_proj_weight`; with fewer key and value heads their slots have fewer rows), `attention_out` |
| Dense feed-forward part | `ffn_in`, `ffn_out` |
| Gated feed-forward part (SwiGLU, GeGLU) | `ffn_gate`, `ffn_up` (rows of `ffn.gate_up_proj.weight`), `ffn_down` |

That covers the layers of the default builders and of GPT-2's, Llama's and Phi-3's layouts. A layer
whose feed-forward part is a child node, such as a mixture of experts, has the slots of its
attention only, since the child holds those weights.

The layer keeps its weights where they are. A module with an adapted weight gets a class of its own,
derived from its class, in which reading the weight returns the stored parameter plus the updates of
the adapters that are switched on. Everything that reads the weight therefore computes with the
adapters: the module's `forward`, PyTorch's attention, the layers' own projections for
`padding_side="right"` and the key-value cache, the statistics, and a compiled or exported network.
The module's parameters, their names and the layer's state ID stay as they are, so `state_dict`,
`load_state_dict` and assigning a new `Parameter` work as before, and the layer is saved as it is
without adapters. A call of an adapted module adds the updates once, however often the module reads
a weight (PyTorch's attention reads its fused weight up to five times), which costs a product of the
two factors per adapted weight and call; folding the adapters in removes it. A read outside such a
call adds them anew. An adapter's switch (`enabled`) is its own, shared by every thread and network
that runs the layer, and `torch.compile` guards on it: a compiled network compiles once more for the
other setting.

`neubau.lora` works on a network. `add_lora_adapters(network, rank=..., alpha=...)` adds a node
named `<layer>_<adapter>` per layer, for the layers and the slots or slot groups (`"attention"`,
`"ffn"`) it is given, by default all; `adapter` names the adapter set, and a layer can carry
several sets, whose updates add up. `lora_nodes` lists them and `adapter_parameter_count` counts
their weights. `merge_lora_adapters` folds the adapters that are switched on into the stored
weights, then zeroes `B` and switches them off, so that the network computes the same from its
weights alone; `remove_lora_adapters` takes the nodes out and gives the modules their classes back;
`adapters_disabled` switches them off for a block. The functions see the nodes of the network they
are given: the layers inside a composite are adapted through its inner network
(`composite.network`). Which weights train stays with the training code: new factors require
gradients, and `network.requires_grad_(False)` before adding them freezes the rest.

Persistence needs nothing of its own. A network saved with adapters holds their nodes like any
others, and loading it attaches them again, for the adapter nodes whose target, the layer's name,
the network holds; `enabled` is saved when it is False. An adapter set is saved apart from its model
as a network of its nodes alone, `Network("task", nodes={node.name: node for node in adapters})`
(a network without links saves as its nodes), and `attach_lora_adapters(network, nodes)` puts a
loaded set onto a model, so several sets are kept beside one copy of a model's weights.

What the mechanism cannot serve raises a `ValueError` that names the node and the reason:

- A quantised layer keeps no weight to add to, so it takes no adapters, and `quantize` refuses a
  layer that has them. Fold them in and take them out first.
- A layer without attention of its own (`SparseTopKEncoderPopulationLayerNode`, whose experts are
  the layers) and every other node type take none.
- `shard_network` refuses a network with adapters, and the functions above a sharded network: FSDP
  gathers a node's weights around the node's call, and an adapter node is never called.
- A layer is not copied or moved apart from its adapter nodes: `Node.clone()` of such a layer, and
  with it the transformations and the growing that copy layers, a structural change that replaces
  one of the two, and `Network.lock` of one without the other are refused. Copying the whole
  network copies both, and new layers go in beside adapted ones (`deepen_network`).
- `llama_state_dict`, `phi3_state_dict` and `gpt2_state_dict` refuse layers whose adapters are
  switched on, since they give the stored weights, which are not what the layer computes with.
  After folding they hold the folded weights; with the adapters switched off, the stored ones.

Two things to know: `torch.nn.MultiheadAttention` takes its fast path only in evaluation mode
while no tensor requires gradients, which new factors do, so outputs before and after adding
adapters are equal to the bit under `torch.no_grad()`, and otherwise as close as PyTorch's two
paths are. And a module with adapters cannot be pickled, as one changed by
`torch.nn.utils.parametrize` cannot; persistence saves weights, not modules, and is unaffected.

### Adding a node type

A new persisted library node should normally provide:

1. A typed constructor that calls `super().__init__` and sets a stable `type` string.
2. `model` and `trainable` when it owns PyTorch parameters.
3. `configure_from_schema` or `configure_from_schemas` when it changes or validates
   shapes.
4. `__call__` returning a tuple with one value per output port.
5. `to_persisted_config` containing JSON-serialisable constructor state.
6. `from_persisted_config`, or `from_persisted_storage` when reconstruction needs child
   nodes or other persisted objects.
7. `child_nodes` and ownership behaviour when it composes nodes hierarchically.
8. Unit tests for schema behaviour and integration tests for graph execution and
   persistence round trips.

Function-backed nodes must register persistence-safe callables through
`register_callable`. Persisted classes and callables must remain importable by their
stored module path or registered callable ID.

## Networks

### Directed graphs of nodes

`Network` is a directed graph whose vertices are named node objects and whose edges are
`Connection` records. Each connection specifies:

- Source node key and source output port.
- Target node key and target input port.

Input ports on a node must be unique and contiguous. The graph must be acyclic. Linking
or unlinking nodes refreshes reverse edges, topological execution order, schema
configuration, and PyTorch module registration.

A node's input ports are linked in order, and the nodes themselves in any order: schemas are
configured once every node that feeds another is fed itself, and until then a call or a save
raises a `ValueError` that names the node without inputs. `Network(name, nodes=...,
connections=...)` links a network at once, from connections by source key as
`network.connections` holds them. It checks them as `link` does and takes them in any order.
If they do not make a whole graph that the nodes fit, it raises a `ValueError` and the nodes
keep the schemas they had. Loading builds a network this way.

At runtime, `Network.forward(**kwargs)`:

1. Resolves required inputs from `InputNode.name`.
2. Validates that tensor inputs use the network device (eager mode only, see below).
3. Executes nodes in topological order.
4. Routes tuple outputs through explicit connection ports.
5. Returns a dictionary keyed by `OutputNode.name`.

This explicit graph representation is flexible and extendable. New node types do not
require changes to the network executor as long as they follow node port and schema
contracts.

### Node sharing between networks

Sharing is based on Python object identity. If the same node instance is inserted into
multiple networks, those networks use the same module and parameters. An optimiser
update through one network is immediately visible through every other network that
references the node.

When optimising several networks together, use `collect_unique_parameters` rather than
concatenating each network's parameter iterator. This prevents shared parameters from
appearing in multiple optimiser groups.

Factories use `FactoryState.shared_nodes` to cache and intentionally reuse node groups.
Default, MoE, and population factory families use this mechanism for shared embeddings,
encoder bodies, experts, and core processing sections.

Schema reuse remains part of sharing safety. One strict node instance cannot be reused
with incompatible inferred schemas; schemas that differ only where one side has a
wildcard dimension are compatible.

A second network over all the nodes of a first is `Network(name, nodes=first.nodes,
connections=first.connections, run_settings=first.run_settings)`. It keeps copies of both
mappings, so `insert_node`, `replace_node`, `link` and `add_node` change it alone, while the
node objects, their parameters and their saved states are the first network's. Several
extensions of one model are made this way (see "Extensions beside one copy of a model" below).
The run settings of single nodes, the metadata and the object ID are not taken over.

### PyTorch module integration

`Network` extends `torch.nn.Module`. It recursively registers unique modules owned by
graph nodes and child nodes. Consequently:

- `network.parameters()` exposes trainable tensors to PyTorch optimisers.
- `network.to(device)` moves the complete registered hierarchy.
- `network.train()` and `network.eval()` propagate module mode.
- Autograd traverses node execution normally.
- PyTorch schedulers, losses, distributed wrappers, and compilation tooling can operate
  on the network where their normal custom-module constraints are satisfied.

Mode propagation also traverses the complete node hierarchy. Coordinator aggregate
modules and disconnected nodes inside composites therefore stay synchronised with
`Network.train()` and `Network.eval()` even when only their child modules are registered.

Under `torch.compile` the executor and the nodes skip checks that read tensor contents
or walk the node hierarchy: the network's input-device check, the causal-mask content
check and the right-padding check of `padding_side="right"` layers. Structural checks of
shapes and dtypes still run, and in eager mode all checks run. Without these checks
a dense network such as the one `build_default_lm` builds compiles to a single graph,
forward and backward, with either padding side and with activation checkpointing. A
caller that compiles a network can run `validate_causal_mask` and
`validate_right_padded` itself before the compiled calls. With the grouped and loop
dispatches, token-routed MoE and causal population layers gather a data-dependent number of
tokens per expert, so they break the graph; with `dispatch="fixed"` they compile into it
(see "Attention, expert and memory options"). The sequence-routed
`SparseTopKEncoderPopulationLayerNode` gathers a data-dependent number of sequences per expert
and still breaks it.

Training-time snapshots use the network's flat PyTorch `state_dict`, which covers every
registered root and child parameter or buffer and restores through strict
`load_state_dict` validation.

This makes networks compatible with most state-of-the-art training frameworks that
accept custom `torch.nn.Module` instances. Integrations that assume positional inputs or
a tensor-only output may need a small batch/output adapter because core networks use
keyword inputs and dictionary outputs.

The framework deliberately does not own a training loop. Training policy, losses,
optimisers, schedulers, mixed precision, and metric collection remain external PyTorch
concerns.

### Devices and sharded weights

A network has one main device, that of every tensor of its nodes except the experts that a
mixture placed on devices of their own, and in eager mode `Network.forward` checks that its
tensor inputs are on it. Working the device out walks every parameter and buffer of every node,
so the network keeps the device it worked out together with a mark (`_input_device_record`).
The mark is one object for the whole process (`base_node._DEVICE_MARKER`), replaced whenever
tensors of nodes may have moved: by `Network._apply` (`to`, `cuda`, `cpu`, `half`, `to_empty`
and the others), by `Node.to`, also after a move that failed part of the way, by
`Network._refresh_modules` on any change of a network's nodes, by `place_experts` and by
`shard_network`, which moves the weights to the mesh's device. It covers
the whole process rather than one network, since nodes are shared between networks and nested
in composite nodes: a move anywhere makes every network work its device out again on its next
call, which costs one walk. Copies and unpickled networks hold a mark that is no longer
current. A network that finds an input on another device works its device out again before it
raises, so a kept device never gives a false error. Tensors moved or replaced directly through
PyTorch, such as with `node.model.to(...)`, by assigning parameters or with
`load_state_dict(assign=True)`, do not replace the mark: inputs on the device those tensors
left then meet PyTorch's own device check, and inputs on their new device make the network work
its device out again. The check is skipped while `torch.compile` traces, and `Network.device`
still walks on every read. On one CPU thread, keeping the device made the forward pass without
gradients of a 12-layer tiny `build_default_lm` take 1.65 ms instead of 2.00 ms, and a training
step 5.70 ms instead of 6.01 ms.

`SparseTopKMoELayerNode.place_experts` places a mixture's experts (see "Attention, expert and
memory options"), and `spread_experts(network, devices)` gives expert `i` of `n` the device
`devices[i * len(devices) // n]`, in every mixture of a network. Both check every device before
any expert moves and raise a `ValueError` for one the machine lacks. The mixture records the
devices, and the network checks that each placed expert is still on its device. Every move of a
network, which reaches `Network._apply` also through a module that holds the network, such as
`torch.compile(network)` or a parent module, and `Node.to` leave placed experts where they are:
for the length of the move, `keeping_placed_nodes` gives the modules of each placed expert an
`_apply` of their own, which applies only the move's change of dtype, or nothing for `Node.to`, so
the experts never pass through the main device and its memory. `Network.to` knows the move and
keeps its change of memory format too; `Network._apply` sees only the function that a move applies
to each tensor, and applies it to an empty tensor on the CPU to tell where it puts tensors and in
which dtype. Conversions without a move, such as `half()`, convert placed experts where they are.
An expert moved by itself, and an expert on another device that was not placed, is still an
error, so experts moved by mistake are still caught. A network saves the
placement of its mixtures in its manifest, the device of each expert or null by mixture object ID,
which makes the manifest `neubau.network.v3` and enters the network's state ID; loading places the
experts again once it has found every device on the machine, unless `place_experts=False`. Composite
nodes load their inner networks without placing experts, which the outermost network places.

`neubau.shard_network` shards a network's weights across processes with FSDP2
(`torch.distributed.fsdp.fully_shard`), node by node. Nodes read weights directly rather than
only through their modules' `forward`: attention reads `in_proj_weight`, a tied head projects
with the embedding's weight, and mixtures stack their experts' weights. Each top-level node,
with its child nodes, therefore becomes one unit through a small module that calls the node,
and the network calls the unit instead of the node (`Network._node_runners`), so the node's
weights are full for its whole call and again for its backward pass. For the factory language
models each encoder layer is a unit; a composite node that holds a whole stack is one. Weights
that several nodes use, such as an embedding tied to the head, are sharded with the network as
the root and gathered for its whole forward pass. The units are not registered as submodules,
so the keys of `state_dict` stay as they are; each unit is therefore an FSDP root of its own,
which is why `reshard_after_forward=True` is passed explicitly. A mixture's experts get other
tokens on each process, and the capacity limit counts each process's own batch, as with
`DistributedDataParallel`. Every process must reduce every weight, also that of an expert
without tokens on one of them; `set_reduce_scatter_unused_params` does that, and without it
gloo aborted the process, so on PyTorch 2.10, which lacks it, `shard_network` refuses
networks with sparse mixtures.

Files written from a sharded network are those of an unsharded one. `gathered_weights` swaps each
sharded weight for a full one, once per weight so that ties stay tied; the nodes' cached weight
digests go by each weight's storage as well as its shape, dtype and version, so they tell a gathered
weight from the one before. Saving, or working out a state ID, with sharded weights outside it
raises. To load, every process loads the network and shards it again. A network has either placed
experts or sharded weights, not both: `shard_network` refuses placed experts, and
`spread_experts` and `quantize` refuse a sharded network, so place experts and quantise before
sharding.

A key-value cache's network shares the source network's nodes but is a network of its own, which
FSDP does not know. It calls the nodes through the source's `_node_runners`, so each node's unit
gathers its weights, and runs each outermost call inside `Network._call_as_root`, which
`shard_network` registers with FSDP (`register_fsdp_forward_method`), so that the weights the
network shards itself are gathered around it as around the network's own calls. Unsharded, that
method only calls. Tests run two CPU processes with gloo, and compile with the `aot_eager` backend.
The same tests run with NCCL on two CUDA devices, compiled by Inductor, on a machine that has them;
they have not run on one yet.

An optimiser's state is no part of NEUBAU's files, but `save_optimizer_state` and
`load_optimizer_state` keep it in a directory of its own with `torch.distributed.checkpoint`.
`get_optimizer_state_dict` keys the state by the names of the network's weights. `shard_network`
keeps the units it shards in `_node_runners`, outside the module tree, so a sharded network's
weights keep the names of an unsharded one, and the same checkpoint loads into either, on any number
of processes: each process writes the shards of the state it holds and reads those its own weights
need. Without a process group the checkpoint is written and read by one process.

### Transforming trained nodes

`neubau.transformations` never changes a node in place: editing a node would leave stale
module registrations in every network that holds it, and nothing to compare with. Each
operation returns a `Transformation` holding a new node built from a copy, with fresh object
IDs and the original's name, so the original keeps working in every network that holds it and
`output_drift` can compare the two; child nodes that the operation leaves alone stay shared.
`exact` means the same outputs in evaluation mode, up to rounding, at every position that is not
padding: a mixture gives padding zero output, where a dense layer computes one. A transformed node
keeps what a copy of the original keeps, also where it is built anew, as for a wider residual
stream: its training mode, description, metadata, run settings, history and statistics, and the
original's frozen parameters stay frozen. Counts of units that change, such as the activity of hidden units or the
attention entropy of heads, stay with the units that remain, and new units count from zero; a
mixture with a new expert counts its routing from zero. Nodes built new, such as a zero-output
layer, start without a history. A new mixture places its experts as the original did (see
`place_experts`), by index, and the new expert of a split runs with the router. Every operation but
`post_norm_to_pre_norm`, which moves only norms, raises a `ValueError` for a node that has
quantised layers or whose child nodes have, since it would have to resize or copy their integer
weights and scales; a network is transformed before it is quantised.

Widening adds hidden units whose output weights are zero. A zero-output layer has zero weights
and biases in the output projection of its attention and in the output layer of its
feed-forward stack, so in a pre-norm stack the residual stream passes through it unchanged,
while in a post-norm stack its two norms still act.
`dense_to_moe` copies the layer's weights into each expert's own module, gated or dense, with biases
or without, as the layer has them, so the experts load as saved, and since the combine weights of
the selected experts add up to one, any routing gives the dense output. Its router starts from a
fresh router's random weights: a zero router would be exact too, but would give every expert the
same gradients, so they would never part. With `share_layer=True` the layer it returns holds the
mixture and nothing else: it computes with the attention and norms of the layer it came from (see
"Hierarchical composition"), where the default is a copy of them. Transformations that give a
sharing layer a new feed-forward part keep it sharing; those that change attention or norms
(`add_attention_heads`, `post_norm_to_pre_norm`, `learned_to_rotary`) return a layer with its own,
and the shared layer stays as it was. `split_expert` gives the new expert the split expert's
router weights and lowers both router biases by ln 2, so each half gets half the probability and the
other experts keep theirs; in a top-k mixture the selection changes, so only tokens that select
neither half keep their output. `post_norm_to_pre_norm` moves the norms by half a layer: in a
post-norm stack `norm1` normalises what the feed-forward layers read and `norm2` what the next
layer's attention reads, so each copy's `norm2` takes its layer's `norm1` and its `norm1` the
previous layer's `norm2`. On a trained model this moved the outputs less, and repaired faster, than
keeping every norm where it was. `learned_to_rotary` gives the positional-encoding node the encoding
`"none"` and its layers rotary positions, which swaps their `MultiheadAttention` for
`GroupedQueryAttention` over the same weights; the result is the network the factory builds with
`positional_encoding="rotary"`.

`replace_node` and `insert_node` change a network's nodes and connections in one step: they
configure schemas, register modules and apply run settings, and if anything fails they restore
the previous state, schemas included. Run settings set for the replaced node, or for its child
nodes at the same positions, carry over to the new node, which takes the network's training
mode. `insert_node` wires the new node's other inputs from the sources of the node it follows,
such as a stack's masks. Other networks and parent nodes that hold the old node keep it, and an
optimiser must be built again for the new parameters. Both refuse a sharded network, whose FSDP
units would keep running the old nodes, as `Network.lock` does: a network changes before
`shard_network` shards it.

Layers can share one `ffn_node`, as causal population layers share their expert pool. A
transformation of one of them copies that layer with a new `ffn_node`, so the layer leaves the
pool. `replace_ffn_node` keeps a pool shared instead: the shared node is transformed once, and
every layer of the network that holds it is replaced by a copy that holds the new one, in one
step as `replace_node` does, with a population layer's `num_experts` following the pool.
`dense_to_shared_moe` builds such a pool from dense layers: `experts_per_layer` copies of each
layer's feed-forward layers under one new router. The router sees a token's hidden state, not
its layer, so no routing gives every layer its own feed-forward output at once: the conversion is
approximate and needs repair by training, after which every layer can draw on the feed-forward
weights of all of them.

Measured on trained 3-layer language models (`d_model=32`, `d_ff=64`, a vocabulary of 64,
learned positions) on a task that repeats the first half of each sequence, whose best loss is
about 1.941; the pre-norm model reached 1.946 and the post-norm one 1.949, with logits up to
about 13. The change is the largest absolute change of a logit, and repair steps are optimiser
steps on the task:

| Operation | Exact | Change | Loss after it, and after repair |
| --- | --- | ---: | --- |
| Widen `d_ff` from 64 to 128 | yes | 0 | 1.946 |
| Prune by weight norm from 64 to 48 | no | 6.28 | 1.948; 1.942 after 30 steps |
| Prune by weight norm from 64 to 32 | no | 8.96 | 1.960; 1.944 after 30 steps |
| Deepen a pre-norm stack | yes | 0 | unchanged |
| Deepen a post-norm stack between layers | no | 0.448 | 1.949; 1.946 after 30 steps |
| Dense to 4 experts, top-2, no capacity limit | yes | 3.8e-6 | unchanged |
| The same with gating noise 0.01 | no | 0.339 | 1.946 |
| Split an expert of a top-2 mixture | no | 0.57 | 1.944; 1.943 after 30 steps |
| Post-norm to pre-norm | no | 11.7 | 2.746; 2.025 after 30 steps, 1.963 after 100 |
| Learned to rotary positions, pre-norm | no | 12.6 | 4.126; 2.656 after 100 steps, 2.019 after 300 |
| Learned to rotary positions, post-norm | no | 14.8 | 4.196; 2.291 after 300 steps |

`neubau.growing` applies these transformations to a whole stack. Its recipes change a network in
place, since growing is a sequence of changes to one model: `grow` copies the network before a step
only to measure the drift, and calls a repair the caller supplies, which owns the training, the data
and the optimiser; a step replaces parameters, so an optimiser from before it would hold parameters
the network no longer has. `widen_network` builds every wider layer before it changes the network,
then puts them in at once, so a layer that cannot widen, such as one that has more hidden units
already, leaves the network unchanged; a pool that layers share widens once, and their copies hold
it. `add_attention_heads` keeps the head size and widens the attention: the heads no longer fill
`d_model`, so the layer moves from `torch.nn.MultiheadAttention`, which ties the two, to
`GroupedQueryAttention`. In a layer with grouped key and value heads, query head `h` reads key and
value head `h // group`, so the old query heads must keep their places within the groups: the new
heads of each group follow its old ones, and new key and value heads start new groups. A group may
grow but not shrink, since its old heads stay with their key and value head. `widen_residual` widens
`d_model` by copying features, as Shen et al. (2022) grow transformers in width: the stream `x`
becomes `factor` copies of `x`, whose mean and variance, or root mean square, are those of `x`, so a
norm with copied scales and biases outputs copies of what it did, and the attention, which keeps its
head size, keeps the scale of its scores. The weights that read the stream need columns that add up
to the old ones over the copies of each feature. Equal parts would give the copies equal gradients,
so they would stay copies and the wider model could learn nothing the narrow one could not; the
parts therefore differ by noise that sums to zero over them, as in the random split of Net2Net (Chen
et al., 2016). Two parts of a network depend on `d_model` itself: an embedding scaled by
`sqrt(d_model)`, whose copies are divided by `sqrt(factor)`, and the sinusoidal table, whose
frequencies depend on `d_model` and whose wider version holds other sinusoids; a learned table
holding copies of the old one takes its place. A tied head reads the stream with the embedding's
copies, which multiply the logits by `factor`, or `sqrt(factor)` with the scaled embedding, and the
norm before it divides its scales and biases by as much; that norm must feed the head alone, since
it divides its output for every node it feeds. NEUBAU has not measured how a widened model trains
yet. `merge_networks` follows the Branch-Train-MiX method, which found that branches trained from
one base on different data stay close enough in their attention and embeddings for the mean of those
to serve all of them, while their feed-forward layers become experts that a new router chooses
between, so that a repair mostly trains the router. NEUBAU has not measured this itself yet. The
branches must differ in their weights alone: `merge_networks` compares the types, saved options and
child nodes of their nodes, their connections and the shapes, dtypes and devices of their
parameters, and names the first other difference, such as one layer's `norm_first`, before it builds
anything.

## Persistence

### Identity model

Persisted objects use two identities:

- `object_id` identifies the logical node, network, or checkpoint across saves.
- `state_id` identifies one content-derived state of that object.

Each object directory contains content-addressed state directories plus `current.json`,
which points to the active state. Save operations retain the current state and a bounded
number of previous states.

`persistence.backend` centralises state hashing, paths, current pointers, and retention.
Pruning keeps recent states plus anything reachable through checkpoint, network, child,
or composite references.

Saves flush state files before atomically replacing `current.json`. A persistence lock
prevents save, load, and pruning operations from racing each other.

Object IDs are validated portable path components, while state IDs are canonical
lowercase SHA-256 hashes. Every derived storage path is resolved and required to remain
inside its persistence root, including when symlinks are present.

Given a `parts_dir`, storage is divided into:

```text
parts_dir/
  .nodes/<object_id>/states/<state_id>/
  .networks/<object_id>/states/<state_id>/
  .checkpoints/<object_id>/states/<state_id>/
```

### Node-centric weight ownership

Weights are persisted at the level of their respective nodes. A node manifest records
its importable class, type, schemas, constructor configuration, metadata, child
references, and weight information. Its weight file contains only tensors owned by that
node.

Child-owned tensors are excluded from a parent's weight file. Child nodes are saved
first and referenced by object/state ID. This keeps ownership unambiguous and allows
shared experts, routers, embeddings, and other components to remain independent
persisted objects.

A node's manifest records a digest of its weights. Loading checks it before it imports the
node's class, and it enters the state ID. The digest is of the tensors' contents: for each
tensor, in the order of the names, its name, dtype, shape and layout as a JSON list, and its
elements as bytes, row by row with each element little-endian
(`neubau.persistence.validation.state_dict_digest`). It does not depend on the platform, on
PyTorch's version or on the storage a tensor lies in, so equal weights have one digest and one
state ID wherever they are saved, and a file written on one machine loads on another. The
weights' entry of the manifest names this as the format `torch.state_dict.v2`. Up to 0.3.0 the
digest was of each tensor as `torch.save` writes it (`torch.state_dict.v1`). What `torch.save`
writes holds PyTorch's `serialization_id`, half of which is a hash from the C++ standard library
that PyTorch was built with, so a file from Linux failed its check on macOS at the same version
of PyTorch. Files of `v1` still load where a build like the one that wrote them checks them, and
a mismatch there says what the digest depends on. Saving a node loaded from one writes a `v2`
state, whose history follows the `v1` state. 0.3.0 refuses `v2` files with a format mismatch.

Load APIs accept a PyTorch `map_location` device and default to CPU. Reconstructed modules
adopt persisted tensors rather than copying them into constructor-default tensors, so
floating dtype and requested placement survive reload. Tensors that a node does not save, such
as the table of sinusoidal positions, move to `map_location` with them.

A node's configuration lists, under `frozen`, the names of its saved parameters that do not
train, only when there are any, and loading freezes them again. The list enters the state ID, so
freezing a weight gives its node a new state, while nodes without frozen weights keep theirs.
NEUBAU 0.2.0 passes over the key and loads every weight trainable, as it always did; the weights
compute the same, so the list needs no requirement (below).

### What a node file requires

A node rebuilds from the configuration keys its class reads, and NEUBAU 0.2.0's classes pass
over keys they do not know. A layer option added later would therefore load there as the layer
without it, which computes something else. Options are saved only when they are set, so a
configuration says what its node needs: `neubau.persistence.requirements` names it
(`layer_option:<key>` for the options of open models, `activation:silu`,
`positional_encoding:none`, `quantization`, and `shared_layer` for a layer saved without attention
and norms of its own), and a node that requires something is saved in the
format `neubau.node.v3` with that list. 0.2.0 reads only `neubau.node.v1` and `v2`, so it refuses
these files with a format mismatch; later versions read `v3` and refuse a file whose list holds
something they do not know. A node that requires nothing keeps `v2`, so files that 0.2.0
computes correctly stay readable there. A version that adds an option, or a value of one, adds a
requirement for it, and the layer's `_layer_options_config` and a test hold its options and the
requirements together. New node classes need none: loading an unknown class fails on the import.
The list is no part of the state ID, since the configuration already decides it.

### Training history and statistics

A state ID covers a node's class, name, type, schemas, configuration, child state references,
callable and metadata, and the digest of its weights. It does not cover the object ID, the time
of writing, run settings, the history or statistics, so equal weights keep one state wherever
they were trained. A node keeps the records of `record_training` in memory, merged by sources
and tasks, until it is saved as a new state. That state's manifest then holds a `history`: the
parent state (a `StateRef`, the state the node was last saved as or loaded from), the records
since then, running totals and a snapshot of the statistics counted since the parent. The
history is written once, with the state: saving unchanged weights again finds the state and
leaves its history as it is, and the records wait for the next new state. Each total adds the
records to the parent's total, so `node_lineage`, which follows the parents while their states
are saved, ends at a pruned state with the totals of the whole lineage intact. Keeping the
history in the weights or the metadata would give equal weights different state IDs, and
keeping every record of the lineage in each state would grow without bound. Copies keep their
original's parent and pending records under their own object IDs, and a shared node collects the
records of every network that records training with it, so a batch is recorded once, on the
network that trained on it. Manifests without a history, such as those of NEUBAU 0.2.0, load
with an empty one, and 0.2.0 ignores the history of newer files.

Saving, loading and copying are the ways a history reaches a node, since each of them makes or
names the node's state. Weights copied from one node's module into another's pass NEUBAU by: a
training script that builds its network from a configuration and then loads a checkpoint's
weights into it with `load_state_dict` trains nodes that know nothing of the checkpoint.
`Node.continue_history(source)` hands such a node what a copy of `source` would hold: the
parent state, the history saved with it and the records since, each child node from the child
node of `source` in the same place, found by its path among the child nodes and refused unless
the classes along both trees agree. The node keeps its object ID, so its next state continues
the lineage of `source` under its own, as a copy's does. A child node that both share is left
alone. The statistics the histories record count from zero again, because the node's counters
belong to its own past and not to the weights it was given.

Statistics are counters that a node type names in `STATISTICS`. They are tensors outside the module
tree, so they never enter the state dict, made on the node's device when counting is enabled and
added to in place, in training mode only, so counting reads nothing on the host and breaks no graph.
Calls with a key-value cache, and `generate`'s calls without one, count nothing.
A mixture counts in one `(2, experts)` tensor the pairs routed to each expert and those it kept,
from which `statistics()` gives `tokens`, `expert_tokens` and `dropped_tokens`. An encoder layer
counts the real tokens in a whole-count counter and, in a counter of sums in double precision
(single on Apple's MPS, which has no double), each query head's entropies and the mean squares of
the two sub-layers' outputs, from which
`statistics()` gives means and root mean squares. The entropy needs the attention weights, which
`scaled_dot_product_attention` never returns, so the layer projects the queries and keys once more,
without gradients and under the autocast of its call, as the attention itself does, and takes the
softmax of their scores in float32 outside autocast, under the layer's own masks, a few query rows
at a time so that no more than 2**24 scores exist at once; the loop has a fixed length for a fixed
shape, so it compiles into the graph. A recomputation by activation
checkpointing in backward does not count (`torch._C._current_graph_task_id()` is -1 only outside
backward). Decoder layers, feed-forward blocks and the attention nodes count in the same way, with
the functions of `neubau.node_types.layer_statistics`. The share of the tokens for which a hidden
unit is active needs the activations inside a feed-forward stack, which calling it as one module
hides, so a counting call runs the stack's modules one by one instead, the same operations in the
same order, and adds up where each unit's activation is above zero in a whole-count counter of
`d_ff` entries. A stack with hooks or another `forward`, and every stack while global module hooks
are registered, would compute something else that way: such a stack is called as one module, with
a forward hook on its activation for the length of the call, so that the statistics see what it
computes. That call runs eagerly and breaks the graph of compiled code, which
`torch.compile(..., fullgraph=True)` refuses. Counting is a switch of the node rather than a run
setting, since run settings belong to networks, which cache networks copy, while the counts belong
to the node; a mixture that several layers share counts every call.

### Network persistence

A network manifest persists graph configuration rather than absorbing node weights. It
contains:

- Its format: `neubau.network.v3` if it holds an expert placement, which NEUBAU 0.2.0
  refuses, and `neubau.network.v2` otherwise. NEUBAU reads `v1`, written by 0.1.0, too.
- Network name, object ID, and state ID.
- Node keys mapped to exact node object/state references.
- Directed edges and port indices.
- User metadata.
- Run settings, if there are any: the network-wide values and, by node object ID, node values
  that differ from them (see "Run settings" above).
- The expert placement, if a mixture placed experts on devices of their own: the device of
  each of its experts, or null for one that stays with its router, by mixture object ID (see
  "Devices and sharded weights" above).
- The time of writing.

The state ID is the hash of the name, the node references, the edges, the metadata, the run
settings and the expert placement, so neither the object ID nor the time of writing enters it.

Saving a network first saves its reachable nodes. Loading reconstructs referenced nodes,
then rebuilds connections, execution order, schemas, and module registration.

Networks that share nodes share them on disk when they are saved into one directory, in one
checkpoint or one by one: a node state that is there already is not written again, and each
manifest refers to it by object and state ID. Nodes are kept by object ID, so nodes of the same
name or key in different networks never collide. `load_network` and `Network.load` build node
objects of their own on every call. With one `node_cache`, a dict that starts empty and keeps
the loaded nodes by object and state ID, the networks loaded share the node objects of the
states they have in common, as the networks of one checkpoint do. A node found in the dict is
the object that was loaded first, on the device it was loaded to and with the weights it holds
by then, so such networks are loaded together, to one `map_location`, before any of them trains.

### Checkpoints

A checkpoint is a named collection of network references. It is useful for large systems
that consist of multiple networks, especially when those networks share nodes. Slots
give each network a stable role such as `encoder`, `decoder`, `policy`, or `critic`.

Checkpoint loading uses one node cache across every referenced network. Repeated node
object/state references therefore resolve to the same in-memory node object, restoring
sharing rather than duplicating parameters.

Checkpoint manifests can include metadata and a phase of `final` or `in_progress`.
Checkpoints remain lightweight because network and node state stays in the corresponding
ownership layers.

Garbage collection validates manifests preventing partial pruning from corrupted storage.

## Builders and factories

### Builders

Builders are standardised construction tools parameterised by explicit function
arguments. They operate close to graph structure and generally do one of two things:

- Create a reusable group or sequence of nodes, such as vision inputs, text inputs,
  encoder bodies, MoE feed-forward children, or population experts.
- Assemble and link supplied node groups into a complete network template, such as an
  image classifier, language model, RL policy, or multimodal network.

Builders should remain focused. They should validate structural assumptions, use
existing node types, assign deterministic names, and return nodes or networks without
introducing hidden training behaviour.

### Factories

Factories create nodes and complete network architectures, normally by combining
builders according to a user-provided specification. Public specifications include:

- `ModelFactorySpec` for shared model dimensions and task settings.
- `MoeFactorySpec` for sparse Top-2 expert routing and processing sections.
- `PopulationFactorySpec` for sparse Top-K population architectures.

Factory families currently produce language modelling, multi-token language modelling,
image classification, image reconstruction, reinforcement-learning policy, and
image-text contrastive networks.

Factories are useful when complex architectures must be produced consistently and
repeatedly. A specification captures user intent; builders provide standard graph
parts; the factory controls names, composition, and sharing.

### Factory state and sharing

`FactoryState` is mutable construction-time state. Its `shared_nodes` mapping caches
components that subsequent factory calls should reuse. Passing one state object across
calls is the explicit mechanism for producing related networks with shared node
identity.

Cache keys include a deterministic specification fingerprint so incompatible factory
configurations cannot reuse shared components.

Factory code must distinguish intentional sharing from accidental reuse. Cache keys
should encode pathway and processing roles clearly. Signature or schema changes must be
updated across factory call sites, examples, and persistence tests.

Factory-family-specific code selects and builds default, MoE, or population bodies.
Common input and output-head assembly lives in `factories.common`, preventing task-head
and multimodal-input behaviour from diverging between families.

### Published weights

`factories.gpt2` loads GPT-2's published weights. `build_gpt2_lm` turns GPT-2's
configuration values into a `ModelFactorySpec` in GPT-2's layout, builds it with
`build_default_lm` and gives the network inputs of any length, so loading the weights
tests that layout from end to end. It then copies a state dict with GPT-2's names into
the nodes' parameters:

| GPT-2 | NEUBAU |
| --- | --- |
| `wte` | `text_embed`, which the tied `lm_head` reads |
| `wpe` | the learned table of `text_pos` |
| `h.N.ln_1`, `h.N.ln_2` | `norm1`, `norm2` of the `CausalEncoderLayer` `text_encoder_N` |
| `h.N.attn.c_attn` | `self_attn.in_proj_weight` and `in_proj_bias`, query, key and value fused as in GPT-2 |
| `h.N.attn.c_proj` | `self_attn.out_proj` |
| `h.N.mlp.c_fc`, `h.N.mlp.c_proj` | the two linear layers of `ffn` |
| `ln_f` | the trailing `LayerNormNode` `text_encoder_ln` |

GPT-2's `Conv1D` layers store their weights as `(in_features, out_features)`, so those
are transposed. Every name, shape and dtype is checked before anything is copied.
`gpt2_state_dict` applies the same map backwards. The dropout sites map the same way:
`embd_pdrop` to the dropout of `text_pos`, `attn_pdrop` to the attention weights,
`resid_pdrop` to the layer's residual dropout, and none between the feed-forward layers.
NEUBAU does not depend on the libraries that publish weights: callers read the files and
pass the tensors.

On an RTX 4070, over 512 LAMBADA passages, GPT-2 (124M parameters) with GPT-2's weights gave in
float32 the logits of Transformers' `GPT2LMHeadModel` in float32, with TF32 off, up to a largest
absolute difference of 0.0098, with the same most likely token at every position and the same
mean loss, 3.62579. In bfloat16 NEUBAU's model agreed with float32's most likely token at
88.37 % of positions, with a mean KL divergence from float32 of 0.01827 and a mean loss of
3.64068; Transformers' model in bfloat16 gave 88.58 %, 0.01830 and 3.64071. NEUBAU's bfloat16
is thus as close to float32 as Transformers' own.

`factories.llama` does the same for Llama's layout, which Mistral, TinyLlama, SmolLM, Qwen2, Qwen3,
Phi-3 and Phi-4-mini share. `build_llama_lm`, `build_mistral_lm`, `build_qwen2_lm`, `build_qwen3_lm`
and `build_phi3_lm` turn the values of Transformers' `LlamaConfig`, `MistralConfig`, `Qwen2Config`,
`Qwen3Config` and `Phi3Config` into a `ModelFactorySpec` with the layer options of these models (see
"Layer options of open models"), build it with `build_default_lm`, and copy a state dict with their
names into the nodes. Qwen2's query, key and value projections have biases and its output projection
has none (`attention_bias=True`, `attention_out_bias=False`). Mistral 7B v0.1 attends within a
sliding window of 4,096 positions in every layer; Qwen2 and Qwen3 with `use_sliding_window=True` in
the layers from `max_window_layers` on, or in those `layer_types` names `"sliding_attention"`. Phi-3
has no biases and fuses its projections in NEUBAU's order under names of its own:

| Llama, Mistral, Qwen2, Qwen3 and Phi-3 | NEUBAU |
| --- | --- |
| `model.embed_tokens` | `text_embed`, without `embedding_scale` |
| `model.layers.N.self_attn.q_proj`, `k_proj`, `v_proj` | slices of `self_attn.in_proj_weight` and `in_proj_bias` of the `CausalEncoderLayer` `text_encoder_N`: queries, then keys, then values |
| `model.layers.N.self_attn.qkv_proj` (Phi-3) | `self_attn.in_proj_weight` itself |
| `model.layers.N.self_attn.o_proj` | `self_attn.out_proj` |
| `model.layers.N.self_attn.q_norm`, `k_norm` (Qwen3) | `self_attn.q_norm`, `self_attn.k_norm` |
| `model.layers.N.mlp.gate_proj`, `up_proj` | slices of `ffn.gate_up_proj`, the gate first |
| `model.layers.N.mlp.gate_up_proj` (Phi-3) | `ffn.gate_up_proj` itself |
| `model.layers.N.mlp.down_proj` | `ffn.down_proj` |
| `model.layers.N.input_layernorm`, `post_attention_layernorm` | `norm1`, `norm2` |
| `model.norm` | the trailing `RMSNormNode` `text_encoder_ln` |
| `lm_head` | a bias-free `FullyConnectedNode` `lm_head`, or with `tie_word_embeddings` the tied head that reads `text_embed` |

The token inputs' `text_pos` has the encoding `"none"`, as the positions enter as rotary
positions in the layers. Every name and shape is checked, and every tensor must be floating
point, before anything is copied; the rotary frequencies that older checkpoints save
(`rotary_emb.inv_freq`) are ignored. The rotary parameters (`rope_parameters`, or `rope_scaling` in
configurations written before Transformers 5) give the base and, with `rope_type` `"llama3"` (Llama
3.1 and later), `"linear"`, `"dynamic"`, `"yarn"` or `"longrope"`, the `RotaryScaling`, with
Transformers' defaults: `original_max_position_embeddings` is `max_position_embeddings` unless
given, and always for dynamic scaling, and the factor of YaRN and LongRoPE is the ratio of the two.
Other scalings (such as `"proportional"`) are refused, since the layers do not compute them.
`build_phi3_lm` turns `partial_rotary_factor` into the layers' `rotary_dim`,
`int(head_dim * partial_rotary_factor)` as in Transformers, reads `"su"` and `"yarn"` as LongRoPE,
and takes LongRoPE's original context from the `original_max_position_embeddings` beside the rotary
parameters, as `Phi3Config` does; the Llama builders refuse `partial_rotary_factor`, as Llama's
attention in Transformers turns every feature of a head. `max_seq_len`, a keyword of NEUBAU's own,
is the longest input, by default `max_position_embeddings`; a larger one lets dynamic scaling, and
YaRN in configurations such as Qwen2.5's whose `max_position_embeddings` is the original context,
reach the context they stretch to. `llama_state_dict` returns the parameters under these names, the
slices as views of the fused tensors, and `phi3_state_dict` under Phi-3's, the fused tensors
themselves. Tests compare the networks with a Llama written in plain PyTorch and, where Transformers
is installed, with `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`
and `Phi3ForCausalLM` of small random configurations, scaled rotary positions, partly turned heads
and sliding windows shorter than the sequences included, to 1e-5; dynamic scaling and LongRoPE step
by step with Transformers' cache, as their frequencies change while it grows. Phi-3's generation
with LongRoPE is not compared: `Phi3ForCausalLM.generate` computes the whole sequence again once it
outgrows the original context, where NEUBAU's cache keeps the keys of the earlier calls.

### Extensions beside one copy of a model

A published model is extended without a second copy of it, from parts described above. The model
is frozen (`neubau.utils.freeze_network`, or `requires_grad_(False)` on what should not train)
and saved. Each extension is a network of its own over the model's node objects (see "Node
sharing between networks") that takes new nodes: layers from `zero_output_layer` with
`insert_node`, which keep the outputs exactly in the pre-norm stacks of Llama's layout, or
layers from `dense_to_moe` with `replace_node`, which keep them up to rounding at every position
that is not padding. Both take a `generator` for the new weights, a layer's and a router's, and
then leave PyTorch's global stream as it was, so every process of a run builds the same extension
whatever it drew before. Saved into the model's directory, an extension writes its new nodes and a
manifest that refers to the model's node states, and extensions loaded with one `node_cache`
hold the model's nodes once (see "Network persistence"). With `share_layer=True` the layers
around the mixtures compute with the model's attention and norms in place of copies (see
"Hierarchical composition"): each saves a state without weights that refers to its mixture and
to the state of the model's layer, so the mixtures' weights are all the extension writes, and
loaded with the model in one `node_cache` it holds the model's layers once. The key-value cache
runs an extension as it runs the model. A deepened extension exports with `llama_state_dict` as a Llama with more
layers, in the order they run; one with mixtures is no longer in the layout and is refused.
`tests/integration/test_published_model_extensions.py` walks all of it on a small random model.

Only what is new trains. Frozen parameters get no gradients, so an optimiser over the
extension's parameters leaves them as they are, `record_training` adds records to the nodes
that train and to no others, and the next save writes new states of those nodes alone. The
experts of `dense_to_moe` are copies and start frozen where the layer's weights are; the router
is new and trains, and `requires_grad_(True)` on the mixture's `model` lets the experts train.
Which nodes an extension added is read from the two networks, as the keys whose node object is
not the model's, `[key for key, node in extension.nodes.items() if model.nodes.get(key) is not
node]`: a node's history records what trained it, not which network it came from.

Three things cost more than they might:

- Whether a weight trains is part of its node's state, and each node state holds its weights.
  A model that is frozen after it was saved is therefore saved a second time, whole, by the
  next save. Freeze it before its first save.
- `dense_to_moe` returns a new layer that holds a copy of the layer's attention and norms next
  to the mixture, as every transformation returns a copy. These weights are saved beside the
  model's own, and again with every later state of that layer, which also changes when only its
  mixture was trained, since the layer's state refers to the mixture's. `share_layer=True`
  avoids both: the new layer shares the model's attention and norms and saves no weights. The
  model's layer then stays whole in memory behind it, its dense feed-forward weights unused,
  and an extension loaded without the model loads those layers with it. It shares for as long
  as the model's layer stays frozen and unchanged: a layer that trains with the mixture is saved
  in a new state, whole, as any trained node is.
- Saving an extension reads the model's saved weights again to check that each state on disk
  is whole.

## Architectural invariants

Changes to core code should preserve these invariants:

- Graphs remain acyclic, and each target input port has exactly one source.
- Schemas describe per-sample values and propagate in execution order.
- Node calls return tuples matching declared output ports.
- Every trainable module is reachable through network module registration.
- Shared node identity implies shared parameters and shared persistence identity.
- Parent weight files never duplicate child-owned tensors.
- Network manifests reference node states rather than owning node weights.
- Histories and statistics never enter state IDs; run settings and expert placements enter only
  the network's.
- Checkpoint reload restores cross-network sharing.
- Builders remain structural; training behaviour remains outside the graph core.
- Factories express repeatable architecture policy through explicit specifications.
