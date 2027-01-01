# Nodes

`Node` is the one building block of neubau: everything a network computes and every weight it holds
belongs to a node. This page describes its contract, how shapes are checked and how nodes hold other
nodes. [Working with the repo](../contributing/development.md#add-a-node-type) says what a new node
type has to provide.

## Foundational building block

`Node` in `neubau.node_types.base_node` is the foundational computation unit; every core node type
extends this contract.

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

## Self-contained computation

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

## Schemas and ports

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

A node that only one network uses is no shared node: when that network's links change its interface,
such as an optional port linked after the others, the node takes the new interface. The check of
strict reuse applies once another network uses the node too.

An `InputNode` made with `optional=True` may be left out of a call, or given as None. Its schema is
configured as any input's, but in a call without it the ports it links to receive None, so only
ports that take None may follow it: the document index and the continuations of a causal layer
and of a positional encoding (see [Packed documents](attention.md#packed-documents)). An input that is not optional
saves as before, so its state ID does not change.

## Nodes that work position by position

`per_position_inputs` returns the input ports that a node maps along their last dimension only:
each output, at an index of the dimensions before the last, depends on the port's entries at that
index and on nothing else of the port. None by default. `LayerNormNode`, `RMSNormNode`,
`FullyConnectedNode`, `ReLUNode`, `TiedTokenProjectionNode`, `MultiTokenPredictionHeadNode` and an
`OutputNode` without a schema name their input, `LogSoftmaxNode` if its dimension is the last. A
node declares what holds for any input; whether a port has positions at all the network reads from
the schemas (see [Outputs at chosen positions](networks.md#outputs-at-chosen-positions)). A node
that names a port wrongly makes `Network.outputs_at` return other values than a call, so a node
that mixes positions, such as attention, a pooling or a positional encoding, names none. A subclass
inherits its base class's answer and overrides it where it no longer holds, as when it adds an
output that has no positions.

## Hierarchical composition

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

## Composite nodes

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
