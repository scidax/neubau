# Persistence

How nodes, networks and checkpoints are identified, written and read.

## Identity model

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
  .weights/<digest>.pt
```

## Node-centric weight ownership

Weights are persisted at the level of their respective nodes. A node manifest records
its importable class, type, schemas, constructor configuration, metadata, child
references, and weight information. Its weight file contains only tensors owned by that
node.

The weight file lies in `.weights`, under the digest of its tensors, and the manifest records that
path and the digest. A node state is its manifest, and states with equal weights refer to one
file: a node's states before and after it was frozen, a node's and its untrained copy's, the
experts that `dense_to_moe` copies from one feed-forward layer. So what a save writes of a node's
weights depends on the weights alone, and a change of anything else in a node's state, such as
which of its weights train, writes a manifest.
`neubau.persistence.node_weights_file` gives the file of a saved state. Saving a new state whose
weights are in the store reads that file and checks its digest before the state refers to it, and
writes it again if it is truncated or holds something else. Garbage collection removes a file once
no retained node state refers to it (see [Checkpoints](#checkpoints)). All of it happens under the
lock of the persistence root that saving takes. Up to 0.3.0 each node state held its weights in
its own directory, as `weights.pt`; such states load from there, stay where they are, and a new
state of their weights writes them into the store.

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

A node's configuration lists, under `frozen`, the names of its saved parameters that do not train,
only when there are any, and loading freezes them again. The list enters the state ID, so freezing a
weight gives its node a new state, while nodes without frozen weights keep theirs. The new state
is a manifest that refers to the weights the old one refers to, so freezing a saved model writes
none of its weights again. neubau 0.2.0
passes over the key and loads every weight trainable, as it always did; the weights compute the
same, so the list needs no [requirement](#what-a-node-file-requires).

## What a node file requires

A node rebuilds from the configuration keys its class reads, and neubau 0.2.0's classes pass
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

## Training history and statistics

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
network that trained on it. Manifests without a history, such as those of neubau 0.2.0, load
with an empty one, and 0.2.0 ignores the history of newer files.

Saving, loading and copying are the ways a history reaches a node, since each of them makes or
names the node's state. Weights copied from one node's module into another's pass neubau by: a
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

## Network persistence

A network manifest persists graph configuration rather than absorbing node weights. It
contains:

- Its format: `neubau.network.v3` if it holds an expert placement, which neubau 0.2.0 refuses, and
  `neubau.network.v2` otherwise. neubau reads `v1`, written by 0.1.0, too.
- Network name, object ID, and state ID.
- Node keys mapped to exact node object/state references.
- Directed edges and port indices.
- User metadata.
- Run settings, if there are any: the network-wide values and, by node object ID, node values that
  differ from them (see [Run settings](run_settings.md)).
- The expert placement, if a mixture placed experts on devices of their own: the device of each of
  its experts, or null for one that stays with its router, by mixture object ID (see [Devices and
  sharded weights](networks.md#devices-and-sharded-weights)).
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

## Checkpoints

A checkpoint is a named collection of network references. It is useful for large systems
that consist of multiple networks, especially when those networks share nodes. Slots
give each network a stable role such as `encoder`, `decoder`, `policy`, or `critic`.

Checkpoint loading uses one node cache across every referenced network. Repeated node
object/state references therefore resolve to the same in-memory node object, restoring
sharing rather than duplicating parameters.

Checkpoint manifests can include metadata and a phase of `final` or `in_progress`.
Checkpoints remain lightweight because network and node state stays in the corresponding
ownership layers.

Garbage collection validates manifests preventing partial pruning from corrupted storage. After
the states it removes the files of `.weights` that no retained node state names, and what an
interrupted write left there. Files of other names are left alone.
