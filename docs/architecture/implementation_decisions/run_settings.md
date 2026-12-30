# Run settings

Options that choose how a network runs its nodes, not what they compute. The
[reference](../../guides/reference/run_settings.md) lists them with their values.

`activation_checkpointing`, `padding_side`, `right_padding_check`, `dispatch`, `attention_kernel`
and `kv_cache` are run settings: they choose how a node computes, not what it computes, so they
describe how a network runs rather than what a node is. They are no part of a node's state ID; the
network saves them in its own manifest, except `kv_cache`, which holds a key-value cache of one
session (see [Key-value cache](key_value_cache.md)). A node type lists the run settings it takes,
with their defaults, in its `RUN_SETTINGS` class attribute, and makes each a property with
`base_node.run_setting`. A node keeps two values of each: its own, from its constructor or an
assignment to the property, which validates it, and the value it holds, which a network gives it.
The property returns the value the node runs with: in a forward pass the running network's (see the
next paragraphs), otherwise the value it holds.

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

What neubau does in eager mode only, such as its content checks, it skips while the running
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
