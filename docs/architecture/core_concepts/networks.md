# Networks

A `Network` connects nodes into a graph and runs it. It is a `torch.nn.Module`, so this page also says
how devices, `torch.compile` and FSDP meet a graph of nodes.

## Directed graphs of nodes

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
2. Validates that tensor inputs use the network device (eager mode only, see [PyTorch module
   integration](#pytorch-module-integration)).
3. Executes nodes in topological order.
4. Routes tuple outputs through explicit connection ports.
5. Returns a dictionary keyed by `OutputNode.name`.

This explicit graph representation is flexible and extendable. New node types do not
require changes to the network executor as long as they follow node port and schema
contracts.

## Node sharing between networks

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
connections=first.connections, run_settings=first.run_settings)`. It keeps copies of both mappings,
so `insert_node`, `replace_node`, `link` and `add_node` change it alone, while the node objects,
their parameters and their saved states are the first network's. Several extensions of one model are
made this way (see [Extensions beside one copy of a
model](transformations.md#extensions-beside-one-copy-of-a-model)). The run settings of single nodes,
the metadata and the object ID are not taken over.

## PyTorch module integration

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

Under `torch.compile` the executor and the nodes skip checks that read tensor contents or walk the
node hierarchy: the network's input-device check, the causal-mask content check and the
right-padding check of `padding_side="right"` layers. Structural checks of shapes and dtypes still
run, and in eager mode all checks run. Without these checks a dense network such as the one
`build_default_lm` builds compiles to a single graph, forward and backward, with either padding side
and with activation checkpointing. A caller that compiles a network can run `validate_causal_mask`
and `validate_right_padded` itself before the compiled calls. With the grouped and loop dispatches,
token-routed MoE and causal population layers gather a data-dependent number of tokens per expert,
so they break the graph; with `dispatch="fixed"` they compile into it (see [Mixtures of
experts](mixtures.md#the-fixed-dispatch)). The sequence-routed
`SparseTopKEncoderPopulationLayerNode` gathers a data-dependent number of sequences per expert and
still breaks it.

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

## Outputs at chosen positions

`Network.outputs_at(positions, **inputs)` returns the outputs at some positions of each sequence:
the logits after a prompt's last token, or the values at the positions where an agent acts. A call
of the network computes every position of every output, and for a language model the last nodes
are the widest: the projection onto the vocabulary gives each position as many numbers as the
vocabulary has tokens, 131 times the hidden state in a model 384 wide with GPT-2's vocabulary.

The network therefore picks the positions before these nodes rather than after them. A node says
which of its inputs it maps along the last dimension only (`Node.per_position_inputs`): a norm over
the last dimension, a linear layer, the tied projection, an output. The network takes such a port
where its schema has a dimension before the last, the one the positions index. From these it works
out the tail of the graph (`Network._position_plan`): the nodes that have such ports and feed only
such ports of other nodes of the tail. Whatever enters the tail from outside it is picked at the
positions, so the tail computes those alone; everything before it, the layers that attend among
them, computes every position as in any call. An output that is not in the tail, such as one
behind a softmax over the positions or with a schema that fixes its length, is computed whole and
picked afterwards, so the method returns the same for every network. An output belongs to the
tail only if a node of the tail feeds it: picking at the output itself would save nothing, and a
call for positions so leaves alone an output that is not asked for, such as a weight matrix
returned beside the hidden states, which has no batch dimension. The plan is kept until the graph
changes.

On one CPU thread, the call in which a key-value cache reads 32 prompts of up to 128 tokens took
911 ms instead of 2,109 ms this way, in a model 384 wide with six layers and GPT-2's vocabulary,
and allocated 66 MiB instead of 791 MiB at its peak (`benchmarks/prompts.py`, see the
[speed report](../reports/speed.md#generation)).

Two other designs were weighed. A run setting does not fit: run settings choose how a network
runs its nodes and leave what it returns alone, and this returns other shapes. A slice inside
`generate` alone would have served only the built-in loop, while training loops need the same for
values, rewards and the scores of single positions.

The positions reach the graph as one more keyword of the call, `outputs_at_positions`, which
`Network._run_graph` reads beside the inputs. They are therefore an input like any other to
`torch.compile`: a network compiled in place compiles a call for positions apart from its other
calls, with the picking inside the graph, and a key-value cache that compiles its prompts
(`cache.compile(prompts=True)`) compiles them so. No input may have that name. The check that the
positions lie inside the sequences reads the tensor and so runs in eager mode only.

## Devices and sharded weights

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

`SparseTopKMoELayerNode.place_experts` places a mixture's experts (see [Mixtures of
experts](mixtures.md#experts-on-devices-of-their-own)), and `spread_experts(network, devices)` gives
expert `i` of `n` the device `devices[i * len(devices) // n]`, in every mixture of a network. Both
check every device before any expert moves and raise a `ValueError` for one the machine lacks. The
mixture records the devices, and the network checks that each placed expert is still on its device.
Every move of a network, which reaches `Network._apply` also through a module that holds the
network, such as `torch.compile(network)` or a parent module, and `Node.to` leave placed experts
where they are: for the length of the move, `keeping_placed_nodes` gives the modules of each placed
expert an `_apply` of their own, which applies only the move's change of dtype, or nothing for
`Node.to`, so the experts never pass through the main device and its memory. `Network.to` knows the
move and keeps its change of memory format too; `Network._apply` sees only the function that a move
applies to each tensor, and applies it to an empty tensor on the CPU to tell where it puts tensors
and in which dtype. Conversions without a move, such as `half()`, convert placed experts where they
are. An expert moved by itself, and an expert on another device that was not placed, is still an
error, so experts moved by mistake are still caught. A network saves the placement of its mixtures
in its manifest, the device of each expert or null by mixture object ID, which makes the manifest
`neubau.network.v3` and enters the network's state ID; loading places the experts again once it has
found every device on the machine, unless `place_experts=False`. Composite nodes load their inner
networks without placing experts, which the outermost network places.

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
On a machine with two CUDA devices the same tests also run with NCCL, compiled by Inductor (see the
[report on several devices](../reports/several_devices.md)).

An optimiser's state is no part of neubau's files, but `save_optimizer_state` and
`load_optimizer_state` keep it in a directory of its own with `torch.distributed.checkpoint`.
`get_optimizer_state_dict` keys the state by the names of the network's weights. `shard_network`
keeps the units it shards in `_node_runners`, outside the module tree, so a sharded network's
weights keep the names of an unsharded one, and the same checkpoint loads into either, on any number
of processes: each process writes the shards of the state it holds and reads those its own weights
need. Without a process group the checkpoint is written and read by one process.
