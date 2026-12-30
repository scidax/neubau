# Conventions
The rules that hold everywhere in neubau.

## Shapes
A **schema** is the shape of one sample. It never includes the batch dimension:

| Data | Schema | Tensor |
|---|---|---|
| A vector | `[features]` | `(batch, features)`, or `(features,)` |
| An image | `[channels, height, width]` | `(batch, channels, height, width)` |
| Token IDs | `[seq_len]` | `(batch, seq_len)`, integers |
| Hidden states | `[seq_len, d_model]` | `(batch, seq_len, d_model)` |
| Padding mask | `[seq_len]` | `(batch, seq_len)`, booleans |
| Causal mask | `[seq_len, seq_len]` | `(seq_len, seq_len)`, booleans, without a batch |

`WILDCARD_DIM` from `neubau.node_types` stands for a dimension of any size.

## Inputs and outputs
- Call a network with one keyword argument per `InputNode`, named by its `name`. A missing one raises a `ValueError`,
  unless the node has `optional=True`. Then the nodes behind it get `None`
- It returns a dict with one entry per `OutputNode`, named by its `name`
- A node returns a tuple. Position `i` is its output port `i`

## Links
- `link(source, target, output_index=0, input_index=0)` takes the **keys** of the nodes, not their names
- An input port takes one link. The input ports of a node are numbered from 0 without gaps
- An output port can feed any number of nodes
- Names have to be unique within a network

## Masks
**`True` means "leave out".** In a padding mask it marks the filling, in a causal mask the later tokens.
`make_causal_mask(length)` from `neubau.utils` makes the second one.

## Sharing
- The same node object in several networks is the same part, with the same weights
- It has to see the same input shapes in all of them, except encoder layers, which take any length
- `clone()` and `deepcopy_network` make independent copies
- Pass `collect_unique_parameters([network_a, network_b])` to an optimiser that trains several networks

## Devices
- The inputs have to be on the device of the network. Otherwise it raises a `ValueError`, except while it's compiled
- Loading puts everything on the CPU unless you pass `map_location`
- Experts with [devices of their own](../advanced/several_devices.md#experts-on-devices-of-their-own) stay there when the
  network moves

## Saving
- `parts_dir` is `.parts` in the working directory by default
- Functions need `register_callable`, before saving and before loading
- **Only load files you trust.** The weights are read without running code (`weights_only=True`), and only subclasses of
  `Node` are accepted. But a saved node names the module of its class, and loading imports this module

## Errors
Wrong values, shapes, links and settings raise a `ValueError` that names the node and what it expected. The
[troubleshooting](../troubleshooting.md) explains the common ones.
