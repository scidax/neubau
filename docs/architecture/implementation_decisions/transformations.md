# Transforming and growing trained networks

How trained nodes are widened, pruned, split and turned into mixtures, and how a published model is
extended beside one copy of it.

## Copies, never edits

`neubau.transformations` never changes a node in place: editing a node would leave stale module
registrations in every network that holds it, and nothing to compare with. Each operation returns a
`Transformation` holding a new node built from a copy, with fresh object IDs and the original's
name, so the original keeps working in every network that holds it and `output_drift` can compare
the two; child nodes that the operation leaves alone stay shared. `exact` means the same outputs in
evaluation mode, up to rounding, at every position that is not padding: a mixture gives padding zero
output, where a dense layer computes one. A transformed node keeps what a copy of the original
keeps, also where it is built anew, as for a wider residual stream: its training mode, description,
metadata, run settings, history and statistics, and the original's frozen parameters stay frozen.
Counts of units that change, such as the activity of hidden units or the attention entropy of heads,
stay with the units that remain, and new units count from zero; a mixture with a new expert counts
its routing from zero. Nodes built new, such as a zero-output layer, start without a history. A new
mixture places its experts as the original did (see `place_experts`), by index, and the new expert
of a split runs with the router. Every operation but `post_norm_to_pre_norm`, which moves only
norms, raises a `ValueError` for a node that has quantised layers or whose child nodes have, since
it would have to resize or copy their integer weights and scales; a network is transformed before it
is quantised.

Widening adds hidden units whose output weights are zero. A zero-output layer has zero weights and
biases in the output projection of its attention and in the output layer of its feed-forward stack,
so in a pre-norm stack the residual stream passes through it unchanged, while in a post-norm stack
its two norms still act. `dense_to_moe` copies the layer's weights into each expert's own module,
gated or dense, with biases or without, as the layer has them, so the experts load as saved, and
since the combine weights of the selected experts add up to one, any routing gives the dense output.
Its router starts from a fresh router's random weights: a zero router would be exact too, but would
give every expert the same gradients, so they would never part. With `share_layer=True` the layer it
returns holds the mixture and nothing else: it computes with the attention and norms of the layer it
came from (see [Hierarchical composition](nodes.md#hierarchical-composition)), where the default is
a copy of them. Transformations that give a sharing layer a new feed-forward part keep it sharing;
those that change attention or norms (`add_attention_heads`, `post_norm_to_pre_norm`,
`learned_to_rotary`) return a layer with its own, and the shared layer stays as it was.
`split_expert` gives the new expert the split expert's router weights and lowers both router biases
by ln 2, so each half gets half the probability and the other experts keep theirs; in a top-k
mixture the selection changes, so only tokens that select neither half keep their output.
`post_norm_to_pre_norm` moves the norms by half a layer: in a post-norm stack `norm1` normalises
what the feed-forward layers read and `norm2` what the next layer's attention reads, so each copy's
`norm2` takes its layer's `norm1` and its `norm1` the previous layer's `norm2`. On a trained model
this moved the outputs less, and repaired faster, than keeping every norm where it was.
`learned_to_rotary` gives the positional-encoding node the encoding `"none"` and its layers rotary
positions, which swaps their `MultiheadAttention` for `GroupedQueryAttention` over the same weights;
the result is the network the factory builds with `positional_encoding="rotary"`.

The [report on transformations](../reports/transformations.md) shows how far each operation moves a
trained model, and what a repair recovers.

## Changing a network

`replace_node` and `insert_node` change a network's nodes and connections in one step: they
configure schemas, register modules and apply run settings, and if anything fails they restore
the previous state, schemas included. Run settings set for the replaced node, or for its child
nodes at the same positions, carry over to the new node, which takes the network's training
mode. `insert_node` wires the new node's other inputs from the sources of the node it follows,
such as a stack's masks. Other networks and parent nodes that hold the old node keep it, and an
optimiser must be built again for the new parameters. Both refuse a sharded network, whose FSDP
units would keep running the old nodes, as `Network.lock` does: a network changes before
`shard_network` shards it.

## Shared pools of experts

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

## Growing whole stacks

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
it divides its output for every node it feeds. neubau has not measured how a widened model trains
yet. `merge_networks` follows the Branch-Train-MiX method, which found that branches trained from
one base on different data stay close enough in their attention and embeddings for the mean of those
to serve all of them, while their feed-forward layers become experts that a new router chooses
between, so that a repair mostly trains the router. neubau has not measured this itself yet. The
branches must differ in their weights alone: `merge_networks` compares the types, saved options and
child nodes of their nodes, their connections and the shapes, dtypes and devices of their
parameters, and names the first other difference, such as one layer's `norm_first`, before it builds
anything.

## Extensions beside one copy of a model

A published model is extended without a second copy of it, from the parts described on this page.
The model is frozen (`neubau.utils.freeze_network`, or `requires_grad_(False)` on what should not
train) and saved. Each extension is a network of its own over the model's node objects (see [Node
sharing between networks](networks.md#node-sharing-between-networks)) that takes new nodes: layers
from `zero_output_layer` with `insert_node`, which keep the outputs exactly in the pre-norm stacks
of Llama's layout, or layers from `dense_to_moe` with `replace_node`, which keep them up to rounding
at every position that is not padding. Both take a `generator` for the new weights, a layer's and a
router's, and then leave PyTorch's global stream as it was, so every process of a run builds the
same extension whatever it drew before. Saved into the model's directory, an extension writes its
new nodes and a manifest that refers to the model's node states, and extensions loaded with one
`node_cache` hold the model's nodes once (see [Network
persistence](persistence.md#network-persistence)). With `share_layer=True` the layers around the
mixtures compute with the model's attention and norms in place of copies (see [Hierarchical
composition](nodes.md#hierarchical-composition)): each saves a state without weights that refers to
its mixture and to the state of the model's layer, so the mixtures' weights are all the extension
writes, and loaded with the model in one `node_cache` it holds the model's layers once. The
key-value cache runs an extension as it runs the model. A deepened extension exports with
`llama_state_dict` as a Llama with more layers, in the order they run; one with mixtures is no
longer in the layout and is refused. `tests/integration/test_published_model_extensions.py` walks
all of it on a small random model.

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
