# Mixtures of experts

How a sparse mixture sends tokens to its experts. The dispatch and the placement of the experts
leave the weights unchanged, so a checkpoint loads with any setting of them.

## The grouped dispatch

`SparseTopKMoELayerNode` sorts its token-expert pairs by expert (`dispatch="grouped"`, the default),
so each expert's pairs form a contiguous block. In bfloat16, plain `FFNExpertNode` experts whose
modules run their own `forward` without hooks form classes by their settings: sizes, activation,
dropout, gating, biases, and train or eval mode. A gated expert's gate and up projections are one
weight, so its class runs in the same two multiplications as a dense one. The experts of a class
with two or more members run in two grouped matrix multiplications on their stacked weights; every
other expert runs its own module on its block. The weights stay owned by the expert nodes, so the
[child-node contract](nodes.md#hierarchical-composition) and per-node persistence are unchanged.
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

## The fixed dispatch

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
default), plus one row per expert, and more with padding, which counts towards the block size but
not towards the limit. Without a limit, `capacity_factor=0`, a block has one row per input row, so
the experts compute as much as a dense mixture of all experts, `num_experts / top_k` times the
routed work; that is the price of a compiled mixture whose causality holds without exception (see
[Hierarchical composition](nodes.md#hierarchical-composition)). Each call stacks its classes'
weights, so a mixture that several layers share keeps one copy per layer for backward, not one per
forward pass as the grouped dispatch does; the grouped matrix multiplications of the fixed dispatch
stack in each call too. Because of these copies, the filler of experts that cannot run in grouped
matrix multiplications and the different gradients of experts without tokens, `"grouped"` stays the
default; `"fixed"` is for networks that are compiled whole.

## Experts on devices of their own

`SparseTopKMoELayerNode.place_experts` puts experts on devices of their own, such as other GPUs (see
[Devices and sharded weights](networks.md#devices-and-sharded-weights)). Routing, the capacity limit
and the combination of the outputs stay on the input's device. Each placed expert's rows go to its
device and its outputs come back, in `_run_on_device`, and autograd sends the gradients the same
way. The device is part of a class's key in the grouped and fixed dispatches, so the experts of a
class share a device, and `_run_expert_class`, where a class of experts meets its tokens as
contiguous blocks, runs each device's experts together; the loop dispatch runs each expert where it
is. An expert on a device of another type computes under the autocast settings of the input's
device. The transfers run eagerly, also in a compiled network: with the grouped dispatch they are
part of its eager block dispatch, while the loop and fixed dispatches break the graph around each
expert or class on another device, so `torch.compile(..., fullgraph=True)` refuses a fixed mixture
with placed experts. Without placed experts every dispatch runs as before. The placement is no run
setting, which a network may set for one call and another network for the next: it moves weights.
The mixture records it in `expert_devices`, and networks save it (see [Devices and sharded
weights](networks.md#devices-and-sharded-weights)).
