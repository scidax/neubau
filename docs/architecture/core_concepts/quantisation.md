# Weight-only quantisation

How linear weights are stored in 8 or 4 bits for inference, and how a network leaves neubau as a
`torch.export` program.

## The formats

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

## Which weights are quantised

Quantised are the attention projections of encoder layers, causal and population layers included, of
decoder layers and of attention nodes, and every `torch.nn.Linear` of the nodes: dense and gated
feed-forward layers, experts, fully connected nodes such as an untied head, and adapters. Routers,
embeddings, norms, convolutions and biases keep their weights. A module changes its class in place,
as `torch.nn.utils.parametrize` does, so the aggregate modules of mixtures, populations and
composites, the nodes' attributes and the network's module registration keep referring to the same
objects. A linear module that several nodes share is quantised once, so that they all hold the
quantised module. `MultiheadAttention` reads its weights itself and cannot use a quantised module,
so an encoder layer that has one gets an equivalent `GroupedQueryAttention` over the same
parameters, whose `in_proj` module then holds the quantised fused projection; a `MultiheadAttention`
that several nodes share is refused, since each would get a module of its own, also when `nodes`
selects only some of them, whose new modules would quantise weights that the others still read.
Decoder layers and attention nodes get a `SplitProjectionAttention` instead, with a module for each
of the query, key, value and output projections, since their cross-attention projects the queries
and the keys of different inputs; it computes what `MultiheadAttention` computes, masks and dropout
included, through scaled dot-product attention, and quantising each part of the fused weight gives
the integers of quantising it whole, as both schemes quantise each output feature apart.
`QuantizedLinear` is deliberately not a subclass of `Linear`: the grouped and fixed dispatches would
otherwise stack its integer weights as floats, so mixtures run quantised experts with their own
modules instead. A tied head projects with the token embedding, which lookups still need in full;
`tied_heads=True` gives it a quantised copy of the embedding weight, which does not follow later
changes of the embedding. An output head holds its copy as its model; a multi-token head keeps its
adapter as its model, as an `AdapterWithTiedHead` that holds the copy as `head` beside the adapter
layers, under their old names, and runs those layers alone when called, so that the head projects
after the residual connection. These new modules are registered by the network passed to `quantize`
and by the composite nodes in it (`CompositeNode.refresh_model`); another network that shares such a
node keeps registering the old module, and so misses the new one in `parameters()`, `state_dict()`
and `to()`, until `quantize` is called on it too, which finds the node quantised and registers its
modules. Quantised weights cannot be trained, and the node transformations other than
`post_norm_to_pre_norm` refuse quantised nodes, so a network is trained and transformed first and
quantised last.

## Saving a quantised network

A quantised node's configuration records each quantised module and its scheme under
`"quantization"`, so loading builds the quantised modules, the attention swaps and the heads'
copies included, before it loads the weights, and the record enters the state ID together with
the integer weights and scales. Quantisation is deterministic, so the same weights quantised the
same way give the same state ID, and nodes left as they were keep theirs.

## Outlier features and fitted scales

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

## Accuracy and speed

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

## Export

`export_network` runs quantised networks elsewhere through `torch.export` rather than a format of
neubau's own: tracing a network calls its nodes' own code, so a program holds the quantised layers'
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
