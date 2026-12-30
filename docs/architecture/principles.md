# Principles
The principles that neubau follows, why they were chosen and what they mean for the code. How the code is laid out is in
the [structure of the repo](structure.md), the choices within its parts are in the
[implementation decisions](implementation_decisions/index.md).

neubau stands for *Neuronaler Baukasten*, German for "neural construction kit". It applies the idea of a construction
kit to model architecture: small parts that are easy to understand combine into larger systems without losing their
identity.

1. [A model is a graph of parts](#1-a-model-is-a-graph-of-parts)
2. [Still plain PyTorch](#2-still-plain-pytorch)
3. [Sharing is identity](#3-sharing-is-identity)
4. [Whoever owns a weight saves it](#4-whoever-owns-a-weight-saves-it)
5. [Composition instead of copies](#5-composition-instead-of-copies)
6. [What a node is and how it runs are separate](#6-what-a-node-is-and-how-it-runs-are-separate)
7. [Errors come early and name the node](#7-errors-come-early-and-name-the-node)
8. [Equal results, shown by a test](#8-equal-results-shown-by-a-test)
9. [Measured before it is built, and before it is a default](#9-measured-before-it-is-built-and-before-it-is-a-default)
10. [The training belongs to you](#10-the-training-belongs-to-you)

## 1. A model is a graph of parts
**Every part of a model has a name, and every connection between parts can be read and changed.**

In a plain module the structure is hidden in a `forward` method. It can be run but not asked: which layer feeds this one,
what shape arrives here, what would change if this layer became a mixture? As a graph the structure is data, so a tool
can print it, check it and rewrite it.

In practice:
- A `Network` holds its nodes by key and its connections as records with the source port and the target port
- The execution order follows from the connections, nobody writes it down
- Shapes are propagated along the edges before anything runs
- `link`, `insert_node`, `replace_node` and `lock` change a network, also after it was trained

## 2. Still plain PyTorch
**A network is a `torch.nn.Module`, and everything that works on a module works on it.**

A framework that brings its own tensors, optimisers or devices has to follow PyTorch in all of them, and its users give up
the tools they know. neubau adds the graph and leaves the rest to PyTorch.

In practice:
- `parameters()`, `state_dict()`, `to()`, `train()`, `torch.compile`, FSDP and `torch.export` work on a network
- A trainable node keeps an ordinary module in `node.model`
- Where PyTorch has a kernel or a mechanism, neubau uses it instead of its own, for example
  `scaled_dot_product_attention`, flex attention and `torch.distributed.checkpoint`
- neubau needs PyTorch and NumPy, nothing else

## 3. Sharing is identity
**The same node object in two networks is the same part with the same weights.**

Models of one family have parts in common: an embedding, an encoder, a pool of experts. Copies of them drift apart, and
weights that are tied by a rule somewhere in the code are easy to break without noticing. With one object nothing can
drift, and the question whether two networks share a part has a plain answer: `a.nodes["encoder"] is b.nodes["encoder"]`.

In practice:
- An optimiser step through one network changes every network that holds the node
- `collect_unique_parameters` lists a shared weight once for the optimiser
- A shared node must see the same shapes everywhere, otherwise the second use raises a `ValueError`
- Factories share parts on purpose, through a `FactoryState` that is passed along, and never by accident

## 4. Whoever owns a weight saves it
**A node saves its own configuration and weights. Networks and checkpoints only refer to nodes.**

One file per model stores a shared part once per model, and the sharing is lost when the files are loaded. With one file
per part, a part is stored once, can be loaded alone and keeps its own versions.

In practice:
- A parent's weight file never repeats the tensors of its child nodes
- Every state has an ID that is worked out from its content, so equal weights have one state wherever they were saved
- Loading a checkpoint, or several networks with one `node_cache`, brings back the shared objects
- An extension of a model, or a set of adapters, is saved as a few small nodes beside the one copy of the model

## 5. Composition instead of copies
**A new architecture is put together from existing parts. A new variant of a layer is an option of the layer.**

Libraries that write a file per model repeat the attention, the cache and the generation loop in each of them, and a
fix has to be made everywhere. In neubau the published models share one layer, so the key-value cache, quantisation and
adapters serve all of them.

In practice:
- GPT-2, Llama, Mistral, Qwen2, Qwen3, Phi-3 and Phi-4-mini are the default language model with different options
- Nodes can own other nodes: an encoder layer holds a mixture, a mixture holds its experts
- Builders put node groups together, factories turn a specification into whole model families
- A `CompositeNode` turns a whole network into one node of another

## 6. What a node is and how it runs are separate
**An option that changes the result is saved with the node. One that only changes how it is computed is a run setting of
the network.**

The same weights run in training with activation checkpointing, in evaluation with another attention kernel and in
generation with a cache. If these choices were part of the node, each of them would give the same weights another
identity, and two networks that share a node couldn't run it differently.

In practice:
- [Run settings](implementation_decisions/run_settings.md) such as `dispatch` and `attention_kernel` belong to the
  network and don't enter a node's state ID
- The training history and the statistics don't enter it either
- The key-value cache is a mode of the same layers, not a second set of them

## 7. Errors come early and name the node
**A graph that can't work raises an error when it's built, and the error says which node, what was expected and what
came.**

A shape error from the middle of a matrix multiplication costs time, and a silent one, such as a mask that hides the
wrong positions, costs a training run.

In practice:
- Shapes, ports and names are checked when nodes are linked, options when a node is made
- Invalid values raise a `ValueError` with the actual and the expected value
- Checks that read tensors, for example whether a causal mask really is one, run in eager mode and are left out while
  `torch.compile` traces
- An operation that fails leaves the network as it was

## 8. Equal results, shown by a test
**A faster path, another layout or another way to run a model gives the same results, and a test compares them.**

Many of neubau's features promise that something stays the same: a cached step, a packed row, a compiled mixture, a
sharded model. A small mistake there doesn't crash, it only makes the model a little worse.

In practice:
- Published models are compared with Transformers' models, cached generation with the whole sequence, packed documents
  with each document alone
- A transformation says whether it is exact, and `output_drift` measures it
- The [reports](index.md) show the comparisons that need a GPU or real weights

## 9. Measured before it is built, and before it is a default
**A new kernel needs a measurement that shows the need, and becomes the default only after it was faster on more than one
machine.**

A kernel that is faster on one card can be slower on another. Flex attention was: on an RTX 4070 it lost to
`scaled_dot_product_attention` with left padding, on an RTX 4090 it won in every case.

In practice:
- `benchmarks/speed.py` compares neubau with the same models in plain PyTorch, and every release runs it
- Options that pay off only sometimes stay options: `attention_kernel="flex"`, `dispatch="fixed"`
- The results name the hardware, the versions and the date

## 10. The training belongs to you
**neubau builds, runs, changes and saves models. It has no training loop.**

Loops differ in everything: data, losses, precision, logging. A loop that serves everybody has a setting for all of it,
and whoever needs something else works against it.

In practice:
- Losses, optimisers, schedulers and mixed precision are plain PyTorch in your code
- neubau has what a loop is built from: parameters without duplicates, saved states, histories, optimiser states
- `generate` is a loop because a cache has to be driven in one particular way

## Rules of the core
Changes to the core keep these rules. Each of them is held by tests:

- Graphs stay acyclic, and each target input port has exactly one source
- Schemas describe one sample and are propagated in execution order
- Node calls return tuples that match the declared output ports
- Every trainable module is reachable through the network's module registration
- The same node object means the same parameters and the same persistence identity
- A parent's weight file never repeats tensors of its child nodes
- A network's manifest refers to node states and never holds weights
- Histories and statistics never enter a state ID. Run settings and the placement of experts enter only the network's
- Loading a checkpoint brings back the sharing between its networks
- Builders stay structural, training stays outside of the graph core
- Factories take their policy from explicit specifications
