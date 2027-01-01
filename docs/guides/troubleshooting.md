# Troubleshooting
Common problems and their solutions. neubau's own errors name the node or the setting, so search this page for the words
after the name. If yours is missing, [open an issue](https://github.com/scidax/neubau/issues) with the code, the whole
error and the versions of Python, PyTorch and neubau.

- [Installation](#installation)
- [Build a network](#build-a-network)
- [Call a network](#call-a-network)
- [Train](#train)
- [Save and load](#save-and-load)
- [Published models](#published-models)
- [Generate text](#generate-text)
- [Speed and memory](#speed-and-memory)

## Installation
**`No matching distribution found for neubau`.** Your version of Python is too old or too new. neubau needs 3.12, 3.13 or
3.14. `python --version` shows yours.

**`torch.cuda.is_available()` is `False`.** Either PyTorch was installed without CUDA, which is the standard on Windows, or
the driver is missing or old. `nvidia-smi` has to show your GPU. Then install the PyTorch build that fits, see
[choose the PyTorch build](getting_started/installation.md#choose-the-pytorch-build).

**Something from these docs isn't there.** The docs describe the newest code, which can be ahead of the version on PyPI. The
[changelog](../../CHANGELOG.md) lists under "Unreleased" what's missing there, and
[this is how to install it](getting_started/installation.md#install-the-newest-code).

## Build a network
**`target node '...' is not available`.** `link` takes the keys of the `nodes` dict. The error lists those that exist.

**`expected last dim 32, got [16]`,** or another error with two shapes. The node gets an input of another shape than it was
built for. Check the node before it, and that the schema of the input has no batch dimension.

**`duplicate input_index values`.** Two links lead to the same input port. Give the second one another `input_index`, or
add the two outputs in a [custom node](getting_started/custom_nodes.md).

**`graph contains a cycle`.** A node would need its own output. Networks have no loops, so put a loop into a node of your
own.

**`duplicate node names alias inputs/outputs`.** Two nodes have the same `name`. Names have to be unique, also if the keys
differ.

**`was reused with incompatible schemas`.** Two networks share a node, but give it inputs of different shapes. Use
`WILDCARD_DIM` for a length that varies, or give the second network a copy with `node.clone()`.

**`FactoryState was already bound to a different spec`.** One `FactoryState` belongs to one specification. Make a new one for
another.

## Call a network
**`missing required inputs`.** Pass every input by name. The error lists what's missing and what you passed.

**`input shape [8, 8] does not match schema [16, 16]`.** The language models of the factories take exactly `max_seq_len`
positions. Fill shorter sequences up and mark the filling in `pad_mask`, or use `generate`, which takes any length.

**`input 'input_ids' is on cpu, expected cuda:0`.** Move the inputs to the device of the network, the masks too.

**`pad_mask must be right-padded`.** The network was told that the padding is on the right (`padding_side="right"`), but
there's a real token after a padded one. Pad on the right, or set `padding_side="any"`. `generate` always needs prompts
padded on the right.

**The outputs are wrong, but there's no error.** Check that `True` marks the padding in your mask. Hugging Face's
`attention_mask` is the other way around: `pad_mask = attention_mask == 0`. And call `network.eval()`, or the dropout
stays on.

## Train
**The loss doesn't change.** Is the optimiser older than a change of the network? New nodes have new weights, so build the
optimiser again. Are the weights frozen? `sum(p.numel() for p in network.parameters() if p.requires_grad)` counts those
that train.

**An optimiser warns about duplicate parameters.** You joined the parameters of networks that share nodes. Use
`collect_unique_parameters([network_a, network_b])` from `neubau.utils`.

**`the optimiser trains ... weights that network '...' does not hold`.** `save_optimizer_state` needs an optimiser of this
network alone, built after its last change and after sharding.

**Some experts of a mixture get no tokens.** See
[is every expert used?](advanced/mixtures_of_experts.md#is-every-expert-used).

## Save and load
**`uses an unregistered callable and cannot be saved`.** Give the function an ID with `register_callable`, before saving and
before loading, see [a node from a function](getting_started/custom_nodes.md#a-node-from-a-function).

**`Cannot import class from path: '__main__....'`.** The class of a node was defined in the script or notebook that saved
it. Move it into a module of its own that can be imported, and save the network again.

**`FileNotFoundError` for `current.json`.** The ID or the folder is wrong. Without `parts_dir` neubau looks for `.parts` in
the current working directory, so start your script from the same folder or pass the path.

**A file from an older version doesn't load.** The format can change until version 1.0. Load it with the version that saved
it, write the weights with `torch.save(network.state_dict(), path)`, and load them into a network that the new version
builds.

## Published models
**`state dict does not fit a model with ...`.** The values you passed aren't those of the weights. Copy them from the
`config.json` of the model. If the model comes in several files, join all of them.

**`neubau scales rotary positions with rope_type ...`.** The model uses a method for long contexts that neubau doesn't
have.

## Generate text
**`encodes at most max_len=16 positions, fewer than the cache's`.** The prompt and `max_new_tokens` together are longer than
the model allows. Generate less, or use `use_cache=False`, which forgets the oldest tokens.

**The text is random.** A model of a factory has random weights until you train it. For a published model check the
tokenizer: it has to be the one of the model.

**The text repeats itself.** That's common if always the most likely token is taken. Set a `temperature`, see
[choose how tokens are picked](getting_started/generate_text.md#choose-how-tokens-are-picked).

**`in_features=... is not a multiple of group_size=128`.** The layers are too small for 4 bits in groups of 128. Pass a
smaller `group_size`, or use 8 bits.

## Speed and memory
**The first step is slow.** That's the compilation. If later steps are slow too, the shapes probably change from step to
step, and each new one compiles again.

**`FlexAttentionFallbackWarning`.** A layer with `attention_kernel="flex"` used the usual kernel instead. The warning says
why: usually the network isn't compiled, isn't on a CUDA GPU, or has attention dropout.

**`VarlenAttentionFallbackWarning`.** A layer with `attention_kernel="varlen"` used the usual kernel for its packed
documents. The warning says why: usually the network isn't on a CUDA GPU, runs in float32 instead of bfloat16 autocast,
has `padding_side="any"`, or has attention dropout. To silence both warnings, filter `AttentionKernelFallbackWarning`.

**`export_network needs mixtures with dispatch='fixed'`.** Call `network.set_run_settings(dispatch="fixed")` first. The same
helps if `torch.compile(..., fullgraph=True)` refuses a mixture.

**`CUDA out of memory`.** See [less memory](advanced/performance.md#less-memory) for the training and
[less memory for the cache](advanced/faster_generation.md#less-memory) for generating.

**The GPU is slower than the CPU.** That's normal for small networks, see
[CPU or GPU](advanced/performance.md#cpu-or-gpu).
