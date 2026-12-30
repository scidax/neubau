# Run settings
Options that change how a network computes: how fast and with how much memory. The results stay the same up to rounding, and
so do the weights. [Optimisation and speed](../advanced/performance.md) says when to use which.

```python
from neubau.factories import ModelFactorySpec, build_default_lm

lm = build_default_lm(ModelFactorySpec(num_encoder_layers=2))
lm.set_run_settings(activation_checkpointing=True)  # all nodes that know this setting
lm.set_run_settings(nodes=["text_encoder_0"], activation_checkpointing=False)  # only this one
```

| Setting | Values | Default | For |
|---|---|---|---|
| `activation_checkpointing` | `True`, `False` | `False` | Encoder layers. `True` computes their activations again in the backward pass instead of keeping them: less memory, more time |
| `padding_side` | `"any"`, `"right"` | `"any"` | Causal layers. `"right"` promises that the padding is always on the right, which allows faster kernels |
| `right_padding_check` | `"first"`, `"always"`, `"off"` | `"first"` | Causal layers with `padding_side="right"`. Which batches are checked for padding elsewhere |
| `attention_kernel` | `"sdpa"`, `"flex"`, `"varlen"` | `"sdpa"` | Causal layers. `"flex"` skips blocks that no token sees. It needs a compiled network on a CUDA GPU and no attention dropout. `"varlen"` is for [packed documents](../advanced/packed_documents.md#faster-on-a-gpu) and needs a CUDA GPU, half precision, padding on the right and no attention dropout. Both fall back with a warning otherwise |
| `dispatch` | `"grouped"`, `"fixed"`, `"loop"` | `"grouped"` | Mixtures of experts. `"fixed"` compiles into one graph, see [mixtures](../advanced/mixtures_of_experts.md#compile-it) |
| `kv_cache` | A `KVCache` or `None` | `None` | Set by a [cache](../advanced/faster_generation.md) for its own network. You don't set it yourself |

- **They belong to the network.** Two networks that share a layer can run it with different settings
- **They're saved with the network**, except `kv_cache`
- **Later calls win.** A call without `nodes` replaces what was set for single nodes
- `lm.run_settings` returns what's set for the whole network

How they work inside is in [run settings](../../architecture/implementation_decisions/run_settings.md).
