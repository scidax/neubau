# Utilities
Small helpers for training scripts and for nodes of your own.

## Masks and documents
```{eval-rst}
.. autofunction:: neubau.utils.make_causal_mask
.. autofunction:: neubau.utils.document_mask
.. autofunction:: neubau.utils.document_positions
.. autofunction:: neubau.utils.document_boundaries
```

## Parameters and nodes
```{eval-rst}
.. autofunction:: neubau.utils.collect_unique_parameters
.. autofunction:: neubau.utils.collect_unique_nodes
.. autofunction:: neubau.utils.collect_unique_trainable_nodes
.. autofunction:: neubau.utils.walk_child_nodes
.. autofunction:: neubau.utils.model_param_count
```

## Modes, freezing and copies
```{eval-rst}
.. autofunction:: neubau.utils.prepare_for_training
.. autofunction:: neubau.utils.prepare_for_inference
.. autofunction:: neubau.utils.keeping_training_modes
.. autofunction:: neubau.utils.freeze_network
.. autofunction:: neubau.utils.deepcopy_network
.. autofunction:: neubau.utils.clone_node_mapping
.. autofunction:: neubau.utils.snapshot_network_model_state
.. autofunction:: neubau.utils.load_network_model_state
```

## Registered functions
```{eval-rst}
.. autofunction:: neubau.callables.register_callable
.. autofunction:: neubau.callables.resolve_callable
.. autofunction:: neubau.callables.callable_id_for
```

## Warnings
```{eval-rst}
.. autoclass:: neubau.AttentionKernelFallbackWarning
   :no-members:
.. autoclass:: neubau.FlexAttentionFallbackWarning
   :no-members:
.. autoclass:: neubau.VarlenAttentionFallbackWarning
   :no-members:
```
