# Transformations and growth
[Transform and grow networks](../../advanced/transform_and_grow.md) shows them in use.

## Change a layer
```{eval-rst}
.. autoclass:: neubau.transformations.Transformation

.. autofunction:: neubau.transformations.widen_feed_forward
.. autofunction:: neubau.transformations.add_attention_heads
.. autofunction:: neubau.transformations.prune_feed_forward
.. autofunction:: neubau.transformations.zero_output_layer
.. autofunction:: neubau.transformations.post_norm_to_pre_norm
.. autofunction:: neubau.transformations.learned_to_rotary
```

## Mixtures of experts
```{eval-rst}
.. autofunction:: neubau.transformations.dense_to_moe
.. autofunction:: neubau.transformations.dense_to_shared_moe
.. autofunction:: neubau.transformations.split_expert
.. autofunction:: neubau.transformations.dropped_pairs
```

## Change a network
```{eval-rst}
.. autofunction:: neubau.transformations.insert_node
.. autofunction:: neubau.transformations.replace_node
.. autofunction:: neubau.transformations.replace_ffn_node
.. autofunction:: neubau.transformations.output_drift
```

## Grow a network
```{eval-rst}
.. autofunction:: neubau.growing.grow
.. autofunction:: neubau.growing.widen_network
.. autofunction:: neubau.growing.widen_residual
.. autofunction:: neubau.growing.deepen_network
.. autofunction:: neubau.growing.merge_networks
.. autofunction:: neubau.growing.stack_layers

.. autoclass:: neubau.growing.GrowthRecord
```
