# Nodes
Every node of neubau. [Build a network](../../getting_started/build_a_network.md) shows how to link them, and
[custom nodes](../../getting_started/custom_nodes.md) how to write one.

All of them can be imported from `neubau.node_types`, and most from `neubau`.

## The class to extend
```{eval-rst}
.. autoclass:: neubau.node_types.Node
```

## Inputs and outputs
```{eval-rst}
.. autoclass:: neubau.node_types.InputNode
   :no-members:

.. autoclass:: neubau.node_types.OutputNode
   :no-members:
```

## Dense and convolutional layers
```{eval-rst}
.. autoclass:: neubau.node_types.FullyConnectedNode
   :no-members:

.. autoclass:: neubau.node_types.Conv2dNode
   :no-members:

.. autoclass:: neubau.node_types.MaxPool2dNode
   :no-members:

.. autoclass:: neubau.node_types.FlattenNode
   :no-members:

.. autoclass:: neubau.node_types.ReLUNode
   :no-members:

.. autoclass:: neubau.node_types.LogSoftmaxNode
   :no-members:

.. autoclass:: neubau.node_types.DropoutNode
   :no-members:

.. autoclass:: neubau.node_types.Dropout2dNode
   :no-members:
```

## Tokens and positions
```{eval-rst}
.. autoclass:: neubau.node_types.EmbeddingNode
   :no-members:

.. autoclass:: neubau.node_types.PositionalEncodingNode
   :no-members:

.. autoclass:: neubau.node_types.TiedTokenProjectionNode
   :no-members:

.. autoclass:: neubau.node_types.MultiTokenPredictionHeadNode
   :no-members:
```

## Images
```{eval-rst}
.. autoclass:: neubau.node_types.PatchEmbeddingNode
   :no-members:

.. autoclass:: neubau.node_types.ReshapePatchesToImageNode
   :no-members:
```

## Transformer layers
```{eval-rst}
.. autoclass:: neubau.node_types.EncoderLayer
   :no-members:

.. autoclass:: neubau.node_types.CausalEncoderLayer
   :no-members:

.. autoclass:: neubau.node_types.DecoderLayer
   :no-members:

.. autoclass:: neubau.node_types.FeedForwardBlock
   :no-members:
```

## Attention
```{eval-rst}
.. autoclass:: neubau.node_types.MultiHeadAttentionNode
   :no-members:

.. autoclass:: neubau.node_types.SelfAttentionNode
   :no-members:

.. autoclass:: neubau.node_types.CrossAttentionNode
   :no-members:
```

## Norms
```{eval-rst}
.. autoclass:: neubau.node_types.LayerNormNode
   :no-members:

.. autoclass:: neubau.node_types.RMSNormNode
   :no-members:
```

## Mixtures and populations of experts
```{eval-rst}
.. autoclass:: neubau.node_types.SparseTopKMoELayerNode

.. autoclass:: neubau.node_types.MoELayerNode
   :no-members:

.. autoclass:: neubau.node_types.FFNExpertNode
   :no-members:

.. autoclass:: neubau.node_types.SoftmaxGatingNode
   :no-members:

.. autoclass:: neubau.node_types.SparseTopKCausalEncoderPopulationLayerNode
   :no-members:

.. autoclass:: neubau.node_types.SparseTopKEncoderPopulationLayerNode
   :no-members:
```

## Pooling and shapes
```{eval-rst}
.. autoclass:: neubau.node_types.MaskedTokenMeanPoolNode
   :no-members:

.. autoclass:: neubau.node_types.SqueezeSeqDimNode
   :no-members:

.. autoclass:: neubau.node_types.UnsqueezeSeqDimNode
   :no-members:

.. autoclass:: neubau.node_types.PreprocessingNode
   :no-members:
```

## Composite nodes
```{eval-rst}
.. autoclass:: neubau.node_types.CompositeNode
   :no-members:
```

## Low-rank adapters
```{eval-rst}
.. autoclass:: neubau.node_types.LoRANode
   :no-members:

.. autoclass:: neubau.node_types.LoRAWeight
   :no-members:
```

## Options and modules of the layers
```{eval-rst}
.. autoclass:: neubau.node_types.LayerOptions
   :no-members:

.. autoclass:: neubau.node_types.RotaryScaling
   :no-members:

.. autoclass:: neubau.node_types.GroupedQueryAttention
   :no-members:

.. autoclass:: neubau.node_types.GatedFeedForward
   :no-members:
```
