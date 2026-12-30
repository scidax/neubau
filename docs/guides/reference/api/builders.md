# Builders
Functions that return groups of nodes, and functions that link such groups into a network. Use them to change a part of a
standard network, as in [ready-made networks](../../getting_started/ready_made_networks.md#builders-for-something-in-between).

## Inputs
```{eval-rst}
.. autofunction:: neubau.builders.build_text_input_group
.. autofunction:: neubau.builders.build_text_input_nodes
.. autofunction:: neubau.builders.build_vision_input_group
.. autofunction:: neubau.builders.build_vision_input_nodes
```

## Bodies
```{eval-rst}
.. autofunction:: neubau.builders.build_causal_body
.. autofunction:: neubau.builders.build_encoder_body
.. autofunction:: neubau.builders.build_causal_encoder_nodes
.. autofunction:: neubau.builders.build_shared_encoder_nodes
.. autofunction:: neubau.builders.build_transformer_body_nodes
.. autofunction:: neubau.builders.build_norm_node
.. autofunction:: neubau.builders.build_sparse_top2_moe_ffn_node
.. autofunction:: neubau.builders.build_sparse_top2_moe_ffn_nodes
.. autofunction:: neubau.builders.build_sparse_topk_causal_encoder_population_nodes
.. autofunction:: neubau.builders.build_sparse_topk_encoder_population_nodes
```

## Language models
```{eval-rst}
.. autofunction:: neubau.builders.build_lm_network
.. autofunction:: neubau.builders.build_multi_token_lm_network
```

## Images, and images with text
```{eval-rst}
.. autofunction:: neubau.builders.build_image_classification_network
.. autofunction:: neubau.builders.build_image_reconstruction_network
.. autofunction:: neubau.builders.build_image_text_contrastive_network
.. autofunction:: neubau.builders.mean_pool_tokens
```

## Reinforcement learning
```{eval-rst}
.. autofunction:: neubau.builders.build_rl_policy_network
```

## Sequence to sequence
```{eval-rst}
.. autofunction:: neubau.builders.build_seq2seq_transformer_network
.. autofunction:: neubau.builders.build_seq2seq_transformer_network_from_body
.. autofunction:: neubau.builders.build_multitask_seq2seq_transformer_networks
.. autofunction:: neubau.builders.ensure_required_seq2seq_body_nodes

.. autoclass:: neubau.builders.Seq2SeqTransformerNodeNames

.. autoclass:: neubau.builders.MultitaskTrainingTask
```
