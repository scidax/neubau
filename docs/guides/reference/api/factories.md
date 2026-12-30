# Factories
Functions that return a complete network. [Ready-made networks](../../getting_started/ready_made_networks.md) and
[published models](../../getting_started/published_models.md) show them in use.

## Specifications
```{eval-rst}
.. autoclass:: neubau.factories.ModelFactorySpec

.. autoclass:: neubau.factories.MoeFactorySpec

.. autoclass:: neubau.factories.PopulationFactorySpec

.. autoclass:: neubau.factories.FactoryState
```

## Dense Transformers
```{eval-rst}
.. autofunction:: neubau.factories.build_default_lm
.. autofunction:: neubau.factories.build_default_multi_token_lm
.. autofunction:: neubau.factories.build_default_image_classifier
.. autofunction:: neubau.factories.build_default_image_reconstruction
.. autofunction:: neubau.factories.build_default_image_text_contrastive
.. autofunction:: neubau.factories.build_default_rl_policy
.. autofunction:: neubau.factories.build_default_networks
```

## Mixtures of experts
```{eval-rst}
.. autofunction:: neubau.factories.build_moe_lm
.. autofunction:: neubau.factories.build_moe_multi_token_lm
.. autofunction:: neubau.factories.build_moe_image_classifier
.. autofunction:: neubau.factories.build_moe_image_reconstruction
.. autofunction:: neubau.factories.build_moe_image_text_contrastive
.. autofunction:: neubau.factories.build_moe_rl_policy
.. autofunction:: neubau.factories.build_moe_networks
```

## Populations of experts
```{eval-rst}
.. autofunction:: neubau.factories.build_population_lm
.. autofunction:: neubau.factories.build_population_multi_token_lm
.. autofunction:: neubau.factories.build_population_image_classifier
.. autofunction:: neubau.factories.build_population_image_reconstruction
.. autofunction:: neubau.factories.build_population_image_text_contrastive
.. autofunction:: neubau.factories.build_population_rl_policy
.. autofunction:: neubau.factories.build_population_networks
```

## Published models
```{eval-rst}
.. autofunction:: neubau.factories.build_gpt2_lm
.. autofunction:: neubau.factories.build_llama_lm
.. autofunction:: neubau.factories.build_mistral_lm
.. autofunction:: neubau.factories.build_qwen2_lm
.. autofunction:: neubau.factories.build_qwen3_lm
.. autofunction:: neubau.factories.build_phi3_lm
```

## Weights for Transformers
```{eval-rst}
.. autofunction:: neubau.factories.gpt2_state_dict
.. autofunction:: neubau.factories.llama_state_dict
.. autofunction:: neubau.factories.phi3_state_dict
```
