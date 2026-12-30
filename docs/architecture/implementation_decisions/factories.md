# Builders, factories and published weights

How complete networks are assembled, and how the weights of published models find their place in
them.

## Builders

Builders are standardised construction tools parameterised by explicit function
arguments. They operate close to graph structure and generally do one of two things:

- Create a reusable group or sequence of nodes, such as vision inputs, text inputs,
  encoder bodies, MoE feed-forward children, or population experts.
- Assemble and link supplied node groups into a complete network template, such as an
  image classifier, language model, RL policy, or multimodal network.

Builders should remain focused. They should validate structural assumptions, use
existing node types, assign deterministic names, and return nodes or networks without
introducing hidden training behaviour.

## Factories

Factories create nodes and complete network architectures, normally by combining
builders according to a user-provided specification. Public specifications include:

- `ModelFactorySpec` for shared model dimensions and task settings.
- `MoeFactorySpec` for sparse Top-2 expert routing and processing sections.
- `PopulationFactorySpec` for sparse Top-K population architectures.

Factory families currently produce language modelling, multi-token language modelling,
image classification, image reconstruction, reinforcement-learning policy, and
image-text contrastive networks.

Factories are useful when complex architectures must be produced consistently and
repeatedly. A specification captures user intent; builders provide standard graph
parts; the factory controls names, composition, and sharing.

## Factory state and sharing

`FactoryState` is mutable construction-time state. Its `shared_nodes` mapping caches
components that subsequent factory calls should reuse. Passing one state object across
calls is the explicit mechanism for producing related networks with shared node
identity.

Cache keys include a deterministic specification fingerprint so incompatible factory
configurations cannot reuse shared components.

Factory code must distinguish intentional sharing from accidental reuse. Cache keys
should encode pathway and processing roles clearly. Signature or schema changes must be
updated across factory call sites, examples, and persistence tests.

Factory-family-specific code selects and builds default, MoE, or population bodies.
Common input and output-head assembly lives in `factories.common`, preventing task-head
and multimodal-input behaviour from diverging between families.

## Published weights

`factories.gpt2` loads GPT-2's published weights. `build_gpt2_lm` turns GPT-2's
configuration values into a `ModelFactorySpec` in GPT-2's layout, builds it with
`build_default_lm` and gives the network inputs of any length, so loading the weights
tests that layout from end to end. It then copies a state dict with GPT-2's names into
the nodes' parameters:

| GPT-2 | neubau |
| --- | --- |
| `wte` | `text_embed`, which the tied `lm_head` reads |
| `wpe` | the learned table of `text_pos` |
| `h.N.ln_1`, `h.N.ln_2` | `norm1`, `norm2` of the `CausalEncoderLayer` `text_encoder_N` |
| `h.N.attn.c_attn` | `self_attn.in_proj_weight` and `in_proj_bias`, query, key and value fused as in GPT-2 |
| `h.N.attn.c_proj` | `self_attn.out_proj` |
| `h.N.mlp.c_fc`, `h.N.mlp.c_proj` | the two linear layers of `ffn` |
| `ln_f` | the trailing `LayerNormNode` `text_encoder_ln` |

GPT-2's `Conv1D` layers store their weights as `(in_features, out_features)`, so those
are transposed. Every name, shape and dtype is checked before anything is copied.
`gpt2_state_dict` applies the same map backwards. The dropout sites map the same way:
`embd_pdrop` to the dropout of `text_pos`, `attn_pdrop` to the attention weights,
`resid_pdrop` to the layer's residual dropout, and none between the feed-forward layers.
neubau does not depend on the libraries that publish weights: callers read the files and
pass the tensors.

The [report on published models](../reports/published_models.md) compares the loaded networks with
Transformers.

`factories.llama` does the same for Llama's layout, which Mistral, TinyLlama, SmolLM, Qwen2, Qwen3,
Phi-3 and Phi-4-mini share. `build_llama_lm`, `build_mistral_lm`, `build_qwen2_lm`, `build_qwen3_lm`
and `build_phi3_lm` turn the values of Transformers' `LlamaConfig`, `MistralConfig`, `Qwen2Config`,
`Qwen3Config` and `Phi3Config` into a `ModelFactorySpec` with the layer options of these models (see
[Layer options of open models](attention.md#layer-options-of-open-models)), build it with
`build_default_lm`, and copy a state dict with their names into the nodes. Qwen2's query, key and
value projections have biases and its output projection has none (`attention_bias=True`,
`attention_out_bias=False`). Mistral 7B v0.1 attends within a sliding window of 4,096 positions in
every layer; Qwen2 and Qwen3 with `use_sliding_window=True` in the layers from `max_window_layers`
on, or in those `layer_types` names `"sliding_attention"`. Phi-3 has no biases and fuses its
projections in neubau's order under names of its own:

| Llama, Mistral, Qwen2, Qwen3 and Phi-3 | neubau |
| --- | --- |
| `model.embed_tokens` | `text_embed`, without `embedding_scale` |
| `model.layers.N.self_attn.q_proj`, `k_proj`, `v_proj` | slices of `self_attn.in_proj_weight` and `in_proj_bias` of the `CausalEncoderLayer` `text_encoder_N`: queries, then keys, then values |
| `model.layers.N.self_attn.qkv_proj` (Phi-3) | `self_attn.in_proj_weight` itself |
| `model.layers.N.self_attn.o_proj` | `self_attn.out_proj` |
| `model.layers.N.self_attn.q_norm`, `k_norm` (Qwen3) | `self_attn.q_norm`, `self_attn.k_norm` |
| `model.layers.N.mlp.gate_proj`, `up_proj` | slices of `ffn.gate_up_proj`, the gate first |
| `model.layers.N.mlp.gate_up_proj` (Phi-3) | `ffn.gate_up_proj` itself |
| `model.layers.N.mlp.down_proj` | `ffn.down_proj` |
| `model.layers.N.input_layernorm`, `post_attention_layernorm` | `norm1`, `norm2` |
| `model.norm` | the trailing `RMSNormNode` `text_encoder_ln` |
| `lm_head` | a bias-free `FullyConnectedNode` `lm_head`, or with `tie_word_embeddings` the tied head that reads `text_embed` |

The token inputs' `text_pos` has the encoding `"none"`, as the positions enter as rotary
positions in the layers. Every name and shape is checked, and every tensor must be floating
point, before anything is copied; the rotary frequencies that older checkpoints save
(`rotary_emb.inv_freq`) are ignored. The rotary parameters (`rope_parameters`, or `rope_scaling` in
configurations written before Transformers 5) give the base and, with `rope_type` `"llama3"` (Llama
3.1 and later), `"linear"`, `"dynamic"`, `"yarn"` or `"longrope"`, the `RotaryScaling`, with
Transformers' defaults: `original_max_position_embeddings` is `max_position_embeddings` unless
given, and always for dynamic scaling, and the factor of YaRN and LongRoPE is the ratio of the two.
Other scalings (such as `"proportional"`) are refused, since the layers do not compute them.
`build_phi3_lm` turns `partial_rotary_factor` into the layers' `rotary_dim`,
`int(head_dim * partial_rotary_factor)` as in Transformers, reads `"su"` and `"yarn"` as LongRoPE,
and takes LongRoPE's original context from the `original_max_position_embeddings` beside the rotary
parameters, as `Phi3Config` does; the Llama builders refuse `partial_rotary_factor`, as Llama's
attention in Transformers turns every feature of a head. `max_seq_len`, a keyword of neubau's own,
is the longest input, by default `max_position_embeddings`; a larger one lets dynamic scaling, and
YaRN in configurations such as Qwen2.5's whose `max_position_embeddings` is the original context,
reach the context they stretch to. `llama_state_dict` returns the parameters under these names, the
slices as views of the fused tensors, and `phi3_state_dict` under Phi-3's, the fused tensors
themselves. Tests compare the networks with a Llama written in plain PyTorch and, where Transformers
is installed, with `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`
and `Phi3ForCausalLM` of small random configurations, scaled rotary positions, partly turned heads
and sliding windows shorter than the sequences included, to 1e-5; dynamic scaling and LongRoPE step
by step with Transformers' cache, as their frequencies change while it grows. Phi-3's generation
with LongRoPE is not compared: `Phi3ForCausalLM.generate` computes the whole sequence again once it
outgrows the original context, where neubau's cache keeps the keys of the earlier calls.
