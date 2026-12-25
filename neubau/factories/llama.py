"""Language models in the layout of Llama, Mistral, Qwen2, Qwen3 and Phi-3, and their published weights.

Llama, and the many models that share its layout (Mistral with sliding-window attention,
TinyLlama, SmolLM, Qwen2 with biases in its query, key and value projections, Qwen3 with
QK-norm, Phi-3 and Phi-4-mini with fused projections), are pre-norm Transformers with RMSNorm,
rotary positions, grouped-query attention and SwiGLU feed-forward layers.
:func:`build_llama_lm`, :func:`build_mistral_lm`, :func:`build_qwen2_lm`,
:func:`build_qwen3_lm` and :func:`build_phi3_lm` build NEUBAU's default language model with
these layer options (see :class:`~neubau.factories.ModelFactorySpec`) and load the weights of
Hugging Face Transformers' ``LlamaForCausalLM``, ``MistralForCausalLM``, ``Qwen2ForCausalLM``,
``Qwen3ForCausalLM`` and ``Phi3ForCausalLM`` into it; :func:`llama_state_dict` and
:func:`phi3_state_dict` return a network's weights under those names.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, cast

import torch
from torch import Tensor

from neubau.factories.default import build_default_lm
from neubau.factories.gpt2 import _listed, _stack_nodes, _with_any_length_inputs
from neubau.factories.specs import ModelFactorySpec
from neubau.network import Network
from neubau.node_types import (
    CausalEncoderLayer,
    EmbeddingNode,
    FullyConnectedNode,
    GatedFeedForward,
    GroupedQueryAttention,
    PositionalEncodingNode,
    RMSNormNode,
    RotaryScaling,
    TiedTokenProjectionNode,
)
from neubau.node_types.lora import _attached_adapters
from neubau.utils import ActivationName

# Transformers' hidden_act values and the NEUBAU activations that compute them
_ACTIVATIONS: dict[str, ActivationName] = {
    "silu": "silu",
    "swish": "silu",
    "gelu": "gelu",
    "gelu_pytorch_tanh": "gelu_tanh",
    "relu": "relu",
}
# The rotary frequencies of older checkpoints, which Transformers now computes instead of saving
_IGNORED_NAMES = re.compile(r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq")
# The rope_type values that NEUBAU scales by, and the values of each, under the names of
# Transformers' rotary parameters and RotaryScaling's fields
_SCALING_FIELDS: dict[str, tuple[str, ...]] = {
    "linear": ("factor",),
    "llama3": ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"),
    "dynamic": ("factor",),
    "yarn": (
        "factor",
        "original_max_position_embeddings",
        "beta_fast",
        "beta_slow",
        "mscale",
        "mscale_all_dim",
        "attention_factor",
        "truncate",
    ),
    "longrope": ("factor", "short_factor", "long_factor", "original_max_position_embeddings", "attention_factor"),
}
_HEAD_NAME = "lm_head.weight"
_EMBEDDING_NAME = "model.embed_tokens.weight"


def build_llama_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    vocab_size: int = 32000,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    num_hidden_layers: int = 32,
    num_attention_heads: int = 32,
    num_key_value_heads: int | None = None,
    head_dim: int | None = None,
    max_position_embeddings: int = 2048,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    rope_parameters: Mapping[str, Any] | None = None,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
    attention_bias: bool = False,
    mlp_bias: bool = False,
    hidden_act: str = "silu",
    attention_dropout: float = 0.0,
    max_seq_len: int | None = None,
) -> Network:
    """Build a language model in Llama's layout and load Llama's weights into it.

    The keyword arguments are the values of the same names in Hugging Face Transformers'
    ``LlamaConfig``, with its defaults (the sizes of Llama 2 7B), and the network is the one
    :func:`~neubau.factories.build_default_lm` builds in Llama's layout: pre-norm layers with
    RMSNorm of epsilon ``rms_norm_eps``, rotary positions of base ``rope_theta``, grouped-query
    attention with ``num_key_value_heads`` key and value heads (default
    ``num_attention_heads``) of ``head_dim`` features (default
    ``hidden_size // num_attention_heads``), SwiGLU feed-forward layers of
    ``intermediate_size``, a final RMSNorm, and an output head of its own or, with
    ``tie_word_embeddings=True``, the token embedding. ``attention_bias`` and ``mlp_bias`` give
    the attention projections and the feed-forward layers biases. ``rope_parameters`` (from
    Transformers 5) or ``rope_scaling`` (from earlier versions) may give ``rope_theta`` and the
    scaling of the rotary positions: ``rope_type`` ``"default"`` scales none, as in Llama 2,
    Llama 3 8B, Mistral 7B v0.2 and TinyLlama; ``"llama3"``, as in Llama 3.1 and later,
    ``"linear"``, ``"dynamic"``, ``"yarn"`` and ``"longrope"`` scale them as Transformers does
    (see :class:`~neubau.node_types.layer_modules.RotaryScaling`), with the values of the same
    names. As in Transformers, ``original_max_position_embeddings`` defaults to
    ``max_position_embeddings``, which is always the original context of ``"dynamic"`` scaling,
    and the ``factor`` of ``"yarn"`` and ``"longrope"`` to the ratio of the two. There is no
    dropout except ``attention_dropout`` on the attention weights.

    Its inputs ``input_ids``, ``pad_mask`` and ``causal_mask`` take sequences of any length up to
    ``max_seq_len``, which is NEUBAU's own and defaults to ``max_position_embeddings``. A larger
    ``max_seq_len`` lets scaled rotary positions reach the context they stretch to where
    ``max_position_embeddings`` is the original one, as with ``"dynamic"`` scaling and Qwen2.5's
    YaRN. The network returns ``logits``. NEUBAU's ``pad_mask`` is True at
    padding, where Transformers' ``attention_mask`` is 1 at tokens. Positions count from the
    start of the input, as in Transformers without ``position_ids``; since rotary attention
    depends only on how far apart two positions are, left padding changes no output at a
    token, unless ``"dynamic"`` or ``"longrope"`` scaling chooses the frequencies by the largest
    position of a call, padding included. :func:`~neubau.generation.generate` continues a batch
    of prompts with a key-value cache that holds the key and value heads only. Like every
    PyTorch module, the network starts in training mode; call ``eval()`` for the model's outputs
    without dropout.

    ``state_dict`` maps Llama's parameter names to tensors, as ``LlamaForCausalLM.state_dict()``
    or a published ``model.safetensors`` holds them. With ``tie_word_embeddings=True`` it may
    leave out ``lm_head.weight``, which must otherwise equal ``model.embed_tokens.weight``. The
    rotary frequencies that older checkpoints save (``rotary_emb.inv_freq``) are ignored. The
    tensors are copied into the network's parameters, which keep their dtype: the query, key
    and value projections into one fused projection per layer, and the gate and up projections
    into one per feed-forward layer. NEUBAU reads no files and depends on no Hugging Face
    package: read them with ``safetensors.torch.load_file(path)``, or take
    ``LlamaForCausalLM.from_pretrained(name).state_dict()``. Without ``state_dict`` the network
    keeps NEUBAU's initial weights.

    Raises ``ValueError`` for missing, unexpected or mis-shaped tensors, for a ``hidden_act``
    other than ``"silu"``, ``"swish"``, ``"gelu"``, ``"gelu_pytorch_tanh"`` and ``"relu"``, and
    for rotary positions that are scaled in another way (such as ``rope_type``
    ``"proportional"``) or that turn only part of each head (``partial_rotary_factor``).
    """

    rope_theta, rotary_scaling = _rope_settings(rope_theta, max_position_embeddings, rope_parameters, rope_scaling)
    return _build_llama_layout(
        state_dict,
        name="llama",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_scaling=rotary_scaling,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=attention_bias,
        mlp_bias=mlp_bias,
        hidden_act=hidden_act,
        attention_dropout=attention_dropout,
        qk_norm=False,
    )


def build_mistral_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    vocab_size: int = 32000,
    hidden_size: int = 4096,
    intermediate_size: int = 14336,
    num_hidden_layers: int = 32,
    num_attention_heads: int = 32,
    num_key_value_heads: int | None = 8,
    head_dim: int | None = None,
    max_position_embeddings: int = 4096 * 32,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    rope_parameters: Mapping[str, Any] | None = None,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
    sliding_window: int | None = 4096,
    hidden_act: str = "silu",
    attention_dropout: float = 0.0,
    max_seq_len: int | None = None,
) -> Network:
    """Build a language model in Mistral's layout and load Mistral's weights into it.

    Mistral 7B has Llama's layout (see :func:`build_llama_lm`) without biases, and v0.1
    attends within a sliding window: each position sees itself and the ``sliding_window - 1``
    positions before it, in every layer. Later versions set ``sliding_window`` to None and
    attend to every earlier position. The keyword arguments are the values of the same names in
    Transformers' ``MistralConfig``, with its defaults, the sizes of Mistral 7B v0.1, besides
    ``max_seq_len`` as in :func:`build_llama_lm`, and ``state_dict`` holds the weights of
    ``MistralForCausalLM``, whose names are Llama's.
    :func:`llama_state_dict` returns the weights of the network under these names. A key-value
    cache holds every position unless made with ``rolling_windows=True``, which keeps only the
    window's (see :class:`~neubau.generation.KVCache`).

    Raises ``ValueError`` as :func:`build_llama_lm` does.
    """

    rope_theta, rotary_scaling = _rope_settings(rope_theta, max_position_embeddings, rope_parameters, rope_scaling)
    return _build_llama_layout(
        state_dict,
        name="mistral",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_scaling=rotary_scaling,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=False,
        mlp_bias=False,
        hidden_act=hidden_act,
        attention_dropout=attention_dropout,
        qk_norm=False,
        sliding_window=sliding_window,
    )


def build_qwen2_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    vocab_size: int = 151936,
    hidden_size: int = 4096,
    intermediate_size: int = 22016,
    num_hidden_layers: int = 32,
    num_attention_heads: int = 32,
    num_key_value_heads: int | None = 32,
    max_position_embeddings: int = 32768,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    rope_parameters: Mapping[str, Any] | None = None,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
    hidden_act: str = "silu",
    attention_dropout: float = 0.0,
    use_sliding_window: bool = False,
    sliding_window: int | None = 4096,
    max_window_layers: int = 28,
    layer_types: list[str] | None = None,
    max_seq_len: int | None = None,
) -> Network:
    """Build a language model in Qwen2's layout and load Qwen2's weights into it.

    Qwen2 and Qwen2.5 have Llama's layout (see :func:`build_llama_lm`) with biases in the query,
    key and value projections of attention, but none in its output projection or in the
    feed-forward layers. The keyword arguments are the values of the same names in Transformers'
    ``Qwen2Config``, with its defaults, besides ``max_seq_len`` as in :func:`build_llama_lm`,
    and ``state_dict`` holds the weights of
    ``Qwen2ForCausalLM`` under its names, which are Llama's with ``self_attn.q_proj.bias``,
    ``k_proj.bias`` and ``v_proj.bias`` in every layer. :func:`llama_state_dict` returns the
    weights of the network under these names.

    With ``use_sliding_window=True`` the layers of type ``"sliding_attention"`` attend within a
    window of ``sliding_window`` positions, as in Transformers: those from ``max_window_layers``
    on, unless ``layer_types`` names the type of every layer. Qwen2.5's published
    configurations leave the window off.

    Raises ``ValueError`` as :func:`build_llama_lm` does, and for ``layer_types`` other than
    ``"full_attention"`` and ``"sliding_attention"``.
    """

    window, windowed_layers = _sliding_window_settings(
        "build_qwen2_lm", num_hidden_layers, use_sliding_window, sliding_window, max_window_layers, layer_types
    )
    rope_theta, rotary_scaling = _rope_settings(rope_theta, max_position_embeddings, rope_parameters, rope_scaling)
    return _build_llama_layout(
        state_dict,
        name="qwen2",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=None,
        max_position_embeddings=max_position_embeddings,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_scaling=rotary_scaling,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=True,
        attention_out_bias=False,
        mlp_bias=False,
        hidden_act=hidden_act,
        attention_dropout=attention_dropout,
        qk_norm=False,
        sliding_window=window,
        sliding_window_layers=windowed_layers,
    )


def build_qwen3_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    vocab_size: int = 151936,
    hidden_size: int = 4096,
    intermediate_size: int = 22016,
    num_hidden_layers: int = 32,
    num_attention_heads: int = 32,
    num_key_value_heads: int | None = 32,
    head_dim: int = 128,
    max_position_embeddings: int = 32768,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    rope_parameters: Mapping[str, Any] | None = None,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
    attention_bias: bool = False,
    hidden_act: str = "silu",
    attention_dropout: float = 0.0,
    use_sliding_window: bool = False,
    sliding_window: int | None = 4096,
    max_window_layers: int = 28,
    layer_types: list[str] | None = None,
    max_seq_len: int | None = None,
) -> Network:
    """Build a language model in Qwen3's layout and load Qwen3's weights into it.

    Qwen3's dense models have Llama's layout (see :func:`build_llama_lm`) with QK-norm: each
    query and key head is normalised with RMSNorm over its ``head_dim`` features, with learned
    scales and epsilon ``rms_norm_eps``, before the rotary positions. The keyword arguments are
    the values of the same names in Transformers' ``Qwen3Config``, with its defaults, besides
    ``max_seq_len`` as in :func:`build_llama_lm`, and ``state_dict`` holds the weights of
    ``Qwen3ForCausalLM`` under its names, which are Llama's
    and ``self_attn.q_norm.weight`` and ``self_attn.k_norm.weight`` in every layer. Its
    feed-forward layers have no biases. :func:`llama_state_dict` returns the weights of the
    network under these names.

    Sliding windows work as in :func:`build_qwen2_lm`.

    Raises ``ValueError`` as :func:`build_qwen2_lm` does.
    """

    window, windowed_layers = _sliding_window_settings(
        "build_qwen3_lm", num_hidden_layers, use_sliding_window, sliding_window, max_window_layers, layer_types
    )
    rope_theta, rotary_scaling = _rope_settings(rope_theta, max_position_embeddings, rope_parameters, rope_scaling)
    return _build_llama_layout(
        state_dict,
        name="qwen3",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_scaling=rotary_scaling,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=attention_bias,
        mlp_bias=False,
        hidden_act=hidden_act,
        attention_dropout=attention_dropout,
        qk_norm=True,
        sliding_window=window,
        sliding_window_layers=windowed_layers,
    )


def build_phi3_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    vocab_size: int = 32064,
    hidden_size: int = 3072,
    intermediate_size: int = 8192,
    num_hidden_layers: int = 32,
    num_attention_heads: int = 32,
    num_key_value_heads: int | None = None,
    resid_pdrop: float = 0.0,
    embd_pdrop: float = 0.0,
    attention_dropout: float = 0.0,
    hidden_act: str = "silu",
    max_position_embeddings: int = 4096,
    original_max_position_embeddings: int = 4096,
    rms_norm_eps: float = 1e-5,
    rope_theta: float = 10000.0,
    rope_parameters: Mapping[str, Any] | None = None,
    rope_scaling: Mapping[str, Any] | None = None,
    partial_rotary_factor: float = 1.0,
    tie_word_embeddings: bool = False,
    sliding_window: int | None = None,
    max_seq_len: int | None = None,
) -> Network:
    """Build a language model in the layout of Phi-3 and Phi-4-mini and load their weights into it.

    Phi-3 and Phi-4-mini have Llama's layout (see :func:`build_llama_lm`) without biases, with
    heads of ``hidden_size // num_attention_heads`` features. Phi-3's models with a context of
    128K positions scale their rotary positions with LongRoPE, for which ``rope_type``
    ``"longrope"`` (or ``"su"`` and ``"yarn"``, which Transformers reads as ``"longrope"`` for
    Phi-3) takes ``short_factor`` and ``long_factor`` and the context the model was first trained
    on, ``original_max_position_embeddings``, which Phi-3 keeps beside ``rope_parameters``.
    Phi-4-mini turns only the first ``int(head_dim * partial_rotary_factor)`` features of each
    head (see ``rotary_dim`` of :class:`~neubau.node_types.EncoderLayer`) and ties its output
    head to the token embedding. With ``sliding_window`` every layer attends within a window of
    that many positions, as in Mistral (see :func:`build_mistral_lm`). ``resid_pdrop`` is the
    dropout on the attention and feed-forward outputs before the residual connection;
    ``embd_pdrop`` changes nothing, as Transformers applies no dropout to the embeddings.

    The keyword arguments are the values of the same names in Transformers' ``Phi3Config``, with
    its defaults (the sizes of Phi-3-mini), besides ``max_seq_len`` as in :func:`build_llama_lm`.
    ``state_dict`` holds the weights of ``Phi3ForCausalLM`` under its names, which are Llama's
    with the query, key and value projections fused into ``self_attn.qkv_proj.weight`` and the
    gate and up projections into ``mlp.gate_up_proj.weight``, in NEUBAU's order, so they load
    into NEUBAU's fused projections as they are. :func:`phi3_state_dict` returns the weights of
    the network under these names. A key-value cache keeps the keys and values of earlier calls,
    and with LongRoPE their frequencies, where ``Phi3ForCausalLM.generate`` computes the whole
    sequence again once it outgrows ``original_max_position_embeddings``.

    Raises ``ValueError`` as :func:`build_llama_lm` does, but for a ``rope_type`` other than
    ``"default"`` and ``"longrope"``, as Transformers does, and for a ``partial_rotary_factor``
    that turns an odd number of features, fewer than 2 or more than a head has.
    """

    rope_theta, rotary_scaling, rotary_dim = _phi3_rope_settings(
        rope_theta,
        max_position_embeddings,
        original_max_position_embeddings,
        partial_rotary_factor,
        hidden_size // num_attention_heads,
        rope_scaling or rope_parameters,
    )
    _ = embd_pdrop
    return _build_llama_layout(
        state_dict,
        name="phi3",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=None,
        max_position_embeddings=max_position_embeddings,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        rotary_scaling=rotary_scaling,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=False,
        mlp_bias=False,
        hidden_act=hidden_act,
        attention_dropout=attention_dropout,
        qk_norm=False,
        sliding_window=sliding_window,
        rotary_dim=rotary_dim,
        residual_dropout=resid_pdrop,
        fused_names=True,
    )


def llama_state_dict(network: Network) -> dict[str, Tensor]:
    """Return the weights of a language model in Llama's, Mistral's, Qwen2's or Qwen3's layout under their names.

    The names are those of ``LlamaForCausalLM.state_dict()`` in Hugging Face Transformers, which
    ``MistralForCausalLM`` and ``Qwen2ForCausalLM`` share, and for a network with QK-norm, such as one from
    :func:`build_qwen3_lm`, those of ``Qwen3ForCausalLM.state_dict()``, so the model with the
    matching configuration loads them with ``load_state_dict``. ``lm_head.weight`` is the tensor
    of ``model.embed_tokens.weight`` when the head is tied to the token embedding. ``network`` is
    a network from :func:`build_llama_lm`, :func:`build_mistral_lm`, :func:`build_qwen2_lm` or
    :func:`build_qwen3_lm`, or
    from :func:`~neubau.factories.build_default_lm` in Llama's layout. Its layers become
    ``model.layers.0`` on in the order the network runs them, also those that growing inserted,
    such as :func:`~neubau.growing.deepen_network`. As in ``state_dict()``, the tensors are
    detached and share memory with the network: the query, key and value projections, and the
    gate and up projections, are slices of NEUBAU's fused ones. Raises
    ``ValueError`` for a network in another layout, such as one whose rotary positions turn
    only part of each head, as Phi-4-mini's do, which Llama's attention cannot compute: export
    that with :func:`phi3_state_dict`. Raises ``ValueError`` too for a network whose layers or
    untied output head are quantised (:func:`~neubau.quantization.quantize`), since the state
    dict holds floating-point weights; a tied head quantised with ``tied_heads=True`` gives the
    embedding its quantised copy was made from. A layer that computes with low-rank adapters
    (:func:`~neubau.lora.add_lora_adapters`) raises ``ValueError`` as well, since its stored
    weights are not the weights it computes with: fold the adapters in first
    (:func:`~neubau.lora.merge_lora_adapters`), after which the state dict holds the folded
    weights. With its adapters switched off the network gives its stored weights, those of the
    model without the adapters.
    """

    weights = _llama_parameters(network)
    weights.setdefault(_HEAD_NAME, weights[_EMBEDDING_NAME])
    return weights


def phi3_state_dict(network: Network) -> dict[str, Tensor]:
    """Return the weights of a language model in Phi-3's layout under the names of ``Phi3ForCausalLM.state_dict()``.

    ``network`` is a network from :func:`build_phi3_lm`, or one in Llama's layout (see
    :func:`llama_state_dict`) without biases and QK-norm, which Phi-3 does not have. The query,
    key and value projections are NEUBAU's fused one itself, as are the gate and up
    projections, and ``lm_head.weight`` is the tensor of ``model.embed_tokens.weight`` when the
    head is tied to the token embedding. As in ``state_dict()``, the tensors are detached and
    share memory with the network. Raises ``ValueError`` for a network in another layout, for
    one whose layers or untied output head are quantised and for one whose layers compute with
    low-rank adapters that are not folded in, as :func:`llama_state_dict` does.
    """

    weights = _llama_parameters(network, fused=True)
    weights.setdefault(_HEAD_NAME, weights[_EMBEDDING_NAME])
    return weights


def _build_llama_layout(
    state_dict: Mapping[str, Tensor] | None,
    *,
    name: str,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int | None,
    head_dim: int | None,
    max_position_embeddings: int,
    max_seq_len: int | None,
    rms_norm_eps: float,
    rope_theta: float,
    rotary_scaling: RotaryScaling | None,
    tie_word_embeddings: bool,
    attention_bias: bool,
    mlp_bias: bool,
    hidden_act: str,
    attention_dropout: float,
    qk_norm: bool,
    attention_out_bias: bool | None = None,
    sliding_window: int | None = None,
    sliding_window_layers: tuple[int, ...] | None = None,
    rotary_dim: int | None = None,
    residual_dropout: float = 0.0,
    fused_names: bool = False,
) -> Network:
    """Build the default language model in Llama's layout, with QK-norm or without, and load ``state_dict``.

    ``fused_names`` says that ``state_dict`` holds Phi-3's fused projections.
    """

    if hidden_act not in _ACTIVATIONS:
        raise ValueError(f"hidden_act must be one of {sorted(_ACTIVATIONS)}, got {hidden_act!r}")
    # Leave out the values that equal the defaults of the layer options
    if num_key_value_heads == num_attention_heads:
        num_key_value_heads = None
    if head_dim is not None and head_dim * num_attention_heads == hidden_size:
        head_dim = None
    spec = ModelFactorySpec(
        vocab_size=vocab_size,
        d_model=hidden_size,
        num_heads=num_attention_heads,
        d_ff=intermediate_size,
        num_encoder_layers=num_hidden_layers,
        max_seq_len=max_position_embeddings if max_seq_len is None else max_seq_len,
        norm_first=True,
        activation=_ACTIVATIONS[hidden_act],
        positional_encoding="rotary",
        embedding_scale=False,
        embedding_dropout_p=0.0,
        attention_dropout_p=attention_dropout,
        ffn_dropout_p=0.0,
        residual_dropout_p=residual_dropout,
        rotary_base=rope_theta,
        rotary_scaling=rotary_scaling,
        num_kv_heads=num_key_value_heads,
        head_dim=head_dim,
        qk_norm=qk_norm,
        attention_bias=attention_bias,
        attention_out_bias=attention_out_bias,
        norm="rms",
        norm_eps=rms_norm_eps,
        gated_ffn=True,
        ffn_bias=mlp_bias,
        tie_embeddings=tie_word_embeddings,
        sliding_window=sliding_window,
        sliding_window_layers=sliding_window_layers,
        rotary_dim=rotary_dim,
    )
    network = _with_any_length_inputs(build_default_lm(spec), name=name)
    if state_dict is not None:
        _load_llama_state_dict(network, state_dict, fused=fused_names)
    return network


def _sliding_window_settings(
    builder: str,
    num_hidden_layers: int,
    use_sliding_window: bool,
    sliding_window: int | None,
    max_window_layers: int,
    layer_types: list[str] | None,
) -> tuple[int | None, tuple[int, ...] | None]:
    """Return the sliding window and the layers that attend within it (None: all), as Qwen2Config works them out."""

    window = sliding_window if use_sliding_window else None
    if layer_types is None:
        layer_types = [
            "sliding_attention" if window is not None and index >= max_window_layers else "full_attention"
            for index in range(num_hidden_layers)
        ]
    unknown = sorted(set(layer_types) - {"full_attention", "sliding_attention"})
    if unknown or len(layer_types) != num_hidden_layers:
        raise ValueError(
            f"{builder}: layer_types must name 'full_attention' or 'sliding_attention' for each of the "
            f"{num_hidden_layers} layers; got {layer_types!r}"
        )
    windowed = tuple(index for index, layer_type in enumerate(layer_types) if layer_type == "sliding_attention")
    if window is None or not windowed:
        return None, None
    return window, None if len(windowed) == num_hidden_layers else windowed


def _rope_settings(
    rope_theta: float, max_position_embeddings: int, *parameters: Mapping[str, Any] | None
) -> tuple[float, RotaryScaling | None]:
    """Return the rotary base and scaling from ``rope_theta`` and the rotary parameters, refusing other scalings.

    As Transformers does, ``original_max_position_embeddings`` defaults to
    ``max_position_embeddings``, which is always the original context of ``"dynamic"``
    scaling, and the ``factor`` of ``"yarn"`` and ``"longrope"`` to the ratio of the two.
    """

    scaling: RotaryScaling | None = None
    for values in parameters:
        if values is None:
            continue
        rope_type = values.get("rope_type", values.get("type", "default"))
        partial = values.get("partial_rotary_factor", 1.0)
        if partial != 1.0:
            raise ValueError(
                f"NEUBAU's rotary positions turn every feature of a head; got partial_rotary_factor={partial!r}"
            )
        if rope_type in _SCALING_FIELDS:
            # RotaryScaling has the fields of Transformers, under their names
            settings: dict[str, Any] = {name: values.get(name) for name in _SCALING_FIELDS[rope_type]}
            if rope_type == "dynamic" or (
                rope_type != "linear" and settings.get("original_max_position_embeddings") is None
            ):
                settings["original_max_position_embeddings"] = max_position_embeddings
            if rope_type in ("yarn", "longrope") and settings["factor"] is None:
                settings["factor"] = max_position_embeddings / settings["original_max_position_embeddings"]
            scaling = RotaryScaling.from_value({"kind": rope_type, **settings})
        elif rope_type != "default":
            raise ValueError(
                f"NEUBAU scales rotary positions with rope_type {', '.join(map(repr, _SCALING_FIELDS))} or not "
                f"at all ('default'); got {rope_type!r}"
            )
        rope_theta = values.get("rope_theta", rope_theta)
    return float(rope_theta), scaling


def _phi3_rope_settings(
    rope_theta: float,
    max_position_embeddings: int,
    original_max_position_embeddings: int,
    partial_rotary_factor: float,
    head_dim: int,
    parameters: Mapping[str, Any] | None,
) -> tuple[float, RotaryScaling | None, int | None]:
    """Return the rotary base, scaling and turning features of a head as ``Phi3Config`` works them out.

    ``partial_rotary_factor`` in the rotary parameters wins over the argument; ``"su"`` and
    ``"yarn"`` mean ``"longrope"``, whose original context is ``original_max_position_embeddings``.
    """

    values = dict(parameters or {})
    factor = float(values.pop("partial_rotary_factor", partial_rotary_factor))
    rope_type = values.pop("rope_type", values.pop("type", "default"))
    if rope_type in ("su", "yarn"):
        rope_type = "longrope"
    if rope_type not in ("default", "longrope"):
        raise ValueError(f"Phi-3 scales rotary positions with rope_type 'longrope' or not at all; got {rope_type!r}")
    if rope_type == "longrope":
        values["original_max_position_embeddings"] = original_max_position_embeddings
    rope_theta, scaling = _rope_settings(rope_theta, max_position_embeddings, {**values, "rope_type": rope_type})
    rotary_dim = int(head_dim * factor)
    if rotary_dim % 2 or not 2 <= rotary_dim <= head_dim:
        raise ValueError(
            f"partial_rotary_factor={factor!r} turns {rotary_dim} of the {head_dim} features of each head; "
            "NEUBAU turns an even number of them, at least 2"
        )
    return rope_theta, scaling, None if rotary_dim == head_dim else rotary_dim


def _llama_parameters(network: Network, *, fused: bool = False) -> dict[str, Tensor]:
    """Map Llama's parameter names to the parameters of ``network``, or to slices of its fused ones.

    With ``fused`` the names are Phi-3's, whose fused projections are NEUBAU's. The head is
    listed only when it is a projection of its own.
    """

    # Validate the layout
    def layout_error(problem: str) -> ValueError:
        """Return the error for a network that is not in the layout, saying why."""

        return ValueError(f"Network {network.name!r} is not in {'Phi-3' if fused else 'Llama'}'s layout: {problem}")

    nodes = network.nodes
    embedding = nodes.get("text_embed")
    if not isinstance(embedding, EmbeddingNode) or embedding.scale:
        raise layout_error("'text_embed' must be an EmbeddingNode with scale=False")
    positions = nodes.get("text_pos")
    if not isinstance(positions, PositionalEncodingNode) or positions.encoding != "none":
        raise layout_error("'text_pos' must be a PositionalEncodingNode with encoding='none'")
    head = nodes.get("lm_head")
    tied = isinstance(head, TiedTokenProjectionNode) and head.embedding_node is embedding
    if not tied and not (isinstance(head, FullyConnectedNode) and cast(torch.nn.Linear, head.model).bias is None):
        raise layout_error("'lm_head' must be tied to 'text_embed' or a FullyConnectedNode without bias")
    if not tied and not isinstance(cast(FullyConnectedNode, head).model, torch.nn.Linear):
        raise layout_error("'lm_head' is quantised, and the state dict holds floating-point weights")
    final_norm = nodes.get("text_encoder_ln")
    if not isinstance(final_norm, RMSNormNode):
        raise layout_error("'text_encoder_ln' must be an RMSNormNode")
    layers: list[CausalEncoderLayer] = []
    for layer in _stack_nodes(network, layout_error):
        if (
            not isinstance(layer, CausalEncoderLayer)
            or not layer.norm_first
            or layer.ffn_node is not None
            or layer.norm != "rms"
            or not layer.rotary
            or not layer.gated_ffn
        ):
            raise layout_error(
                f"{layer.name!r} must be a pre-norm CausalEncoderLayer with RMS norms, rotary positions and a gated "
                "feed-forward layer of its own"
            )
        if fused and (layer.attention_bias or layer.attention_out_bias or layer.ffn_bias or layer.qk_norm):
            raise layout_error(f"{layer.name!r} has biases or QK-norm, which Phi-3's layers do not have")
        attention, ffn = cast(GroupedQueryAttention, layer.self_attn), cast(GatedFeedForward, layer.ffn)
        linear_modules = (attention.out_proj, ffn.gate_up_proj, ffn.down_proj)
        if attention.in_proj is not None or not all(isinstance(module, torch.nn.Linear) for module in linear_modules):
            raise layout_error(f"{layer.name!r} is quantised, and the state dict holds floating-point weights")
        if any(adapter.enabled for adapter in _attached_adapters(layer)):
            raise layout_error(
                f"{layer.name!r} computes with low-rank adapters, which the weights of the state dict lack: fold "
                "them in first (merge_lora_adapters), or switch them off (adapters_disabled) for the stored weights"
            )
        if not fused and layer.rotary_dim is not None:
            raise layout_error(
                f"{layer.name!r} turns {layer.rotary_dim} of the {layer.head_dim} features of each head, where "
                "Llama's attention turns all of them"
            )
        layers.append(layer)
    if not layers:
        raise layout_error("it has no layers")

    # Assemble the mapping
    parameters: dict[str, Tensor] = {_EMBEDDING_NAME: cast(torch.nn.Embedding, embedding.model).weight}
    for index, layer in enumerate(layers):
        prefix = f"model.layers.{index}."
        attention = cast(GroupedQueryAttention, layer.self_attn)
        ffn = cast(GatedFeedForward, layer.ffn)
        parameters[f"{prefix}input_layernorm.weight"] = cast(torch.nn.RMSNorm, layer.norm1).weight
        parameters[f"{prefix}post_attention_layernorm.weight"] = cast(torch.nn.RMSNorm, layer.norm2).weight
        if fused:
            parameters[f"{prefix}self_attn.qkv_proj.weight"] = attention.in_proj_weight
            parameters[f"{prefix}self_attn.o_proj.weight"] = attention.out_proj.weight
            parameters[f"{prefix}mlp.gate_up_proj.weight"] = ffn.gate_up_proj.weight
            parameters[f"{prefix}mlp.down_proj.weight"] = ffn.down_proj.weight
            continue
        query_size = attention.num_heads * attention.head_dim
        key_size = attention.num_kv_heads * attention.head_dim
        projections = {
            "q_proj": (0, query_size),
            "k_proj": (query_size, key_size),
            "v_proj": (query_size + key_size, key_size),
        }
        for projection, (start, size) in projections.items():
            parameters[f"{prefix}self_attn.{projection}.weight"] = attention.in_proj_weight.narrow(0, start, size)
            if attention.in_proj_bias is not None:
                parameters[f"{prefix}self_attn.{projection}.bias"] = attention.in_proj_bias.narrow(0, start, size)
        parameters[f"{prefix}self_attn.o_proj.weight"] = attention.out_proj.weight
        if attention.out_proj.bias is not None:
            parameters[f"{prefix}self_attn.o_proj.bias"] = attention.out_proj.bias
        if attention.q_norm is not None and attention.k_norm is not None:
            parameters[f"{prefix}self_attn.q_norm.weight"] = attention.q_norm.weight
            parameters[f"{prefix}self_attn.k_norm.weight"] = attention.k_norm.weight
        for projection, start in (("gate_proj", 0), ("up_proj", ffn.d_ff)):
            parameters[f"{prefix}mlp.{projection}.weight"] = ffn.gate_up_proj.weight.narrow(0, start, ffn.d_ff)
            if ffn.gate_up_proj.bias is not None:
                parameters[f"{prefix}mlp.{projection}.bias"] = ffn.gate_up_proj.bias.narrow(0, start, ffn.d_ff)
        parameters[f"{prefix}mlp.down_proj.weight"] = ffn.down_proj.weight
        if ffn.down_proj.bias is not None:
            parameters[f"{prefix}mlp.down_proj.bias"] = ffn.down_proj.bias
    parameters["model.norm.weight"] = cast(torch.nn.RMSNorm, final_norm.model).weight
    if not tied:
        parameters[_HEAD_NAME] = cast(torch.nn.Linear, cast(FullyConnectedNode, head).model).weight
    # Detached, so that copying into a slice of a fused parameter needs no autograd
    return {name: tensor.detach() for name, tensor in parameters.items()}


def _load_llama_state_dict(network: Network, state_dict: Mapping[str, Tensor], *, fused: bool = False) -> None:
    """Copy a Llama state dict, or with ``fused`` a Phi-3 one, into a network in Llama's layout, after checking every tensor."""

    targets = _llama_parameters(network, fused=fused)
    tied = _HEAD_NAME not in targets
    family = "Phi-3" if fused else "Llama"

    tensors: dict[str, Tensor] = {}
    head: Tensor | None = None
    unexpected: list[str] = []
    for key, value in state_dict.items():
        if not isinstance(value, Tensor):
            raise ValueError(f"{family} state dict entry {key!r} must be a tensor, got {type(value).__name__}")
        if _IGNORED_NAMES.fullmatch(key):
            continue
        if tied and key == _HEAD_NAME:
            head = value
            continue
        if key not in targets:
            unexpected.append(key)
            continue
        tensors[key] = value

    # Validate names, shapes and dtypes
    layers = sum(1 for name in targets if name.endswith(".input_layernorm.weight"))
    embedding_shape = tuple(targets[_EMBEDDING_NAME].shape)
    first = cast(CausalEncoderLayer, network.nodes["text_encoder_0"])
    configuration = (
        f"num_hidden_layers={layers}, vocab_size={embedding_shape[0]}, hidden_size={embedding_shape[1]}, "
        f"intermediate_size={first.d_ff}, num_attention_heads={first.num_heads}, "
        f"num_key_value_heads={first.num_kv_heads}, head_dim={first.head_dim}, "
        f"tie_word_embeddings={tied}"
    )
    missing = [name for name in targets if name not in tensors]
    if missing or unexpected:
        problems = [f"missing {_listed(missing)}"] if missing else []
        problems += [f"unexpected {_listed(unexpected)}"] if unexpected else []
        raise ValueError(
            f"{family} state dict does not fit a model with {configuration}: {'; '.join(problems)}. "
            "Pass the configuration values of the checkpoint."
        )
    mis_shaped = []
    for name, target in targets.items():
        value = tensors[name]
        if tuple(value.shape) != tuple(target.shape):
            mis_shaped.append(f"{name} {tuple(value.shape)}, expected {tuple(target.shape)}")
        elif not value.is_floating_point():
            raise ValueError(f"{family} state dict entry {name!r} must be floating point, got {value.dtype}")
    if mis_shaped:
        raise ValueError(f"{family} state dict tensors do not fit a model with {configuration}: {_listed(mis_shaped)}")
    token_embedding = tensors[_EMBEDDING_NAME]
    if head is not None and head is not token_embedding and not torch.equal(head, token_embedding):
        raise ValueError(
            f"{family} state dict entry {_HEAD_NAME!r} differs from {_EMBEDDING_NAME!r}, but the model ties its output "
            "head to the token embedding; pass tie_word_embeddings=False"
        )

    # Copy the weights
    with torch.no_grad():
        for name, target in targets.items():
            target.copy_(tensors[name])


__all__ = [
    "build_llama_lm",
    "build_mistral_lm",
    "build_phi3_lm",
    "build_qwen2_lm",
    "build_qwen3_lm",
    "llama_state_dict",
    "phi3_state_dict",
]
