from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import cast

import torch
from torch import Tensor

from neubau.factories.default import build_default_lm
from neubau.factories.specs import ModelFactorySpec
from neubau.network import Network
from neubau.node_types import (
    WILDCARD_DIM,
    CausalEncoderLayer,
    EmbeddingNode,
    InputNode,
    LayerNormNode,
    Node,
    OutputNode,
    PositionalEncodingNode,
    TiedTokenProjectionNode,
)
from neubau.node_types.lora import _attached_adapters
from neubau.utils import ActivationName, walk_child_nodes

# GPT2Config's activation_function values and the NEUBAU activations that compute them.
# GPT-2's own, "gelu_new", is the tanh approximation of GELU.
_ACTIVATIONS: dict[str, ActivationName] = {
    "gelu_new": "gelu_tanh",
    "gelu_pytorch_tanh": "gelu_tanh",
    "gelu": "gelu",
    "relu": "relu",
}
# The epsilon of NEUBAU's layer norms (PyTorch's default) and of every published GPT-2
_LAYER_NORM_EPSILON = 1e-5
# Buffers that older Transformers versions save: the causal mask and the score of masked keys
_IGNORED_NAMES = re.compile(r"h\.\d+\.attn\.(bias|masked_bias)")
_PREFIX = "transformer."
_HEAD_NAME = "lm_head.weight"
# The most names an error message lists
_MAX_LISTED = 8


def build_gpt2_lm(
    state_dict: Mapping[str, Tensor] | None = None,
    *,
    n_layer: int = 12,
    n_head: int = 12,
    n_embd: int = 768,
    n_positions: int = 1024,
    vocab_size: int = 50257,
    n_inner: int | None = None,
    activation_function: str = "gelu_new",
    layer_norm_epsilon: float = _LAYER_NORM_EPSILON,
    embd_pdrop: float = 0.1,
    attn_pdrop: float = 0.1,
    resid_pdrop: float = 0.1,
) -> Network:
    """Build a language model in GPT-2's layout and load GPT-2's weights into it.

    The keyword arguments are the values of the same names in Hugging Face Transformers'
    ``GPT2Config``, with the defaults of GPT-2's smallest model (124M parameters). The network
    is the one :func:`~neubau.factories.build_default_lm` builds in GPT-2's layout (see
    :class:`~neubau.factories.ModelFactorySpec`): ``n_embd``, ``n_head``, ``n_layer``,
    ``n_inner`` (default ``4 * n_embd``) and ``n_positions`` give ``d_model``, ``num_heads``,
    ``num_encoder_layers``, ``d_ff`` and ``max_seq_len``; ``embd_pdrop``, ``attn_pdrop`` and
    ``resid_pdrop`` the dropout on the embeddings, the attention weights and the residual
    branches, and there is none between the feed-forward layers, as in GPT-2. Its inputs
    ``input_ids``, ``pad_mask`` and ``causal_mask`` take sequences of any length up to
    ``n_positions``, and it returns ``logits``. NEUBAU's ``pad_mask`` is True at padding, where
    Transformers' ``attention_mask`` is 1 at tokens. Positions count from the start of the
    input, as in GPT-2 without ``position_ids``. Like every PyTorch module, the network starts
    in training mode; call ``eval()`` for GPT-2's outputs without dropout.

    ``state_dict`` maps GPT-2's parameter names to tensors, as ``GPT2LMHeadModel.state_dict()``
    or GPT-2's published ``model.safetensors`` hold them: with or without the ``transformer.``
    prefix, and with or without ``lm_head.weight``, which must equal ``wte.weight``, as the
    output head is tied to the token embedding. The attention-mask buffers of older
    Transformers versions (``attn.bias``, ``attn.masked_bias``) are ignored. The tensors are
    copied into the network's parameters, which keep their dtype. NEUBAU reads no files and
    depends on no Hugging Face package: read them with ``safetensors.torch.load_file(path)``,
    or take ``GPT2LMHeadModel.from_pretrained(name).state_dict()``. Without ``state_dict`` the
    network keeps NEUBAU's initial weights.

    Raises ``ValueError`` for missing, unexpected or mis-shaped tensors, for an
    ``activation_function`` other than ``"gelu_new"``, ``"gelu_pytorch_tanh"``, ``"gelu"`` and
    ``"relu"``, and for a ``layer_norm_epsilon`` other than 1e-5, the epsilon of NEUBAU's layer
    norms and of every published GPT-2.
    """

    # Validate the values that ModelFactorySpec does not check
    if activation_function not in _ACTIVATIONS:
        raise ValueError(f"activation_function must be one of {sorted(_ACTIVATIONS)}, got {activation_function!r}")
    if layer_norm_epsilon != _LAYER_NORM_EPSILON:
        raise ValueError(
            f"layer_norm_epsilon must be {_LAYER_NORM_EPSILON}, the epsilon of NEUBAU's layer norms, "
            f"got {layer_norm_epsilon!r}"
        )

    # Build the default language model in GPT-2's layout
    spec = ModelFactorySpec(
        vocab_size=vocab_size,
        d_model=n_embd,
        num_heads=n_head,
        d_ff=4 * n_embd if n_inner is None else n_inner,
        num_encoder_layers=n_layer,
        max_seq_len=n_positions,
        norm_first=True,
        activation=_ACTIVATIONS[activation_function],
        positional_encoding="learned",
        embedding_scale=False,
        embedding_dropout_p=embd_pdrop,
        attention_dropout_p=attn_pdrop,
        ffn_dropout_p=0.0,
        residual_dropout_p=resid_pdrop,
    )
    network = _with_any_length_inputs(build_default_lm(spec), name="gpt2")

    if state_dict is not None:
        _load_gpt2_state_dict(network, state_dict)
    return network


def gpt2_state_dict(network: Network) -> dict[str, Tensor]:
    """Return the weights of a language model in GPT-2's layout under GPT-2's names.

    The names are those of ``GPT2LMHeadModel.state_dict()`` in Hugging Face Transformers, so
    ``GPT2LMHeadModel(config).load_state_dict(gpt2_state_dict(network))`` loads them into a
    model with the matching ``GPT2Config``; ``lm_head.weight`` is the tensor of
    ``transformer.wte.weight``. ``network`` is a network from :func:`build_gpt2_lm`, or from
    :func:`~neubau.factories.build_default_lm` in GPT-2's layout. Its layers become
    ``transformer.h.0`` on in the order the network runs them, also those that growing inserted,
    such as :func:`~neubau.growing.deepen_network`. As in ``state_dict()``, the
    tensors are detached and share memory with the network, except the weights GPT-2 keeps
    transposed (its ``Conv1D`` layers), which are copies. Raises ``ValueError`` for a network in
    another layout, and for one whose layers compute with low-rank adapters
    (:func:`~neubau.lora.add_lora_adapters`), since their stored weights are not the weights they
    compute with: fold the adapters in first (:func:`~neubau.lora.merge_lora_adapters`), after
    which the state dict holds the folded weights. With its adapters switched off the network
    gives its stored weights, those of the model without the adapters.
    """

    weights: dict[str, Tensor] = {}
    for name, (parameter, transposed) in _gpt2_parameters(network).items():
        tensor = parameter.detach()
        weights[_PREFIX + name] = tensor.t().contiguous() if transposed else tensor
    weights[_HEAD_NAME] = weights[_PREFIX + "wte.weight"]
    return weights


def _with_any_length_inputs(network: Network, *, name: str) -> Network:
    """Return a network named ``name`` over the nodes and connections of ``network``, whose inputs take any length.

    ``network`` is not used again: its nodes belong to the new network alone.
    """

    nodes = {
        key: InputNode(name=node.name, schema=[WILDCARD_DIM] * len(node.schema), optional=node.optional)
        if isinstance(node, InputNode)
        else node
        for key, node in network.nodes.items()
    }
    any_length = Network(name=name, nodes=nodes, connections=network.connections, run_settings=network.run_settings)
    if network.name != name:
        for visit in walk_child_nodes(network.nodes.values()):
            visit.node.used_in_networks.discard(network.name)
    return any_length


def _gpt2_parameters(network: Network) -> dict[str, tuple[Tensor, bool]]:
    """Map GPT-2's parameter names, without ``transformer.``, to the parameters of ``network``.

    The flag says whether GPT-2 keeps the weight transposed: its ``Conv1D`` layers store
    ``(in_features, out_features)``, where ``torch.nn.Linear`` and the fused query, key and
    value projection of ``MultiheadAttention`` store ``(out_features, in_features)``.
    """

    # Validate the layout
    def layout_error(problem: str) -> ValueError:
        return ValueError(f"Network {network.name!r} is not in GPT-2's layout: {problem}")

    nodes = network.nodes
    embedding = nodes.get("text_embed")
    if not isinstance(embedding, EmbeddingNode) or embedding.scale:
        raise layout_error("'text_embed' must be an EmbeddingNode with scale=False")
    positions = nodes.get("text_pos")
    if not isinstance(positions, PositionalEncodingNode) or positions.encoding != "learned":
        raise layout_error("'text_pos' must be a PositionalEncodingNode with encoding='learned'")
    head = nodes.get("lm_head")
    if not isinstance(head, TiedTokenProjectionNode) or head.embedding_node is not embedding:
        raise layout_error("'lm_head' must be a TiedTokenProjectionNode tied to 'text_embed'")
    final_norm = nodes.get("text_encoder_ln")
    if not isinstance(final_norm, LayerNormNode) or final_norm.eps != _LAYER_NORM_EPSILON:
        raise layout_error(f"'text_encoder_ln' must be a LayerNormNode with eps={_LAYER_NORM_EPSILON}")
    layers: list[CausalEncoderLayer] = []
    for layer in _stack_nodes(network, layout_error):
        if (
            not isinstance(layer, CausalEncoderLayer)
            or not layer.norm_first
            or layer.ffn_node is not None
            or not isinstance(layer.self_attn, torch.nn.MultiheadAttention)
            or not layer.attention_bias
            or layer.norm != "layer"
            or layer.norm_eps != _LAYER_NORM_EPSILON
            or layer.sliding_window is not None
            or layer.gated_ffn
            or not layer.ffn_bias
        ):
            raise layout_error(
                f"{layer.name!r} must be a pre-norm CausalEncoderLayer with layer norms of eps={_LAYER_NORM_EPSILON}, "
                "multi-head attention with biases and without a sliding window, and dense feed-forward layers of "
                "its own with biases"
            )
        if any(adapter.enabled for adapter in _attached_adapters(layer)):
            raise layout_error(
                f"{layer.name!r} computes with low-rank adapters, which the weights of the state dict lack: fold "
                "them in first (merge_lora_adapters), or switch them off (adapters_disabled) for the stored weights"
            )
        layers.append(layer)
    if not layers:
        raise layout_error("it has no layers")

    # Assemble the mapping
    position_table = cast(torch.nn.Embedding, cast(torch.nn.ModuleDict, positions.model)["position_embedding"])
    parameters: dict[str, tuple[Tensor, bool]] = {
        "wte.weight": (cast(torch.nn.Embedding, embedding.model).weight, False),
        "wpe.weight": (position_table.weight, False),
    }
    for index, layer in enumerate(layers):
        attention = cast(torch.nn.MultiheadAttention, layer.self_attn)
        ffn = cast(torch.nn.Sequential, layer.ffn)
        hidden, output = cast(torch.nn.Linear, ffn[0]), cast(torch.nn.Linear, ffn[3])
        norm1, norm2 = cast(torch.nn.LayerNorm, layer.norm1), cast(torch.nn.LayerNorm, layer.norm2)
        parameters.update(
            {
                f"h.{index}.ln_1.weight": (norm1.weight, False),
                f"h.{index}.ln_1.bias": (norm1.bias, False),
                f"h.{index}.attn.c_attn.weight": (attention.in_proj_weight, True),
                f"h.{index}.attn.c_attn.bias": (attention.in_proj_bias, False),
                f"h.{index}.attn.c_proj.weight": (attention.out_proj.weight, True),
                f"h.{index}.attn.c_proj.bias": (attention.out_proj.bias, False),
                f"h.{index}.ln_2.weight": (norm2.weight, False),
                f"h.{index}.ln_2.bias": (norm2.bias, False),
                f"h.{index}.mlp.c_fc.weight": (hidden.weight, True),
                f"h.{index}.mlp.c_fc.bias": (hidden.bias, False),
                f"h.{index}.mlp.c_proj.weight": (output.weight, True),
                f"h.{index}.mlp.c_proj.bias": (output.bias, False),
            }
        )
    final_norm_module = cast(torch.nn.LayerNorm, final_norm.model)
    parameters["ln_f.weight"] = (final_norm_module.weight, False)
    parameters["ln_f.bias"] = (final_norm_module.bias, False)
    return parameters


def _stack_nodes(network: Network, layout_error: Callable[[str], ValueError]) -> list[Node]:
    """Return the nodes of ``network`` that a language model's layers must be, in the order the network runs them.

    Those are all but the inputs, the outputs, ``text_embed``, ``text_pos``, ``text_encoder_ln``
    and ``lm_head``: the layers ``text_encoder_0`` on, and those that growing inserted under
    other keys, such as :func:`~neubau.growing.deepen_network`'s.
    """

    if network.execution_order is None:
        raise layout_error("its nodes are not linked")
    outside = {"text_embed", "text_pos", "text_encoder_ln", "lm_head"}
    return [
        network.nodes[key]
        for key in network.execution_order
        if key not in outside and not isinstance(network.nodes[key], (InputNode, OutputNode))
    ]


def _listed(names: list[str]) -> str:
    """Return up to ``_MAX_LISTED`` names for an error message, and how many more there are."""

    shown = ", ".join(names[:_MAX_LISTED])
    return shown if len(names) <= _MAX_LISTED else f"{shown} and {len(names) - _MAX_LISTED} more"


def _load_gpt2_state_dict(network: Network, state_dict: Mapping[str, Tensor]) -> None:
    """Copy a GPT-2 state dict into a network in GPT-2's layout, after checking every tensor."""

    targets = _gpt2_parameters(network)

    # Normalise names: without the "transformer." prefix, and without ignored buffers
    tensors: dict[str, Tensor] = {}
    given_names: dict[str, str] = {}
    head: Tensor | None = None
    unexpected: list[str] = []
    for key, value in state_dict.items():
        if not isinstance(value, Tensor):
            raise ValueError(f"GPT-2 state dict entry {key!r} must be a tensor, got {type(value).__name__}")
        if key == _HEAD_NAME:
            head = value
            continue
        name = key.removeprefix(_PREFIX)
        if _IGNORED_NAMES.fullmatch(name):
            continue
        if name not in targets:
            unexpected.append(key)
            continue
        if name in tensors:
            raise ValueError(f"GPT-2 state dict holds {name!r} twice, as {given_names[name]!r} and as {key!r}")
        tensors[name] = value
        given_names[name] = key

    # Validate names, shapes and dtypes
    layers = sum(1 for name in targets if name.endswith(".ln_1.weight"))
    embedding_shape = tuple(targets["wte.weight"][0].shape)
    configuration = (
        f"n_layer={layers}, vocab_size={embedding_shape[0]}, n_embd={embedding_shape[1]}, "
        f"n_positions={targets['wpe.weight'][0].shape[0]}, n_inner={targets['h.0.mlp.c_fc.weight'][0].shape[0]}"
    )
    missing = [name for name in targets if name not in tensors]
    if missing or unexpected:
        problems = [f"missing {_listed(missing)}"] if missing else []
        problems += [f"unexpected {_listed(unexpected)}"] if unexpected else []
        raise ValueError(
            f"GPT-2 state dict does not fit a GPT-2 with {configuration}: {'; '.join(problems)}. "
            "Pass the configuration values of the checkpoint."
        )
    mis_shaped = []
    for name, (target, transposed) in targets.items():
        value = tensors[name]
        expected_shape = tuple(target.shape[::-1]) if transposed else tuple(target.shape)
        if tuple(value.shape) != expected_shape:
            mis_shaped.append(f"{given_names[name]} {tuple(value.shape)}, expected {expected_shape}")
        elif not value.is_floating_point():
            raise ValueError(f"GPT-2 state dict entry {given_names[name]!r} must be floating point, got {value.dtype}")
    if mis_shaped:
        raise ValueError(f"GPT-2 state dict tensors do not fit a GPT-2 with {configuration}: {_listed(mis_shaped)}")
    token_embedding = tensors["wte.weight"]
    if head is not None and head is not token_embedding and not torch.equal(head, token_embedding):
        raise ValueError(
            f"GPT-2 state dict entry {_HEAD_NAME!r} differs from {given_names['wte.weight']!r}; the output head "
            "of a NEUBAU GPT-2 is tied to the token embedding, as in GPT-2"
        )

    # Copy the weights
    with torch.no_grad():
        for name, (target, transposed) in targets.items():
            value = tensors[name]
            target.copy_(value.t() if transposed else value)


__all__ = ["build_gpt2_lm", "gpt2_state_dict"]
