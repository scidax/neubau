from __future__ import annotations

from typing import Any, cast

from neubau.builders import (
    build_text_input_group,
    build_vision_input_group,
)
from neubau.factories.specs import FactoryState, ModelFactorySpec
from neubau.network import Network
from neubau.node_types import (
    FullyConnectedNode,
    InputNode,
    LogSoftmaxNode,
    MaskedTokenMeanPoolNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReLUNode,
    ReshapePatchesToImageNode,
    TiedTokenProjectionNode,
)
from neubau.node_types.embeddings import EmbeddingNode
from neubau.node_types.moe import DispatchName
from neubau.utils import walk_child_nodes


def set_spec_run_settings(network: Network, spec: ModelFactorySpec, *, dispatch: DispatchName | None = None) -> Network:
    """Set the spec's run settings on a factory network and return it.

    Only settings that a node of the network takes are set, so a network without causal
    layers records no padding settings, for example.
    """

    settings: dict[str, Any] = {
        "activation_checkpointing": spec.activation_checkpointing,
        "padding_side": spec.padding_side,
        "right_padding_check": spec.right_padding_check,
    }
    if dispatch is not None:
        settings["dispatch"] = dispatch
    taken = {name for visit in walk_child_nodes(network.nodes.values()) for name in visit.node.RUN_SETTINGS}
    network.set_run_settings(**{name: value for name, value in settings.items() if name in taken})
    return network


def get_or_build_text_inputs(spec: ModelFactorySpec, state: FactoryState) -> dict[str, Node]:
    """Return spec-scoped shared text inputs, building them on first use."""

    cache_key = state.cache_key("text_inputs")
    shared_text = state.shared_nodes.get(cache_key)
    if shared_text is None:
        shared_text = build_text_input_group(
            vocab_size=spec.vocab_size,
            d_model=spec.d_model,
            max_seq_len=spec.max_seq_len,
            dropout_p=spec.embedding_dropout_p,
            positional_encoding=spec.token_positional_encoding(),
            embedding_scale=spec.embedding_scale,
            padding_idx=spec.padding_idx,
            documents=spec.documents,
            continuations=spec.continuations,
        )
        state.shared_nodes[cache_key] = shared_text
    return shared_text


def build_vision_inputs(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build raw and encoded vision input nodes."""

    return build_vision_input_group(
        in_channels=spec.in_channels,
        image_size=spec.image_size,
        patch_size=spec.patch_size,
        d_model=spec.d_model,
    )


def build_lm_head(
    spec: ModelFactorySpec, text_inputs: dict[str, Node], state: FactoryState | None = None
) -> dict[str, Node]:
    """Build the language model's output projection and logits output nodes.

    The projection is tied to the token embedding, or with ``spec.tie_embeddings=False`` a
    bias-free :class:`FullyConnectedNode` of its own, which ``state`` keeps, so that the
    language models built with one state share it.
    """

    head: Node
    if spec.tie_embeddings:
        head = TiedTokenProjectionNode(
            name="lm_head",
            embedding_node=cast(EmbeddingNode, text_inputs["text_embed"]),
            d_model=spec.d_model,
        )
    else:
        cache_key = None if state is None else state.cache_key("lm_head")
        cached = None if cache_key is None or state is None else state.shared_nodes.get(cache_key)
        head = (
            cached
            if cached is not None
            else FullyConnectedNode(name="lm_head", in_features=spec.d_model, out_features=spec.vocab_size, bias=False)
        )
        if cache_key is not None and state is not None:
            state.shared_nodes[cache_key] = head
    return {"lm_head": head, "logits": OutputNode(name="logits")}


def build_mtp_heads(spec: ModelFactorySpec, text_inputs: dict[str, Node]) -> dict[str, Node]:
    """Build configured multi-token prediction heads and outputs."""

    output_head_nodes: dict[str, Node] = {}
    embedding_node = cast(EmbeddingNode, text_inputs["text_embed"])
    for offset_index, offset in enumerate(spec.mtp_head_offsets):
        head_name = f"mtp_head_{offset_index}"
        if int(offset) == 1:
            output_head_nodes[head_name] = TiedTokenProjectionNode(
                name=head_name,
                embedding_node=embedding_node,
                d_model=spec.d_model,
            )
        else:
            output_head_nodes[head_name] = MultiTokenPredictionHeadNode(
                name=head_name,
                embedding_node=embedding_node,
                d_model=spec.d_model,
                adapter_hidden_dim=spec.mtp_adapter_hidden_dim,
                adapter_type=spec.mtp_adapter_type,  # type: ignore[arg-type]
                offset=int(offset),
            )
        output_name = f"multi_token_logits_{offset_index}"
        output_head_nodes[output_name] = OutputNode(name=output_name)
    return output_head_nodes


def build_image_classifier_head(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build mean-pooling image classification head nodes."""

    return {
        "mean_pool": MaskedTokenMeanPoolNode(name="mean_pool"),
        "cls_head": FullyConnectedNode(
            name="cls_head",
            in_features=spec.d_model,
            out_features=spec.num_classes,
        ),
        "output": OutputNode(name="output"),
    }


def build_image_reconstruction_head(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build image reconstruction and embedding head nodes."""

    patch_dim = spec.in_channels * spec.patch_size * spec.patch_size
    return {
        "decoder_head": FullyConnectedNode(
            name="decoder_head",
            in_features=spec.d_model,
            out_features=patch_dim,
        ),
        "reshape_to_image": ReshapePatchesToImageNode(
            name="reshape_to_image",
            in_channels=spec.in_channels,
            image_size=spec.image_size,
            patch_size=spec.patch_size,
        ),
        "reconstruction": OutputNode(name="reconstruction"),
        "image_pool": MaskedTokenMeanPoolNode(name="image_pool"),
        "image_proj": FullyConnectedNode(
            name="image_proj",
            in_features=spec.d_model,
            out_features=spec.d_model,
        ),
        "image_embedding": OutputNode(name="image_embedding"),
    }


def build_contrastive_text_inputs(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build text inputs adapted to contrastive network port names."""

    text_seq_len = spec.max_seq_len - 1
    text_nodes = build_text_input_group(
        vocab_size=spec.vocab_size,
        d_model=spec.d_model,
        max_seq_len=spec.max_seq_len,
        seq_len=text_seq_len,
        dropout_p=spec.embedding_dropout_p,
        positional_encoding=spec.token_positional_encoding(),
        embedding_scale=spec.embedding_scale,
        padding_idx=spec.padding_idx,
    )
    text_nodes.pop("pad_mask")
    text_nodes.pop("causal_mask")
    text_nodes["text_pad_mask"] = InputNode(name="text_pad_mask", schema=[text_seq_len])
    text_nodes["text_causal_mask"] = InputNode(
        name="text_causal_mask",
        schema=[text_seq_len, text_seq_len],
    )
    return text_nodes


def build_contrastive_vision_inputs(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build vision inputs adapted to contrastive network port names."""

    vision_nodes = build_vision_inputs(spec)
    vision_nodes.pop("pad_mask")
    image_height, image_width = spec.image_size
    patch_count = (image_height // spec.patch_size) * (image_width // spec.patch_size)
    vision_nodes["image_pad_mask"] = InputNode(name="image_pad_mask", schema=[patch_count])
    return vision_nodes


def build_contrastive_heads(spec: ModelFactorySpec) -> dict[str, Node]:
    """Build pooled text and image projection heads."""

    return {
        "image_pool": MaskedTokenMeanPoolNode(name="image_pool"),
        "text_pool": MaskedTokenMeanPoolNode(name="text_pool"),
        "image_proj": FullyConnectedNode(
            name="image_proj",
            in_features=spec.d_model,
            out_features=spec.d_model,
        ),
        "text_proj": FullyConnectedNode(
            name="text_proj",
            in_features=spec.d_model,
            out_features=spec.d_model,
        ),
        "image_embedding": OutputNode(name="image_embedding"),
        "text_embedding": OutputNode(name="text_embedding"),
    }


def build_mlp_rl_groups(
    spec: ModelFactorySpec,
) -> tuple[dict[str, Node], dict[str, Node]]:
    """Build MLP policy input and output node groups."""

    input_nodes: dict[str, Node] = {
        "states": InputNode(name="states", schema=[spec.rl_obs_dim]),
        "fc1": FullyConnectedNode(
            name="fc1",
            in_features=spec.rl_obs_dim,
            out_features=spec.d_model,
        ),
        "relu": ReLUNode(name="relu"),
    }
    output_head_nodes: dict[str, Node] = {
        "fc2": FullyConnectedNode(
            name="fc2",
            in_features=spec.d_model,
            out_features=spec.rl_num_actions,
        ),
        "log_softmax": LogSoftmaxNode(name="log_softmax", dim=1),
        "log_probs": OutputNode(name="log_probs"),
    }
    return input_nodes, output_head_nodes
