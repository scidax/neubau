from __future__ import annotations

from typing import cast

from baukasten_core.builders import (
    build_causal_encoder_nodes,
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_shared_encoder_nodes,
    build_sparse_top2_moe_ffn_nodes,
    build_text_input_group,
    build_vision_input_group,
    mean_pool_tokens,
)
from baukasten_core.factories.specs import FactoryState, ModelFactorySpec, MoeFactorySpec
from baukasten_core.network import Network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    LayerNormNode,
    LogSoftmaxNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReshapePatchesToImageNode,
    SqueezeSeqDimNode,
    TiedTokenProjectionNode,
    UnsqueezeSeqDimNode,
)
from baukasten_core.node_types.embeddings import EmbeddingNode


# ---------------------------------------------------------------------------
# Shared-block helpers
# ---------------------------------------------------------------------------


def _state(state: FactoryState | None) -> FactoryState:
    """Return a usable factory state."""

    return state if state is not None else FactoryState()


def _patch_count(base: ModelFactorySpec) -> int:
    """Return the transformer patch count implied by the base spec."""

    image_height, image_width = base.image_size
    return (image_height // base.patch_size) * (image_width // base.patch_size)


def build_moe_text_inputs(spec: MoeFactorySpec, state: FactoryState) -> dict[str, Node]:
    """Return cached shared text input nodes, building them on first use."""

    shared_text = state.shared_nodes.get("text_inputs")
    if shared_text is None:
        shared_text = build_text_input_group(
            vocab_size=spec.base.vocab_size,
            d_model=spec.base.d_model,
            max_seq_len=spec.base.max_seq_len,
        )
        state.shared_nodes["text_inputs"] = shared_text
    return shared_text


def build_moe_vision_inputs(spec: MoeFactorySpec) -> dict[str, Node]:
    """Build raw and encoded vision input nodes."""

    return build_vision_input_group(
        in_channels=spec.base.in_channels,
        image_size=spec.base.image_size,
        patch_size=spec.base.patch_size,
        d_model=spec.base.d_model,
    )


def _build_moe_ffn_nodes(spec: MoeFactorySpec, *, prefix: str, num_layers: int) -> list[Node]:
    """Build one sparse Top-2 MoE FFN node per encoder layer."""

    return build_sparse_top2_moe_ffn_nodes(
        prefix=prefix,
        num_layers=num_layers,
        d_model=spec.base.d_model,
        d_ff=spec.base.d_ff,
        num_experts=spec.num_experts,
        capacity_factor=spec.capacity_factor,
        ffn_dropout_p=spec.ffn_dropout_p,
        activation=spec.activation,
        router_dtype=spec.router_dtype,
        use_noisy_gating=spec.use_noisy_gating,
        input_jitter_eps=spec.input_jitter_eps,
    )


def _build_encoder_block(
    spec: MoeFactorySpec,
    *,
    encoder_kind: str,
    prefix: str,
    num_layers: int,
    ffn_nodes: list[Node],
) -> list[Node]:
    """Build an ordered encoder block wrapping the supplied MoE FFN nodes.

    The FFN nodes are attached as ``ffn_node`` children of the encoder layers and
    are therefore filtered out of the returned chain-ordered body list.
    """

    if encoder_kind == "causal":
        nodes = build_causal_encoder_nodes(
            d_model=spec.base.d_model,
            num_heads=spec.base.num_heads,
            d_ff=spec.base.d_ff,
            num_encoder_layers=num_layers,
            attention_dropout_p=spec.attention_dropout_p,
            ffn_dropout_p=spec.ffn_dropout_p,
            activation=spec.activation,
            prefix=prefix,
            ffn_nodes=ffn_nodes,
            include_trailing_layer_norm=False,
        )
    elif encoder_kind == "encoder":
        nodes = build_shared_encoder_nodes(
            d_model=spec.base.d_model,
            num_heads=spec.base.num_heads,
            d_ff=spec.base.d_ff,
            num_encoder_layers=num_layers,
            attention_dropout_p=spec.attention_dropout_p,
            ffn_dropout_p=spec.ffn_dropout_p,
            activation=spec.activation,
            prefix=prefix,
            ffn_nodes=ffn_nodes,
            include_trailing_layer_norm=False,
        )
    else:
        raise ValueError(f"encoder_kind must be 'causal' or 'encoder', got {encoder_kind!r}")
    ffn_names = {ffn.name for ffn in ffn_nodes}
    return [node for name, node in nodes.items() if name not in ffn_names]


def _get_or_build_shared_core_moe_ffn_nodes(spec: MoeFactorySpec, state: FactoryState) -> list[Node]:
    """Build globally shared core MoE FFN nodes once."""

    shared_core_ffn = state.shared_nodes.get("shared_core_moe_ffn")
    if shared_core_ffn is not None:
        return shared_core_ffn
    shared_core_ffn = _build_moe_ffn_nodes(
        spec, prefix="shared_core_ffn_", num_layers=spec.num_shared_encoder_layers
    )
    state.shared_nodes["shared_core_moe_ffn"] = shared_core_ffn
    return shared_core_ffn


def _get_or_build_processing_block(
    spec: MoeFactorySpec,
    state: FactoryState,
    *,
    encoder_kind: str,
    section: str,
    processing_name: str,
    num_layers: int,
    shared_ffn_nodes: list[Node] | None = None,
) -> tuple[list[Node], list[Node]]:
    """Build or reuse one named MoE processing section."""

    body_key = f"moe_body:{encoder_kind}:{section}:{processing_name}"
    children_key = f"moe_children:{encoder_kind}:{section}:{processing_name}"
    body_nodes = state.shared_nodes.get(body_key)
    child_nodes = state.shared_nodes.get(children_key)
    if body_nodes is not None and child_nodes is not None:
        return body_nodes, child_nodes

    prefix = f"{processing_name}_{section}_processing_"
    child_nodes = shared_ffn_nodes
    if child_nodes is None:
        child_nodes = _build_moe_ffn_nodes(spec, prefix=f"{prefix}ffn_", num_layers=num_layers)

    body_nodes = _build_encoder_block(
        spec,
        encoder_kind=encoder_kind,
        prefix=f"{prefix}encoder_",
        num_layers=num_layers,
        ffn_nodes=list(child_nodes),
    )
    body_nodes = body_nodes + [
        LayerNormNode(name=f"{prefix}ln", normalized_shape=spec.base.d_model)
    ]
    state.shared_nodes[body_key] = body_nodes
    state.shared_nodes[children_key] = child_nodes
    return body_nodes, child_nodes


def build_moe_blocks(
    spec: MoeFactorySpec,
    state: FactoryState,
    *,
    encoder_kind: str,
    input_processing_name: str,
    core_processing_name: str,
    output_processing_name: str,
) -> tuple[list[Node], list[Node]]:
    """Build ordered encoder body nodes and MoE children for one pathway.

    The processing names determine cache keys and therefore sharing across networks.
    Core sections wrap the globally shared core MoE FFN pool.
    """

    input_body, input_children = _get_or_build_processing_block(
        spec,
        state,
        encoder_kind=encoder_kind,
        section="input",
        processing_name=input_processing_name,
        num_layers=spec.input_layers_for(input_processing_name),
    )
    core_body, core_children = _get_or_build_processing_block(
        spec,
        state,
        encoder_kind=encoder_kind,
        section="core",
        processing_name=core_processing_name,
        num_layers=spec.num_shared_encoder_layers,
        shared_ffn_nodes=list(_get_or_build_shared_core_moe_ffn_nodes(spec, state)),
    )
    output_body, output_children = _get_or_build_processing_block(
        spec,
        state,
        encoder_kind=encoder_kind,
        section="output",
        processing_name=output_processing_name,
        num_layers=spec.output_layers_for(output_processing_name),
    )

    body_nodes = list(input_body) + list(core_body) + list(output_body)
    child_nodes = list(input_children) + list(core_children) + list(output_children)
    return body_nodes, child_nodes


# ---------------------------------------------------------------------------
# Per-network builders
# ---------------------------------------------------------------------------


def build_moe_lm(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE language-model backbone and stash shared node groups."""

    factory_state = _state(state)
    shared_text = build_moe_text_inputs(spec, factory_state)
    body_nodes, child_nodes = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="causal",
        input_processing_name="text",
        core_processing_name="text",
        output_processing_name="text",
    )
    factory_state.shared_nodes["lm_body"] = body_nodes
    factory_state.shared_nodes["lm_children"] = child_nodes
    output_head_nodes: dict[str, Node] = {
        "lm_head": TiedTokenProjectionNode(
            name="lm_head",
            embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
            d_model=spec.base.d_model,
        ),
        "logits": OutputNode(name="logits"),
    }
    return build_lm_network(
        network_name="lm",
        input_nodes=shared_text,
        body_nodes=body_nodes,
        child_nodes=child_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_moe_image_classifier(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE image-classification network."""

    factory_state = _state(state)
    vision_nodes = build_moe_vision_inputs(spec)
    body_nodes, child_nodes = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="image",
    )
    output_head_nodes: dict[str, Node] = {
        "mean_pool": Node(name="mean_pool", func=mean_pool_tokens),
        "cls_head": FullyConnectedNode(
            name="cls_head",
            in_features=spec.base.d_model,
            out_features=spec.base.num_classes,
        ),
        "output": OutputNode(name="output"),
    }
    return build_image_classification_network(
        network_name="image_cls",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        child_nodes=child_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_moe_image_reconstruction(
    spec: MoeFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the MoE image-reconstruction autoencoder."""

    factory_state = _state(state)
    vision_nodes = build_moe_vision_inputs(spec)
    body_nodes, child_nodes = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="image",
    )
    patch_dim = spec.base.in_channels * spec.base.patch_size * spec.base.patch_size
    output_head_nodes: dict[str, Node] = {
        "decoder_head": FullyConnectedNode(
            name="decoder_head",
            in_features=spec.base.d_model,
            out_features=patch_dim,
        ),
        "reshape_to_image": ReshapePatchesToImageNode(
            name="reshape_to_image",
            in_channels=spec.base.in_channels,
            image_size=spec.base.image_size,
            patch_size=spec.base.patch_size,
        ),
        "reconstruction": OutputNode(name="reconstruction"),
        "image_pool": Node(name="image_pool", func=mean_pool_tokens),
        "image_proj": FullyConnectedNode(
            name="image_proj",
            in_features=spec.base.d_model,
            out_features=spec.base.d_model,
        ),
        "image_embedding": OutputNode(name="image_embedding"),
    }
    return build_image_reconstruction_network(
        network_name="image_recon",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        child_nodes=child_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_moe_rl_policy(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE RL policy with per-token-routed input/core/output blocks."""

    factory_state = _state(state)
    d_model = spec.base.d_model
    input_nodes: dict[str, Node] = {
        "states": InputNode(name="states", schema=[spec.base.rl_obs_dim]),
        "rl_pad_mask": InputNode(name="rl_pad_mask", schema=[1]),
        "rl_state_proj": FullyConnectedNode(
            name="rl_state_proj",
            in_features=spec.base.rl_obs_dim,
            out_features=d_model,
        ),
        "rl_unsqueeze": UnsqueezeSeqDimNode(name="rl_unsqueeze", d_model=d_model),
    }
    body_nodes, child_nodes = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="rl",
        core_processing_name="rl",
        output_processing_name="rl",
    )
    output_head_nodes: dict[str, Node] = {
        "rl_squeeze": SqueezeSeqDimNode(name="rl_squeeze", d_model=d_model),
        "policy_head": FullyConnectedNode(
            name="policy_head",
            in_features=d_model,
            out_features=spec.base.rl_num_actions,
        ),
        "log_softmax": LogSoftmaxNode(name="log_softmax", dim=1),
        "log_probs": OutputNode(name="log_probs"),
    }
    return build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        child_nodes=child_nodes,
        output_head_nodes=output_head_nodes,
        pad_mask_name="rl_pad_mask",
    )


def build_moe_image_text_contrastive(
    spec: MoeFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the MoE dual-encoder image/text contrastive network."""

    factory_state = _state(state)
    text_seq_len = spec.base.max_seq_len - 1
    text_nodes = build_text_input_group(
        vocab_size=spec.base.vocab_size,
        d_model=spec.base.d_model,
        max_seq_len=spec.base.max_seq_len,
        seq_len=text_seq_len,
    )
    text_nodes.pop("pad_mask")
    text_nodes.pop("causal_mask")
    text_nodes["text_pad_mask"] = InputNode(name="text_pad_mask", schema=[text_seq_len])
    text_nodes["text_causal_mask"] = InputNode(name="text_causal_mask", schema=[text_seq_len])

    vision_nodes = build_moe_vision_inputs(spec)
    vision_nodes.pop("pad_mask")
    vision_nodes["image_pad_mask"] = InputNode(
        name="image_pad_mask", schema=[_patch_count(spec.base)]
    )

    text_body, text_children = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="causal",
        input_processing_name="text",
        core_processing_name="text",
        output_processing_name="itc_text",
    )
    vision_body, vision_children = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="itc_vision",
    )
    output_head_nodes: dict[str, Node] = {
        "image_pool": Node(name="image_pool", func=mean_pool_tokens),
        "text_pool": Node(name="text_pool", func=mean_pool_tokens),
        "image_proj": FullyConnectedNode(
            name="image_proj", in_features=spec.base.d_model, out_features=spec.base.d_model
        ),
        "text_proj": FullyConnectedNode(
            name="text_proj", in_features=spec.base.d_model, out_features=spec.base.d_model
        ),
        "image_embedding": OutputNode(name="image_embedding"),
        "text_embedding": OutputNode(name="text_embedding"),
    }
    return build_image_text_contrastive_network(
        network_name="image_text_contrastive",
        text_input_nodes=text_nodes,
        text_body_nodes=text_body,
        vision_input_nodes=vision_nodes,
        vision_body_nodes=vision_body,
        child_nodes=list(text_children) + list(vision_children),
        output_head_nodes=output_head_nodes,
    )


def build_moe_multi_token_lm(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE multi-token-prediction LM, reusing the shared LM body."""

    factory_state = _state(state)
    shared_text = build_moe_text_inputs(spec, factory_state)
    body_nodes = factory_state.shared_nodes.get("lm_body")
    child_nodes = factory_state.shared_nodes.get("lm_children")
    if body_nodes is None or child_nodes is None:
        body_nodes, child_nodes = build_moe_blocks(
            spec,
            factory_state,
            encoder_kind="causal",
            input_processing_name="text",
            core_processing_name="text",
            output_processing_name="text",
        )
        factory_state.shared_nodes["lm_body"] = body_nodes
        factory_state.shared_nodes["lm_children"] = child_nodes

    output_head_nodes: dict[str, Node] = {}
    for offset_index, offset in enumerate(spec.base.mtp_head_offsets):
        head_name = f"mtp_head_{offset_index}"
        if int(offset) == 1:
            output_head_nodes[head_name] = TiedTokenProjectionNode(
                name=head_name,
                embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
                d_model=spec.base.d_model,
            )
        else:
            output_head_nodes[head_name] = MultiTokenPredictionHeadNode(
                name=head_name,
                embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
                d_model=spec.base.d_model,
                adapter_hidden_dim=spec.base.mtp_adapter_hidden_dim,
                adapter_type=spec.base.mtp_adapter_type,  # type: ignore[arg-type]
            )
        output_name = f"multi_token_logits_{offset_index}"
        output_head_nodes[output_name] = OutputNode(name=output_name)

    return build_multi_token_lm_network(
        network_name="multi_token_lm",
        input_nodes=shared_text,
        body_nodes=body_nodes,
        child_nodes=child_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_moe_networks(
    spec: MoeFactorySpec, state: FactoryState | None = None
) -> dict[str, Network]:
    """Build the full MoE network collection sharing one factory state.

    Networks share text inputs, the LM body, and the global core MoE FFN pool. The
    LM is built before the multi-token LM so the latter reuses the shared body.
    """

    factory_state = _state(state)
    return {
        "lm": build_moe_lm(spec, factory_state),
        "image_cls": build_moe_image_classifier(spec, factory_state),
        "image_recon": build_moe_image_reconstruction(spec, factory_state),
        "rl_policy": build_moe_rl_policy(spec, factory_state),
        "image_text_contrastive": build_moe_image_text_contrastive(spec, factory_state),
        "multi_token_lm": build_moe_multi_token_lm(spec, factory_state),
    }


__all__ = [
    "build_moe_blocks",
    "build_moe_image_classifier",
    "build_moe_image_reconstruction",
    "build_moe_image_text_contrastive",
    "build_moe_lm",
    "build_moe_multi_token_lm",
    "build_moe_networks",
    "build_moe_rl_policy",
    "build_moe_text_inputs",
    "build_moe_vision_inputs",
]
