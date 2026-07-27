from __future__ import annotations

from typing import cast

from baukasten_core.builders import (
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_sparse_topk_causal_encoder_population_nodes,
    build_sparse_topk_encoder_population_nodes,
    build_text_input_group,
    build_vision_input_group,
    mean_pool_tokens,
)
from baukasten_core.factories.specs import (
    FactoryState,
    ModelFactorySpec,
    PopulationFactorySpec,
)
from baukasten_core.network import Network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    LayerNormNode,
    LogSoftmaxNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReLUNode,
    ReshapePatchesToImageNode,
    TiedTokenProjectionNode,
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


def build_population_text_inputs(
    spec: PopulationFactorySpec, state: FactoryState
) -> dict[str, Node]:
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


def build_population_vision_inputs(spec: PopulationFactorySpec) -> dict[str, Node]:
    """Build raw and encoded vision input nodes."""

    return build_vision_input_group(
        in_channels=spec.base.in_channels,
        image_size=spec.base.image_size,
        patch_size=spec.base.patch_size,
        d_model=spec.base.d_model,
    )


def get_or_build_population_body(
    spec: PopulationFactorySpec,
    state: FactoryState,
    *,
    encoder_kind: str,
    processing_name: str,
) -> tuple[list[Node], list[Node]]:
    """Build or reuse one fixed-template population body sharing an expert pool."""

    body_key = f"population_body:{encoder_kind}:{processing_name}"
    children_key = f"population_children:{encoder_kind}:{processing_name}"
    cached_body = state.shared_nodes.get(body_key)
    cached_children = state.shared_nodes.get(children_key)
    if cached_body is not None and cached_children is not None:
        return cached_body, cached_children

    prefix = f"{processing_name}_{encoder_kind}_population_"
    if encoder_kind == "causal":
        body_nodes, child_nodes = build_sparse_topk_causal_encoder_population_nodes(
            prefix=prefix,
            num_layers=spec.base.num_encoder_layers,
            d_model=spec.base.d_model,
            num_heads=spec.base.num_heads,
            d_ff=spec.base.d_ff,
            num_experts=spec.num_experts,
            top_k=spec.effective_top_k(),
            attention_dropout_p=spec.attention_dropout_p,
            ffn_dropout_p=spec.ffn_dropout_p,
            activation=spec.activation,
            router_dtype=spec.router_dtype,
            use_noisy_gating=spec.use_noisy_gating,
        )
    elif encoder_kind == "encoder":
        body_nodes, child_nodes = build_sparse_topk_encoder_population_nodes(
            prefix=prefix,
            num_layers=spec.base.num_encoder_layers,
            d_model=spec.base.d_model,
            num_heads=spec.base.num_heads,
            d_ff=spec.base.d_ff,
            num_experts=spec.num_experts,
            top_k=spec.effective_top_k(),
            attention_dropout_p=spec.attention_dropout_p,
            ffn_dropout_p=spec.ffn_dropout_p,
            activation=spec.activation,
            router_dtype=spec.router_dtype,
            use_noisy_gating=spec.use_noisy_gating,
        )
    else:
        raise ValueError(f"encoder_kind must be 'causal' or 'encoder', got {encoder_kind!r}")

    body_nodes = list(body_nodes) + [
        LayerNormNode(name=f"{prefix}ln", normalized_shape=spec.base.d_model)
    ]
    state.shared_nodes[body_key] = body_nodes
    state.shared_nodes[children_key] = child_nodes
    return body_nodes, child_nodes


# ---------------------------------------------------------------------------
# Per-network builders
# ---------------------------------------------------------------------------


def build_population_lm(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the population-network language-model backbone."""

    factory_state = _state(state)
    shared_text = build_population_text_inputs(spec, factory_state)
    body_nodes, child_nodes = get_or_build_population_body(
        spec, factory_state, encoder_kind="causal", processing_name="text"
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


def build_population_image_classifier(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the population-network image-classification network."""

    factory_state = _state(state)
    vision_nodes = build_population_vision_inputs(spec)
    body_nodes, child_nodes = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="image_cls"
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


def build_population_image_reconstruction(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the population-network image-reconstruction autoencoder."""

    factory_state = _state(state)
    vision_nodes = build_population_vision_inputs(spec)
    body_nodes, child_nodes = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="image_recon"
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


def build_population_rl_policy(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the tiny MLP RL policy (unchanged from the default architecture)."""

    _ = state
    input_nodes: dict[str, Node] = {
        "states": InputNode(name="states", schema=[spec.base.rl_obs_dim]),
        "fc1": FullyConnectedNode(
            name="fc1",
            in_features=spec.base.rl_obs_dim,
            out_features=spec.base.d_model,
        ),
        "relu": ReLUNode(name="relu"),
    }
    output_head_nodes: dict[str, Node] = {
        "fc2": FullyConnectedNode(
            name="fc2",
            in_features=spec.base.d_model,
            out_features=spec.base.rl_num_actions,
        ),
        "log_softmax": LogSoftmaxNode(name="log_softmax", dim=1),
        "log_probs": OutputNode(name="log_probs"),
    }
    return build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=[],
        output_head_nodes=output_head_nodes,
    )


def build_population_image_text_contrastive(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the population-network dual-encoder contrastive network."""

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

    vision_nodes = build_population_vision_inputs(spec)
    vision_nodes.pop("pad_mask")
    vision_nodes["image_pad_mask"] = InputNode(
        name="image_pad_mask", schema=[_patch_count(spec.base)]
    )

    text_body, text_children = get_or_build_population_body(
        spec, factory_state, encoder_kind="causal", processing_name="text"
    )
    vision_body, vision_children = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="itc_vision"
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


def build_population_multi_token_lm(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build the population-network multi-token-prediction LM, reusing the LM body."""

    factory_state = _state(state)
    shared_text = build_population_text_inputs(spec, factory_state)
    body_nodes = factory_state.shared_nodes.get("lm_body")
    child_nodes = factory_state.shared_nodes.get("lm_children")
    if body_nodes is None or child_nodes is None:
        body_nodes, child_nodes = get_or_build_population_body(
            spec, factory_state, encoder_kind="causal", processing_name="text"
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


def build_population_networks(
    spec: PopulationFactorySpec, state: FactoryState | None = None
) -> dict[str, Network]:
    """Build the full population-network collection sharing one factory state.

    Networks share text inputs and the LM body/expert pool. The LM is built before
    the multi-token LM so the latter reuses the shared body.
    """

    factory_state = _state(state)
    return {
        "lm": build_population_lm(spec, factory_state),
        "image_cls": build_population_image_classifier(spec, factory_state),
        "image_recon": build_population_image_reconstruction(spec, factory_state),
        "rl_policy": build_population_rl_policy(spec, factory_state),
        "image_text_contrastive": build_population_image_text_contrastive(spec, factory_state),
        "multi_token_lm": build_population_multi_token_lm(spec, factory_state),
    }


__all__ = [
    "build_population_image_classifier",
    "build_population_image_reconstruction",
    "build_population_image_text_contrastive",
    "build_population_lm",
    "build_population_multi_token_lm",
    "build_population_networks",
    "build_population_rl_policy",
    "build_population_text_inputs",
    "build_population_vision_inputs",
    "get_or_build_population_body",
]
