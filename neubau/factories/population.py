from __future__ import annotations

from neubau.builders import (
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_sparse_topk_causal_encoder_population_nodes,
    build_sparse_topk_encoder_population_nodes,
)
from neubau.factories.common import (
    set_spec_run_settings,
    build_contrastive_heads,
    build_contrastive_text_inputs,
    build_contrastive_vision_inputs,
    build_image_classifier_head,
    build_image_reconstruction_head,
    build_lm_head,
    build_mlp_rl_groups,
    build_mtp_heads,
    build_vision_inputs,
    get_or_build_text_inputs,
)
from neubau.factories.specs import (
    FactoryState,
    PopulationFactorySpec,
)
from neubau.network import Network
from neubau.node_types import LayerNormNode, Node


# ---------------------------------------------------------------------------
# Shared-block helpers
# ---------------------------------------------------------------------------


def _state(state: FactoryState | None, spec: PopulationFactorySpec) -> FactoryState:
    """Return a usable factory state bound to `spec`."""

    factory_state = state if state is not None else FactoryState()
    factory_state.bind_spec(spec)
    return factory_state


def build_population_text_inputs(spec: PopulationFactorySpec, state: FactoryState) -> dict[str, Node]:
    """Return cached shared text input nodes, building them on first use."""

    state.bind_spec(spec)
    return get_or_build_text_inputs(spec.base, state)


def build_population_vision_inputs(spec: PopulationFactorySpec) -> dict[str, Node]:
    """Build raw and encoded vision input nodes."""

    return build_vision_inputs(spec.base)


def get_or_build_population_body(
    spec: PopulationFactorySpec,
    state: FactoryState,
    *,
    encoder_kind: str,
    processing_name: str,
) -> tuple[list[Node], list[Node]]:
    """Build or reuse one fixed-template population body sharing an expert pool."""

    state.bind_spec(spec)
    body_key = state.cache_key("population_body", encoder_kind, processing_name)
    children_key = state.cache_key("population_children", encoder_kind, processing_name)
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
            activation=spec.effective_activation(),
            router_dtype=spec.router_dtype,
            use_noisy_gating=spec.use_noisy_gating,
            norm_first=spec.base.norm_first,
            residual_dropout_p=spec.residual_dropout_p,
            capacity_factor=spec.capacity_factor,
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
            activation=spec.effective_activation(),
            router_dtype=spec.router_dtype,
            use_noisy_gating=spec.use_noisy_gating,
            norm_first=spec.base.norm_first,
            residual_dropout_p=spec.residual_dropout_p,
        )
    else:
        raise ValueError(f"encoder_kind must be 'causal' or 'encoder', got {encoder_kind!r}")

    body_nodes = list(body_nodes) + [LayerNormNode(name=f"{prefix}ln", normalized_shape=spec.base.d_model)]
    state.shared_nodes[body_key] = body_nodes
    state.shared_nodes[children_key] = child_nodes
    return body_nodes, child_nodes


# ---------------------------------------------------------------------------
# Per-network builders
# ---------------------------------------------------------------------------


def build_population_lm(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the population-network language-model backbone."""

    factory_state = _state(state, spec)
    shared_text = build_population_text_inputs(spec, factory_state)
    body_nodes, child_nodes = get_or_build_population_body(
        spec, factory_state, encoder_kind="causal", processing_name="text"
    )
    factory_state.shared_nodes[factory_state.cache_key("lm_body")] = body_nodes
    factory_state.shared_nodes[factory_state.cache_key("lm_children")] = child_nodes
    output_head_nodes = build_lm_head(spec.base, shared_text, factory_state)
    network = build_lm_network(
        network_name="lm",
        input_nodes=shared_text,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_image_classifier(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the population-network image-classification network."""

    factory_state = _state(state, spec)
    vision_nodes = build_population_vision_inputs(spec)
    body_nodes, _ = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="image_cls"
    )
    output_head_nodes = build_image_classifier_head(spec.base)
    network = build_image_classification_network(
        network_name="image_cls",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_image_reconstruction(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the population-network image-reconstruction autoencoder."""

    factory_state = _state(state, spec)
    vision_nodes = build_population_vision_inputs(spec)
    body_nodes, _ = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="image_recon"
    )
    output_head_nodes = build_image_reconstruction_head(spec.base)
    network = build_image_reconstruction_network(
        network_name="image_recon",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_rl_policy(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the tiny MLP RL policy (unchanged from the default architecture)."""

    _ = state
    input_nodes, output_head_nodes = build_mlp_rl_groups(spec.base)
    network = build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=[],
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_image_text_contrastive(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the population-network dual-encoder contrastive network.

    Its text encoder is the causal population body kept in the factory state, which the LM
    uses too; its text inputs (token embedding and positions) are always its own.
    """

    factory_state = _state(state, spec)
    text_nodes = build_contrastive_text_inputs(spec.base)
    vision_nodes = build_contrastive_vision_inputs(spec.base)

    text_body, _ = get_or_build_population_body(spec, factory_state, encoder_kind="causal", processing_name="text")
    vision_body, _ = get_or_build_population_body(
        spec, factory_state, encoder_kind="encoder", processing_name="itc_vision"
    )
    output_head_nodes = build_contrastive_heads(spec.base)
    network = build_image_text_contrastive_network(
        network_name="image_text_contrastive",
        text_input_nodes=text_nodes,
        text_body_nodes=text_body,
        vision_input_nodes=vision_nodes,
        vision_body_nodes=vision_body,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_multi_token_lm(spec: PopulationFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the population-network multi-token-prediction LM, reusing the LM body."""

    factory_state = _state(state, spec)
    shared_text = build_population_text_inputs(spec, factory_state)
    body_key = factory_state.cache_key("lm_body")
    children_key = factory_state.cache_key("lm_children")
    body_nodes = factory_state.shared_nodes.get(body_key)
    child_nodes = factory_state.shared_nodes.get(children_key)
    if body_nodes is None or child_nodes is None:
        body_nodes, child_nodes = get_or_build_population_body(
            spec, factory_state, encoder_kind="causal", processing_name="text"
        )
        factory_state.shared_nodes[body_key] = body_nodes
        factory_state.shared_nodes[children_key] = child_nodes

    output_head_nodes = build_mtp_heads(spec.base, shared_text)

    network = build_multi_token_lm_network(
        network_name="multi_token_lm",
        input_nodes=shared_text,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_population_networks(spec: PopulationFactorySpec, state: FactoryState | None = None) -> dict[str, Network]:
    """Build the full population-network collection sharing one factory state.

    The LM and the multi-token LM share their text inputs and the LM body with its expert
    pool. The image-text contrastive network shares the LM body and expert pool but has
    text inputs of its own (token embedding and positions). The LM is built before the
    multi-token LM so the latter reuses the shared body.
    """

    factory_state = _state(state, spec)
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
