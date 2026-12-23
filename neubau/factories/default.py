from __future__ import annotations

from neubau.builders import (
    build_causal_body,
    build_encoder_body,
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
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
from neubau.factories.specs import FactoryState, ModelFactorySpec
from neubau.network import Network
from neubau.node_types import Node


def _state(state: FactoryState | None, spec: ModelFactorySpec) -> FactoryState:
    """Return a usable factory state bound to `spec`."""

    factory_state = state if state is not None else FactoryState()
    factory_state.bind_spec(spec)
    return factory_state


def _shared_causal_body(spec: ModelFactorySpec, state: FactoryState) -> list[Node]:
    """Return cached shared causal-encoder body nodes, building them on first use."""

    cache_key = state.cache_key("causal_body")
    cached = state.shared_nodes.get(cache_key)
    if cached is not None:
        return cached
    body = build_causal_body(
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        num_encoder_layers=spec.num_encoder_layers,
        attention_dropout_p=spec.attention_dropout_p,
        ffn_dropout_p=spec.ffn_dropout_p,
        activation=spec.activation,
        prefix="text_",
        norm_first=spec.norm_first,
        residual_dropout_p=spec.residual_dropout_p,
        windowed_layers=spec.sliding_window_layers,
        **spec.layer_options(text=True),
    )
    state.shared_nodes[cache_key] = body
    return body


def _shared_vision_body(spec: ModelFactorySpec, state: FactoryState, *, processing_name: str) -> list[Node]:
    """Return cached non-causal encoder body nodes for a named vision pathway."""

    cache_key = state.cache_key("vision_body", processing_name)
    cached = state.shared_nodes.get(cache_key)
    if cached is not None:
        return cached
    body = build_encoder_body(
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        num_encoder_layers=spec.num_encoder_layers,
        attention_dropout_p=spec.attention_dropout_p,
        ffn_dropout_p=spec.ffn_dropout_p,
        activation=spec.activation,
        prefix=f"{processing_name}_",
        norm_first=spec.norm_first,
        residual_dropout_p=spec.residual_dropout_p,
        **spec.layer_options(text=False),
    )
    state.shared_nodes[cache_key] = body
    return body


def build_default_lm(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default language-model network."""

    factory_state = _state(state, spec)
    shared_text = get_or_build_text_inputs(spec, factory_state)
    body = _shared_causal_body(spec, factory_state)
    output_head_nodes = build_lm_head(spec, shared_text, factory_state)
    network = build_lm_network(
        network_name="lm",
        input_nodes=shared_text,
        body_nodes=body,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_multi_token_lm(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny multi-token LM network."""

    factory_state = _state(state, spec)
    shared_text = get_or_build_text_inputs(spec, factory_state)
    body = _shared_causal_body(spec, factory_state)
    output_head_nodes = build_mtp_heads(spec, shared_text)
    network = build_multi_token_lm_network(
        network_name="multi_token_lm",
        input_nodes=shared_text,
        body_nodes=body,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_image_classifier(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default image classifier."""

    factory_state = _state(state, spec)
    input_nodes = build_vision_inputs(spec)
    body_nodes = _shared_vision_body(spec, factory_state, processing_name="image_cls")
    output_head_nodes = build_image_classifier_head(spec)
    network = build_image_classification_network(
        network_name="image_cls",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_image_reconstruction(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default image-reconstruction autoencoder."""

    factory_state = _state(state, spec)
    input_nodes = build_vision_inputs(spec)
    body_nodes = _shared_vision_body(spec, factory_state, processing_name="image_recon")
    output_head_nodes = build_image_reconstruction_head(spec)
    network = build_image_reconstruction_network(
        network_name="image_recon",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_image_text_contrastive(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default dual-encoder image/text contrastive network.

    Its text encoder is the causal text body kept in the factory state, which the LM uses
    too; its text inputs (token embedding and positions) are always its own.
    """

    factory_state = _state(state, spec)
    text_nodes = build_contrastive_text_inputs(spec)
    vision_nodes = build_contrastive_vision_inputs(spec)

    text_body = _shared_causal_body(spec, factory_state)
    vision_body = _shared_vision_body(spec, factory_state, processing_name="itc_vision")
    output_head_nodes = build_contrastive_heads(spec)
    network = build_image_text_contrastive_network(
        network_name="image_text_contrastive",
        text_input_nodes=text_nodes,
        text_body_nodes=text_body,
        vision_input_nodes=vision_nodes,
        vision_body_nodes=vision_body,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_rl_policy(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny MLP RL policy network."""

    _ = state
    input_nodes, output_head_nodes = build_mlp_rl_groups(spec)
    network = build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=[],
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec)


def build_default_networks(spec: ModelFactorySpec, state: FactoryState | None = None) -> dict[str, Network]:
    """Build the full default network collection sharing one factory state.

    The LM and the multi-token LM share their text inputs and the causal text body. The
    image-text contrastive network shares the causal text body but has text inputs of its
    own (token embedding and positions). The LM is built before the multi-token LM so the
    latter reuses the shared body.
    """

    factory_state = _state(state, spec)
    return {
        "lm": build_default_lm(spec, factory_state),
        "image_cls": build_default_image_classifier(spec, factory_state),
        "image_recon": build_default_image_reconstruction(spec, factory_state),
        "rl_policy": build_default_rl_policy(spec, factory_state),
        "image_text_contrastive": build_default_image_text_contrastive(spec, factory_state),
        "multi_token_lm": build_default_multi_token_lm(spec, factory_state),
    }
