from __future__ import annotations

from neubau.builders import (
    build_causal_encoder_nodes,
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_norm_node,
    build_rl_policy_network,
    build_shared_encoder_nodes,
    build_sparse_top2_moe_ffn_nodes,
)
from neubau.factories.common import (
    set_spec_run_settings,
    build_contrastive_heads,
    build_contrastive_text_inputs,
    build_contrastive_vision_inputs,
    build_image_classifier_head,
    build_image_reconstruction_head,
    build_lm_head,
    build_mtp_heads,
    build_vision_inputs,
    get_or_build_text_inputs,
)
from neubau.factories.specs import FactoryState, MoeFactorySpec
from neubau.network import Network
from neubau.node_types.layer_modules import LayerOptions
from neubau.node_types import (
    FullyConnectedNode,
    InputNode,
    LogSoftmaxNode,
    Node,
    OutputNode,
    SqueezeSeqDimNode,
    UnsqueezeSeqDimNode,
)


# ---------------------------------------------------------------------------
# Shared-block helpers
# ---------------------------------------------------------------------------


def _state(state: FactoryState | None, spec: MoeFactorySpec) -> FactoryState:
    """Return a usable factory state bound to `spec`."""

    factory_state = state if state is not None else FactoryState()
    factory_state.bind_spec(spec)
    return factory_state


def build_moe_text_inputs(spec: MoeFactorySpec, state: FactoryState) -> dict[str, Node]:
    """Return cached shared text input nodes, building them on first use."""

    state.bind_spec(spec)
    return get_or_build_text_inputs(spec.base, state)


def build_moe_vision_inputs(spec: MoeFactorySpec) -> dict[str, Node]:
    """Build raw and encoded vision input nodes."""

    return build_vision_inputs(spec.base)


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
        activation=spec.effective_activation(),
        router_dtype=spec.router_dtype,
        use_noisy_gating=spec.use_noisy_gating,
        input_jitter_eps=spec.input_jitter_eps,
        gated_ffn=spec.base.gated_ffn,
        ffn_bias=spec.base.ffn_bias,
    )


def _layer_options(spec: MoeFactorySpec, *, text: bool) -> LayerOptions:
    """Return the layer options of the encoder layers, whose experts, not the layers, take ``gated_ffn`` and ``ffn_bias``."""

    return {**spec.base.layer_options(text=text), "gated_ffn": False, "ffn_bias": True}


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
            activation=spec.effective_activation(),
            prefix=prefix,
            ffn_nodes=ffn_nodes,
            include_trailing_layer_norm=False,
            norm_first=spec.base.norm_first,
            residual_dropout_p=spec.residual_dropout_p,
            **_layer_options(spec, text=True),
        )
    elif encoder_kind == "encoder":
        nodes = build_shared_encoder_nodes(
            d_model=spec.base.d_model,
            num_heads=spec.base.num_heads,
            d_ff=spec.base.d_ff,
            num_encoder_layers=num_layers,
            attention_dropout_p=spec.attention_dropout_p,
            ffn_dropout_p=spec.ffn_dropout_p,
            activation=spec.effective_activation(),
            prefix=prefix,
            ffn_nodes=ffn_nodes,
            include_trailing_layer_norm=False,
            norm_first=spec.base.norm_first,
            residual_dropout_p=spec.residual_dropout_p,
            **_layer_options(spec, text=False),
        )
    else:
        raise ValueError(f"encoder_kind must be 'causal' or 'encoder', got {encoder_kind!r}")
    ffn_names = {ffn.name for ffn in ffn_nodes}
    return [node for name, node in nodes.items() if name not in ffn_names]


def _get_or_build_shared_core_moe_ffn_nodes(spec: MoeFactorySpec, state: FactoryState) -> list[Node]:
    """Build globally shared core MoE FFN nodes once."""

    cache_key = state.cache_key("shared_core_moe_ffn")
    shared_core_ffn = state.shared_nodes.get(cache_key)
    if shared_core_ffn is not None:
        return shared_core_ffn
    shared_core_ffn = _build_moe_ffn_nodes(spec, prefix="shared_core_ffn_", num_layers=spec.num_shared_encoder_layers)
    state.shared_nodes[cache_key] = shared_core_ffn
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

    body_key = state.cache_key("moe_body", encoder_kind, section, processing_name)
    children_key = state.cache_key("moe_children", encoder_kind, section, processing_name)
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
        build_norm_node(f"{prefix}ln", d_model=spec.base.d_model, norm=spec.base.norm, norm_eps=spec.base.norm_eps)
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

    state.bind_spec(spec)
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

    factory_state = _state(state, spec)
    shared_text = build_moe_text_inputs(spec, factory_state)
    body_nodes, child_nodes = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="causal",
        input_processing_name="text",
        core_processing_name="text",
        output_processing_name="text",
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


def build_moe_image_classifier(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE image-classification network."""

    factory_state = _state(state, spec)
    vision_nodes = build_moe_vision_inputs(spec)
    body_nodes, _ = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="image",
    )
    output_head_nodes = build_image_classifier_head(spec.base)
    network = build_image_classification_network(
        network_name="image_cls",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_moe_image_reconstruction(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE image-reconstruction autoencoder."""

    factory_state = _state(state, spec)
    vision_nodes = build_moe_vision_inputs(spec)
    body_nodes, _ = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="image",
    )
    output_head_nodes = build_image_reconstruction_head(spec.base)
    network = build_image_reconstruction_network(
        network_name="image_recon",
        input_nodes=vision_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_moe_rl_policy(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE RL policy with per-token-routed input/core/output blocks."""

    factory_state = _state(state, spec)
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
    body_nodes, _ = build_moe_blocks(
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
    network = build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
        pad_mask_name="rl_pad_mask",
    )
    return set_spec_run_settings(network, spec.base, dispatch=spec.dispatch)


def build_moe_image_text_contrastive(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE dual-encoder image/text contrastive network.

    Its text encoder uses the text input and core sections kept in the factory state, which
    the LM uses too, and an output section of its own; its text inputs (token embedding and
    positions) are always its own.
    """

    factory_state = _state(state, spec)
    text_nodes = build_contrastive_text_inputs(spec.base)
    vision_nodes = build_contrastive_vision_inputs(spec.base)

    text_body, _ = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="causal",
        input_processing_name="text",
        core_processing_name="text",
        output_processing_name="itc_text",
    )
    vision_body, _ = build_moe_blocks(
        spec,
        factory_state,
        encoder_kind="encoder",
        input_processing_name="image",
        core_processing_name="image",
        output_processing_name="itc_vision",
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


def build_moe_multi_token_lm(spec: MoeFactorySpec, state: FactoryState | None = None) -> Network:
    """Build the MoE multi-token-prediction LM, reusing the shared LM body."""

    factory_state = _state(state, spec)
    shared_text = build_moe_text_inputs(spec, factory_state)
    body_key = factory_state.cache_key("lm_body")
    children_key = factory_state.cache_key("lm_children")
    body_nodes = factory_state.shared_nodes.get(body_key)
    child_nodes = factory_state.shared_nodes.get(children_key)
    if body_nodes is None or child_nodes is None:
        body_nodes, child_nodes = build_moe_blocks(
            spec,
            factory_state,
            encoder_kind="causal",
            input_processing_name="text",
            core_processing_name="text",
            output_processing_name="text",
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


def build_moe_networks(spec: MoeFactorySpec, state: FactoryState | None = None) -> dict[str, Network]:
    """Build the full MoE network collection sharing one factory state.

    All networks share the global core MoE FFN pool. The LM and the multi-token LM share
    their text inputs and the LM body. The image-text contrastive network shares the input
    and core sections of the LM body, but has its own output section and text inputs
    (token embedding and positions). The LM is built before the multi-token LM so the
    latter reuses the shared body.
    """

    factory_state = _state(state, spec)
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
