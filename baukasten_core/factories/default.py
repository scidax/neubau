from __future__ import annotations

from typing import cast

from baukasten_core.builders import (
    build_causal_body,
    build_encoder_body,
    build_image_classification_network,
    build_image_reconstruction_network,
    build_image_text_contrastive_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_text_input_group,
    build_vision_input_group,
    mean_pool_tokens,
)
from baukasten_core.factories.specs import FactoryState, ModelFactorySpec
from baukasten_core.network import Network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    LogSoftmaxNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReLUNode,
    ReshapePatchesToImageNode,
    TiedTokenProjectionNode,
)
from baukasten_core.node_types.embeddings import EmbeddingNode


def _state(state: FactoryState | None, spec: ModelFactorySpec) -> FactoryState:
    """Return a usable factory state bound to `spec`."""

    factory_state = state if state is not None else FactoryState()
    factory_state.bind_spec(spec)
    return factory_state


def _shared_text_inputs(spec: ModelFactorySpec, state: FactoryState) -> dict[str, Node]:
    """Return cached shared text input nodes, building them on first use."""

    shared_text = state.shared_nodes.get("text_inputs")
    if shared_text is None:
        shared_text = build_text_input_group(
            vocab_size=spec.vocab_size,
            d_model=spec.d_model,
            max_seq_len=spec.max_seq_len,
        )
        state.shared_nodes["text_inputs"] = shared_text
    return shared_text


def _shared_causal_body(spec: ModelFactorySpec, state: FactoryState) -> list[Node]:
    """Return cached shared causal-encoder body nodes, building them on first use."""

    cached = state.shared_nodes.get("causal_body")
    if cached is not None:
        return cached
    body = build_causal_body(
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        num_encoder_layers=spec.num_encoder_layers,
        prefix="text_",
    )
    state.shared_nodes["causal_body"] = body
    return body


def _shared_vision_body(
    spec: ModelFactorySpec, state: FactoryState, *, processing_name: str
) -> list[Node]:
    """Return cached non-causal encoder body nodes for a named vision pathway."""

    cache_key = f"vision_body:{processing_name}"
    cached = state.shared_nodes.get(cache_key)
    if cached is not None:
        return cached
    body = build_encoder_body(
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        num_encoder_layers=spec.num_encoder_layers,
        prefix=f"{processing_name}_",
    )
    state.shared_nodes[cache_key] = body
    return body


def build_default_lm(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default language-model network."""

    factory_state = _state(state, spec)
    shared_text = _shared_text_inputs(spec, factory_state)
    body = _shared_causal_body(spec, factory_state)
    output_head_nodes: dict[str, Node] = {
        "lm_head": TiedTokenProjectionNode(
            name="lm_head",
            embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
            d_model=spec.d_model,
        ),
        "logits": OutputNode(name="logits"),
    }
    return build_lm_network(
        network_name="lm",
        input_nodes=shared_text,
        body_nodes=body,
        output_head_nodes=output_head_nodes,
    )


def build_default_multi_token_lm(
    spec: ModelFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build a tiny multi-token LM network."""

    factory_state = _state(state, spec)
    shared_text = _shared_text_inputs(spec, factory_state)
    body = _shared_causal_body(spec, factory_state)
    output_head_nodes: dict[str, Node] = {}
    for index, offset in enumerate(spec.mtp_head_offsets):
        head_name = f"mtp_head_{index}"
        if int(offset) == 1:
            output_head_nodes[head_name] = TiedTokenProjectionNode(
                name=head_name,
                embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
                d_model=spec.d_model,
            )
        else:
            output_head_nodes[head_name] = MultiTokenPredictionHeadNode(
                name=head_name,
                embedding_node=cast(EmbeddingNode, shared_text["text_embed"]),
                d_model=spec.d_model,
                adapter_hidden_dim=spec.mtp_adapter_hidden_dim,
                adapter_type=spec.mtp_adapter_type,  # type: ignore[arg-type]
                offset=int(offset),
            )
        output_head_nodes[f"multi_token_logits_{index}"] = OutputNode(
            name=f"multi_token_logits_{index}"
        )
    return build_multi_token_lm_network(
        network_name="multi_token_lm",
        input_nodes=shared_text,
        body_nodes=body,
        output_head_nodes=output_head_nodes,
    )


def build_default_image_classifier(
    spec: ModelFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build a tiny default image classifier."""

    factory_state = _state(state, spec)
    input_nodes = build_vision_input_group(
        in_channels=spec.in_channels,
        image_size=spec.image_size,
        patch_size=spec.patch_size,
        d_model=spec.d_model,
    )
    body_nodes = _shared_vision_body(spec, factory_state, processing_name="image_cls")
    output_head_nodes: dict[str, Node] = {
        "mean_pool": Node(name="mean_pool", func=mean_pool_tokens),
        "cls_head": FullyConnectedNode(
            name="cls_head", in_features=spec.d_model, out_features=spec.num_classes
        ),
        "output": OutputNode(name="output"),
    }
    return build_image_classification_network(
        network_name="image_cls",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_default_image_reconstruction(
    spec: ModelFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build a tiny default image-reconstruction autoencoder."""

    factory_state = _state(state, spec)
    input_nodes = build_vision_input_group(
        in_channels=spec.in_channels,
        image_size=spec.image_size,
        patch_size=spec.patch_size,
        d_model=spec.d_model,
    )
    body_nodes = _shared_vision_body(spec, factory_state, processing_name="image_recon")
    patch_dim = spec.in_channels * spec.patch_size * spec.patch_size
    output_head_nodes: dict[str, Node] = {
        "decoder_head": FullyConnectedNode(
            name="decoder_head", in_features=spec.d_model, out_features=patch_dim
        ),
        "reshape_to_image": ReshapePatchesToImageNode(
            name="reshape_to_image",
            in_channels=spec.in_channels,
            image_size=spec.image_size,
            patch_size=spec.patch_size,
        ),
        "reconstruction": OutputNode(name="reconstruction"),
        "image_pool": Node(name="image_pool", func=mean_pool_tokens),
        "image_proj": FullyConnectedNode(
            name="image_proj", in_features=spec.d_model, out_features=spec.d_model
        ),
        "image_embedding": OutputNode(name="image_embedding"),
    }
    return build_image_reconstruction_network(
        network_name="image_recon",
        input_nodes=input_nodes,
        body_nodes=body_nodes,
        output_head_nodes=output_head_nodes,
    )


def build_default_image_text_contrastive(
    spec: ModelFactorySpec, state: FactoryState | None = None
) -> Network:
    """Build a tiny default dual-encoder image/text contrastive network."""

    factory_state = _state(state, spec)
    text_seq_len = spec.max_seq_len - 1
    text_nodes = build_text_input_group(
        vocab_size=spec.vocab_size,
        d_model=spec.d_model,
        max_seq_len=spec.max_seq_len,
        seq_len=text_seq_len,
    )
    text_nodes.pop("pad_mask")
    text_nodes.pop("causal_mask")
    text_nodes["text_pad_mask"] = InputNode(name="text_pad_mask", schema=[text_seq_len])
    text_nodes["text_causal_mask"] = InputNode(
        name="text_causal_mask", schema=[text_seq_len, text_seq_len], unbatched=True
    )

    vision_nodes = build_vision_input_group(
        in_channels=spec.in_channels,
        image_size=spec.image_size,
        patch_size=spec.patch_size,
        d_model=spec.d_model,
    )
    vision_nodes.pop("pad_mask")
    image_height, image_width = spec.image_size
    patch_count = (image_height // spec.patch_size) * (image_width // spec.patch_size)
    vision_nodes["image_pad_mask"] = InputNode(name="image_pad_mask", schema=[patch_count])

    text_body = _shared_causal_body(spec, factory_state)
    vision_body = _shared_vision_body(spec, factory_state, processing_name="itc_vision")
    output_head_nodes: dict[str, Node] = {
        "image_pool": Node(name="image_pool", func=mean_pool_tokens),
        "text_pool": Node(name="text_pool", func=mean_pool_tokens),
        "image_proj": FullyConnectedNode(
            name="image_proj", in_features=spec.d_model, out_features=spec.d_model
        ),
        "text_proj": FullyConnectedNode(
            name="text_proj", in_features=spec.d_model, out_features=spec.d_model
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
        output_head_nodes=output_head_nodes,
    )


def build_default_rl_policy(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny MLP RL policy network."""

    _ = state
    input_nodes: dict[str, Node] = {
        "states": InputNode(name="states", schema=[spec.rl_obs_dim]),
        "fc1": FullyConnectedNode(name="fc1", in_features=spec.rl_obs_dim, out_features=spec.d_model),
        "relu": ReLUNode(name="relu"),
    }
    output_head_nodes: dict[str, Node] = {
        "fc2": FullyConnectedNode(name="fc2", in_features=spec.d_model, out_features=spec.rl_num_actions),
        "log_softmax": LogSoftmaxNode(name="log_softmax", dim=1),
        "log_probs": OutputNode(name="log_probs"),
    }
    return build_rl_policy_network(
        network_name="rl_policy",
        input_nodes=input_nodes,
        body_nodes=[],
        output_head_nodes=output_head_nodes,
    )


def build_default_networks(
    spec: ModelFactorySpec, state: FactoryState | None = None
) -> dict[str, Network]:
    """Build the full default network collection sharing one factory state.

    Networks share text inputs and the causal text body. The LM is built before
    the multi-token LM so the latter reuses the shared body.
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
