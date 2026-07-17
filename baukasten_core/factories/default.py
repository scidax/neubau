from __future__ import annotations

from baukasten_core.builders import (
    build_causal_encoder_nodes,
    build_image_classification_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_shared_encoder_nodes,
    build_text_input_nodes,
    build_vision_input_nodes,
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
    TiedTokenProjectionNode,
)


def _state(state: FactoryState | None) -> FactoryState:
    """Return a usable factory state."""

    return state if state is not None else FactoryState()


def _text_inputs(spec: ModelFactorySpec) -> dict[str, Node]:
    nodes: dict[str, Node] = {
        "input_ids": InputNode(name="input_ids", schema=[spec.max_seq_len]),
        "pad_mask": InputNode(name="pad_mask", schema=[spec.max_seq_len]),
        "causal_mask": InputNode(name="causal_mask", schema=[spec.max_seq_len]),
    }
    nodes.update(
        build_text_input_nodes(
            vocab_size=spec.vocab_size,
            d_model=spec.d_model,
            max_seq_len=spec.max_seq_len,
            prefix="text_",
        )
    )
    return nodes


def _causal_body(spec: ModelFactorySpec, state: FactoryState) -> list[Node]:
    cached = state.shared_nodes.get("causal_body")
    if cached is not None:
        return cached
    body = list(
        build_causal_encoder_nodes(
            d_model=spec.d_model,
            num_heads=spec.num_heads,
            d_ff=spec.d_ff,
            num_encoder_layers=spec.num_encoder_layers,
            prefix="text_",
        ).values()
    )
    state.shared_nodes["causal_body"] = body
    return body


def build_default_lm(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default language-model network."""

    factory_state = _state(state)
    shared_text = factory_state.shared_nodes.get("text_inputs")
    if shared_text is None:
        shared_text = _text_inputs(spec)
        factory_state.shared_nodes["text_inputs"] = shared_text
    body = _causal_body(spec, factory_state)
    output_head_nodes: dict[str, Node] = {
        "lm_head": TiedTokenProjectionNode(
            name="lm_head",
            embedding_node=shared_text["text_embed"],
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

    factory_state = _state(state)
    shared_text = factory_state.shared_nodes.get("text_inputs")
    if shared_text is None:
        shared_text = _text_inputs(spec)
        factory_state.shared_nodes["text_inputs"] = shared_text
    body = _causal_body(spec, factory_state)
    output_head_nodes: dict[str, Node] = {}
    for index in range(spec.mtp_num_predictions):
        head_name = f"mtp_head_{index}"
        if index == 0:
            output_head_nodes[head_name] = TiedTokenProjectionNode(
                name=head_name,
                embedding_node=shared_text["text_embed"],
                d_model=spec.d_model,
            )
        else:
            output_head_nodes[head_name] = MultiTokenPredictionHeadNode(
                name=head_name,
                embedding_node=shared_text["text_embed"],
                d_model=spec.d_model,
                adapter_hidden_dim=spec.mtp_adapter_hidden_dim,
                adapter_type=spec.mtp_adapter_type,  # type: ignore[arg-type]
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

    _ = state
    image_height, image_width = spec.image_size
    patch_count = (image_height // spec.patch_size) * (image_width // spec.patch_size)
    input_nodes: dict[str, Node] = {
        "image": InputNode(name="image", schema=[spec.in_channels, image_height, image_width]),
        "pad_mask": InputNode(name="pad_mask", schema=[patch_count]),
    }
    input_nodes.update(
        build_vision_input_nodes(
            in_channels=spec.in_channels,
            image_size=spec.image_size,
            patch_size=spec.patch_size,
            d_model=spec.d_model,
        )
    )
    body = list(
        build_shared_encoder_nodes(
            d_model=spec.d_model,
            num_heads=spec.num_heads,
            d_ff=spec.d_ff,
            num_encoder_layers=spec.num_encoder_layers,
            prefix="image_",
        ).values()
    )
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
        body_nodes=body,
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
