from __future__ import annotations

from typing import cast

from baukasten_core.builders import (
    build_causal_body,
    build_image_classification_network,
    build_lm_network,
    build_multi_token_lm_network,
    build_rl_policy_network,
    build_text_input_group,
    build_vision_input_group,
    mean_pool_tokens,
)
from baukasten_core.builders import build_shared_encoder_nodes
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
from baukasten_core.node_types.embeddings import EmbeddingNode


def _state(state: FactoryState | None) -> FactoryState:
    """Return a usable factory state."""

    return state if state is not None else FactoryState()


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


def build_default_lm(spec: ModelFactorySpec, state: FactoryState | None = None) -> Network:
    """Build a tiny default language-model network."""

    factory_state = _state(state)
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

    factory_state = _state(state)
    shared_text = _shared_text_inputs(spec, factory_state)
    body = _shared_causal_body(spec, factory_state)
    output_head_nodes: dict[str, Node] = {}
    for index in range(spec.mtp_num_predictions):
        head_name = f"mtp_head_{index}"
        if index == 0:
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
    input_nodes = build_vision_input_group(
        in_channels=spec.in_channels,
        image_size=spec.image_size,
        patch_size=spec.patch_size,
        d_model=spec.d_model,
    )
    body = build_shared_encoder_nodes(
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        d_ff=spec.d_ff,
        num_encoder_layers=spec.num_encoder_layers,
        prefix="image_",
    )
    body_nodes = list(body.values())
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
