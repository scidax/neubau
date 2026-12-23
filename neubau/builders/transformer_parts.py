from __future__ import annotations

from collections.abc import Collection
from typing import Unpack

from neubau.node_types.layer_modules import DEFAULT_NORM_EPS, LayerOptions, NormKind, validate_norm
from neubau.node_types.moe import DispatchName, RouterDType
from neubau.node_types.transformer_blocks import PaddingSide, RightPaddingCheck
from neubau.node_types import (
    CausalEncoderLayer,
    DecoderLayer,
    EncoderLayer,
    FFNExpertNode,
    LayerNormNode,
    Node,
    PositionalEncodingNode,
    RMSNormNode,
    SoftmaxGatingNode,
    SparseTopKMoELayerNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
)
from neubau.utils import ActivationName, validate_activation_name


def build_norm_node(
    name: str, *, d_model: int, norm: NormKind = "layer", norm_eps: float = DEFAULT_NORM_EPS
) -> LayerNormNode | RMSNormNode:
    """Create the norm node of kind ``norm``: a :class:`LayerNormNode` or, for ``"rms"``, an :class:`RMSNormNode`.

    The builders use it for the trailing norm of a stack, with the ``norm`` and ``norm_eps``
    of the stack's layers.
    """

    if validate_norm(norm) == "rms":
        return RMSNormNode(name=name, normalized_shape=int(d_model), eps=norm_eps)
    return LayerNormNode(name=name, normalized_shape=int(d_model), eps=norm_eps)


def build_shared_encoder_nodes(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: ActivationName = "gelu",
    prefix: str = "",
    ffn_nodes: list[Node] | None = None,
    include_trailing_layer_norm: bool = True,
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    activation_checkpointing: bool = False,
    **layer_options: Unpack[LayerOptions],
) -> dict[str, Node]:
    """Create a non-causal Transformer encoder stack and optional trailing norm.

    ``norm_first``, ``residual_dropout_p``, ``activation_checkpointing`` and the layer options
    of open models (see :class:`~neubau.node_types.layer_modules.LayerOptions`) are passed to
    every :class:`EncoderLayer`. A pre-norm stack needs the trailing norm unless the caller
    appends its own; it is an RMS norm for ``norm="rms"``, with the layers' ``norm_eps``.
    """

    # Validate inputs
    if num_encoder_layers <= 0:
        raise ValueError(f"num_encoder_layers must be > 0, got {num_encoder_layers}")
    validate_activation_name(activation)
    if ffn_nodes is not None and len(ffn_nodes) != int(num_encoder_layers):
        raise ValueError(
            "ffn_nodes must contain exactly one node per encoder layer; "
            f"expected {int(num_encoder_layers)}, got {len(ffn_nodes)}"
        )

    # Core computation
    nodes: dict[str, Node] = {}
    if ffn_nodes is not None:
        for ffn_node in ffn_nodes:
            ffn_d_model = getattr(ffn_node, "d_model", None)
            if ffn_d_model is not None and int(ffn_d_model) != int(d_model):
                raise ValueError(f"ffn node {ffn_node.name!r} d_model {ffn_d_model} does not match {int(d_model)}")
            nodes[ffn_node.name] = ffn_node

    for layer_index in range(int(num_encoder_layers)):
        layer_name = f"{prefix}encoder_{layer_index}"
        nodes[layer_name] = EncoderLayer(
            name=layer_name,
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(attention_dropout_p),
            ffn_dropout_p=float(ffn_dropout_p),
            activation=activation,
            ffn_node=None if ffn_nodes is None else ffn_nodes[layer_index],
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            activation_checkpointing=activation_checkpointing,
            **layer_options,
        )

    # Assemble outputs
    if include_trailing_layer_norm:
        norm_name = f"{prefix}encoder_ln"
        nodes[norm_name] = build_norm_node(
            norm_name,
            d_model=int(d_model),
            norm=layer_options.get("norm", "layer"),
            norm_eps=layer_options.get("norm_eps", DEFAULT_NORM_EPS),
        )
    return nodes


def build_causal_encoder_nodes(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: ActivationName = "gelu",
    prefix: str = "",
    ffn_nodes: list[Node] | None = None,
    include_trailing_layer_norm: bool = True,
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    padding_side: PaddingSide = "any",
    right_padding_check: RightPaddingCheck = "first",
    activation_checkpointing: bool = False,
    windowed_layers: Collection[int] | None = None,
    **layer_options: Unpack[LayerOptions],
) -> dict[str, Node]:
    """Create a causal Transformer encoder stack and optional trailing norm.

    ``norm_first``, ``residual_dropout_p``, ``padding_side``, ``right_padding_check``,
    ``activation_checkpointing`` and the layer options of open models (see
    :class:`~neubau.node_types.layer_modules.LayerOptions`) are passed to every
    :class:`CausalEncoderLayer`, except that with ``windowed_layers`` only the layers of those
    indices take ``sliding_window``, as in Qwen2's and Qwen3's configurations with
    ``max_window_layers``. A pre-norm stack needs the trailing norm unless the caller appends
    its own; it is an RMS norm for ``norm="rms"``, with the layers' ``norm_eps``.
    """

    # Validate inputs
    if num_encoder_layers <= 0:
        raise ValueError(f"num_encoder_layers must be > 0, got {num_encoder_layers}")
    windowed = _windowed_layers(windowed_layers, int(num_encoder_layers), layer_options.get("sliding_window"))
    validate_activation_name(activation)
    if ffn_nodes is not None and len(ffn_nodes) != int(num_encoder_layers):
        raise ValueError(
            "ffn_nodes must contain exactly one node per encoder layer; "
            f"expected {int(num_encoder_layers)}, got {len(ffn_nodes)}"
        )

    # Core computation
    nodes: dict[str, Node] = {}
    if ffn_nodes is not None:
        for ffn_node in ffn_nodes:
            ffn_d_model = getattr(ffn_node, "d_model", None)
            if ffn_d_model is not None and int(ffn_d_model) != int(d_model):
                raise ValueError(f"ffn node {ffn_node.name!r} d_model {ffn_d_model} does not match {int(d_model)}")
            nodes[ffn_node.name] = ffn_node

    for layer_index in range(int(num_encoder_layers)):
        layer_name = f"{prefix}encoder_{layer_index}"
        options: LayerOptions = layer_options if layer_index in windowed else {**layer_options, "sliding_window": None}
        nodes[layer_name] = CausalEncoderLayer(
            name=layer_name,
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(attention_dropout_p),
            ffn_dropout_p=float(ffn_dropout_p),
            activation=activation,
            ffn_node=None if ffn_nodes is None else ffn_nodes[layer_index],
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            padding_side=padding_side,
            right_padding_check=right_padding_check,
            activation_checkpointing=activation_checkpointing,
            **options,
        )

    # Assemble outputs
    if include_trailing_layer_norm:
        norm_name = f"{prefix}encoder_ln"
        nodes[norm_name] = build_norm_node(
            norm_name,
            d_model=int(d_model),
            norm=layer_options.get("norm", "layer"),
            norm_eps=layer_options.get("norm_eps", DEFAULT_NORM_EPS),
        )
    return nodes


def _windowed_layers(
    windowed_layers: Collection[int] | None, num_layers: int, sliding_window: int | None
) -> frozenset[int]:
    """Return the indices of the layers that take ``sliding_window``: those of ``windowed_layers``, or all."""

    if windowed_layers is None:
        return frozenset(range(num_layers))
    if sliding_window is None:
        raise ValueError("windowed_layers needs a sliding_window in the layer options")
    indices = list(windowed_layers)
    if any(isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < num_layers for index in indices):
        raise ValueError(f"windowed_layers must hold layer indices in [0, {num_layers}); got {indices!r}")
    return frozenset(indices)


def build_sparse_top2_moe_ffn_node(
    *,
    name: str,
    d_model: int,
    d_ff: int,
    num_experts: int,
    top_k: int = 2,
    capacity_factor: float = 1.25,
    ffn_dropout_p: float = 0.0,
    activation: ActivationName = "gelu",
    router_dtype: RouterDType | None = "fp32",
    use_noisy_gating: bool = False,
    input_jitter_eps: float | None = None,
    dispatch: DispatchName = "grouped",
    gated_ffn: bool = False,
    ffn_bias: bool = True,
) -> SparseTopKMoELayerNode:
    """Create a node-centric sparse top-k MoE FFN layer.

    The returned `SparseTopKMoELayerNode` coordinates one child
    `SoftmaxGatingNode` and `num_experts` child `FFNExpertNode` instances. The
    children remain accessible via `node.gating_node` and `node.expert_nodes`.
    `dispatch` selects how tokens reach the experts; see `SparseTopKMoELayerNode`.
    `gated_ffn` and `ffn_bias` go to every expert, so that `gated_ffn=True` with
    `activation="silu"` makes SwiGLU experts.
    """

    validate_activation_name(activation)
    if router_dtype not in {None, "fp32", "fp64"}:
        raise ValueError(f"router_dtype must be None, 'fp32', or 'fp64', got {router_dtype!r}")
    gating_node = SoftmaxGatingNode(
        name=f"{name}_gate",
        d_model=int(d_model),
        num_experts=int(num_experts),
        router_dtype=router_dtype,
        use_noisy_gating=bool(use_noisy_gating),
    )
    expert_nodes: list[Node] = [
        FFNExpertNode(
            name=f"{name}_expert_{expert_index}",
            d_model=int(d_model),
            d_ff=int(d_ff),
            dropout_p=float(ffn_dropout_p),
            activation=activation,
            gated_ffn=gated_ffn,
            ffn_bias=ffn_bias,
        )
        for expert_index in range(int(num_experts))
    ]
    return SparseTopKMoELayerNode(
        name=name,
        d_model=int(d_model),
        num_experts=int(num_experts),
        top_k=int(top_k),
        capacity_factor=float(capacity_factor),
        input_jitter_eps=input_jitter_eps,
        gating_node=gating_node,
        expert_nodes=expert_nodes,
        dispatch=dispatch,
    )


def build_sparse_top2_moe_ffn_nodes(
    *,
    prefix: str,
    num_layers: int,
    d_model: int,
    d_ff: int,
    num_experts: int,
    capacity_factor: float = 1.25,
    ffn_dropout_p: float = 0.0,
    activation: ActivationName = "gelu",
    router_dtype: RouterDType | None = "fp32",
    use_noisy_gating: bool = False,
    input_jitter_eps: float | None = None,
    dispatch: DispatchName = "grouped",
    gated_ffn: bool = False,
    ffn_bias: bool = True,
) -> list[Node]:
    """Build one `SparseTopKMoELayerNode` per encoder layer.

    Produces ``num_layers`` independent MoE FFN nodes named
    ``f"{prefix}moe_ffn_{i}"`` for use with the ``ffn_nodes`` argument of the
    encoder builders. ``dispatch``, ``gated_ffn`` and ``ffn_bias`` are passed to every node.
    """

    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    return [
        build_sparse_top2_moe_ffn_node(
            name=f"{prefix}moe_ffn_{layer_index}",
            d_model=int(d_model),
            d_ff=int(d_ff),
            num_experts=int(num_experts),
            capacity_factor=float(capacity_factor),
            ffn_dropout_p=float(ffn_dropout_p),
            activation=activation,
            router_dtype=router_dtype,
            use_noisy_gating=bool(use_noisy_gating),
            input_jitter_eps=input_jitter_eps,
            dispatch=dispatch,
            gated_ffn=gated_ffn,
            ffn_bias=ffn_bias,
        )
        for layer_index in range(int(num_layers))
    ]


def build_sparse_topk_encoder_population_nodes(
    *,
    prefix: str,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_experts: int,
    top_k: int = 2,
    attention_dropout_p: float = 0.0,
    ffn_dropout_p: float = 0.0,
    activation: ActivationName = "gelu",
    router_dtype: RouterDType | None = "fp32",
    use_noisy_gating: bool = False,
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    activation_checkpointing: bool = False,
) -> tuple[list[Node], list[Node]]:
    """Build non-causal population layers sharing one global expert pool.

    ``norm_first``, ``residual_dropout_p`` and ``activation_checkpointing`` configure the
    encoder-layer experts.
    """

    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    validate_activation_name(activation)
    expert_nodes: list[EncoderLayer] = [
        EncoderLayer(
            name=f"{prefix}population_expert_{expert_index}",
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(attention_dropout_p),
            ffn_dropout_p=float(ffn_dropout_p),
            activation=activation,
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            activation_checkpointing=activation_checkpointing,
        )
        for expert_index in range(int(num_experts))
    ]
    body_nodes: list[Node] = [
        SparseTopKEncoderPopulationLayerNode(
            name=f"{prefix}population_layer_{layer_index}",
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            num_experts=int(num_experts),
            top_k=int(top_k),
            dropout_p=float(ffn_dropout_p),
            activation=activation,
            router_dtype=router_dtype,
            use_noisy_gating=bool(use_noisy_gating),
            expert_nodes=expert_nodes,
        )
        for layer_index in range(int(num_layers))
    ]
    child_nodes: list[Node] = [child_node for body_node in body_nodes for child_node in body_node.child_nodes()]
    return body_nodes, child_nodes


def build_sparse_topk_causal_encoder_population_nodes(
    *,
    prefix: str,
    num_layers: int,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_experts: int,
    top_k: int = 2,
    attention_dropout_p: float = 0.0,
    ffn_dropout_p: float = 0.0,
    activation: ActivationName = "gelu",
    router_dtype: RouterDType | None = "fp32",
    use_noisy_gating: bool = False,
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    padding_side: PaddingSide = "any",
    right_padding_check: RightPaddingCheck = "first",
    activation_checkpointing: bool = False,
    dispatch: DispatchName = "grouped",
    capacity_factor: float = 1.25,
) -> tuple[list[Node], list[Node]]:
    """Build causal population layers sharing one global FFN expert pool.

    Self-attention is per layer; the sparse FFN mixture-of-experts (router and
    experts) is shared across all layers. ``norm_first``, ``residual_dropout_p``,
    ``padding_side``, ``right_padding_check`` and ``activation_checkpointing`` are passed to every layer.
    ``dispatch`` selects how the shared mixture sends tokens to its experts, and
    ``capacity_factor`` how many tokens each expert takes; 0 turns the limit off.
    """

    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    validate_activation_name(activation)
    shared_moe = SparseTopKCausalEncoderPopulationLayerNode._build_moe(
        name=f"{prefix}population",
        d_model=int(d_model),
        d_ff=int(d_ff),
        num_experts=int(num_experts),
        top_k=int(top_k),
        dropout_p=float(ffn_dropout_p),
        activation=activation,
        router_dtype=router_dtype,
        use_noisy_gating=bool(use_noisy_gating),
        capacity_factor=float(capacity_factor),
        dispatch=dispatch,
    )
    body_nodes: list[Node] = [
        SparseTopKCausalEncoderPopulationLayerNode(
            name=f"{prefix}population_layer_{layer_index}",
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            num_experts=int(num_experts),
            top_k=int(top_k),
            dropout_p=float(ffn_dropout_p),
            attention_dropout_p=float(attention_dropout_p),
            activation=activation,
            router_dtype=router_dtype,
            use_noisy_gating=bool(use_noisy_gating),
            moe_node=shared_moe,
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            padding_side=padding_side,
            right_padding_check=right_padding_check,
            activation_checkpointing=activation_checkpointing,
        )
        for layer_index in range(int(num_layers))
    ]
    child_nodes: list[Node] = [child_node for body_node in body_nodes for child_node in body_node.child_nodes()]
    return body_nodes, child_nodes


def build_transformer_body_nodes(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    attention_dropout_p: float,
    ffn_dropout_p: float,
    num_encoder_layers: int,
    num_decoder_layers: int,
    max_len: int,
) -> dict[str, Node]:
    """Build the reusable encoder-decoder Transformer body for seq2seq models.

    Returns positional encodings plus encoder and decoder layers keyed by their
    semantic node names.
    """

    body_nodes: dict[str, Node] = {
        "src_pos": PositionalEncodingNode(
            name="src_pos",
            d_model=int(d_model),
            max_len=int(max_len),
            dropout_p=float(ffn_dropout_p),
        ),
        "tgt_pos": PositionalEncodingNode(
            name="tgt_pos",
            d_model=int(d_model),
            max_len=int(max_len),
            dropout_p=float(ffn_dropout_p),
        ),
    }

    for layer_index in range(int(num_encoder_layers)):
        body_nodes[f"enc_{layer_index}"] = EncoderLayer(
            name=f"enc_{layer_index}",
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(attention_dropout_p),
            ffn_dropout_p=float(ffn_dropout_p),
        )

    for layer_index in range(int(num_decoder_layers)):
        body_nodes[f"dec_{layer_index}"] = DecoderLayer(
            name=f"dec_{layer_index}",
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(attention_dropout_p),
            ffn_dropout_p=float(ffn_dropout_p),
        )

    return body_nodes


def ensure_required_seq2seq_body_nodes(
    *,
    body_nodes: dict[str, Node],
    d_model: int,
    max_len: int,
    src_pos_name: str,
    tgt_pos_name: str,
    encoder_layer_names: tuple[str, ...],
    decoder_layer_names: tuple[str, ...],
) -> dict[str, Node]:
    """Fill in required non-trainable nodes for a partial seq2seq body.

    Expects trainable layer nodes to be present and recreates missing
    positional-encoding nodes when restoring or composing a network.
    """

    completed_body = {node.name: node for node in body_nodes.values()}

    # Recreate non-trainable positional encodings if absent
    if src_pos_name not in completed_body:
        completed_body[src_pos_name] = PositionalEncodingNode(
            name=src_pos_name,
            d_model=int(d_model),
            max_len=int(max_len),
            dropout_p=0.0,
        )
    if tgt_pos_name not in completed_body:
        completed_body[tgt_pos_name] = PositionalEncodingNode(
            name=tgt_pos_name,
            d_model=int(d_model),
            max_len=int(max_len),
            dropout_p=0.0,
        )

    # Validate the trainable layers were supplied
    if not encoder_layer_names:
        raise ValueError("body_nodes must include at least one encoder layer")
    if not decoder_layer_names:
        raise ValueError("body_nodes must include at least one decoder layer")
    for encoder_name in encoder_layer_names:
        if encoder_name not in completed_body:
            raise ValueError(f"Missing encoder layer node {encoder_name!r}")
    for decoder_name in decoder_layer_names:
        if decoder_name not in completed_body:
            raise ValueError(f"Missing decoder layer node {decoder_name!r}")

    return completed_body


def build_causal_body(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: ActivationName = "gelu",
    prefix: str = "text_",
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    padding_side: PaddingSide = "any",
    right_padding_check: RightPaddingCheck = "first",
    activation_checkpointing: bool = False,
    windowed_layers: Collection[int] | None = None,
    **layer_options: Unpack[LayerOptions],
) -> list[Node]:
    """Build an ordered list of causal-encoder body nodes with trailing norm.

    The trailing ``{prefix}encoder_ln`` is kept for both norm placements; with
    ``norm_first=True`` it is the final norm a pre-norm stack needs. ``windowed_layers`` and
    the layer options are passed to :func:`build_causal_encoder_nodes`.
    """

    return list(
        build_causal_encoder_nodes(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_encoder_layers=num_encoder_layers,
            attention_dropout_p=attention_dropout_p,
            ffn_dropout_p=ffn_dropout_p,
            activation=activation,
            prefix=prefix,
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            padding_side=padding_side,
            right_padding_check=right_padding_check,
            activation_checkpointing=activation_checkpointing,
            windowed_layers=windowed_layers,
            **layer_options,
        ).values()
    )


def build_encoder_body(
    *,
    d_model: int,
    num_heads: int,
    d_ff: int,
    num_encoder_layers: int,
    attention_dropout_p: float = 0.1,
    ffn_dropout_p: float = 0.1,
    activation: ActivationName = "gelu",
    prefix: str = "image_",
    norm_first: bool = False,
    residual_dropout_p: float | None = None,
    activation_checkpointing: bool = False,
    **layer_options: Unpack[LayerOptions],
) -> list[Node]:
    """Build an ordered list of non-causal encoder body nodes with trailing norm.

    The trailing ``{prefix}encoder_ln`` is kept for both norm placements. The layer options
    are passed to :func:`build_shared_encoder_nodes`.
    """

    return list(
        build_shared_encoder_nodes(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_encoder_layers=num_encoder_layers,
            attention_dropout_p=attention_dropout_p,
            ffn_dropout_p=ffn_dropout_p,
            activation=activation,
            prefix=prefix,
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            activation_checkpointing=activation_checkpointing,
            **layer_options,
        ).values()
    )


__all__ = [
    "build_causal_body",
    "build_causal_encoder_nodes",
    "build_encoder_body",
    "build_norm_node",
    "build_shared_encoder_nodes",
    "build_sparse_top2_moe_ffn_node",
    "build_sparse_top2_moe_ffn_nodes",
    "build_sparse_topk_causal_encoder_population_nodes",
    "build_sparse_topk_encoder_population_nodes",
    "build_transformer_body_nodes",
    "ensure_required_seq2seq_body_nodes",
]
