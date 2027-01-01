from __future__ import annotations

from typing import Any, ClassVar, cast

import torch
from torch import Tensor

from neubau.node_types.base_node import (
    Node,
    Schemas,
    validate_batch_sequence_hidden,
    validate_batch_sequence_mask,
    validate_causal_mask,
    validate_documents_schema,
)
from neubau.node_types.moe import (
    ROUTING_STATISTICS,
    DispatchName,
    RouterDType,
    FFNExpertNode,
    SoftmaxGatingNode,
    SparseTopKMoELayerNode,
    _count_routing,
    _describe_routing,
)
from neubau.node_types.transformer_blocks import (
    CausalEncoderLayer,
    EncoderLayer,
    PaddingSide,
    RightPaddingCheck,
    _check_documents,
)
from neubau.utils import (
    ActivationName,
    ensure_int_list,
    resolve_router_dtype,
    validate_activation_name,
    validate_optional_probability,
)


def _masked_sequence_mean(x: Tensor, pad_mask: Tensor) -> Tensor:
    """Mean-pool valid sequence positions for sequence-level routing."""

    valid = (~pad_mask.bool()).unsqueeze(-1).to(dtype=x.dtype)
    denom = valid.sum(dim=1).clamp(min=1.0)
    return (x * valid).sum(dim=1) / denom


class SparseTopKEncoderPopulationLayerNode(EncoderLayer):
    """Sequence-routed population layer using globally shared encoder experts.

    Each forward pass routes every sequence item to ``top_k`` full Transformer
    encoder experts. Experts process full sequences, and selected outputs are
    mixed with normalised router probabilities.

    Its experts take the run setting ``activation_checkpointing``; the layer itself takes none.

    With ``statistics_enabled`` set, the layer counts in training mode the routing statistics of
    :class:`SparseTopKMoELayerNode`: ``tokens``, the tokens of its sequences, padding excluded, and
    for each expert ``expert_tokens``, the tokens of the sequences routed to it. It has no capacity
    limit, so ``dropped_tokens`` stay zero.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {}
    STATISTICS: ClassVar[tuple[str, ...]] = ROUTING_STATISTICS
    # Its experts are whole layers, each with attention and norms of its own
    _can_share_layer: ClassVar[bool] = False

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
        dropout_p: float = 0.0,
        activation: ActivationName = "gelu",
        router_dtype: RouterDType | None = "fp32",
        use_noisy_gating: bool = False,
        gating_node: SoftmaxGatingNode | None = None,
        expert_nodes: list[EncoderLayer] | None = None,
    ) -> None:
        """Create a routed encoder population layer."""

        Node.__init__(self, name=name)
        self.type = "sparse_topk_encoder_population_layer"
        self.schema_reuse = "tolerant"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.dropout_p = float(dropout_p)
        self.activation: ActivationName = validate_activation_name(activation)
        self.router_dtype = router_dtype
        self.use_noisy_gating = bool(use_noisy_gating)

        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must be in [1, {self.num_experts}], got {self.top_k}")

        self.gating_node = gating_node or SoftmaxGatingNode(
            name=f"{name}_gate",
            d_model=self.d_model,
            num_experts=self.num_experts,
            router_dtype=self.router_dtype,
            use_noisy_gating=self.use_noisy_gating,
        )
        self.gating_node.schema_reuse = "tolerant"
        self.expert_nodes: list[EncoderLayer] = list(expert_nodes) if expert_nodes is not None else []
        if not self.expert_nodes:
            self.expert_nodes = [
                EncoderLayer(
                    name=f"{name}_expert_{expert_index}",
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    d_ff=self.d_ff,
                    attention_dropout_p=self.dropout_p,
                    ffn_dropout_p=self.dropout_p,
                    activation=self.activation,
                )
                for expert_index in range(self.num_experts)
            ]
        for expert_node in self.expert_nodes:
            expert_node.schema_reuse = "tolerant"
        self._validate_population_children()
        self.rebuild_model()
        if self.model is None:
            raise ValueError(f"Population layer {self.name!r} has no aggregate model")
        self.trainable = any(p.requires_grad for p in self.model.parameters())

    # The coordinator has no attention, norms or FFN of its own. As an EncoderLayer it reports
    # the layer options its experts share, so code that reads them from every encoder layer
    # also works here; set them on the experts.
    @property
    def norm_first(self) -> bool:
        """Whether the experts are pre-norm (see :class:`EncoderLayer`)."""

        return cast(bool, self._shared_expert_option("norm_first"))

    @norm_first.setter
    def norm_first(self, value: bool) -> None:
        self._refuse_expert_option("norm_first")

    @property
    def residual_dropout_p(self) -> float | None:
        """The experts' residual dropout (see :class:`EncoderLayer`)."""

        return cast("float | None", self._shared_expert_option("residual_dropout_p"))

    @residual_dropout_p.setter
    def residual_dropout_p(self, value: float | None) -> None:
        self._refuse_expert_option("residual_dropout_p")

    @property
    def activation_checkpointing(self) -> bool:
        """Whether the experts recompute their activations in backward (see :class:`EncoderLayer`)."""

        return cast(bool, self._shared_expert_option("activation_checkpointing"))

    @activation_checkpointing.setter
    def activation_checkpointing(self, value: bool) -> None:
        self._refuse_expert_option("activation_checkpointing")

    def _shared_expert_option(self, option: str) -> Any:
        """Return the value of a layer option that all experts share."""

        values = {getattr(expert, option) for expert in self.expert_nodes}
        if len(values) != 1:
            raise ValueError(
                f"The experts of population layer {self.name!r} differ in {option}: {sorted(map(repr, values))}"
            )
        return values.pop()

    def _refuse_expert_option(self, option: str) -> None:
        raise AttributeError(f"Population layer {self.name!r} takes {option} from its experts; set it on them")

    def _validate_population_children(self) -> None:
        """Validate router and expert dimensions against this coordinator."""

        if self.gating_node.d_model != self.d_model:
            raise ValueError(f"gating_node d_model {self.gating_node.d_model} does not match {self.d_model}")
        if self.gating_node.num_experts != self.num_experts:
            raise ValueError(
                f"gating_node num_experts {self.gating_node.num_experts} does not match " f"{self.num_experts}"
            )
        if len(self.expert_nodes) != self.num_experts:
            raise ValueError(f"expected {self.num_experts} expert nodes, got {len(self.expert_nodes)}")
        for expert_index, expert_node in enumerate(self.expert_nodes):
            expert_d_model = expert_node.d_model
            if expert_d_model != self.d_model:
                raise ValueError(f"expert {expert_index} d_model {expert_d_model} does not match {self.d_model}")

    def rebuild_model(self) -> None:
        """Expose child trainables as an aggregate module for checkpoints, in the training mode of the one it replaces.

        Computing a state ID, saving and copying rebuild it, and the layer reads its mode for
        statistics, so a layer in evaluation mode stays in it.
        """

        previous = self.model
        modules = torch.nn.ModuleDict()
        if self.gating_node.model is not None:
            modules["gate"] = self.gating_node.model
        for expert_index, expert_node in enumerate(self.expert_nodes):
            if expert_node.model is not None:
                modules[f"expert_{expert_index}"] = expert_node.model
        if previous is not None:
            modules.training = previous.training
        self.model = modules

    def child_nodes(self) -> list[Node]:
        """Return the router and globally shared expert children."""

        return [self.gating_node, *self.expert_nodes]

    def include_own_parameters_with_children(self) -> bool:
        """The coordinator has no parameters beyond its children."""

        return False

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted population coordinator configuration."""

        return {
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "d_ff": int(self.d_ff),
            "num_experts": int(self.num_experts),
            "top_k": int(self.top_k),
            "dropout_p": float(self.dropout_p),
            "activation": str(self.activation),
            "router_dtype": self.router_dtype,
            "use_noisy_gating": bool(self.use_noisy_gating),
        }

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> SparseTopKEncoderPopulationLayerNode:
        """Rebuild a population layer with persisted router and experts."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("Population layer persisted payload missing children")
        gate = children[0]
        experts = children[1:]
        if not isinstance(gate, SoftmaxGatingNode):
            raise ValueError("Population layer first child must be SoftmaxGatingNode")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            d_ff=int(payload["d_ff"]),
            num_experts=int(payload["num_experts"]),
            top_k=int(payload["top_k"]),
            dropout_p=float(payload["dropout_p"]),
            activation=validate_activation_name(payload["activation"]),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
            gating_node=gate,
            expert_nodes=[cast(EncoderLayer, expert) for expert in experts],
        )

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the routing counter: the tokens routed to each expert and those it kept."""

        return {"routing": (2, self.num_experts)}

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the routing statistics (see the class docstring) from the counter's values."""

        return _describe_routing(counts, num_experts=self.num_experts, top_k=self.top_k)

    def _router_scores_and_logits(self, router_input: Tensor) -> tuple[Tensor, Tensor]:
        """Return softmax scores and raw logits from the gating node."""

        if self.gating_node.model is None:
            raise ValueError(f"gating_node for {self.name!r} has no model")
        logits = self.gating_node.model(router_input)
        if self.use_noisy_gating and self.gating_node.model.training:
            logits = logits + torch.randn_like(logits) * 1e-2
        # Compute the router softmax in the configured precision; return logits
        # in the same dtype so downstream losses (z_loss) stay consistent.
        router_dtype = resolve_router_dtype(self.router_dtype)
        if router_dtype is not None:
            logits = logits.to(router_dtype)
        return torch.softmax(logits, dim=-1), logits

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure hidden-state and pad-mask schemas for sequence routing."""

        schemas = [ensure_int_list(schema) for schema in input_schemas]
        if len(schemas) != 2:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects 2 inputs: x, src_pad_mask. " f"Got {len(schemas)}"
            )
        x_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects x schema [seq_len, d_model], " f"got {x_schema}"
            )
        if int(x_schema[1]) != self.d_model:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expected d_model={self.d_model} " f"but got {x_schema[1]}"
            )
        if mask_schema != [int(x_schema[0])]:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects src_pad_mask schema "
                f"{[int(x_schema[0])]} but got {mask_schema}"
            )

        self.gating_node.configure_from_schema(x_schema)
        for expert_node in self.expert_nodes:
            expert_node.configure_from_schemas([x_schema, mask_schema])

        output_schemas = [list(x_schema), [self.num_experts], [self.num_experts], [], []]
        self.input_schemas = schemas
        self.output_schemas = output_schemas
        self.input_schema = None
        self.output_schema = list(x_schema)
        self.initialized_in_network = True
        return output_schemas

    def _expert_output(
        self,
        expert_node: EncoderLayer,
        x: Tensor,
        pad_mask: Tensor,
        causal_mask: Tensor | None = None,
    ) -> Tensor:
        """Run one selected expert on a batch subset."""

        _ = causal_mask
        return expert_node(x, pad_mask)[0]

    def __call__(  # type: ignore[override]
        self, x: Tensor, src_pad_mask: Tensor
    ) -> tuple[Tensor, ...]:
        """Route sequence items to full encoder experts and mix their outputs."""

        batch_size, _seq_len, _hidden = validate_batch_sequence_hidden(x, name="x", d_model=self.d_model)
        validate_batch_sequence_mask(
            src_pad_mask,
            name="src_pad_mask",
            batch_size=batch_size,
            seq_len=int(x.shape[1]),
        )

        if batch_size == 0:
            # Means over no sequences would be NaN; return zero statistics instead.
            zero_scalar = x.reshape(-1)[:0].sum().float()
            zero_experts = torch.zeros(self.num_experts, dtype=torch.float32, device=x.device)
            return torch.zeros_like(x), zero_experts, zero_experts.clone(), zero_scalar, zero_scalar.clone()

        router_input = _masked_sequence_mean(x, src_pad_mask)
        scores, logits = self._router_scores_and_logits(router_input)
        topk_probs, topk_indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=True)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-20)
        if self._counts_statistics():
            # Each expert receives the tokens of the sequences routed to it; there is no capacity limit
            sequence_tokens = (~src_pad_mask).sum(dim=1)
            routed = torch.zeros(self.num_experts, dtype=torch.long, device=x.device).scatter_add_(
                0, topk_indices.reshape(-1), sequence_tokens.unsqueeze(-1).expand(-1, self.top_k).reshape(-1)
            )
            _count_routing(self, routed, None)

        output = torch.zeros_like(x)
        for expert_index, expert_node in enumerate(self.expert_nodes):
            route_positions = topk_indices == expert_index
            rows = route_positions.any(dim=-1).nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            expert_input = x.index_select(0, rows)
            expert_mask = src_pad_mask.index_select(0, rows)
            expert_output = self._expert_output(expert_node, expert_input, expert_mask)
            weights = torch.where(
                route_positions.index_select(0, rows),
                topk_probs.index_select(0, rows),
                torch.zeros_like(topk_probs.index_select(0, rows)),
            ).sum(dim=-1)
            output.index_add_(0, rows, expert_output * weights.to(expert_output.dtype).view(-1, 1, 1))

        importance = scores.sum(dim=0).to(dtype=torch.float32)
        selected = torch.zeros(self.num_experts, dtype=torch.float32, device=x.device).scatter_add_(
            0,
            topk_indices.reshape(-1),
            torch.ones(batch_size * self.top_k, dtype=torch.float32, device=x.device),
        )
        z_loss = torch.square(torch.logsumexp(logits.float(), dim=-1)).mean()
        entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1).mean()
        return output.to(dtype=x.dtype), importance, selected, z_loss, entropy


class SparseTopKCausalEncoderPopulationLayerNode(CausalEncoderLayer):
    """Per-token routed causal encoder layer with sparse FFN experts.

    Self-attention is shared and dense (run once over all tokens with a causal
    mask), matching standard sparse mixture-of-experts transformers. Only the
    position-wise feed-forward network is routed: each token is dispatched to
    its ``top_k`` experts via a :class:`SparseTopKMoELayerNode`, so the
    feed-forward compute scales with ``top_k`` rather than ``num_experts``.

    Returns ``(output, importance, selected, z_loss, entropy)`` where the last
    four are router auxiliary statistics computed over the valid tokens.

    ``norm_first`` selects post-norm (default) or pre-norm residual blocks as in
    :class:`EncoderLayer`. ``dropout_p`` is the dropout inside newly built experts and,
    while ``residual_dropout_p`` is None, the residual dropout on the attention and expert
    outputs. ``attention_dropout_p`` is the attention-weight dropout; None, the default,
    uses ``dropout_p``. ``padding_side="right"`` lets the shared
    attention use fused kernels for right-padded batches, as in
    :class:`CausalEncoderLayer`; routing still excludes padded tokens. ``right_padding_check``
    says which batches such a layer checks for right padding, as in :class:`CausalEncoderLayer`.
    ``activation_checkpointing`` recomputes attention, routing and experts in backward.
    ``dispatch`` selects how a mixture the layer builds itself sends tokens to its experts (see
    :class:`SparseTopKMoELayerNode`); a given ``moe_node`` keeps its own. The mixture, ``moe_node``,
    counts the routing statistics, with ``statistics_enabled`` set on it. An optional fourth input
    takes a document index, with which the shared attention attends within each document, and an
    optional fifth continuations that share tokens, as in :class:`CausalEncoderLayer`; routing is
    per token, so neither changes it.
    """

    # Its saved configuration names no shared layer
    _can_share_layer: ClassVar[bool] = False

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 2,
        dropout_p: float = 0.0,
        attention_dropout_p: float | None = None,
        activation: ActivationName = "gelu",
        router_dtype: RouterDType | None = "fp32",
        use_noisy_gating: bool = False,
        capacity_factor: float = 1.25,
        moe_node: SparseTopKMoELayerNode | None = None,
        norm_first: bool = False,
        residual_dropout_p: float | None = None,
        padding_side: PaddingSide = "any",
        right_padding_check: RightPaddingCheck = "first",
        activation_checkpointing: bool = False,
        dispatch: DispatchName = "grouped",
    ) -> None:
        """Create a causal per-token routed FFN-expert population layer."""

        # Validate population config early
        num_experts = int(num_experts)
        top_k = int(top_k)
        if num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {num_experts}")
        if top_k <= 0 or top_k > num_experts:
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        activation = validate_activation_name(activation)

        # Build or reuse the shared sparse FFN mixture-of-experts
        moe = (
            moe_node
            if moe_node is not None
            else self._build_moe(
                name=name,
                d_model=int(d_model),
                d_ff=int(d_ff),
                num_experts=num_experts,
                top_k=top_k,
                dropout_p=float(dropout_p),
                activation=activation,
                router_dtype=router_dtype,
                use_noisy_gating=bool(use_noisy_gating),
                capacity_factor=float(capacity_factor),
                dispatch=dispatch,
            )
        )

        # Attention/norm parameters live on this node; the MoE is the FFN child
        super().__init__(
            name=name,
            d_model=int(d_model),
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            attention_dropout_p=float(
                dropout_p
                if attention_dropout_p is None
                else cast(float, validate_optional_probability("attention_dropout_p", attention_dropout_p))
            ),
            ffn_dropout_p=float(dropout_p),
            activation=activation,
            ffn_node=moe,
            norm_first=norm_first,
            residual_dropout_p=residual_dropout_p,
            padding_side=padding_side,
            right_padding_check=right_padding_check,
            activation_checkpointing=activation_checkpointing,
        )
        self.type = "sparse_topk_causal_encoder_population_layer"
        self.schema_reuse = "tolerant"
        self.num_experts = num_experts
        self.top_k = top_k
        self.router_dtype = router_dtype
        self.use_noisy_gating = bool(use_noisy_gating)
        self.capacity_factor = float(capacity_factor)
        self.dropout_p = float(dropout_p)

    @staticmethod
    def _build_moe(
        *,
        name: str,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int,
        dropout_p: float,
        activation: ActivationName,
        router_dtype: RouterDType | None,
        use_noisy_gating: bool,
        capacity_factor: float,
        dispatch: DispatchName = "grouped",
    ) -> SparseTopKMoELayerNode:
        """Construct the shared sparse FFN mixture-of-experts for this layer."""

        gating_node = SoftmaxGatingNode(
            name=f"{name}_gate",
            d_model=d_model,
            num_experts=num_experts,
            router_dtype=router_dtype,
            use_noisy_gating=use_noisy_gating,
        )
        gating_node.schema_reuse = "tolerant"
        expert_nodes: list[Node] = [
            FFNExpertNode(
                name=f"{name}_expert_{expert_index}",
                d_model=d_model,
                d_ff=d_ff,
                dropout_p=dropout_p,
                activation=activation,
            )
            for expert_index in range(num_experts)
        ]
        for expert_node in expert_nodes:
            expert_node.schema_reuse = "tolerant"
        return SparseTopKMoELayerNode(
            name=f"{name}_moe",
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            capacity_factor=capacity_factor,
            gating_node=gating_node,
            expert_nodes=expert_nodes,
            dispatch=dispatch,
        )

    @property
    def moe_node(self) -> SparseTopKMoELayerNode:
        """Return the attached sparse FFN mixture-of-experts."""

        return cast(SparseTopKMoELayerNode, self.ffn_node)

    @property
    def gating_node(self) -> SoftmaxGatingNode:
        """Return the shared router of the FFN mixture-of-experts."""

        return cast(SoftmaxGatingNode, self.moe_node.gating_node)

    @property
    def expert_nodes(self) -> tuple[Node, ...]:
        """Return the shared FFN experts."""

        return self.moe_node.expert_nodes

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted causal population coordinator configuration."""

        return {
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "d_ff": int(self.d_ff),
            "num_experts": int(self.num_experts),
            "top_k": int(self.top_k),
            "dropout_p": float(self.dropout_p),
            "attention_dropout_p": float(self.attention_dropout_p),
            "activation": str(self.activation),
            "router_dtype": self.router_dtype,
            "use_noisy_gating": bool(self.use_noisy_gating),
            "capacity_factor": float(self.capacity_factor),
            "norm_first": self.norm_first,
            "residual_dropout_p": self.residual_dropout_p,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> SparseTopKCausalEncoderPopulationLayerNode:
        """Create a causal population layer from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            d_ff=int(payload["d_ff"]),
            num_experts=int(payload["num_experts"]),
            top_k=int(payload["top_k"]),
            dropout_p=float(payload.get("dropout_p", 0.0)),
            attention_dropout_p=payload.get("attention_dropout_p"),
            activation=validate_activation_name(payload.get("activation", "gelu")),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
            capacity_factor=float(payload.get("capacity_factor", 1.25)),
            norm_first=bool(payload.get("norm_first", False)),
            residual_dropout_p=payload.get("residual_dropout_p"),
            padding_side=payload.get("padding_side", "any"),
            right_padding_check=payload.get("right_padding_check", "first"),
            activation_checkpointing=bool(payload.get("activation_checkpointing", False)),
        )

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> SparseTopKCausalEncoderPopulationLayerNode:
        """Rebuild a causal population layer with its persisted MoE child."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("Population layer persisted payload missing children")
        moe = children[0]
        if not isinstance(moe, SparseTopKMoELayerNode):
            raise ValueError("Causal population first child must be SparseTopKMoELayerNode")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            d_ff=int(payload["d_ff"]),
            num_experts=int(payload["num_experts"]),
            top_k=int(payload["top_k"]),
            dropout_p=float(payload.get("dropout_p", 0.0)),
            attention_dropout_p=payload.get("attention_dropout_p"),
            activation=validate_activation_name(payload.get("activation", "gelu")),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
            capacity_factor=float(payload.get("capacity_factor", 1.25)),
            norm_first=bool(payload.get("norm_first", False)),
            residual_dropout_p=payload.get("residual_dropout_p"),
            padding_side=payload.get("padding_side", "any"),
            right_padding_check=payload.get("right_padding_check", "first"),
            activation_checkpointing=bool(payload.get("activation_checkpointing", False)),
            moe_node=moe,
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure hidden-state, pad-mask, causal-mask and optional document-index schemas."""

        schemas = [ensure_int_list(schema) for schema in input_schemas]
        if len(schemas) not in {3, 4, 5}:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects 3 to 5 inputs: x, "
                f"src_pad_mask, causal_mask and optionally documents and continuations. Got {len(schemas)}"
            )
        x_schema, mask_schema, causal_schema = schemas[:3]
        if len(x_schema) != 2:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects x schema " f"[seq_len, d_model], got {x_schema}"
            )
        seq_len = int(x_schema[0])
        if int(x_schema[1]) != self.d_model:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expected d_model=" f"{self.d_model} but got {x_schema[1]}"
            )
        if mask_schema != [seq_len]:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects src_pad_mask "
                f"schema {[seq_len]} but got {mask_schema}"
            )
        if causal_schema != [seq_len, seq_len]:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects causal_mask "
                f"schema {[seq_len, seq_len]} but got {causal_schema}"
            )
        if len(schemas) >= 4:
            validate_documents_schema(self, schemas[3], seq_len)
        if len(schemas) == 5:
            validate_documents_schema(self, schemas[4], seq_len, "continuations")

        # Router and experts operate on flattened token vectors [tokens, d_model]
        self.gating_node.configure_from_schema([seq_len, self.d_model])
        for expert_node in self.expert_nodes:
            expert_node.configure_from_schema([seq_len, self.d_model])

        output_schemas = [list(x_schema), [self.num_experts], [self.num_experts], [], []]
        self.input_schemas = schemas
        self.output_schemas = output_schemas
        self.input_schema = None
        self.output_schema = list(x_schema)
        self.initialized_in_network = True
        return output_schemas

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        src_pad_mask: Tensor,
        causal_mask: Tensor,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Run shared causal attention, within each document and continuation if given, then route tokens through FFN experts."""

        # Validate inputs
        batch_size, seq_len, _hidden = validate_batch_sequence_hidden(x, name="x", d_model=self.d_model)
        validate_batch_sequence_mask(
            src_pad_mask,
            name="src_pad_mask",
            batch_size=batch_size,
            seq_len=seq_len,
        )
        exact = self.padding_side == "right" or self.kv_cache is not None
        validate_causal_mask(causal_mask, tgt_len=seq_len, exact=exact)
        if documents is None and continuations is None:
            return self._run_sublayers(self._encode_with_router_stats, x, src_pad_mask, causal_mask)
        documents = _check_documents(self, documents, x, continuations)
        if continuations is None:
            return self._run_sublayers(self._encode_with_router_stats, x, src_pad_mask, causal_mask, documents)
        return self._run_sublayers(
            self._encode_with_router_stats, x, src_pad_mask, causal_mask, documents, continuations
        )

    def _encode_with_router_stats(
        self,
        x: Tensor,
        src_pad_mask: Tensor,
        causal_mask: Tensor,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Apply the attention and routed FFN sub-layers; return output and router statistics."""

        # Shared dense causal self-attention (run once over all tokens)
        attention_input = self.norm1(x) if self.norm_first else x
        attended = self._self_attention(attention_input, src_pad_mask, causal_mask, documents, continuations)
        if self.norm_first:
            hidden = x + self.dropout(attended)
            ffn_input = self.norm2(hidden)
        else:
            hidden = self.norm1(x + self.dropout(attended))
            ffn_input = hidden

        # Token-sparse FFN mixture-of-experts with router auxiliary statistics
        moe_output, importance, selected, z_loss, entropy = self.moe_node(
            ffn_input, src_pad_mask, return_router_stats=True
        )
        output = hidden + self.dropout(moe_output)
        if not self.norm_first:
            output = self.norm2(output)
        if self._counts_statistics():
            self._count_layer_statistics(
                attention_input,
                attended,
                moe_output,
                src_pad_mask,
                causal_mask,
                documents=documents,
                continuations=continuations,
            )
        # Zero padded positions so padding never contributes to downstream state
        output = output.masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        return output.to(dtype=x.dtype), importance, selected, z_loss, entropy


__all__ = [
    "SparseTopKCausalEncoderPopulationLayerNode",
    "SparseTopKEncoderPopulationLayerNode",
]
