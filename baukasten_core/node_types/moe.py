from __future__ import annotations

from typing import Any, Literal
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import (
    ensure_int_list,
    get_activation_module,
    resolve_router_dtype,
    validate_activation_name,
)


class FFNExpertNode(Node):
    """Feed-forward expert used by MoE-style nodes."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        d_ff: int,
        dropout_p: float = 0.0,
        activation: Literal["relu", "gelu"] = "gelu",
    ) -> None:
        """Create a feed-forward expert."""

        super().__init__(name=name)
        self.type = "ffn_expert"
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout_p)
        self.activation = str(activation)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(self.d_model, self.d_ff),
            get_activation_module(self.activation),
            torch.nn.Dropout(self.dropout_p),
            torch.nn.Linear(self.d_ff, self.d_model),
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted expert configuration."""

        return {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "dropout_p": self.dropout_p,
            "activation": self.activation,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> FFNExpertNode:
        """Create an expert from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            d_ff=int(payload["d_ff"]),
            dropout_p=float(payload.get("dropout_p", 0.0)),
            activation=validate_activation_name(payload.get("activation", "gelu")),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve hidden-state schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"FFNExpertNode {self.name!r} expected [T, {self.d_model}], got {schema}")
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply the expert network."""

        if self.model is None:
            raise ValueError(f"FFNExpertNode {self.name!r} has no model")
        return (self.model(x),)


class SoftmaxGatingNode(Node):
    """Softmax router producing expert probabilities."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_experts: int,
        router_dtype: Literal["fp32", "fp64"] | None = "fp32",
        use_noisy_gating: bool = False,
    ) -> None:
        """Create a softmax gating node."""

        super().__init__(name=name)
        self.type = "softmax_gating"
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.router_dtype = router_dtype
        self.use_noisy_gating = bool(use_noisy_gating)
        self.model = torch.nn.Linear(self.d_model, self.num_experts)
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted router configuration."""

        return {
            "d_model": self.d_model,
            "num_experts": self.num_experts,
            "router_dtype": self.router_dtype,
            "use_noisy_gating": self.use_noisy_gating,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> SoftmaxGatingNode:
        """Create a gating node from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_experts=int(payload["num_experts"]),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer router probability schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"SoftmaxGatingNode {self.name!r} expected [T, {self.d_model}], got {schema}")
        output_schema = [schema[0], self.num_experts]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def probs_and_logits(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return routing probabilities and the raw logits used to produce them.

        Logits are returned in the configured router precision so downstream
        auxiliary losses (such as router z-loss) stay numerically consistent
        with the softmax that produced the probabilities.
        """

        if self.model is None:
            raise ValueError(f"SoftmaxGatingNode {self.name!r} has no model")
        logits = self.model(x)
        if self.use_noisy_gating and self.model.training:
            logits = logits + torch.randn_like(logits) * 1e-2
        router_dtype = resolve_router_dtype(self.router_dtype)
        if router_dtype is not None:
            logits = logits.to(router_dtype)
            return torch.softmax(logits, dim=-1).to(x.dtype), logits
        return torch.softmax(logits, dim=-1), logits

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Return softmax routing probabilities."""

        return (self.probs_and_logits(x)[0],)


class MoELayerNode(Node):
    """Dense mixture-of-experts FFN layer."""

    def __init__(
        self,
        name: str,
        *,
        gating_node: SoftmaxGatingNode,
        expert_nodes: list[Node],
    ) -> None:
        """Create a dense MoE layer from a router and experts."""

        super().__init__(name=name)
        self.type = "moe_layer"
        self.gating_node = gating_node
        self.expert_nodes = tuple(expert_nodes)
        self._validate_moe_children(
            d_model=self.gating_node.d_model,
            num_experts=self.gating_node.num_experts,
        )
        self.rebuild_model()
        self.trainable = True

    def _validate_moe_children(self, *, d_model: int, num_experts: int) -> None:
        """Validate router and expert topology against expected dimensions."""

        if self.gating_node.d_model != int(d_model):
            raise ValueError(
                f"gating_node d_model {self.gating_node.d_model} does not match "
                f"{int(d_model)}"
            )
        if self.gating_node.num_experts != int(num_experts):
            raise ValueError(
                f"gating_node num_experts {self.gating_node.num_experts} does not match "
                f"{int(num_experts)}"
            )
        if len(self.expert_nodes) != int(num_experts):
            raise ValueError(
                f"expected {int(num_experts)} expert nodes, got {len(self.expert_nodes)}"
            )
        for expert_index, expert in enumerate(self.expert_nodes):
            expert_d_model = getattr(expert, "d_model", None)
            if expert_d_model != int(d_model):
                raise ValueError(
                    f"expert {expert_index} d_model {expert_d_model!r} does not match "
                    f"{int(d_model)}"
                )

    def rebuild_model(self) -> None:
        """Rebuild the aggregate `ModuleDict` from live child modules."""

        self.model = torch.nn.ModuleDict(
            {
                "gate": self.gating_node.model or torch.nn.Identity(),
                **{
                    f"expert_{index}": expert.model or torch.nn.Identity()
                    for index, expert in enumerate(self.expert_nodes)
                },
            }
        )

    def child_nodes(self) -> list[Node]:
        """Return router and expert child nodes."""

        return [self.gating_node, *self.expert_nodes]

    def include_own_parameters_with_children(self) -> bool:
        """Avoid double-counting child module parameters."""

        return False

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any = None,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> MoELayerNode:
        """Rebuild a dense MoE layer from reconstructed child nodes."""

        _ = payload, parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("MoE layer persisted payload missing child nodes")
        gating_node = children[0]
        if not isinstance(gating_node, SoftmaxGatingNode):
            raise ValueError("MoE layer first child must be SoftmaxGatingNode")
        return cls(name=name, gating_node=gating_node, expert_nodes=children[1:])

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve hidden-state schema."""

        schema = ensure_int_list(input_schema)
        self.gating_node.configure_from_schema(schema)
        for expert in self.expert_nodes:
            expert.configure_from_schema(schema)
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor, pad_mask: Tensor | None = None) -> tuple[Tensor, ...]:
        """Apply all experts and combine them by router probabilities."""

        _ = pad_mask
        weights = self.gating_node(x)[0]
        expert_outputs = torch.stack([expert(x)[0] for expert in self.expert_nodes], dim=-2)
        return ((expert_outputs * weights.unsqueeze(-1)).sum(dim=-2),)


class SparseTopKMoELayerNode(MoELayerNode):
    """Top-k MoE layer with sparse per-token expert dispatch."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        gating_node: SoftmaxGatingNode,
        expert_nodes: list[Node],
        input_jitter_eps: float | None = None,
    ) -> None:
        """Create a top-k MoE layer."""

        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        self.top_k = int(top_k)
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(
                f"top_k must be in [1, {self.num_experts}], got {self.top_k}"
            )
        super().__init__(name=name, gating_node=gating_node, expert_nodes=expert_nodes)
        self._validate_moe_children(
            d_model=self.d_model, num_experts=self.num_experts
        )
        self.type = "sparse_topk_moe_layer"
        self.capacity_factor = float(capacity_factor)
        self.input_jitter_eps = input_jitter_eps

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted sparse MoE configuration."""

        return {
            "d_model": self.d_model,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "capacity_factor": self.capacity_factor,
            "input_jitter_eps": self.input_jitter_eps,
        }

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any = None,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> SparseTopKMoELayerNode:
        """Rebuild a top-k MoE layer from config and reconstructed children."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("Sparse MoE layer persisted payload missing child nodes")
        gating_node = children[0]
        if not isinstance(gating_node, SoftmaxGatingNode):
            raise ValueError("Sparse MoE layer first child must be SoftmaxGatingNode")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_experts=int(payload["num_experts"]),
            top_k=int(payload.get("top_k", 2)),
            capacity_factor=float(payload.get("capacity_factor", 1.25)),
            gating_node=gating_node,
            expert_nodes=children[1:],
            input_jitter_eps=payload.get("input_jitter_eps"),
        )

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        pad_mask: Tensor | None = None,
        *,
        return_router_stats: bool = False,
    ) -> tuple[Tensor, ...]:
        """Apply top-k routing with sparse per-token expert dispatch.

        Each token is routed to its ``top_k`` highest-probability experts and
        only those experts run on the token. ``capacity_factor`` caps how many
        tokens an expert may accept; overflow tokens (lowest combine weight
        first) are dropped for that expert. Input jitter is applied only during
        training.

        When ``return_router_stats`` is set the return value is
        ``(output, importance, selected, z_loss, entropy)`` with auxiliary
        router statistics computed over the valid (non-padded) tokens.
        """

        valid_rows: Tensor | None = None
        if pad_mask is not None:
            if not isinstance(pad_mask, Tensor):
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must be a "
                    f"torch.Tensor, got {type(pad_mask)!r}"
                )
            if pad_mask.dtype != torch.bool:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must have "
                    f"dtype=bool, got {pad_mask.dtype}"
                )
            expected_shape = tuple(x.shape[:-1])
            if tuple(pad_mask.shape) != expected_shape:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must have shape "
                    f"{expected_shape}, got {tuple(pad_mask.shape)}"
                )
            if pad_mask.device != x.device:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask is on "
                    f"{pad_mask.device}, expected {x.device}"
                )

        # Gather first so padding cannot consume random jitter or expert capacity.
        lead_shape = x.shape[:-1]
        flat_x = x.reshape(-1, x.shape[-1])
        routed_x = flat_x
        if pad_mask is not None:
            valid_rows = (~pad_mask.reshape(-1)).nonzero(as_tuple=False).flatten()
            if valid_rows.numel() == 0:
                # Empty reduction keeps an autograd edge without reading padded values.
                zeros = torch.zeros_like(x) + x.reshape(-1)[:0].sum()
                if return_router_stats:
                    return (zeros, *self._zero_router_stats(x))
                return (zeros,)
            routed_x = flat_x.index_select(0, valid_rows)

        # Optional training-only input jitter
        if (
            self.model is not None
            and self.model.training
            and self.input_jitter_eps is not None
            and self.input_jitter_eps > 0
        ):
            routed_x = routed_x + torch.randn_like(routed_x) * float(self.input_jitter_eps)

        # Router probabilities and top-k selection
        weights, logits = self.gating_node.probs_and_logits(routed_x)
        num_experts = weights.shape[-1]
        k = min(self.top_k, num_experts)
        top_values, top_indices = torch.topk(weights, k=k, dim=-1)
        top_values = top_values / top_values.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Flatten leading dims to a token axis for scatter/gather dispatch
        num_tokens = int(routed_x.shape[0])
        flat_indices = top_indices.reshape(num_tokens, k)
        flat_values = top_values.reshape(num_tokens, k)

        # Per-expert capacity: 0 or negative disables dropping
        capacity = (
            int((self.capacity_factor * num_tokens * k) // max(num_experts, 1) + 1)
            if self.capacity_factor > 0
            else None
        )

        routed_output = torch.zeros_like(routed_x)
        for expert_index, expert in enumerate(self.expert_nodes):
            selected = flat_indices == expert_index
            token_rows = selected.any(dim=-1).nonzero(as_tuple=False).flatten()
            if token_rows.numel() == 0:
                continue
            # Combine weight this expert contributes to each selected token
            row_weights = torch.where(
                selected.index_select(0, token_rows),
                flat_values.index_select(0, token_rows),
                torch.zeros_like(flat_values.index_select(0, token_rows)),
            ).sum(dim=-1)
            # Enforce capacity by keeping the highest-weight tokens
            if capacity is not None and token_rows.numel() > capacity:
                keep = torch.topk(row_weights, k=capacity, dim=0).indices
                token_rows = token_rows.index_select(0, keep)
                row_weights = row_weights.index_select(0, keep)
            expert_input = routed_x.index_select(0, token_rows)
            expert_output = expert(expert_input)[0]
            routed_output.index_add_(
                0, token_rows, expert_output * row_weights.to(expert_output.dtype).unsqueeze(-1)
            )

        # Assemble router auxiliary statistics over the valid tokens
        stats: tuple[Tensor, ...] = ()
        if return_router_stats:
            stats = self._router_stats(
                scores=weights, logits=logits, top_indices=top_indices
            )

        if valid_rows is None:
            output = routed_output.reshape(*lead_shape, x.shape[-1])
        else:
            zero_output = torch.zeros_like(flat_x) + flat_x.reshape(-1)[:0].sum()
            filled = zero_output.index_copy(0, valid_rows, routed_output)
            output = filled.reshape(*lead_shape, x.shape[-1])
        if return_router_stats:
            return (output, *stats)
        return (output,)

    def _router_stats(
        self, *, scores: Tensor, logits: Tensor, top_indices: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute (importance, selected, z_loss, entropy) over routed tokens.

        ``scores`` are the full softmax probabilities ``[num_tokens, num_experts]``
        and ``logits`` the matching raw router logits.
        """

        device = scores.device
        importance = scores.sum(dim=0).to(dtype=torch.float32)
        selected = torch.zeros(
            self.num_experts, dtype=torch.float32, device=device
        ).scatter_add_(
            0,
            top_indices.reshape(-1),
            torch.ones(top_indices.numel(), dtype=torch.float32, device=device),
        )
        z_loss = torch.square(torch.logsumexp(logits.float(), dim=-1)).mean()
        entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1).mean()
        return importance, selected, z_loss, entropy

    def _zero_router_stats(
        self, x: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return zero router statistics that preserve an autograd edge."""

        zero_scalar = x.reshape(-1)[:0].sum().float()
        zero_experts = torch.zeros(
            self.num_experts, dtype=torch.float32, device=x.device
        )
        return zero_experts, zero_experts.clone(), zero_scalar, zero_scalar.clone()


__all__ = ["FFNExpertNode", "MoELayerNode", "SoftmaxGatingNode", "SparseTopKMoELayerNode"]
