from __future__ import annotations

from typing import Any, Literal
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list, get_activation_module, validate_activation_name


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

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Return softmax routing probabilities."""

        if self.model is None:
            raise ValueError(f"SoftmaxGatingNode {self.name!r} has no model")
        logits = self.model(x)
        if self.use_noisy_gating and self.model.training:
            logits = logits + torch.randn_like(logits) * 1e-2
        return (torch.softmax(logits, dim=-1),)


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
        self.expert_nodes = list(expert_nodes)
        self.rebuild_model()
        self.trainable = True

    def rebuild_model(self) -> None:
        """Rebuild the aggregate `ModuleDict` from live child modules.

        Must be called after mutating `gating_node` or `expert_nodes` so the
        aggregate module never references stale expert/gating submodules.
        """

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


class SparseTop2MoELayerNode(MoELayerNode):
    """Top-2 MoE layer with dense execution and sparse combine weights."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_experts: int,
        capacity_factor: float = 1.25,
        gating_node: SoftmaxGatingNode,
        expert_nodes: list[Node],
        input_jitter_eps: float | None = None,
    ) -> None:
        """Create a top-2 MoE layer."""

        super().__init__(name=name, gating_node=gating_node, expert_nodes=expert_nodes)
        self.type = "sparse_top2_moe_layer"
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.capacity_factor = float(capacity_factor)
        self.input_jitter_eps = input_jitter_eps

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted sparse MoE configuration."""

        return {
            "d_model": self.d_model,
            "num_experts": self.num_experts,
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
    ) -> SparseTop2MoELayerNode:
        """Rebuild a top-2 MoE layer from config and reconstructed children."""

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
            capacity_factor=float(payload.get("capacity_factor", 1.25)),
            gating_node=gating_node,
            expert_nodes=children[1:],
            input_jitter_eps=payload.get("input_jitter_eps"),
        )

    def __call__(self, x: Tensor, pad_mask: Tensor | None = None) -> tuple[Tensor, ...]:
        """Apply top-2 routing with dense expert execution."""

        _ = pad_mask
        if self.input_jitter_eps is not None and self.input_jitter_eps > 0:
            x = x + torch.randn_like(x) * float(self.input_jitter_eps)
        weights = self.gating_node(x)[0]
        top_values, top_indices = torch.topk(weights, k=min(2, weights.shape[-1]), dim=-1)
        sparse_weights = torch.zeros_like(weights).scatter(-1, top_indices, top_values)
        sparse_weights = sparse_weights / sparse_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        expert_outputs = torch.stack([expert(x)[0] for expert in self.expert_nodes], dim=-2)
        return ((expert_outputs * sparse_weights.unsqueeze(-1)).sum(dim=-2),)


__all__ = ["FFNExpertNode", "MoELayerNode", "SoftmaxGatingNode", "SparseTop2MoELayerNode"]
