from __future__ import annotations

from typing import Any, Literal, cast

import torch
from torch import Tensor

from baukasten_core.node_types.base_node import (
    Node,
    Schemas,
    validate_batch_sequence_hidden,
    validate_batch_sequence_mask,
    validate_causal_mask,
)
from baukasten_core.node_types.moe import SoftmaxGatingNode
from baukasten_core.node_types.transformer_blocks import CausalEncoderLayer, EncoderLayer
from baukasten_core.utils import ensure_int_list, resolve_router_dtype


Activation = Literal["relu", "gelu"]
RouterDType = Literal["fp32", "fp64"]


def _masked_sequence_mean(x: Tensor, pad_mask: Tensor) -> Tensor:
    """Mean-pool valid sequence positions for sequence-level routing."""

    valid = (~pad_mask.bool()).unsqueeze(-1).to(dtype=x.dtype)
    denom = valid.sum(dim=1).clamp(min=1.0)
    return (x * valid).sum(dim=1) / denom


class SparseTopKEncoderPopulationLayerNode(EncoderLayer):
    """Sequence-routed population layer using globally shared encoder experts.

    Each forward pass routes every sequence item to ``top_k`` full Transformer
    encoder experts. Experts process full sequences, and selected outputs are
    mixed with normalized router probabilities.
    """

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
        activation: Activation = "gelu",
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
        self.activation: Activation = activation
        self.router_dtype = router_dtype
        self.use_noisy_gating = bool(use_noisy_gating)

        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must be in [1, {self.num_experts}], got {self.top_k}")
        if self.activation not in {"relu", "gelu"}:
            raise ValueError(f"activation must be 'relu' or 'gelu', got {self.activation!r}")

        self.gating_node = gating_node or SoftmaxGatingNode(
            name=f"{name}_gate",
            d_model=self.d_model,
            num_experts=self.num_experts,
            router_dtype=self.router_dtype,
            use_noisy_gating=self.use_noisy_gating,
        )
        self.gating_node.schema_reuse = "tolerant"
        self.expert_nodes: list[EncoderLayer] = (
            list(expert_nodes) if expert_nodes is not None else []
        )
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

    def _validate_population_children(self) -> None:
        """Validate router and expert dimensions against this coordinator."""

        if self.gating_node.d_model != self.d_model:
            raise ValueError(
                f"gating_node d_model {self.gating_node.d_model} does not match {self.d_model}"
            )
        if self.gating_node.num_experts != self.num_experts:
            raise ValueError(
                f"gating_node num_experts {self.gating_node.num_experts} does not match "
                f"{self.num_experts}"
            )
        if len(self.expert_nodes) != self.num_experts:
            raise ValueError(
                f"expected {self.num_experts} expert nodes, got {len(self.expert_nodes)}"
        )
        for expert_index, expert_node in enumerate(self.expert_nodes):
            expert_d_model = expert_node.d_model
            if expert_d_model != self.d_model:
                raise ValueError(
                    f"expert {expert_index} d_model {expert_d_model} does not match {self.d_model}"
                )

    def rebuild_model(self) -> None:
        """Expose child trainables as an aggregate module for checkpoints."""

        modules = torch.nn.ModuleDict()
        if self.gating_node.model is not None:
            modules["gate"] = self.gating_node.model
        for expert_index, expert_node in enumerate(self.expert_nodes):
            if expert_node.model is not None:
                modules[f"expert_{expert_index}"] = expert_node.model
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
            activation=cast(Activation, str(payload["activation"])),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
            gating_node=gate,
            expert_nodes=[cast(EncoderLayer, expert) for expert in experts],
        )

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
                f"{self.__class__.__name__} '{self.name}' expects 2 inputs: x, src_pad_mask. "
                f"Got {len(schemas)}"
            )
        x_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects x schema [seq_len, d_model], "
                f"got {x_schema}"
            )
        if int(x_schema[1]) != self.d_model:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expected d_model={self.d_model} "
                f"but got {x_schema[1]}"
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

        batch_size, _seq_len, _hidden = validate_batch_sequence_hidden(
            x, name="x", d_model=self.d_model
        )
        validate_batch_sequence_mask(
            src_pad_mask,
            name="src_pad_mask",
            batch_size=batch_size,
            seq_len=int(x.shape[1]),
        )

        router_input = _masked_sequence_mean(x, src_pad_mask)
        scores, logits = self._router_scores_and_logits(router_input)
        topk_probs, topk_indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=True)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-20)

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
            output.index_add_(
                0, rows, expert_output * weights.to(expert_output.dtype).view(-1, 1, 1)
            )

        importance = scores.sum(dim=0).to(dtype=torch.float32)
        selected = torch.zeros(
            self.num_experts, dtype=torch.float32, device=x.device
        ).scatter_add_(
            0,
            topk_indices.reshape(-1),
            torch.ones(batch_size * self.top_k, dtype=torch.float32, device=x.device),
        )
        z_loss = torch.square(torch.logsumexp(logits.float(), dim=-1)).mean()
        entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1).mean()
        return output.to(dtype=x.dtype), importance, selected, z_loss, entropy


class SparseTopKCausalEncoderPopulationLayerNode(
    SparseTopKEncoderPopulationLayerNode, CausalEncoderLayer
):
    """Per-token routed population layer with full causal experts."""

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
        activation: Activation = "gelu",
        router_dtype: RouterDType | None = "fp32",
        use_noisy_gating: bool = False,
        gating_node: SoftmaxGatingNode | None = None,
        expert_nodes: list[CausalEncoderLayer] | None = None,
    ) -> None:
        """Create a causal routed encoder population layer."""

        super().__init__(
            name=name,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_experts=num_experts,
            top_k=top_k,
            dropout_p=dropout_p,
            activation=activation,
            router_dtype=router_dtype,
            use_noisy_gating=use_noisy_gating,
            gating_node=gating_node,
            expert_nodes=expert_nodes,  # type: ignore[arg-type]
        )
        self.type = "sparse_topk_causal_encoder_population_layer"
        if expert_nodes is None:
            self.expert_nodes = [
                CausalEncoderLayer(
                    name=f"{name}_expert_{expert_index}",
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    d_ff=self.d_ff,
                    attention_dropout_p=self.dropout_p,
                    ffn_dropout_p=self.dropout_p,
                    activation=cast(Activation, self.activation),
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
        """Rebuild a causal population layer with persisted children."""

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
            activation=cast(Activation, str(payload["activation"])),
            router_dtype=payload.get("router_dtype"),
            use_noisy_gating=bool(payload.get("use_noisy_gating", False)),
            gating_node=gate,
            expert_nodes=[cast(CausalEncoderLayer, expert) for expert in experts],
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure hidden-state, pad-mask, and causal-mask schemas."""

        schemas = [ensure_int_list(schema) for schema in input_schemas]
        if len(schemas) != 3:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects 3 inputs: x, src_pad_mask, "
                f"causal_mask. Got {len(schemas)}"
            )
        x_schema, mask_schema, causal_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects x schema [seq_len, d_model], "
                f"got {x_schema}"
            )
        seq_len = int(x_schema[0])
        if int(x_schema[1]) != self.d_model:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expected d_model={self.d_model} "
                f"but got {x_schema[1]}"
            )
        if mask_schema != [seq_len]:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects src_pad_mask schema "
                f"{[seq_len]} but got {mask_schema}"
            )
        if causal_schema != [seq_len, seq_len]:
            raise ValueError(
                f"{self.__class__.__name__} '{self.name}' expects causal_mask schema "
                f"{[seq_len, seq_len]} but got {causal_schema}"
            )

        self.gating_node.configure_from_schema(x_schema)
        for expert_node in self.expert_nodes:
            expert_node.configure_from_schemas([x_schema, mask_schema, [seq_len, seq_len]])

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
        """Run one selected causal expert on a batch subset."""

        if causal_mask is None:
            raise ValueError("causal_mask is required for causal population experts")
        return cast(CausalEncoderLayer, expert_node)(x, pad_mask, causal_mask)[0]

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        src_pad_mask: Tensor,
        causal_mask: Tensor,
    ) -> tuple[Tensor, ...]:
        """Route valid tokens to full causal experts and mix token outputs."""

        batch_size, seq_len, _hidden = validate_batch_sequence_hidden(
            x, name="x", d_model=self.d_model
        )
        validate_batch_sequence_mask(
            src_pad_mask,
            name="src_pad_mask",
            batch_size=batch_size,
            seq_len=seq_len,
        )
        validate_causal_mask(causal_mask, tgt_len=seq_len)

        valid_mask = ~src_pad_mask
        valid_coordinates = valid_mask.nonzero(as_tuple=False)
        if valid_coordinates.numel() == 0:
            zero_scalar = x.reshape(-1)[:0].sum().float()
            zero_experts = torch.zeros(
                self.num_experts, dtype=torch.float32, device=x.device
            )
            return (
                torch.zeros_like(x) + x.reshape(-1)[:0].sum(),
                zero_experts,
                zero_experts.clone(),
                zero_scalar,
                zero_scalar.clone(),
            )

        router_input = x[valid_mask]
        scores, logits = self._router_scores_and_logits(router_input)
        topk_probs, topk_indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=True)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-20)

        output = torch.zeros_like(x)
        for expert_index, expert_node in enumerate(self.expert_nodes):
            route_positions = topk_indices == expert_index
            routed_tokens = route_positions.any(dim=-1)
            rows = torch.unique(valid_coordinates[routed_tokens, 0], sorted=True)
            if rows.numel() == 0:
                continue
            expert_input = x.index_select(0, rows)
            expert_mask = src_pad_mask.index_select(0, rows)
            expert_output = self._expert_output(
                expert_node, expert_input, expert_mask, causal_mask
            )
            token_coordinates = valid_coordinates[routed_tokens]
            token_weights = torch.where(
                route_positions[routed_tokens],
                topk_probs[routed_tokens],
                torch.zeros_like(topk_probs[routed_tokens]),
            ).sum(dim=-1)
            local_rows = torch.searchsorted(rows, token_coordinates[:, 0].contiguous())
            weights = torch.zeros(
                (rows.numel(), seq_len), dtype=topk_probs.dtype, device=x.device
            )
            weights.index_put_(
                (local_rows, token_coordinates[:, 1]), token_weights, accumulate=True
            )
            output.index_add_(
                0, rows, expert_output * weights.to(expert_output.dtype).unsqueeze(-1)
            )

        importance = scores.sum(dim=0).to(dtype=torch.float32)
        selected = torch.zeros(
            self.num_experts, dtype=torch.float32, device=x.device
        ).scatter_add_(
            0,
            topk_indices.reshape(-1),
            torch.ones(
                valid_coordinates.shape[0] * self.top_k,
                dtype=torch.float32,
                device=x.device,
            ),
        )
        z_loss = torch.square(torch.logsumexp(logits.float(), dim=-1)).mean()
        entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1).mean()
        return output.to(dtype=x.dtype), importance, selected, z_loss, entropy


__all__ = [
    "SparseTopKCausalEncoderPopulationLayerNode",
    "SparseTopKEncoderPopulationLayerNode",
]
