from __future__ import annotations

from typing import Any, Literal, cast
import torch
from torch import Tensor

from neubau.node_types.base_node import Node, Schema
from neubau.utils import (
    ActivationName,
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
        activation: ActivationName = "gelu",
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
            raise ValueError(f"gating_node d_model {self.gating_node.d_model} does not match " f"{int(d_model)}")
        if self.gating_node.num_experts != int(num_experts):
            raise ValueError(
                f"gating_node num_experts {self.gating_node.num_experts} does not match " f"{int(num_experts)}"
            )
        if len(self.expert_nodes) != int(num_experts):
            raise ValueError(f"expected {int(num_experts)} expert nodes, got {len(self.expert_nodes)}")
        for expert_index, expert in enumerate(self.expert_nodes):
            expert_d_model = getattr(expert, "d_model", None)
            if expert_d_model != int(d_model):
                raise ValueError(f"expert {expert_index} d_model {expert_d_model!r} does not match " f"{int(d_model)}")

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
    """Top-k MoE layer with sparse per-token expert dispatch.

    ``dispatch`` selects how tokens reach their experts; both give the same result up to
    rounding:

    - ``"grouped"`` (default): the token-expert pairs are sorted by expert, so each expert's
      tokens form one contiguous block. When every expert is a plain :class:`FFNExpertNode`
      with the same settings and the device and dtype allow it (CPU in float32 or bfloat16,
      CUDA in bfloat16 on compute capability 8.0 or newer, ``d_model`` and ``d_ff`` a multiple
      of 16 bytes), all experts run in two grouped matrix multiplications
      (``torch.nn.functional.grouped_mm``) on their weights stacked for the call. Each expert
      keeps its own parameters, so persistence, freezing and adding experts work as before;
      the experts' module forward and its hooks are bypassed on that path. Otherwise each
      expert runs on its block, with one host synchronisation per call instead of one per
      expert.
    - ``"loop"``: each expert gathers and runs its own tokens in turn, as in NEUBAU 0.1.0.
    """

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
        dispatch: Literal["grouped", "loop"] = "grouped",
    ) -> None:
        """Create a top-k MoE layer."""

        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        self.top_k = int(top_k)
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must be in [1, {self.num_experts}], got {self.top_k}")
        if dispatch not in ("grouped", "loop"):
            raise ValueError(f"dispatch must be 'grouped' or 'loop', got {dispatch!r}")
        super().__init__(name=name, gating_node=gating_node, expert_nodes=expert_nodes)
        self._validate_moe_children(d_model=self.d_model, num_experts=self.num_experts)
        self.type = "sparse_topk_moe_layer"
        self.capacity_factor = float(capacity_factor)
        self.input_jitter_eps = input_jitter_eps
        self.dispatch: Literal["grouped", "loop"] = dispatch

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted sparse MoE configuration."""

        return {
            "d_model": self.d_model,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "capacity_factor": self.capacity_factor,
            "input_jitter_eps": self.input_jitter_eps,
            "dispatch": self.dispatch,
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
            dispatch=payload.get("dispatch", "grouped"),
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
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must be a " f"torch.Tensor, got {type(pad_mask)!r}"
                )
            if pad_mask.dtype != torch.bool:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must have " f"dtype=bool, got {pad_mask.dtype}"
                )
            expected_shape = tuple(x.shape[:-1])
            if tuple(pad_mask.shape) != expected_shape:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask must have shape "
                    f"{expected_shape}, got {tuple(pad_mask.shape)}"
                )
            if pad_mask.device != x.device:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} pad_mask is on " f"{pad_mask.device}, expected {x.device}"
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

        if self.dispatch == "grouped":
            routed_output = self._dispatch_grouped(routed_x, flat_indices, flat_values, capacity)
        else:
            routed_output = self._dispatch_loop(routed_x, flat_indices, flat_values, capacity)

        # Assemble router auxiliary statistics over the valid tokens
        stats: tuple[Tensor, ...] = ()
        if return_router_stats:
            stats = self._router_stats(scores=weights, logits=logits, top_indices=top_indices)

        if valid_rows is None:
            output = routed_output.reshape(*lead_shape, x.shape[-1])
        else:
            zero_output = torch.zeros_like(flat_x) + flat_x.reshape(-1)[:0].sum()
            filled = zero_output.index_copy(0, valid_rows, routed_output)
            output = filled.reshape(*lead_shape, x.shape[-1])
        if return_router_stats:
            return (output, *stats)
        return (output,)

    def _dispatch_loop(
        self, routed_x: Tensor, flat_indices: Tensor, flat_values: Tensor, capacity: int | None
    ) -> Tensor:
        """Run each expert in turn on the tokens routed to it, as NEUBAU 0.1.0 did.

        ``flat_indices`` and ``flat_values`` are the ``(num_tokens, top_k)`` chosen experts and
        their combine weights; the result is the weighted sum of expert outputs per token.
        """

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
            weighted = expert_output * row_weights.to(expert_output.dtype).unsqueeze(-1)
            # Under autocast the expert output can be bfloat16 while the tokens are float32
            routed_output.index_add_(0, token_rows, weighted.to(routed_output.dtype))
        return routed_output

    def _dispatch_grouped(
        self, routed_x: Tensor, flat_indices: Tensor, flat_values: Tensor, capacity: int | None
    ) -> Tensor:
        """Sort the token-expert pairs by expert and run the experts on contiguous blocks.

        Same inputs and result as :meth:`_dispatch_loop`. With a capacity limit, each expert
        keeps its highest-weight pairs, as the loop does; pairs of equal weight may resolve
        differently.
        """

        # Flatten the top-k choices into token-expert pairs, token by token
        num_tokens, k = flat_indices.shape
        expert_ids = flat_indices.reshape(-1)
        pair_weights = flat_values.reshape(-1)
        token_ids = torch.arange(num_tokens, device=routed_x.device).repeat_interleave(k)

        # Order the pairs by expert, keeping token order (or, with a capacity, weight order) within one
        if capacity is None:
            order = torch.argsort(expert_ids, stable=True)
        else:
            by_weight = torch.argsort(pair_weights, descending=True, stable=True)
            order = by_weight.index_select(0, torch.argsort(expert_ids.index_select(0, by_weight), stable=True))
        expert_ids = expert_ids.index_select(0, order)
        counts = torch.bincount(expert_ids, minlength=len(self.expert_nodes))

        # Drop the pairs beyond each expert's capacity
        if capacity is not None:
            block_starts = torch.cumsum(counts, dim=0) - counts
            rank_in_expert = torch.arange(order.numel(), device=order.device) - block_starts.index_select(0, expert_ids)
            kept = (rank_in_expert < capacity).nonzero(as_tuple=False).flatten()
            order = order.index_select(0, kept)
            expert_ids = expert_ids.index_select(0, kept)
            counts = counts.clamp(max=capacity)

        # Core computation
        token_ids = token_ids.index_select(0, order)
        expert_input = routed_x.index_select(0, token_ids)
        compute_dtype = self._grouped_mm_dtype(routed_x)
        if compute_dtype is None:
            expert_output = self._run_expert_blocks(expert_input, counts)
        else:
            expert_output = self._run_experts_grouped(expert_input, expert_ids, counts, compute_dtype)

        # Combine the weighted expert outputs per token
        weights = pair_weights.index_select(0, order).to(expert_output.dtype).unsqueeze(-1)
        routed_output = torch.zeros_like(routed_x)
        routed_output.index_add_(0, token_ids, (expert_output * weights).to(routed_output.dtype))
        return routed_output

    def _grouped_mm_dtype(self, x: Tensor) -> torch.dtype | None:
        """Return the dtype for grouped matrix multiplications over the experts, or None.

        None means the experts run one block at a time: they are not all plain
        :class:`FFNExpertNode` with the same settings, or the device, dtype or sizes are not
        supported by ``torch.nn.functional.grouped_mm``.
        """

        # Every expert must be a plain two-layer FFN expert with the same settings
        experts = self.expert_nodes
        first = experts[0]
        for expert in experts:
            if type(expert) is not FFNExpertNode or not _is_plain_ffn(expert.model):
                return None
        reference = cast(FFNExpertNode, first)
        settings = (reference.d_ff, reference.activation, reference.dropout_p)
        if any(
            (
                cast(FFNExpertNode, expert).d_ff,
                cast(FFNExpertNode, expert).activation,
                cast(FFNExpertNode, expert).dropout_p,
            )
            != settings
            for expert in experts
        ):
            return None

        # The matrix multiplications run in the autocast dtype when autocast is on
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            dtype = torch.get_autocast_dtype(device_type)
        else:
            dtype = x.dtype
            parameters = (
                parameter for expert in experts for parameter in cast(torch.nn.Module, expert.model).parameters()
            )
            if any(parameter.dtype != dtype for parameter in parameters):
                return None

        # Devices, dtypes and row sizes the grouped kernels accept
        if device_type == "cuda":
            if dtype != torch.bfloat16 or torch.cuda.get_device_capability(x.device) < (8, 0):
                return None
        elif device_type != "cpu" or dtype not in (torch.float32, torch.bfloat16):
            return None
        if dtype != torch.bfloat16 and torch.compiler.is_compiling():
            # torch.compile traces grouped_mm with a meta function that accepts only bfloat16
            return None
        if (reference.d_model * dtype.itemsize) % 16 or (reference.d_ff * dtype.itemsize) % 16:
            return None
        return dtype

    def _run_expert_blocks(self, expert_input: Tensor, counts: Tensor) -> Tensor:
        """Run each expert's own module on its contiguous block of rows, in expert order."""

        blocks = torch.split(expert_input, counts.tolist())
        outputs = [expert(block)[0] for expert, block in zip(self.expert_nodes, blocks, strict=True) if block.shape[0]]
        if not outputs:
            return torch.zeros_like(expert_input)
        return torch.cat(outputs, dim=0)

    def _run_experts_grouped(
        self, expert_input: Tensor, expert_ids: Tensor, counts: Tensor, dtype: torch.dtype
    ) -> Tensor:
        """Run every expert at once: two grouped matrix multiplications over stacked weights.

        ``expert_input`` holds each expert's rows as one contiguous block, in expert order, and
        ``expert_ids`` the expert of each row. The weights are stacked for this call only; each
        expert keeps its own parameters, which receive their own gradients.
        """

        # Stack the experts' weights as (num_experts, out_features, in_features)
        modules = [cast(torch.nn.Sequential, expert.model) for expert in self.expert_nodes]
        first_layers = [cast(torch.nn.Linear, module[0]) for module in modules]
        second_layers = [cast(torch.nn.Linear, module[3]) for module in modules]
        first_weight = torch.stack([layer.weight for layer in first_layers]).to(dtype)
        first_bias = torch.stack([cast(Tensor, layer.bias) for layer in first_layers]).to(dtype)
        second_weight = torch.stack([layer.weight for layer in second_layers]).to(dtype)
        second_bias = torch.stack([cast(Tensor, layer.bias) for layer in second_layers]).to(dtype)

        # Core computation: Linear, the experts' activation and dropout, Linear
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        hidden = torch.nn.functional.grouped_mm(expert_input.to(dtype), first_weight.transpose(-2, -1), offs=offsets)
        hidden = hidden + first_bias.index_select(0, expert_ids)
        hidden = modules[0][2](modules[0][1](hidden))
        output = torch.nn.functional.grouped_mm(hidden, second_weight.transpose(-2, -1), offs=offsets)
        return output + second_bias.index_select(0, expert_ids)

    def _router_stats(
        self, *, scores: Tensor, logits: Tensor, top_indices: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute (importance, selected, z_loss, entropy) over routed tokens.

        ``scores`` are the full softmax probabilities ``[num_tokens, num_experts]``
        and ``logits`` the matching raw router logits.
        """

        device = scores.device
        importance = scores.sum(dim=0).to(dtype=torch.float32)
        selected = torch.zeros(self.num_experts, dtype=torch.float32, device=device).scatter_add_(
            0,
            top_indices.reshape(-1),
            torch.ones(top_indices.numel(), dtype=torch.float32, device=device),
        )
        z_loss = torch.square(torch.logsumexp(logits.float(), dim=-1)).mean()
        entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1).mean()
        return importance, selected, z_loss, entropy

    def _zero_router_stats(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return zero router statistics that preserve an autograd edge."""

        zero_scalar = x.reshape(-1)[:0].sum().float()
        zero_experts = torch.zeros(self.num_experts, dtype=torch.float32, device=x.device)
        return zero_experts, zero_experts.clone(), zero_scalar, zero_scalar.clone()


def _is_plain_ffn(module: Any) -> bool:
    """Return whether ``module`` is the ``Linear, activation, Dropout, Linear`` stack of an FFN expert."""

    return (
        isinstance(module, torch.nn.Sequential)
        and len(module) == 4
        and isinstance(module[0], torch.nn.Linear)
        and isinstance(module[2], torch.nn.Dropout)
        and isinstance(module[3], torch.nn.Linear)
        and module[0].bias is not None
        and module[3].bias is not None
    )


__all__ = ["FFNExpertNode", "MoELayerNode", "SoftmaxGatingNode", "SparseTopKMoELayerNode"]
