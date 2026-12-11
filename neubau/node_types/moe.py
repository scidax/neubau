from __future__ import annotations

from typing import Any, ClassVar, Literal, cast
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
        router_dtype: RouterDType | None = "fp32",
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


RouterDType = Literal["fp32", "fp64"]
DispatchName = Literal["grouped", "loop"]
DISPATCH_NAMES: tuple[DispatchName, ...] = ("grouped", "loop")


def validate_dispatch(dispatch: Any) -> DispatchName:
    """Return ``dispatch`` if it names an expert dispatch of :class:`SparseTopKMoELayerNode`."""

    if dispatch not in DISPATCH_NAMES:
        raise ValueError(f"dispatch must be 'grouped' or 'loop', got {dispatch!r}")
    return cast(DispatchName, dispatch)


class SparseTopKMoELayerNode(MoELayerNode):
    """Top-k MoE layer with sparse per-token expert dispatch.

    ``dispatch`` selects how tokens reach their experts:

    - ``"grouped"`` (default): the token-expert pairs are sorted by expert, so each expert's
      tokens form one contiguous block, and each expert runs its own module on its block.
      When every expert is a plain :class:`FFNExpertNode` with the same settings and the
      computation runs in bfloat16 (CPU, or CUDA with compute capability 8.0 or newer, with
      ``d_model`` and ``d_ff`` multiples of 8), all experts instead run in two grouped matrix
      multiplications (``torch.nn.functional.grouped_mm``) on their weights stacked for the
      call. Each expert keeps its own parameters, so persistence, freezing and adding experts
      work as before. That path computes the experts' ``Linear``, activation, ``Dropout``,
      ``Linear`` stack itself, so it is taken only while the experts' modules run their own
      class's ``forward`` with no module hooks, and their activation and dropout (including
      train or eval mode) agree; otherwise the experts run block by block. Each call stacks
      the expert weights and keeps the bfloat16 stack for the backward pass,
      ``2 * num_experts * d_model * d_ff * 2`` bytes, so a mixture that several layers share
      keeps one copy per layer; under autocast ``"loop"`` keeps one copy per forward pass,
      from autocast's cast cache (see the architecture notes for measured sizes). The grouped
      dispatch synchronises with the host once per call, to read how many pairs each expert
      received.
    - ``"loop"``: each expert gathers and runs its own tokens in turn, as in NEUBAU 0.1.0,
      with one host synchronisation per expert.

    Both select the same pairs, also at capacity, and give the same outputs and gradients up
    to rounding; experts that receive no tokens get no gradient in either. With dropout in
    training the two draw different masks, so their outputs and the random state after the
    layer differ. A pad mask adds one host synchronisation to either.

    ``dispatch`` is a run setting: a network that sets it
    (:meth:`~neubau.network.Network.set_run_settings`) saves it with the network, and it is no
    part of the layer's state ID.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {"dispatch": "grouped"}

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
        dispatch: DispatchName = "grouped",
    ) -> None:
        """Create a top-k MoE layer."""

        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        if self.num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {self.num_experts}")
        self.top_k = int(top_k)
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(f"top_k must be in [1, {self.num_experts}], got {self.top_k}")
        self.dispatch = dispatch
        super().__init__(name=name, gating_node=gating_node, expert_nodes=expert_nodes)
        self._validate_moe_children(d_model=self.d_model, num_experts=self.num_experts)
        self.type = "sparse_topk_moe_layer"
        self.capacity_factor = float(capacity_factor)
        self.input_jitter_eps = input_jitter_eps

    @property
    def dispatch(self) -> DispatchName:
        """How tokens reach their experts, ``"grouped"`` or ``"loop"``; see the class docstring."""

        return self._dispatch

    @dispatch.setter
    def dispatch(self, value: DispatchName) -> None:
        self._dispatch = validate_dispatch(value)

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
        tokens an expert may accept: an expert at capacity keeps the tokens with
        the highest combine weight, then the highest router probability, then
        the earliest, and drops the rest. Input jitter is applied only during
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
            routed_x = flat_x.index_select(0, valid_rows)
        if routed_x.shape[0] == 0:
            # No token to route (all padded, or an empty input): zero output and statistics,
            # where means over no tokens would be NaN. The empty reduction keeps an autograd
            # edge without reading padded values.
            zeros = torch.zeros_like(x) + x.reshape(-1)[:0].sum()
            if return_router_stats:
                return (zeros, *self._zero_router_stats(x))
            return (zeros,)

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
        top_probs, top_indices = torch.topk(weights, k=k, dim=-1)
        top_values = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Flatten leading dims to a token axis for scatter/gather dispatch
        num_tokens = int(routed_x.shape[0])
        flat_indices = top_indices.reshape(num_tokens, k)
        flat_values = top_values.reshape(num_tokens, k)
        flat_probs = top_probs.reshape(num_tokens, k)

        # Per-expert capacity: 0 or negative disables dropping
        capacity = (
            int((self.capacity_factor * num_tokens * k) // max(num_experts, 1) + 1)
            if self.capacity_factor > 0
            else None
        )

        if self.dispatch == "grouped":
            routed_output = self._dispatch_grouped(routed_x, flat_indices, flat_values, flat_probs, capacity)
        else:
            routed_output = self._dispatch_loop(routed_x, flat_indices, flat_values, flat_probs, capacity)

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
        self,
        routed_x: Tensor,
        flat_indices: Tensor,
        flat_values: Tensor,
        flat_probs: Tensor,
        capacity: int | None,
    ) -> Tensor:
        """Run each expert in turn on the tokens routed to it, as NEUBAU 0.1.0 did.

        ``flat_indices``, ``flat_values`` and ``flat_probs`` are the ``(num_tokens, top_k)``
        chosen experts, their combine weights and their router probabilities; the result is
        the weighted sum of expert outputs per token.
        """

        routed_output = torch.zeros_like(routed_x)
        for expert_index, expert in enumerate(self.expert_nodes):
            selected = flat_indices == expert_index
            token_rows = selected.any(dim=-1).nonzero(as_tuple=False).flatten()
            if token_rows.numel() == 0:
                continue
            selected_rows = selected.index_select(0, token_rows)
            # Combine weight this expert contributes to each selected token
            row_weights = torch.where(
                selected_rows,
                flat_values.index_select(0, token_rows),
                torch.zeros_like(flat_values.index_select(0, token_rows)),
            ).sum(dim=-1)
            # Enforce capacity by keeping the highest-ranked tokens
            if capacity is not None and token_rows.numel() > capacity:
                row_probs = torch.where(
                    selected_rows,
                    flat_probs.index_select(0, token_rows),
                    torch.zeros_like(flat_probs.index_select(0, token_rows)),
                ).sum(dim=-1)
                keep = _capacity_order(row_weights, row_probs)[:capacity]
                token_rows = token_rows.index_select(0, keep)
                row_weights = row_weights.index_select(0, keep)
            expert_input = routed_x.index_select(0, token_rows)
            expert_output = expert(expert_input)[0]
            weighted = expert_output * row_weights.to(expert_output.dtype).unsqueeze(-1)
            # Under autocast the expert output can be bfloat16 while the tokens are float32
            routed_output.index_add_(0, token_rows, weighted.to(routed_output.dtype))
        return routed_output

    def _dispatch_grouped(
        self,
        routed_x: Tensor,
        flat_indices: Tensor,
        flat_values: Tensor,
        flat_probs: Tensor,
        capacity: int | None,
    ) -> Tensor:
        """Sort the token-expert pairs by expert and run the experts on contiguous blocks.

        Same inputs and result as :meth:`_dispatch_loop`, including which pairs each expert
        keeps at capacity.
        """

        # Flatten the top-k choices into token-expert pairs, token by token
        num_tokens, k = flat_indices.shape
        expert_ids = flat_indices.reshape(-1)
        pair_weights = flat_values.reshape(-1)
        token_ids = torch.arange(num_tokens, device=routed_x.device).repeat_interleave(k)

        # Order the pairs by expert, keeping token order (or, with a capacity, rank order) within one
        if capacity is None:
            order = torch.argsort(expert_ids, stable=True)
        else:
            by_rank = _capacity_order(pair_weights, flat_probs.reshape(-1))
            order = by_rank.index_select(0, torch.argsort(expert_ids.index_select(0, by_rank), stable=True))
        expert_ids = expert_ids.index_select(0, order)
        counts = torch.zeros(len(self.expert_nodes), dtype=torch.long, device=expert_ids.device)
        counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids))
        # The one host synchronisation: block sizes, and which experts get no pairs
        counts_list = cast(list[int], counts.tolist())

        # Drop the pairs beyond each expert's capacity
        if capacity is not None and max(counts_list) > capacity:
            block_starts = torch.cumsum(counts, dim=0) - counts
            rank_in_expert = torch.arange(order.numel(), device=order.device) - block_starts.index_select(0, expert_ids)
            counts = counts.clamp(max=capacity)
            counts_list = [min(count, capacity) for count in counts_list]
            # A stable sort moves the kept pairs to the front in their order, without another synchronisation
            kept = torch.argsort((rank_in_expert >= capacity).to(torch.int32), stable=True)[: sum(counts_list)]
            order = order.index_select(0, kept)
            expert_ids = expert_ids.index_select(0, kept)

        # Core computation
        token_ids = token_ids.index_select(0, order)
        expert_input = routed_x.index_select(0, token_ids)
        compute_dtype = self._grouped_mm_dtype(routed_x)
        if compute_dtype is None:
            expert_output = self._run_expert_blocks(expert_input, counts_list)
        else:
            expert_output = self._run_experts_grouped(expert_input, counts, counts_list, compute_dtype)

        # Combine the weighted expert outputs per token
        weights = pair_weights.index_select(0, order).to(expert_output.dtype).unsqueeze(-1)
        routed_output = torch.zeros_like(routed_x)
        routed_output.index_add_(0, token_ids, (expert_output * weights).to(routed_output.dtype))
        return routed_output

    def _grouped_mm_dtype(self, x: Tensor) -> torch.dtype | None:
        """Return the dtype for grouped matrix multiplications over the experts, or None.

        None means the experts run one block at a time: they are not all plain
        :class:`FFNExpertNode` with the same settings whose modules run their own forward
        without hooks, the computation does not run in bfloat16, or the device or sizes are
        not supported by ``torch.nn.functional.grouped_mm``.
        """

        # Every expert must be a plain two-layer FFN expert with the same settings
        if not hasattr(torch.nn.functional, "grouped_mm") or _global_module_hooks():
            return None
        experts = self.expert_nodes
        settings = {
            _grouped_ffn_settings(expert.model) if type(expert) is FFNExpertNode else None for expert in experts
        }
        if len(settings) != 1 or None in settings:
            return None

        # The matrix multiplications run in the autocast dtype when autocast is on; autocast
        # leaves float64 alone
        device_type = x.device.type
        parameter_dtypes = {
            parameter.dtype for expert in experts for parameter in cast(torch.nn.Module, expert.model).parameters()
        }
        if torch.is_autocast_enabled(device_type):
            if torch.float64 in parameter_dtypes or x.dtype == torch.float64:
                return None
            dtype = torch.get_autocast_dtype(device_type)
        elif parameter_dtypes == {x.dtype}:
            dtype = x.dtype
        else:
            return None

        # Grouped kernels run in bfloat16 only: in float32 on CPU they are slower than the blocks
        if dtype != torch.bfloat16:
            return None
        if device_type == "cuda":
            if torch.version.hip is not None or torch.cuda.get_device_capability(x.device) < (8, 0):
                return None
        elif device_type != "cpu":
            return None
        reference = cast(FFNExpertNode, experts[0])
        if (reference.d_model * dtype.itemsize) % 16 or (reference.d_ff * dtype.itemsize) % 16:
            return None
        return dtype

    def _run_expert_blocks(self, expert_input: Tensor, counts: list[int]) -> Tensor:
        """Run each expert's own module on its contiguous block of rows, in expert order."""

        blocks = torch.split(expert_input, counts)
        outputs = [expert(block)[0] for expert, block in zip(self.expert_nodes, blocks, strict=True) if block.shape[0]]
        if not outputs:
            return torch.zeros_like(expert_input)
        return torch.cat(outputs, dim=0)

    def _run_experts_grouped(
        self, expert_input: Tensor, counts: Tensor, counts_list: list[int], dtype: torch.dtype
    ) -> Tensor:
        """Run every expert at once: two grouped matrix multiplications over stacked weights.

        ``expert_input`` holds each expert's rows as one contiguous block, in expert order, and
        ``counts`` (``counts_list`` on the host) the size of each block. The weights are
        stacked for this call only; each expert keeps its own parameters, which receive their
        own gradients. An expert without rows enters the stack detached, so it gets no
        gradient, as in the loop.
        """

        modules = [cast(torch.nn.Sequential, expert.model) for expert in self.expert_nodes]
        first_layers = [cast(torch.nn.Linear, module[0]) for module in modules]
        second_layers = [cast(torch.nn.Linear, module[3]) for module in modules]

        def used(tensor: Tensor, count: int) -> Tensor:
            return tensor if count else tensor.detach()

        # Stack the weights as (num_experts, out_features, in_features)
        first_weight = torch.stack([used(layer.weight, n) for layer, n in zip(first_layers, counts_list)]).to(dtype)
        second_weight = torch.stack([used(layer.weight, n) for layer, n in zip(second_layers, counts_list)]).to(dtype)

        # Core computation: Linear, the experts' activation and dropout, Linear
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        hidden = torch.nn.functional.grouped_mm(expert_input.to(dtype), first_weight.transpose(-2, -1), offs=offsets)
        hidden = hidden + _block_bias(first_layers, counts_list, dtype)
        hidden = modules[0][2](modules[0][1](hidden))
        output = torch.nn.functional.grouped_mm(hidden, second_weight.transpose(-2, -1), offs=offsets)
        return output + _block_bias(second_layers, counts_list, dtype)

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


def _capacity_order(combine_weights: Tensor, router_probs: Tensor) -> Tensor:
    """Return the order in which an expert keeps candidates when its capacity is reached.

    Candidates must be given in token order. The highest combine weight comes first; ties go
    to the higher router probability, which tells tokens apart when ``top_k=1`` makes every
    combine weight 1, and then to the earlier token.
    """

    by_prob = torch.argsort(router_probs, descending=True, stable=True)
    return by_prob.index_select(
        0, torch.argsort(combine_weights.index_select(0, by_prob), descending=True, stable=True)
    )


def _block_bias(layers: list[torch.nn.Linear], counts: list[int], dtype: torch.dtype) -> Tensor:
    """Return each layer's bias repeated over its expert's block of rows.

    Each bias is expanded over its block rather than gathered per row, so its gradient is a
    sum over the block with float32 accumulation, as in ``nn.Linear``, not bfloat16
    additions row by row.
    """

    return torch.cat(
        [
            (cast(Tensor, layer.bias) if count else cast(Tensor, layer.bias).detach()).to(dtype).expand(count, -1)
            for layer, count in zip(layers, counts, strict=True)
        ]
    )


def _runs_class_forward(module: torch.nn.Module, cls: type[torch.nn.Module]) -> bool:
    """Return whether ``module`` is a ``cls`` that runs ``cls.forward``, with no hooks."""

    return (
        isinstance(module, cls)
        and type(module).forward is cls.forward
        and "forward" not in module.__dict__
        and not (
            module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
        )
    )


def _grouped_ffn_settings(module: Any) -> tuple[Any, ...] | None:
    """Return the settings grouped kernels need to match across experts, or None.

    None unless ``module`` is the ``Linear, activation, Dropout, Linear`` stack of an
    :class:`FFNExpertNode` whose modules all run their own class's ``forward`` without hooks:
    the grouped path computes the stack itself and would skip anything else. A parametrised
    ``Linear`` qualifies, since its ``weight`` gives the parametrised value.
    """

    if not _runs_class_forward(module, torch.nn.Sequential) or type(module) is not torch.nn.Sequential:
        return None
    if len(module) != 4:
        return None
    first, activation, dropout, second = module
    if not (
        _runs_class_forward(first, torch.nn.Linear)
        and _runs_class_forward(second, torch.nn.Linear)
        and first.bias is not None
        and second.bias is not None
        and type(activation) in (torch.nn.ReLU, torch.nn.GELU)
        and _runs_class_forward(activation, type(activation))
        and type(dropout) is torch.nn.Dropout
        and _runs_class_forward(dropout, torch.nn.Dropout)
    ):
        return None
    return (
        first.in_features,
        first.out_features,
        type(activation),
        getattr(activation, "approximate", None),
        float(dropout.p),
        bool(dropout.training),
    )


def _global_module_hooks() -> bool:
    """Return whether global module hooks are registered, which the grouped path would skip."""

    module_module = torch.nn.modules.module
    return any(
        getattr(module_module, name, None)
        for name in (
            "_global_forward_hooks",
            "_global_forward_pre_hooks",
            "_global_backward_hooks",
            "_global_backward_pre_hooks",
        )
    )


__all__ = [
    "DISPATCH_NAMES",
    "DispatchName",
    "FFNExpertNode",
    "MoELayerNode",
    "RouterDType",
    "SoftmaxGatingNode",
    "SparseTopKMoELayerNode",
    "validate_dispatch",
]
