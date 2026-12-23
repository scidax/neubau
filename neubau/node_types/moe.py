from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal, cast
import contextlib
import functools
import weakref
import torch
from torch import Tensor

from neubau.node_types.base_node import (
    _FORWARD_PASS,
    _RUN_STATE,
    Node,
    Schema,
    _device_exists,
    _note_device_change,
    run_setting,
    validate_kv_cache,
)
from neubau.node_types.layer_modules import GatedFeedForward
from neubau.utils import (
    ActivationName,
    _is_traced,
    ensure_int_list,
    get_activation_module,
    resolve_router_dtype,
    validate_activation_name,
    validate_flag,
)


class FFNExpertNode(Node):
    """Feed-forward expert used by MoE-style nodes.

    The expert is a dense feed-forward layer, ``Linear, activation, Dropout, Linear``, or with
    ``gated_ffn=True`` a :class:`~neubau.node_types.layer_modules.GatedFeedForward`,
    ``down(act(gate(x)) * up(x))`` with the dropout on the product, which is SwiGLU with
    ``activation="silu"``, as in the feed-forward layers of Llama-style models.
    ``ffn_bias=False`` leaves out the biases of both projections. The two options are those of
    the same names of :class:`~neubau.node_types.EncoderLayer`, and the expert saves each only
    where it is set, so experts saved before load unchanged.
    """

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        d_ff: int,
        dropout_p: float = 0.0,
        activation: ActivationName = "gelu",
        gated_ffn: bool = False,
        ffn_bias: bool = True,
    ) -> None:
        """Create a feed-forward expert."""

        super().__init__(name=name)
        self.type = "ffn_expert"
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout_p)
        self.activation = str(activation)
        self.gated_ffn = validate_flag("gated_ffn", gated_ffn)
        self.ffn_bias = validate_flag("ffn_bias", ffn_bias)
        if self.gated_ffn:
            self.model = GatedFeedForward(
                self.d_model,
                self.d_ff,
                activation=validate_activation_name(self.activation),
                dropout_p=self.dropout_p,
                bias=self.ffn_bias,
            )
        else:
            self.model = torch.nn.Sequential(
                torch.nn.Linear(self.d_model, self.d_ff, bias=self.ffn_bias),
                get_activation_module(self.activation),
                torch.nn.Dropout(self.dropout_p),
                torch.nn.Linear(self.d_ff, self.d_model, bias=self.ffn_bias),
            )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted expert configuration."""

        config: dict[str, Any] = {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "dropout_p": self.dropout_p,
            "activation": self.activation,
        }
        if self.gated_ffn:
            config["gated_ffn"] = True
        if not self.ffn_bias:
            config["ffn_bias"] = False
        return config

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> FFNExpertNode:
        """Create an expert from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            d_ff=int(payload["d_ff"]),
            dropout_p=float(payload.get("dropout_p", 0.0)),
            activation=validate_activation_name(payload.get("activation", "gelu")),
            gated_ffn=payload.get("gated_ffn", False),
            ffn_bias=payload.get("ffn_bias", True),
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
        """Rebuild the aggregate `ModuleDict` from live child modules, in the training mode of the one it replaces.

        Computing a state ID, saving and copying rebuild it, and the mixture reads its mode for
        input jitter and statistics, so a mixture in evaluation mode stays in it.
        """

        previous = self.model
        self.model = torch.nn.ModuleDict(
            {
                "gate": self.gating_node.model or torch.nn.Identity(),
                **{
                    f"expert_{index}": expert.model or torch.nn.Identity()
                    for index, expert in enumerate(self.expert_nodes)
                },
            }
        )
        if previous is not None:
            self.model.training = previous.training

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
# Experts that the grouped dispatch computes together: their indices, the dtype of their grouped
# matrix multiplications (None: each runs its own module) and their device (None: the input's)
_ExpertRun = tuple[list[int], torch.dtype | None, torch.device | None]
DispatchName = Literal["grouped", "loop", "fixed"]
# The major compute capabilities of the CUDA GPUs on which PyTorch runs bfloat16 grouped matrix
# multiplications with a kernel of their own (2.15: 9 and 10). On the others, such as 8.x, it
# copies the offsets to the host and loops over the blocks, which the fixed dispatch, compiled
# into one graph and captured in CUDA graphs, must not do.
_SYNC_FREE_GROUPED_MM_MAJORS = (9, 10)
# The device types without float64, on which the host works out capacity limits for the device
_DEVICE_TYPES_WITHOUT_FLOAT64 = ("mps",)
DISPATCH_NAMES: tuple[DispatchName, ...] = ("grouped", "loop", "fixed")
# The statistics of token-routed mixtures (see SparseTopKMoELayerNode)
ROUTING_STATISTICS: tuple[str, ...] = ("tokens", "expert_tokens", "dropped_tokens")


def validate_dispatch(dispatch: Any) -> DispatchName:
    """Return ``dispatch`` if it names an expert dispatch of :class:`SparseTopKMoELayerNode`."""

    if dispatch not in DISPATCH_NAMES:
        raise ValueError(f"dispatch must be 'grouped', 'loop' or 'fixed', got {dispatch!r}")
    return cast(DispatchName, dispatch)


class SparseTopKMoELayerNode(MoELayerNode):
    """Top-k MoE layer with sparse per-token expert dispatch.

    ``dispatch`` selects how tokens reach their experts:

    - ``"grouped"`` (default): the token-expert pairs are sorted by expert, so each expert's
      tokens form one contiguous block, and each expert runs its own module on its block.
      When the computation runs in bfloat16 (CPU, or CUDA with compute capability 8.0 or
      newer), plain :class:`FFNExpertNode` experts with the same settings (``d_model`` and
      ``d_ff`` multiples of 8, the same activation (``"relu"``, ``"gelu"``, ``"gelu_tanh"`` or
      ``"silu"``), dropout, gating and biases, train or eval mode included) form a class, and
      the experts of each class of two or more instead run in two grouped matrix
      multiplications (``torch.nn.functional.grouped_mm``) on their stacked weights. That path
      computes the experts' ``Linear``, activation, ``Dropout``, ``Linear`` stack, or their
      gated layer (``gated_ffn=True``), itself, so it takes only experts whose modules run
      their own class's ``forward`` with no module hooks. Each class's weights are stacked once
      per forward pass of the outermost network, and every call of the pass shares the stack,
      which backward keeps: ``2 * num_experts * d_model * d_ff * 2`` bytes, three times
      ``num_experts * d_model * d_ff * 2`` for gated experts, however many layers share the mixture,
      as ``"loop"`` keeps one copy per forward pass under autocast, from autocast's cast cache
      (see the architecture notes for measured sizes). Called outside a network, the layer
      stacks in each call. Each expert keeps its own parameters, which receive their own
      gradients, so persistence, freezing, adding experts and per-expert optimiser settings
      work as before. The grouped dispatch synchronises with the host once per call, to read
      how many pairs each expert received.
    - ``"loop"``: each expert gathers and runs its own tokens in turn, as in NEUBAU 0.1.0,
      with one host synchronisation per expert.
    - ``"fixed"``: each expert runs on a block of a fixed size, the capacity limit, which the
      pairs it keeps fill in the order in which it keeps them and zero rows of filler complete.
      No shape depends on the data and nothing is read on the host, so ``torch.compile``
      traces the layer into the graph around it (``fullgraph=True`` works) and compiles it once
      per input shape. Padded rows stay in place but take no capacity: the limit counts the
      tokens alone, as in the other dispatches, while the block size counts every row. Without
      a limit (``capacity_factor=0``) a block has one row per row of the input, so the experts
      compute as many rows as a dense mixture of all experts. Plain :class:`FFNExpertNode`
      experts with the same settings, parameter dtype and device form a class, as in
      ``"grouped"`` but in any dtype and size, and run in two batched matrix multiplications
      over their weights, stacked in each call; every other expert, such as one whose modules
      have hooks, runs its own module on its whole block, filler included. Its outputs for the
      filler reach no token, but one whose output for a row of zeros is not finite gets
      gradients that are not finite. When all the experts form one class of ``"grouped"`` on
      the input's device, on a CPU or a CUDA GPU of compute capability 9.x or 10.x, they
      compute only the pairs they keep instead, without filler: in two grouped matrix
      multiplications over one row per token-expert pair, in which the dropped and padded pairs
      run on zero weights. (On other GPUs PyTorch's grouped matrix multiplications read their
      offsets on the host.) Every expert gets a gradient, zero for an expert without tokens.

    All three select the same pairs, also at capacity, and give the same outputs and gradients
    up to rounding; experts that receive no tokens get no gradient in ``"grouped"`` and
    ``"loop"`` and a zero gradient in ``"fixed"``. With dropout in training they draw different
    masks, so their outputs and the random state after the layer differ; with a pad mask,
    ``"loop"`` also draws other input jitter and gating noise, as it routes the tokens alone and
    the other two route every row, padding marked. A pad mask adds one host synchronisation to
    ``"loop"``.

    ``dispatch`` is a run setting: a network that sets it
    (:meth:`~neubau.network.Network.set_run_settings`) saves it with the network, and it is no
    part of the layer's state ID.

    While a network runs the layer with a :class:`~neubau.generation.KVCache` (the run setting
    ``kv_cache``), the layer applies no capacity limit, whatever ``capacity_factor`` says. The
    limit counts the tokens of one call, so at capacity later tokens and the other sequences of
    the batch decide which tokens are dropped: a step of one token per sequence would drop
    other tokens than the whole sequence does, and the cached keys and values of earlier
    positions would no longer match. Cached generation therefore computes what the whole
    sequence computes with ``capacity_factor=0``, for every batch and prompt length.
    :func:`~neubau.generation.generate` without a cache (``use_cache=False``) applies no limit
    either, in its own thread only.

    With ``statistics_enabled`` set, the layer counts in training mode how its tokens were routed
    (see :meth:`~neubau.node_types.base_node.Node.statistics`): ``tokens``, the tokens it routed, and
    for each expert ``expert_tokens``, the tokens it received, and ``dropped_tokens``, those routed to
    it that it dropped over the capacity limit. Each token counts once per expert it was routed to,
    so the counts of the experts add up to ``top_k`` times ``tokens``; padding counts nowhere. The
    three dispatches count the same, and calls with a key-value cache and the calls of
    :func:`~neubau.generation.generate` count nothing, as in the encoder layers.

    :meth:`place_experts` places experts on devices of their own, such as other GPUs. The layer
    then sends each expert's rows to the device that holds it and the outputs back to the
    input's device, where routing, the capacity limit and the combination of the outputs stay;
    autograd sends the gradients the same way. The experts of a class of the grouped and fixed
    dispatches share a device, so each device's experts run together. An expert on a device of
    another type computes under the autocast settings of the input's device. The transfers run
    eagerly, also in a compiled network: with ``"grouped"`` they are part of the eager block
    dispatch, and ``"loop"`` and ``"fixed"`` break the graph around each expert or class on
    another device, so ``torch.compile(..., fullgraph=True)`` rejects a fixed mixture with
    placed experts.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {"dispatch": "grouped", "kv_cache": None}
    # The device of each expert that ``place_experts`` placed, None for one that stays with the
    # router; None when no expert is placed
    expert_devices: tuple[torch.device | None, ...] | None = None
    STATISTICS: ClassVar[tuple[str, ...]] = ROUTING_STATISTICS
    dispatch = run_setting(
        "dispatch",
        validate_dispatch,
        'How tokens reach their experts, ``"grouped"``, ``"loop"`` or ``"fixed"``; see above.',
    )
    kv_cache = run_setting(
        "kv_cache", validate_kv_cache, "The key-value cache the layer runs with, or None; see above."
    )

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

    def place_experts(self, devices: Sequence[torch.device | str | None] | None) -> None:
        """Move each expert to its device in ``devices``, one entry per expert, and run it there.

        An entry of None, and ``devices=None`` for every expert, keeps the expert with the router,
        on the device of the network; such an expert moves to the router's device now and with
        the network later. Moving the network (``to``, ``cuda``, ``cpu`` and the like, also of a
        module that holds it, such as ``torch.compile(network)``) or the layer (``to``) leaves the
        placed experts on their devices; they take the new dtype of a network. A network that
        holds the layer checks its inputs against the device of its other nodes and raises if a
        placed expert is not on its device, as after moving the expert by itself: place it again
        then. The placement is no part of the layer's state ID. A network saves
        the placement of its mixtures with its own state, and loading it places the experts again
        (see :func:`~neubau.persistence.networks.load_network`); a layer saved or loaded by itself
        has no placed experts. Every device is checked before any expert moves: a device this
        machine lacks raises a ``ValueError`` and leaves the experts where they are.
        """

        # Validate inputs
        if devices is None:
            targets: list[torch.device | None] = [None] * len(self.expert_nodes)
        else:
            if isinstance(devices, (str, torch.device)) or len(devices) != len(self.expert_nodes):
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} needs one device per expert "
                    f"({len(self.expert_nodes)}), got {devices!r}"
                )
            targets = []
            for device in devices:
                try:
                    targets.append(None if device is None else torch.device(device))
                except RuntimeError as error:
                    raise ValueError(f"SparseTopKMoELayerNode {self.name!r}: {device!r} is not a device") from error
            # Every device before any expert moves, so that a missing one leaves the experts as they are
            missing = sorted({str(target) for target in targets if target is not None and not _device_exists(target)})
            if missing:
                raise ValueError(
                    f"SparseTopKMoELayerNode {self.name!r} cannot place experts on {', '.join(missing)}, "
                    "which this machine lacks"
                )

        # Move the experts, and record where their tensors went, such as cuda:0 for "cuda"
        router_device = self.gating_node.device
        placed: list[torch.device | None] = []
        for expert, target in zip(self.expert_nodes, targets, strict=True):
            destination = router_device if target is None else target
            if destination is not None:
                expert.to(destination)
            placed.append(None if target is None else (expert.device or target))
        self.expert_devices = None if all(device is None for device in placed) else tuple(placed)
        # Every network works out its device again, also when no expert moved
        _note_device_change()

    def placed_child_nodes(self) -> list[tuple[Node, torch.device]]:
        """Return the experts that :meth:`place_experts` placed on devices of their own, with their devices."""

        devices = self._expert_placement()
        if devices is None:
            return []
        return [
            (expert, device) for expert, device in zip(self.expert_nodes, devices, strict=True) if device is not None
        ]

    def _counts_statistics(self) -> bool:
        """Return whether the layer counts its routing in the current call: as any node, but not with a cache."""

        return self.kv_cache is None and super()._counts_statistics()

    def _expert_placement(self) -> tuple[torch.device | None, ...] | None:
        """Return the device of each placed expert, None for one with the router; None without placed experts."""

        devices = self.expert_devices
        if devices is not None and len(devices) != len(self.expert_nodes):
            raise ValueError(
                f"SparseTopKMoELayerNode {self.name!r} has {len(self.expert_nodes)} experts but placed "
                f"{len(devices)}; place the experts again (place_experts) after changing them"
            )
        return devices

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

        # The loop gathers the tokens first, which reads their number on the host. The grouped and
        # fixed dispatches keep every row instead, so no shape depends on the data before the
        # experts, and mark the tokens: padding takes no expert capacity, and the padded rows are
        # zeroed, so what they hold reaches no output or gradient.
        dispatch = self.dispatch
        lead_shape = x.shape[:-1]
        flat_x = x.reshape(-1, x.shape[-1])
        routed_x = flat_x
        valid: Tensor | None = None
        if pad_mask is not None and dispatch != "loop":
            valid = ~pad_mask.reshape(-1)
            routed_x = torch.where(valid.unsqueeze(-1), flat_x, 0)
        elif pad_mask is not None:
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
        num_tokens = routed_x.shape[0]
        flat_indices = top_indices.reshape(num_tokens, k)
        flat_values = top_values.reshape(num_tokens, k)
        flat_probs = top_probs.reshape(num_tokens, k)

        # Per-expert capacity, for every row: with padding the grouped and fixed dispatches
        # count the tokens themselves
        capacity = self._capacity(num_tokens, k, num_experts)

        if dispatch == "fixed":
            routed_output = self._dispatch_fixed(routed_x, flat_indices, flat_values, flat_probs, capacity, valid)
        elif dispatch == "grouped":
            routed_output = self._dispatch_grouped(routed_x, flat_indices, flat_values, flat_probs, capacity, valid)
        else:
            routed_output = self._dispatch_loop(routed_x, flat_indices, flat_values, flat_probs, capacity)

        # Assemble router auxiliary statistics over the valid tokens
        stats: tuple[Tensor, ...] = ()
        if return_router_stats:
            stats = self._router_stats(scores=weights, logits=logits, top_indices=top_indices, valid=valid)

        if valid_rows is None:
            output = routed_output.reshape(*lead_shape, x.shape[-1])
        else:
            zero_output = torch.zeros_like(flat_x) + flat_x.reshape(-1)[:0].sum()
            filled = zero_output.index_copy(0, valid_rows, routed_output)
            output = filled.reshape(*lead_shape, x.shape[-1])
        if return_router_stats:
            return (output, *stats)
        return (output,)

    def _capacity(self, num_tokens: int, k: int, num_experts: int) -> int | None:
        """Return each expert's capacity for ``num_tokens`` tokens routed to ``k`` experts each, or None.

        None means no limit: a ``capacity_factor`` of 0 or less, a key-value cache, or generation
        without one (see ``applying_no_capacity_limits``).
        """

        if self.capacity_factor <= 0 or self.kv_cache is not None or not _RUN_STATE.capacity_limits:
            return None
        # is_exporting() reads a process-wide flag, which an export in another thread sets too
        if _is_traced() and torch.compiler.is_exporting():
            # int() would fix a symbolic token count, and a floor division of floats leaves math.floor in the
            # graph, which torch.export cannot save; truncating the quotient gives the same for these positive
            # values, but where rounding puts the exact quotient just below a whole number
            return torch.sym_int(self.capacity_factor * num_tokens * k / max(num_experts, 1)) + 1
        return int((self.capacity_factor * num_tokens * k) // max(num_experts, 1) + 1)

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

        if self._counts_statistics():
            routed = _pairs_per_expert(flat_indices, len(self.expert_nodes))
            _count_routing(self, routed, None if capacity is None else routed.clamp(max=capacity))
        devices = self._expert_placement()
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
            device = _remote_device(devices, expert_index, routed_x.device)
            if device is None:
                expert_output = expert(expert_input)[0]
            else:
                expert_output = _run_on_device(device, functools.partial(_first_output, expert), expert_input)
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
        valid: Tensor | None,
    ) -> Tensor:
        """Sort the token-expert pairs by expert and run the experts on contiguous blocks.

        Same inputs and result as :meth:`_dispatch_loop`, including which pairs each expert
        keeps at capacity; ``valid`` marks the rows that are tokens rather than padding (None:
        every row), and ``capacity`` is the limit for all rows, which the dispatch counts again
        for the tokens alone.
        """

        # Order the experts by class, so the pairs of each class's experts form one run of blocks;
        # from here on an expert is named by its position in that order
        runs = self._expert_runs(routed_x)
        expert_order = [index for members, _, _ in runs for index in members]
        num_tokens, k = flat_indices.shape
        num_experts = len(self.expert_nodes)
        expert_ids = flat_indices.reshape(-1)
        position_of: Tensor | None = None
        if expert_order != list(range(len(expert_order))):
            positions = [0] * len(expert_order)
            for position, index in enumerate(expert_order):
                positions[index] = position
            position_of = torch.tensor(positions, dtype=expert_ids.dtype, device=expert_ids.device)
            expert_ids = position_of.index_select(0, expert_ids)
        if valid is not None:
            # Padded rows' pairs go to a bucket after the last expert, which runs no expert, and
            # sort to the end, where they take no capacity
            expert_ids = torch.where(valid.unsqueeze(-1).expand(-1, k).reshape(-1), expert_ids, num_experts)

        # Flatten the top-k choices into token-expert pairs, token by token
        pair_weights = flat_values.reshape(-1)
        token_ids = torch.arange(num_tokens, device=routed_x.device).repeat_interleave(k)

        # Order the pairs by expert, keeping token order (or, with a capacity, rank order) within one
        if capacity is None:
            order = torch.argsort(expert_ids, stable=True)
        else:
            by_rank = _capacity_order(pair_weights, flat_probs.reshape(-1))
            order = by_rank.index_select(0, torch.argsort(expert_ids.index_select(0, by_rank), stable=True))
        expert_ids = expert_ids.index_select(0, order)
        counts = torch.zeros(num_experts + 1, dtype=torch.long, device=expert_ids.device)
        counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids))
        if self._counts_statistics():
            # The counts are by position in the experts' order; the statistics are by expert
            routed = counts[:num_experts] if position_of is None else counts.index_select(0, position_of)
            kept: Tensor | None = None
            if capacity is not None:
                kept = routed.clamp(max=capacity if valid is None else self._token_capacity(valid, k, num_experts))
            _count_routing(self, routed, kept)
        return self._run_sorted_pairs(runs, routed_x, token_ids, pair_weights, expert_ids, order, counts, capacity, k)

    @torch.compiler.disable
    def _run_sorted_pairs(
        self,
        runs: list[_ExpertRun],
        routed_x: Tensor,
        token_ids: Tensor,
        pair_weights: Tensor,
        expert_ids: Tensor,
        order: Tensor,
        counts: Tensor,
        capacity: int | None,
        k: int,
    ) -> Tensor:
        """Run the experts on the pairs in ``order``, ``counts`` per expert, and combine their outputs.

        The last count is that of the padded rows' pairs, which ``order`` puts last; ``k`` is the
        number of pairs per token, and ``capacity`` the limit for all rows (None: no limit).
        Everything here depends on the block sizes, which the dispatch's one host synchronisation
        reads, so it runs eagerly, also in a compiled network: compiled code would be
        specialised to the block sizes, such as which experts get no pairs, and compiled again
        for most batches.
        """

        # The one host synchronisation: block sizes, and which experts get no pairs
        *counts_list, padded = cast(list[int], counts.tolist())
        counts = counts[:-1]
        if padded:
            # Drop the padded rows' pairs and count the capacity for the tokens alone
            pairs = sum(counts_list)
            order, expert_ids = order[:pairs], expert_ids[:pairs]
            if capacity is not None:
                capacity = self._capacity(pairs // k, k, len(counts_list))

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
        expert_output = self._run_expert_runs(runs, expert_input, counts, counts_list)

        # Combine the weighted expert outputs per token
        weights = pair_weights.index_select(0, order).to(expert_output.dtype).unsqueeze(-1)
        routed_output = torch.zeros_like(routed_x)
        routed_output.index_add_(0, token_ids, (expert_output * weights).to(routed_output.dtype))
        return routed_output

    def _expert_runs(self, x: Tensor) -> list[_ExpertRun]:
        """Split the experts into runs that are computed together, in the order of their first expert.

        A class is two or more plain :class:`FFNExpertNode` experts with the same settings (see
        ``_grouped_ffn_settings``) on the same device whose computation runs in bfloat16 on a
        supported device and with supported sizes; each class is one run, computed with grouped
        matrix multiplications over its stacked weights in the run's dtype. Every other expert
        is a run of its own (dtype ``None``) and runs its own module. A run's device is that of
        its placed experts (see :meth:`place_experts`), or None on the device of ``x``.
        """

        placement = self._expert_placement()
        dtypes: dict[torch.device | None, torch.dtype | None] = {}
        classes: dict[tuple[Any, ...], list[int]] = {}
        runs: list[_ExpertRun] = []
        for index, expert in enumerate(self.expert_nodes):
            device = _remote_device(placement, index, x.device)
            if device not in dtypes:
                dtypes[device] = self._grouped_mm_dtype(x, device)
            settings = _grouped_class(expert, x, dtypes[device])
            if settings is None:
                runs.append(([index], None, device))
            elif (*settings, device) in classes:
                classes[(*settings, device)].append(index)
            else:
                classes[(*settings, device)] = [index]
                runs.append((classes[(*settings, device)], dtypes[device], device))
        # An expert alone in its class runs its own module
        return [(members, run_dtype if len(members) > 1 else None, device) for members, run_dtype, device in runs]

    def _grouped_mm_dtype(self, x: Tensor, device: torch.device | None = None) -> torch.dtype | None:
        """Return the dtype in which grouped matrix multiplications would run on ``x``, or None.

        The kernels run on ``device``, by default that of ``x``. None when
        ``torch.nn.functional.grouped_mm`` is missing, global module hooks are registered (the
        grouped path would skip them), forward-mode automatic differentiation or a
        ``torch.func`` transform is active (the grouped path supports neither), or the device
        does not support it.
        Under autocast on the device of ``x`` the dtype is autocast's, which leaves float64
        alone; otherwise it is the input's. Only bfloat16 qualifies: in float32 on CPU the
        grouped kernels are slower than the blocks.
        """

        if not hasattr(torch.nn.functional, "grouped_mm") or _global_module_hooks():
            return None
        if not _is_traced() and _function_transforms_active():
            return None
        kernel_device = x.device if device is None else device
        if kernel_device.type == "cuda":
            if torch.version.hip is not None or torch.cuda.get_device_capability(kernel_device) < (8, 0):
                return None
        elif kernel_device.type != "cpu":
            return None
        device_type = x.device.type
        if torch.is_autocast_enabled(device_type):
            if x.dtype == torch.float64:
                return None
            dtype = torch.get_autocast_dtype(device_type)
        else:
            dtype = x.dtype
        return dtype if dtype == torch.bfloat16 else None

    def _run_expert_runs(
        self,
        runs: list[_ExpertRun],
        expert_input: Tensor,
        counts: Tensor,
        counts_list: list[int],
    ) -> Tensor:
        """Run the experts on their contiguous blocks of rows, run by run, in the runs' order.

        A run on another device gets its rows there and returns its outputs to the device of
        ``expert_input`` (see ``_run_on_device``).
        """

        outputs: list[Tensor] = []
        start = row = 0
        for members, dtype, device in runs:
            stop = start + len(members)
            run_counts = counts_list[start:stop]
            rows = sum(run_counts)
            if rows:
                experts = [self.expert_nodes[index] for index in members]
                run_input = expert_input.narrow(0, row, rows)
                run: Callable[..., Tensor]
                tensors: tuple[Tensor, ...]
                if dtype is None:
                    run = functools.partial(_run_expert_blocks, experts, counts=run_counts)
                    tensors = (run_input,)
                else:
                    run = functools.partial(self._run_expert_class, experts, counts_list=run_counts, dtype=dtype)
                    tensors = (run_input, counts[start:stop])
                outputs.append(run(*tensors) if device is None else _run_on_device(device, run, *tensors))
            start, row = stop, row + rows
        if not outputs:
            return torch.zeros_like(expert_input)
        if len(outputs) == 1:
            return outputs[0]
        dtype = functools.reduce(torch.promote_types, [output.dtype for output in outputs])
        return torch.cat([output.to(dtype) for output in outputs])

    def _run_expert_class(
        self,
        experts: list[Node],
        expert_input: Tensor,
        counts: Tensor,
        counts_list: list[int],
        dtype: torch.dtype,
    ) -> Tensor:
        """Run a class of equal experts: two grouped matrix multiplications over stacked weights.

        ``expert_input`` holds each expert's rows as one contiguous block, in the order of
        ``experts``, and ``counts`` (``counts_list`` on the host) the size of each block. This is
        the one place where a class of experts meets its tokens. The experts of a class share a
        device: for a class placed on another device (see :meth:`place_experts`),
        ``_run_expert_runs`` sends the rows and counts there, runs this there and sends the
        output back; the router, the capacity and the combination of outputs stay as they are.

        The stacked weights come from ``_stacked_expert_weights``, once per forward pass of the
        outermost network. Each expert keeps its own parameters, which receive their own
        gradients; an expert that no call of the pass routed tokens to gets none, as in the loop.
        """

        first_layers, second_layers = _expert_projections(experts)
        first_weight, second_weight = _stacked_expert_weights(
            [[layer.weight for layer in first_layers], [layer.weight for layer in second_layers]], counts_list, dtype
        )

        # Core computation: Linear, the experts' activation, gating and dropout, Linear
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        hidden = torch.nn.functional.grouped_mm(expert_input.to(dtype), first_weight.transpose(-2, -1), offs=offsets)
        if first_layers[0].bias is not None:
            hidden = hidden + _block_bias(first_layers, counts_list, dtype)
        hidden = _expert_hidden(experts[0], hidden)
        output = torch.nn.functional.grouped_mm(hidden, second_weight.transpose(-2, -1), offs=offsets)
        if second_layers[0].bias is None:
            return output
        return output + _block_bias(second_layers, counts_list, dtype)

    def _dispatch_fixed(
        self,
        routed_x: Tensor,
        flat_indices: Tensor,
        flat_values: Tensor,
        flat_probs: Tensor,
        capacity: int | None,
        valid: Tensor | None,
    ) -> Tensor:
        """Run each expert on a block of a fixed size, completed with filler, and combine the outputs.

        Same inputs and result as :meth:`_dispatch_loop`, including which pairs each expert keeps
        at capacity; ``valid`` marks the rows that are tokens rather than padding (None: every
        row), and ``capacity`` is the limit for all rows. Each expert's block has ``capacity``
        rows, or one per row without a limit, but never more rows than ``routed_x``, as an expert
        takes at most one pair per row. The pairs it keeps fill the block in the order in which
        it keeps them; zero rows with combine weight 0 complete it. Experts that form one class
        of the grouped dispatch run on the pairs they keep instead (see
        :meth:`_run_kept_pairs`). Every shape depends only on the input's shape and nothing is
        read on the host, so ``torch.compile`` traces this into the graph around it.
        """

        # Name the pairs token by token; padded rows' pairs go to a bucket after the last expert,
        # where they take no capacity and fill no block
        num_tokens, k = flat_indices.shape
        num_experts = len(self.expert_nodes)
        block_size = num_tokens if capacity is None else min(capacity, num_tokens)
        expert_ids = flat_indices.reshape(-1)
        pair_weights = flat_values.reshape(-1)
        if valid is not None:
            expert_ids = torch.where(valid.unsqueeze(-1).expand(-1, k).reshape(-1), expert_ids, num_experts)

        # Order the pairs by expert, keeping token order (or, with a capacity, rank order) within one
        if capacity is None:
            order = torch.argsort(expert_ids, stable=True)
        else:
            by_rank = _capacity_order(pair_weights, flat_probs.reshape(-1))
            order = by_rank.index_select(0, torch.argsort(expert_ids.index_select(0, by_rank), stable=True))
        counts = torch.zeros(num_experts + 1, dtype=torch.long, device=expert_ids.device)
        counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids))
        block_starts = (torch.cumsum(counts, dim=0) - counts)[:num_experts]
        kept = counts[:num_experts]
        if capacity is not None and valid is not None:
            # The limit counts the tokens, as the other dispatches, which see only them, do
            kept = torch.minimum(kept, self._token_capacity(valid, k, num_experts))
        if self._counts_statistics():
            # A block holds at most block_size pairs, which is the capacity limit without padding
            _count_routing(self, counts[:num_experts], None if capacity is None else kept.clamp(max=block_size))

        # When the experts form one class of the grouped dispatch, they compute only the pairs they
        # keep, in grouped matrix multiplications, rather than blocks completed with filler
        dtype = self._kept_pairs_dtype(routed_x)
        if dtype is not None:
            limits = kept.clamp(max=block_size)
            return self._run_kept_pairs(routed_x, expert_ids, order, counts, limits, pair_weights, k, dtype)

        # Fill each expert's block with the first pairs it keeps, then with filler
        rows, limits = block_size, kept
        # (is_exporting() reads a process-wide flag, which an export in another thread sets too)
        if _is_traced() and torch.compiler.is_exporting():
            # torch.arange's strides depend on whether it makes one row, so torch.export would fix
            # that; exported blocks hold at least two rows, filler beyond the block_size pairs kept
            # (torch.sym_max for a symbolic size alone: PyTorch 2.10's Dynamo, which takes this
            # branch under torch.compile too, cannot trace it returning an int)
            rows = torch.sym_max(block_size, 2) if isinstance(block_size, torch.SymInt) else max(block_size, 2)
            limits = kept.clamp(max=block_size)
        block_rows = torch.arange(rows, device=expert_ids.device)
        slot_used = (block_rows < limits.unsqueeze(-1)).reshape(-1)
        sorted_positions = (block_starts.unsqueeze(-1) + block_rows).reshape(-1).clamp(max=order.numel() - 1)
        slot_pairs = order.index_select(0, sorted_positions)
        slot_tokens = torch.div(slot_pairs, k, rounding_mode="floor")
        expert_input = torch.where(slot_used.unsqueeze(-1), routed_x.index_select(0, slot_tokens), 0)

        # Core computation
        expert_output = self._run_fixed_blocks(expert_input.view(num_experts, rows, -1))

        # Combine the weighted expert outputs per token; filler adds zeros, also where an expert's
        # output for it is not finite, which a combine weight of 0 would turn into NaN
        slot_weights = torch.where(slot_used, pair_weights.index_select(0, slot_pairs), 0).to(expert_output.dtype)
        # Merging the blocks' dimensions branches on whether a block holds one row, which would fix
        # that under torch.export; there the blocks are concatenated instead, at the cost of a copy
        if _is_traced() and torch.compiler.is_exporting():
            flat_output = torch.cat(expert_output.unbind(0))
        else:
            flat_output = expert_output.reshape(num_experts * rows, -1)
        weighted = torch.where(slot_used.unsqueeze(-1), flat_output * slot_weights.unsqueeze(-1), 0)
        routed_output = torch.zeros_like(routed_x)
        routed_output.index_add_(0, slot_tokens, weighted.to(routed_output.dtype))
        return routed_output

    def _kept_pairs_dtype(self, x: Tensor) -> torch.dtype | None:
        """Return the dtype in which :meth:`_run_kept_pairs` would compute the experts on ``x``, or None.

        None unless all the experts form one class of the grouped dispatch (see
        :meth:`_expert_runs`) on the device of ``x``, and that device runs grouped matrix
        multiplications without reading their offsets on the host (see
        ``_SYNC_FREE_GROUPED_MM_MAJORS``).
        """

        if (
            x.device.type == "cuda"
            and torch.cuda.get_device_capability(x.device)[0] not in _SYNC_FREE_GROUPED_MM_MAJORS
        ):
            return None
        runs = self._expert_runs(x)
        if len(runs) != 1:
            return None
        _, dtype, device = runs[0]
        return dtype if device is None else None

    def _run_kept_pairs(
        self,
        routed_x: Tensor,
        expert_ids: Tensor,
        order: Tensor,
        counts: Tensor,
        kept: Tensor,
        pair_weights: Tensor,
        k: int,
        dtype: torch.dtype,
    ) -> Tensor:
        """Run the experts, one class, on the pairs they keep in grouped matrix multiplications, and combine.

        ``order`` sorts the pairs by expert, the padded rows' pairs last; ``counts`` holds the
        number of pairs of each expert and then of the padded rows, and ``kept`` how many of its
        first pairs each expert keeps. The kept pairs form a contiguous block per expert and all
        other pairs a last block, which runs on zero weights, so the blocks cover every pair, no
        shape depends on the data, and the experts compute no filler. Rows past the last block
        would not do: a grouped matrix multiplication leaves their gradient undefined.
        """

        num_experts = len(self.expert_nodes)
        num_pairs = order.numel()
        sorted_ids = expert_ids.index_select(0, order)
        starts = torch.cumsum(counts, dim=0) - counts
        rank = torch.arange(num_pairs, device=order.device) - starts.index_select(0, sorted_ids)
        limits = torch.cat([kept, kept.new_zeros(1)])
        block = torch.where(rank < limits.index_select(0, sorted_ids), sorted_ids, num_experts)
        # A stable sort keeps each expert's pairs in the order in which it keeps them
        regroup = torch.argsort(block, stable=True)
        pairs = order.index_select(0, regroup)
        block = block.index_select(0, regroup)
        sizes = torch.cat([kept, (num_pairs - kept.sum()).reshape(1)])
        offsets = torch.cumsum(sizes, dim=0, dtype=torch.int32)
        tokens = torch.div(pairs, k, rounding_mode="floor")

        # Core computation: Linear, the experts' activation, gating and dropout, Linear
        one_hot = torch.nn.functional.one_hot(block, num_experts + 1).to(dtype)
        first_layers, second_layers = _expert_projections(self.expert_nodes)
        hidden = _grouped_linear(first_layers, routed_x.index_select(0, tokens).to(dtype), offsets, one_hot, dtype)
        hidden = _expert_hidden(self.expert_nodes[0], hidden)
        expert_output = _grouped_linear(second_layers, hidden, offsets, one_hot, dtype)

        # Combine the weighted expert outputs per token; the last block adds zeros
        weights = torch.where(block < num_experts, pair_weights.index_select(0, pairs), 0).to(expert_output.dtype)
        routed_output = torch.zeros_like(routed_x)
        routed_output.index_add_(0, tokens, (expert_output * weights.unsqueeze(-1)).to(routed_output.dtype))
        return routed_output

    def _token_capacity(self, valid: Tensor, k: int, num_experts: int) -> Tensor:
        """Return the capacity limit for the rows that ``valid`` marks, as a tensor on their device.

        It is the limit the other dispatches compute on the host from the number of tokens, in
        the same float64 operations, so it keeps the same pairs. On a device without float64,
        such as Apple's MPS, the host works out the limit for every number of tokens up to the
        number of rows, and the device picks the one for its tokens, so nothing is read on the
        host there either.
        """

        on_host = valid.device.type in _DEVICE_TYPES_WITHOUT_FLOAT64
        if on_host:
            num_tokens = torch.arange(valid.numel() + 1, dtype=torch.float64)
        else:
            num_tokens = valid.sum(dtype=torch.float64)
        limits = torch.div(self.capacity_factor * num_tokens * k, max(num_experts, 1), rounding_mode="floor").long() + 1
        if not on_host:
            return limits
        return limits.to(valid.device).index_select(0, valid.sum().reshape(1)).squeeze(0)

    def _run_fixed_blocks(self, expert_input: Tensor) -> Tensor:
        """Run every expert on its block of ``expert_input``, ``(num_experts, block_size, d_model)``.

        The experts of each class (see ``_stack_class``) run together in batched matrix
        multiplications over their stacked weights; every other expert runs its own module on
        its block, filler included. A class or expert on another device gets its block there and
        returns its output (see ``_run_on_device``). Returns the outputs in the same layout.
        """

        num_experts = len(self.expert_nodes)
        placement = self._expert_placement()
        output_of: dict[int, Tensor] = {}
        for members in self._stack_classes(expert_input):
            # The experts of a class share their parameters' device, so the first one tells it
            device = _remote_device(placement, members[0], expert_input.device)
            if len(members) == 1:
                expert = self.expert_nodes[members[0]]
                if device is None:
                    output_of[members[0]] = expert(expert_input[members[0]])[0]
                else:
                    run = functools.partial(_first_output, expert)
                    output_of[members[0]] = _run_on_device(device, run, expert_input[members[0]])
                continue
            if members == list(range(members[0], members[-1] + 1)):
                class_input = expert_input[members[0] : members[-1] + 1]
            else:
                class_input = torch.stack([expert_input[index] for index in members])
            experts = [self.expert_nodes[index] for index in members]
            if device is None:
                class_output = _run_expert_stack(experts, class_input)
            else:
                class_output = _run_on_device(device, functools.partial(_run_expert_stack, experts), class_input)
            if len(members) == num_experts:
                return class_output
            output_of.update(zip(members, class_output.unbind(0), strict=True))
        outputs = [output_of[index] for index in range(num_experts)]
        dtype = functools.reduce(torch.promote_types, [output.dtype for output in outputs])
        return torch.stack([output.to(dtype) for output in outputs])

    def _stack_classes(self, x: Tensor) -> list[list[int]]:
        """Split the experts into classes that run together, in the order of their first expert.

        A class of the fixed dispatch is two or more plain :class:`FFNExpertNode` experts with
        the same settings, parameter dtype and device (see ``_stack_class``). Every other expert,
        and every expert while global module hooks are registered, is a class of its own.
        """

        if _global_module_hooks():
            return [[index] for index in range(len(self.expert_nodes))]
        classes: dict[tuple[Any, ...], list[int]] = {}
        runs: list[list[int]] = []
        for index, expert in enumerate(self.expert_nodes):
            settings = _stack_class(expert, x)
            if settings is None:
                runs.append([index])
            elif settings in classes:
                classes[settings].append(index)
            else:
                classes[settings] = [index]
                runs.append(classes[settings])
        return runs

    def _router_stats(
        self, *, scores: Tensor, logits: Tensor, top_indices: Tensor, valid: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute (importance, selected, z_loss, entropy) over routed tokens.

        ``scores`` are the full softmax probabilities ``[num_tokens, num_experts]``
        and ``logits`` the matching raw router logits. ``valid`` marks the rows that are
        tokens, which the statistics then cover alone (None: every row).
        """

        device = scores.device
        if valid is not None:
            # Statistics over the marked rows, with masks instead of a gather of a data-dependent size
            row_weights = valid.to(torch.float32)
            num_tokens = row_weights.sum().clamp(min=1.0)
            importance = torch.where(valid.unsqueeze(-1), scores, 0).sum(dim=0).to(dtype=torch.float32)
            selected = torch.zeros(self.num_experts, dtype=torch.float32, device=device).scatter_add_(
                0, top_indices.reshape(-1), row_weights.unsqueeze(-1).expand_as(top_indices).reshape(-1)
            )
            z_loss = torch.where(valid, torch.square(torch.logsumexp(logits.float(), dim=-1)), 0).sum() / num_tokens
            token_entropy = -(scores * scores.clamp(min=1e-20).log()).sum(dim=-1)
            entropy = torch.where(valid, token_entropy, 0).sum() / num_tokens.to(token_entropy.dtype)
            return importance, selected, z_loss, entropy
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

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the routing counter: the tokens routed to each expert and those it kept."""

        return {"routing": (2, len(self.expert_nodes))}

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the routing statistics (see the class docstring) from the counter's values."""

        return _describe_routing(counts, num_experts=len(self.expert_nodes), top_k=self.top_k)


def _grouped_class(expert: Node, x: Tensor, dtype: torch.dtype | None) -> tuple[Any, ...] | None:
    """Return the class of ``expert`` for grouped matrix multiplications in ``dtype``, or None.

    None unless ``expert`` is a plain :class:`FFNExpertNode` whose modules qualify (see
    ``_grouped_ffn_settings``), whose parameters suit the computation (no float64 under
    autocast, which leaves it alone; otherwise the input's dtype) and whose sizes the grouped
    kernels take in ``dtype``.
    """

    if dtype is None or type(expert) is not FFNExpertNode:
        return None
    settings = _grouped_ffn_settings(expert.model)
    if settings is None:
        return None
    parameter_dtypes = {parameter.dtype for parameter in cast(torch.nn.Module, expert.model).parameters()}
    if torch.is_autocast_enabled(x.device.type):
        if torch.float64 in parameter_dtypes:
            return None
    elif parameter_dtypes != {x.dtype}:
        return None
    in_features, out_features = int(settings[0]), int(settings[1])
    if (in_features * dtype.itemsize) % 16 or (out_features * dtype.itemsize) % 16:
        return None
    return settings


def _stack_class(expert: Node, x: Tensor) -> tuple[Any, ...] | None:
    """Return the class of ``expert`` for batched matrix multiplications on ``x``, or None.

    None unless ``expert`` is a plain :class:`FFNExpertNode` whose modules qualify (see
    ``_grouped_ffn_settings``) and whose parameters share one dtype and device that suit the
    computation: no float64 under autocast, which leaves it alone, and otherwise the input's
    dtype. Unlike the grouped kernels, batched matrix multiplications take any dtype and size.
    """

    if type(expert) is not FFNExpertNode:
        return None
    settings = _grouped_ffn_settings(expert.model)
    if settings is None:
        return None
    parameters = list(cast(torch.nn.Module, expert.model).parameters())
    dtype, device = parameters[0].dtype, parameters[0].device
    if any(parameter.dtype != dtype or parameter.device != device for parameter in parameters):
        return None
    autocast = torch.is_autocast_enabled(x.device.type)
    if (autocast and dtype == torch.float64) or (not autocast and dtype != x.dtype):
        return None
    return (*settings, dtype, device)


def _run_expert_stack(experts: list[Node], expert_input: Tensor) -> Tensor:
    """Run a class of equal experts on their blocks, ``(experts, rows, d_model)``, in two ``baddbmm`` calls.

    The weights are stacked in each call. Each expert keeps its own parameters, which receive
    their slices of the gradient: zero for an expert whose block holds only filler.
    """

    first_layers, second_layers = _expert_projections(experts)

    # Core computation: Linear, the experts' activation, gating and dropout, Linear
    hidden = _batched_linear(first_layers, expert_input)
    return _batched_linear(second_layers, _expert_hidden(experts[0], hidden))


def _batched_linear(layers: list[torch.nn.Linear], x: Tensor) -> Tensor:
    """Apply each of ``layers`` to its block of ``x``, ``(len(layers), rows, in_features)``, over stacked weights."""

    weights = torch.stack([layer.weight for layer in layers]).transpose(1, 2)
    if layers[0].bias is None:
        return torch.bmm(x, weights)
    return torch.baddbmm(torch.stack([cast(Tensor, layer.bias) for layer in layers]).unsqueeze(1), x, weights)


def _expert_projections(experts: Sequence[Node]) -> tuple[list[torch.nn.Linear], list[torch.nn.Linear]]:
    """Return the input and output projections of a class of experts, dense or gated (see ``_grouped_ffn_settings``)."""

    first_layers: list[torch.nn.Linear] = []
    second_layers: list[torch.nn.Linear] = []
    for expert in experts:
        module = expert.model
        if isinstance(module, GatedFeedForward):
            first_layers.append(module.gate_up_proj)
            second_layers.append(module.down_proj)
        else:
            stack = cast(torch.nn.Sequential, module)
            first_layers.append(cast(torch.nn.Linear, stack[0]))
            second_layers.append(cast(torch.nn.Linear, stack[3]))
    return first_layers, second_layers


def _expert_hidden(expert: Node, hidden: Tensor) -> Tensor:
    """Apply the activation and dropout of a class of experts, which ``expert`` belongs to, to their input projection's output.

    A gated expert's input projection computes the gate, then the up projection; the
    activation of the gate multiplies the up projection before the dropout.
    """

    module = expert.model
    if isinstance(module, GatedFeedForward):
        gate, up = hidden.split(module.d_ff, dim=-1)
        return cast(Tensor, module.dropout(module.activation(gate) * up))
    stack = cast(torch.nn.Sequential, module)
    return cast(Tensor, stack[2](stack[1](hidden)))


def _run_expert_blocks(experts: list[Node], expert_input: Tensor, counts: list[int]) -> Tensor:
    """Run each expert's own module on its contiguous block of rows, in the order of ``experts``."""

    blocks = torch.split(expert_input, counts)
    outputs = [expert(block)[0] for expert, block in zip(experts, blocks, strict=True) if block.shape[0]]
    if not outputs:
        return torch.zeros_like(expert_input)
    return torch.cat(outputs, dim=0)


def _first_output(expert: Node, expert_input: Tensor) -> Tensor:
    """Return the first output of ``expert`` on ``expert_input``."""

    return cast(Tensor, expert(expert_input)[0])


def _remote_device(
    devices: tuple[torch.device | None, ...] | None, index: int, home: torch.device
) -> torch.device | None:
    """Return the device of expert ``index`` in a mixture's placement ``devices`` if it is not ``home``, else None."""

    device = None if devices is None else devices[index]
    return None if device is None or device == home else device


@torch.compiler.disable(reason="NEUBAU runs experts on another device eagerly")
def _run_on_device(device: torch.device, run: Callable[..., Tensor], *tensors: Tensor) -> Tensor:
    """Return ``run`` of ``tensors`` sent to ``device``, sent back to the device of the first tensor.

    The copies are part of the autograd graph, so the gradients take the same way back. On a
    device of another type, ``run`` computes under the autocast settings of the tensors' device.
    This runs eagerly, also in a compiled network, which breaks the graph around it.
    """

    home = tensors[0].device
    with _autocast_like(device, home):
        output = run(*(tensor.to(device) for tensor in tensors))
    return output.to(home)


def _autocast_like(device: torch.device, like: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Return a context that gives ``device`` the autocast settings of ``like``, a no-op for the same device type."""

    if device.type == like.type:
        return contextlib.nullcontext()
    return torch.autocast(
        device.type, dtype=torch.get_autocast_dtype(like.type), enabled=torch.is_autocast_enabled(like.type)
    )


class _StackExpertWeights(torch.autograd.Function):
    """Copy the weights of a class of experts into one tensor, cast to the computation's dtype.

    Each weight is cast while it is copied, so float32 weights cost 6 bytes of memory traffic
    per parameter. Backward hands each expert its slice of the gradient, cast to the weight's
    dtype, and no gradient to an expert that ``used`` does not mark, as when it runs on its
    own. The calls that share the stack mark ``used`` in their own backward (see
    :class:`_MarkExpertsUsed`), which runs before this one; this one clears the marks for the
    next backward pass through the same graph.
    """

    @staticmethod
    def forward(ctx: Any, dtype: torch.dtype, used: list[bool], *weights: Tensor) -> Tensor:
        ctx.used = used
        ctx.weight_dtypes = [weight.dtype for weight in weights]
        stack = weights[0].new_empty((len(weights), *weights[0].shape), dtype=dtype)
        for row, weight in zip(stack, weights, strict=True):
            row.copy_(weight)
        return stack

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        grads = [
            grad[index].to(weight_dtype) if used and needs_grad else None
            for index, (used, weight_dtype, needs_grad) in enumerate(
                zip(ctx.used, ctx.weight_dtypes, ctx.needs_input_grad[2:], strict=True)
            )
        ]
        ctx.used[:] = [False] * len(ctx.used)
        return (None, None, *grads)


class _MarkExpertsUsed(torch.autograd.Function):
    """Pass a stack of expert weights to one call unchanged; backward marks the call's experts.

    Backward marks in ``used`` the experts that the call routed tokens to. It runs only for a
    call whose output the loss depends on, so an expert gets a gradient exactly when such a
    call routed tokens to it, as in the loop.
    """

    @staticmethod
    def forward(ctx: Any, stack: Tensor, used: list[bool], counts: list[int]) -> Tensor:
        ctx.used = used
        ctx.experts = [index for index, count in enumerate(counts) if count]
        return stack.view_as(stack)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        for index in ctx.experts:
            ctx.used[index] = True
        return grad, None, None


@torch.compiler.disable
def _stacked_expert_weights(weight_lists: list[list[Tensor]], counts: list[int], dtype: torch.dtype) -> list[Tensor]:
    """Return each list of expert weights stacked as ``(num_experts, out_features, in_features)``.

    Within a forward pass of the outermost network the first call that needs a stack builds it,
    and later calls with the same weights, dtype and gradient mode share it, so a mixture that
    several layers share keeps one stack for backward, not one per layer. The pass keeps a stack
    that needs gradients, as backward does anyway; any other stack it keeps only while a call
    uses it, until a second call with the same weights shows that later calls need it too, so
    layers with their own experts free their stacks as they go in a pass without gradients.
    Each call gets the stack through :class:`_MarkExpertsUsed`, whose backward marks the experts
    the call routed tokens to (``counts``). Outside a network, and for weights that are
    inference tensors (which have no version to tell changes by), every call builds its own
    stacks. This runs eagerly, also in a compiled network, which a network compiled in place
    then shares as well.
    """

    forward_pass = _FORWARD_PASS.get()
    stacks: list[Tensor] = []
    for weights in weight_lists:
        key = None
        if forward_pass is not None and not any(weight.is_inference() for weight in weights):
            key = (
                "neubau.expert_stack",
                dtype,
                torch.is_grad_enabled(),
                tuple((id(weight), weight._version, weight.requires_grad) for weight in weights),
            )
        entry = None if forward_pass is None or key is None else forward_pass.get(key)
        stack: Tensor | None = None
        used: list[bool] = []
        if entry is not None:
            held, used, _ = entry
            stack = held() if isinstance(held, weakref.ref) else held
        if stack is None:
            used = [False] * len(weights)
            stack = cast(Tensor, _StackExpertWeights.apply(dtype, used, *weights))
            if forward_pass is not None and key is not None:
                # The entry keeps the weights, so their ids stay theirs for the pass
                kept = stack if stack.requires_grad or entry is not None else weakref.ref(stack)
                forward_pass[key] = (kept, used, weights)
        stacks.append(_MarkExpertsUsed.apply(stack, used, counts) if stack.requires_grad else stack)
    return stacks


def _pairs_per_expert(expert_indices: Tensor, num_experts: int) -> Tensor:
    """Return how many of the token-expert pairs ``expert_indices`` name each expert, on their device."""

    flat = expert_indices.reshape(-1)
    return torch.zeros(num_experts, dtype=torch.long, device=flat.device).scatter_add_(0, flat, torch.ones_like(flat))


def _count_routing(node: Node, routed: Tensor, kept: Tensor | None) -> None:
    """Add one call's routing to the statistics of ``node``, in place on the device.

    ``routed`` holds the tokens routed to each expert, ``kept`` those of them that it kept (None:
    all). The counter ``routing`` holds both, as rows of ``(2, num_experts)``.
    """

    counter = node._statistics_counter("routing", (2, routed.shape[0]), routed.device)
    # Without a limit both rows add the same counts, by broadcasting
    counter.add_(routed if kept is None else torch.stack((routed, kept)))


def _describe_routing(counts: dict[str, Any], *, num_experts: int, top_k: int) -> dict[str, Any]:
    """Return the routing statistics from the values of the counter ``routing``, zeros without it."""

    routed, kept = counts.get("routing", [[0] * num_experts] * 2)
    return {
        "tokens": sum(routed) // top_k,
        "expert_tokens": list(kept),
        "dropped_tokens": [routed_count - kept_count for routed_count, kept_count in zip(routed, kept, strict=True)],
    }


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


def _grouped_linear(
    layers: list[torch.nn.Linear], x: Tensor, offsets: Tensor, one_hot: Tensor, dtype: torch.dtype
) -> Tensor:
    """Apply each layer to its block of rows of ``x``, and zero weights to one last block, in ``dtype``.

    ``offsets`` ends the blocks, one per layer and then the last, and ``one_hot`` marks each
    row's block. The biases, where the layers have them, are added through ``one_hot``, in a
    matrix multiplication whose backward sums each bias's gradient over its block with float32
    accumulation, as in ``nn.Linear``, not in bfloat16 additions row by row. The weights are
    stacked in each call.
    """

    weight = layers[0].weight
    weights = torch.stack([*(layer.weight.to(dtype) for layer in layers), weight.new_zeros(weight.shape, dtype=dtype)])
    output = torch.nn.functional.grouped_mm(x, weights.transpose(-2, -1), offs=offsets)
    if layers[0].bias is None:
        return output
    biases = torch.stack(
        [*(cast(Tensor, layer.bias).to(dtype) for layer in layers), weight.new_zeros(weight.shape[0], dtype=dtype)]
    )
    return output + one_hot @ biases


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
    :class:`FFNExpertNode`, or its :class:`GatedFeedForward`, whose modules all run their own
    class's ``forward`` without hooks: the grouped path computes the stack itself and would
    skip anything else. A parametrised ``Linear`` qualifies, since its ``weight`` gives the
    parametrised value. The settings start with ``d_model`` and ``d_ff``.
    """

    parts: tuple[Any, ...]
    if _runs_class_forward(module, GatedFeedForward) and type(module) is GatedFeedForward:
        parts = (module.gate_up_proj, module.activation, module.dropout, module.down_proj)
    elif _runs_class_forward(module, torch.nn.Sequential) and type(module) is torch.nn.Sequential and len(module) == 4:
        parts = tuple(module)
    else:
        return None
    first, activation, dropout, second = parts
    if not (
        _runs_class_forward(first, torch.nn.Linear)
        and _runs_class_forward(second, torch.nn.Linear)
        and (first.bias is None) == (second.bias is None)
        and type(activation) in (torch.nn.ReLU, torch.nn.GELU, torch.nn.SiLU)
        and _runs_class_forward(activation, type(activation))
        and type(dropout) is torch.nn.Dropout
        and _runs_class_forward(dropout, torch.nn.Dropout)
    ):
        return None
    return (
        first.in_features,
        second.in_features,
        type(activation),
        getattr(activation, "approximate", None),
        float(dropout.p),
        bool(dropout.training),
        isinstance(module, GatedFeedForward),
        first.bias is not None,
    )


def _function_transforms_active() -> bool:
    """Return whether forward-mode automatic differentiation or a ``torch.func`` transform is active."""

    return torch.autograd.forward_ad._current_level >= 0 or torch._C._functorch.peek_interpreter_stack() is not None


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
    "ROUTING_STATISTICS",
    "RouterDType",
    "SoftmaxGatingNode",
    "SparseTopKMoELayerNode",
    "validate_dispatch",
]
