"""Low-rank adapters (LoRA; Hu et al., 2021) as nodes.

An adapted projection with the weight ``W``, ``(out, in)``, computes with ``W + (alpha / rank) B A``,
where ``A`` is ``(rank, in)`` and ``B`` ``(out, rank)``. ``B`` starts at zero, so a new adapter
leaves the layer as it was. The two factors of a projection are a :class:`LoRAWeight`, and the
adapters of one layer a :class:`LoRANode`, which joins the network unlinked: it is never called,
it only holds the factors, so that they train, move, save and load as any node's weights do.

The layer keeps its weights where they were. Each module that holds an adapted weight gets a
class of its own, derived from its class, in which reading the weight returns the stored weight
plus the updates of the adapters that are switched on (see :func:`_attach`). So everything that
reads the weight computes with the adapters, whether it is the module's ``forward``, PyTorch's
attention, a key-value cache or the layer's statistics, while the module's parameters, their
names and the layer's saved weights stay the same.

A slot names one projection of a layer (see :func:`lora_slots`). The projections that a layer
computes with one fused weight, such as the query, key and value of attention, are slots of their
own: each has its factors and adapts its rows of the weight. The functions that work on a whole
network are in :mod:`neubau.lora`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
import math
import threading
from typing import Any, cast

import torch
from torch import Tensor

from neubau.node_types.base_node import Node, Schemas
from neubau.node_types.layer_modules import GatedFeedForward, GroupedQueryAttention, validate_positive_number
from neubau.node_types.transformer_blocks import EncoderLayer
from neubau.utils import validate_flag, walk_child_nodes

# The groups of slots, by which add_lora_adapters selects them: a slot belongs to the group its
# name starts with
_SLOT_GROUPS: tuple[str, ...] = ("attention", "ffn")
# Every slot, in the order in which a node holds its adapters and draws their factors
_SLOT_ORDER: tuple[str, ...] = (
    "attention_query",
    "attention_key",
    "attention_value",
    "attention_out",
    "ffn_in",
    "ffn_out",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)
# On a module with adapted weights: parameter name -> [(first row, row after the last, adapters of
# those rows)], in the order of the rows. Slots of one parameter adapt the same rows or other
# rows, never rows that overlap in part.
_ADAPTERS_ATTRIBUTE = "_lora_adapters"
# On the class such a module gets: the class it had before
_BASE_CLASS_ATTRIBUTE = "_lora_base_class"
# While a thread runs the forward of an adapted module: the adapted weights that call has read so
# far, of the module and of the modules inside it, by the module's id and the parameter's name
_FORWARD_WEIGHTS = threading.local()


class LoRAWeight(torch.nn.Module):
    """The two factors of one adapted projection.

    ``lora_a`` is ``(rank, in_features)`` and ``lora_b`` ``(out_features, rank)``. The update of
    the projection's weight is ``(alpha / rank) * lora_b @ lora_a``, ``(out_features, in_features)``.
    ``lora_b`` starts at zero, so a new adapter changes nothing. While ``enabled`` is False the
    weight is used without the update.
    """

    def __init__(
        self,
        *,
        out_features: int,
        in_features: int,
        rank: int,
        alpha: float,
        generator: torch.Generator | None = None,
    ) -> None:
        """Create the factors and draw ``lora_a`` from ``generator`` (see :meth:`reset_parameters`)."""

        super().__init__()
        self.out_features = _validate_size("out_features", out_features)
        self.in_features = _validate_size("in_features", in_features)
        self.rank = _validate_size("rank", rank)
        self.alpha = validate_positive_number("alpha", alpha)
        self.scale = self.alpha / self.rank
        self.enabled = True
        self.lora_a = torch.nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_b = torch.nn.Parameter(torch.zeros(self.out_features, self.rank))
        self.reset_parameters(generator)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Draw ``lora_a`` as ``torch.nn.Linear`` draws its weight and set ``lora_b`` to zero.

        That is uniformly within ``1 / sqrt(in_features)`` of zero, Kaiming's uniform rule with
        ``a = sqrt(5)``, as in the authors' implementation. ``generator`` is a CPU generator, by
        default PyTorch's global one; the values are drawn on the CPU and copied to the factor.
        """

        bound = 1.0 / math.sqrt(self.in_features)
        values = torch.empty(self.rank, self.in_features).uniform_(-bound, bound, generator=generator)
        with torch.no_grad():
            self.lora_a.copy_(values)
            self.lora_b.zero_()

    def delta(self) -> Tensor:
        """Return the update ``(alpha / rank) * lora_b @ lora_a``, ``(out_features, in_features)``."""

        return (self.lora_b @ self.lora_a) * self.scale

    def extra_repr(self) -> str:
        """Return the sizes, the rank, ``alpha`` and whether the adapter is switched on."""

        return (
            f"out_features={self.out_features}, in_features={self.in_features}, rank={self.rank}, "
            f"alpha={self.alpha:g}, enabled={self.enabled}"
        )


def _validate_size(name: str, value: Any) -> int:
    """Return ``value`` as an int if it is an integer >= 1; a bool is refused."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


# ---------------------------------------------------------------------------
# Adapted weights
# ---------------------------------------------------------------------------


def _adapted_weight(name: str) -> property:
    """Return a class property that reads a module's parameter ``name`` with its adapters' updates."""

    def get(module: torch.nn.Module) -> Tensor | None:
        parameters = module._parameters
        if name not in parameters:
            raise AttributeError(f"'{type(module).__name__}' object has no attribute '{name}'")
        weight = parameters[name]
        if weight is None:
            return None
        # Within one forward of the module the weight is computed once, however often it is read
        read: dict[tuple[int, str], Tensor] | None = getattr(_FORWARD_WEIGHTS, "read", None)
        if read is None:
            return compute(module, weight)
        key = (id(module), name)
        if key not in read:
            read[key] = compute(module, weight)
        return read[key]

    def compute(module: torch.nn.Module, weight: Tensor) -> Tensor:
        # One piece per run of rows: as stored, or plus the updates of the adapters of those rows
        pieces: list[Tensor] = []
        position = 0
        rows = int(weight.shape[0])
        for start, stop, adapters in getattr(module, _ADAPTERS_ATTRIBUTE).get(name, ()):
            update: Tensor | None = None
            for adapter in adapters:
                if adapter.enabled:
                    delta = adapter.delta().to(dtype=weight.dtype)
                    update = delta if update is None else update + delta
            if update is None:
                continue
            if position < start:
                pieces.append(weight[position:start])
            pieces.append((weight if (start, stop) == (0, rows) else weight[start:stop]) + update)
            position = stop
        if not pieces:
            return weight
        if position < rows:
            pieces.append(weight[position:])
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    return property(get, doc=f"The stored {name!r}, plus the updates of the low-rank adapters that are switched on.")


def _forward_reading_each_weight_once(module: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Run the forward of the class ``module`` had before its adapters, with each adapted weight computed once.

    A module may read a weight several times in one call: ``torch.nn.MultiheadAttention`` reads
    ``in_proj_weight`` three times while training and five times in evaluation mode, where it
    checks whether its fast path applies, and the weight of its output projection twice. The
    weights, the module's own and those of the modules inside it, are kept for this call of this
    thread only, so the next call computes them from the factors as they are then, in a graph of
    its own. A read outside such a call, like a layer's own projection for the key-value cache,
    computes the weight as before.
    """

    base = getattr(type(module), _BASE_CLASS_ATTRIBUTE)
    if getattr(_FORWARD_WEIGHTS, "read", None) is not None:
        # Called inside another adapted module's forward, which keeps the weights
        return base.forward(module, *args, **kwargs)
    _FORWARD_WEIGHTS.read = {}
    try:
        return base.forward(module, *args, **kwargs)
    finally:
        _FORWARD_WEIGHTS.read = None


def _attach(module: torch.nn.Module, name: str, start: int, stop: int, adapter: LoRAWeight) -> None:
    """Make ``module.<name>`` add ``adapter``'s update to the rows ``start`` to ``stop`` of the stored weight.

    The module gets a class of its own, derived from its class, with a property of that name. The
    weight stays in the module's parameters under its name, so ``state_dict``,
    ``named_parameters``, ``load_state_dict`` and assigning a new ``Parameter`` work as before.
    The adapter is kept out of the module's submodules: its factors belong to the adapter's node.
    """

    cls = type(module)
    if _BASE_CLASS_ATTRIBUTE not in cls.__dict__:
        adapted = type(
            f"Adapted{cls.__name__}",
            (cls,),
            {
                _BASE_CLASS_ATTRIBUTE: cls,
                "__module__": cls.__module__,
                "forward": _forward_reading_each_weight_once,
            },
        )
        module.__class__ = adapted
        # A plain attribute: a dict is no module, so its adapters do not become submodules
        setattr(module, _ADAPTERS_ATTRIBUTE, {})
        cls = adapted
    if name not in cls.__dict__:
        setattr(cls, name, _adapted_weight(name))
    segments: list[tuple[int, int, list[LoRAWeight]]] = getattr(module, _ADAPTERS_ATTRIBUTE).setdefault(name, [])
    for segment_start, segment_stop, adapters in segments:
        if (segment_start, segment_stop) == (start, stop):
            if not any(attached is adapter for attached in adapters):
                adapters.append(adapter)
            return
    segments.append((start, stop, [adapter]))
    segments.sort(key=lambda segment: segment[:2])


def _detach(module: torch.nn.Module, name: str, adapter: LoRAWeight) -> None:
    """Take ``adapter`` off ``module.<name>``; a module without adapters gets its class back."""

    registry: dict[str, list[tuple[int, int, list[LoRAWeight]]]] | None = module.__dict__.get(_ADAPTERS_ATTRIBUTE)
    if registry is None:
        return
    segments = registry.get(name, [])
    for index, (start, stop, adapters) in enumerate(segments):
        kept = [attached for attached in adapters if attached is not adapter]
        if len(kept) == len(adapters):
            continue
        if kept:
            segments[index] = (start, stop, kept)
        else:
            del segments[index]
        break
    if not segments:
        registry.pop(name, None)
    if not registry:
        module.__class__ = getattr(type(module), _BASE_CLASS_ATTRIBUTE)
        delattr(module, _ADAPTERS_ATTRIBUTE)


def _attached_adapters(node: Node) -> list[LoRAWeight]:
    """Return the adapters attached to the weights of ``node`` and of its child nodes, each once.

    They are those of every adapter set, switched on or off.
    """

    found: dict[int, LoRAWeight] = {}
    for visit in walk_child_nodes([node]):
        model = getattr(visit.node, "model", None)
        if not isinstance(model, torch.nn.Module):
            continue
        for module in model.modules():
            for segments in module.__dict__.get(_ADAPTERS_ATTRIBUTE, {}).values():
                for _, _, adapters in segments:
                    for adapter in adapters:
                        found.setdefault(id(adapter), adapter)
    return list(found.values())


def _refuse_unheld_adapters(nodes: Iterable[Node]) -> None:
    """Raise ``ValueError`` if one of ``nodes`` computes with adapters that no adapter node among them holds.

    Child nodes count as well. Such a node is a layer copied without the nodes of its adapters:
    the copies of their factors would be trained by no optimiser and saved with no node.
    """

    visited = [visit.node for visit in walk_child_nodes(nodes)]
    held = {id(adapter) for node in visited if isinstance(node, LoRANode) for adapter in node.weights().values()}
    for node in visited:
        if any(id(adapter) not in held for adapter in _attached_adapters(node)):
            raise ValueError(
                f"Node {node.name!r} cannot be copied apart from the nodes of its low-rank adapters: copy them "
                "together, as a copy of the network does, or fold the adapters in (merge_lora_adapters) and "
                "take them out (remove_lora_adapters) first"
            )


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Slot:
    """Where the weight of a slot is: the module, its parameter's name and the slot's rows of it."""

    module: torch.nn.Module
    path: str
    parameter: str
    start: int
    stop: int

    @property
    def weight(self) -> torch.nn.Parameter:
        """The stored weight, without any adapter's update."""

        return cast(torch.nn.Parameter, self.module._parameters[self.parameter])

    @property
    def shape(self) -> tuple[int, int]:
        """The slot's ``(out_features, in_features)``."""

        return self.stop - self.start, int(self.weight.shape[1])


def _layer_slots(layer: Node) -> dict[str, _Slot]:
    """Return the slots of ``layer`` by name, in the order of ``_SLOT_ORDER``, or raise ``ValueError``.

    The error names the layer and why it takes no adapters.
    """

    # Validate inputs
    if not isinstance(layer, EncoderLayer):
        raise ValueError(
            f"Node {getattr(layer, 'name', layer)!r} is a {type(layer).__name__}, and low-rank adapters go on "
            "the layers built with EncoderLayer or CausalEncoderLayer"
        )
    attention = getattr(layer, "self_attn", None)
    if isinstance(attention, torch.nn.MultiheadAttention):
        query_rows = key_rows = int(attention.embed_dim)
    elif isinstance(attention, GroupedQueryAttention):
        query_rows = attention.num_heads * attention.head_dim
        key_rows = attention.num_kv_heads * attention.head_dim
    else:
        reason = (
            "has no attention of its own"
            if attention is None
            else f"attends with a {type(attention).__name__}, as a quantised layer does"
        )
        raise ValueError(f"Layer {layer.name!r} takes no low-rank adapters: it {reason}")

    # The attention's fused projection, by its rows, and its output projection
    slots = {
        "attention_query": _Slot(attention, "self_attn", "in_proj_weight", 0, query_rows),
        "attention_key": _Slot(attention, "self_attn", "in_proj_weight", query_rows, query_rows + key_rows),
        "attention_value": _Slot(
            attention, "self_attn", "in_proj_weight", query_rows + key_rows, query_rows + 2 * key_rows
        ),
        "attention_out": _linear_slot(attention.out_proj, "self_attn.out_proj"),
    }

    # The layer's own feed-forward part; that of a child node is the child's
    if layer.ffn_node is None:
        ffn = layer.ffn
        if isinstance(ffn, GatedFeedForward):
            slots["ffn_gate"] = _Slot(ffn.gate_up_proj, "ffn.gate_up_proj", "weight", 0, ffn.d_ff)
            slots["ffn_up"] = _Slot(ffn.gate_up_proj, "ffn.gate_up_proj", "weight", ffn.d_ff, 2 * ffn.d_ff)
            slots["ffn_down"] = _linear_slot(ffn.down_proj, "ffn.down_proj")
        elif isinstance(ffn, torch.nn.Sequential) and len(ffn) == 4:
            slots["ffn_in"] = _linear_slot(ffn[0], "ffn.0")
            slots["ffn_out"] = _linear_slot(ffn[3], "ffn.3")
        else:
            raise ValueError(
                f"Layer {layer.name!r} takes no low-rank adapters: its feed-forward part is a "
                f"{type(ffn).__name__}, not a Linear, activation, Dropout, Linear stack or a GatedFeedForward"
            )

    # Every slot needs a full-precision weight of its rows, which a quantised module does not keep
    for slot in slots.values():
        weight = slot.module._parameters.get(slot.parameter)
        if weight is None or weight.ndim != 2 or int(weight.shape[0]) < slot.stop or not weight.is_floating_point():
            raise ValueError(
                f"Layer {layer.name!r} takes no low-rank adapters: its {slot.path} keeps no full-precision "
                f"{slot.parameter!r} with the rows of its projections (a quantised layer keeps none)"
            )
    return {name: slots[name] for name in _SLOT_ORDER if name in slots}


def _linear_slot(module: torch.nn.Module, path: str) -> _Slot:
    """Return the slot of all rows of the ``weight`` of ``module``."""

    weight = module._parameters.get("weight")
    return _Slot(module, path, "weight", 0, 0 if weight is None else int(weight.shape[0]))


def lora_slots(layer: Node) -> dict[str, tuple[int, int]]:
    """Return the slots of ``layer`` that take low-rank adapters, each with its ``(out_features, in_features)``.

    A slot is one projection of a layer built with ``EncoderLayer`` or ``CausalEncoderLayer``:

    - ``attention_query``, ``attention_key`` and ``attention_value``, the rows of the attention's
      fused input projection (``self_attn.in_proj_weight``), and ``attention_out``, its output
      projection. With fewer key and value heads than query heads the key and value slots have
      fewer rows than the query slot.
    - ``ffn_in`` and ``ffn_out``, the two linear layers of a dense feed-forward part, or
      ``ffn_gate``, ``ffn_up`` and ``ffn_down`` of a gated one (SwiGLU or GeGLU), whose gate and
      up projection are the rows of one fused weight. A layer whose feed-forward part is a child
      node, such as a mixture of experts, has none: those weights are the child's.

    The names start with the slot's group, ``attention`` or ``ffn``. Any other node, a layer
    without attention of its own, such as a population layer that holds its experts' layers, and
    a quantised layer raise a ``ValueError`` that says why.
    """

    return {name: slot.shape for name, slot in _layer_slots(layer).items()}


def _missing_group_reason(layer: Node, group: str) -> str:
    """Return why ``layer`` has no slot of ``group``."""

    ffn_node = getattr(layer, "ffn_node", None)
    if group == "ffn" and ffn_node is not None:
        return (
            f"its feed-forward part is the child node {ffn_node.name!r}, a {type(ffn_node).__name__}, "
            "whose weights the layer does not hold"
        )
    return f"it has no {group} slots"


def _resolve_slots(layer: Node, slots: str | Iterable[str] | None) -> list[str]:
    """Return the slot names of ``layer`` that ``slots`` selects, in the order a node holds them.

    ``slots`` holds slot names and the groups ``"attention"`` and ``"ffn"``; None selects every
    slot the layer has. A name that is no slot, and a slot or group that this layer lacks, raise
    ``ValueError``.
    """

    available = _layer_slots(layer)
    if slots is None:
        return list(available)
    requested = [slots] if isinstance(slots, str) else list(slots)
    selected: set[str] = set()
    for item in requested:
        if item in _SLOT_GROUPS:
            members = [name for name in available if name.split("_")[0] == item]
            if not members:
                raise ValueError(
                    f"Layer {layer.name!r} has no {item!r} slots for low-rank adapters: "
                    f"{_missing_group_reason(layer, item)}"
                )
            selected.update(members)
        elif item in available:
            selected.add(item)
        elif item in _SLOT_ORDER:
            raise ValueError(
                f"Layer {layer.name!r} has no slot {item!r} for low-rank adapters: "
                f"{_missing_group_reason(layer, item.split('_')[0])}; its slots are {list(available)}"
            )
        else:
            raise ValueError(
                f"Unknown slot {item!r} for low-rank adapters; the slots are {list(_SLOT_ORDER)} "
                f"and the groups {list(_SLOT_GROUPS)}"
            )
    if not selected:
        raise ValueError(f"slots must name at least one slot or group, got {requested!r}")
    return [name for name in available if name in selected]


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------


class LoRANode(Node):
    """The low-rank adapters of one layer, kept apart from the layer's weights.

    ``target`` is the name of the layer's node and ``adapter`` the name of the adapter set the
    node belongs to; a layer can have nodes of several sets, whose updates add up. ``shapes``
    gives each adapted slot (see :func:`lora_slots`) its ``(out_features, in_features)``. The
    node's ``model`` holds one :class:`LoRAWeight` per slot under the slot's name, so its weights
    are ``<slot>.lora_a`` and ``<slot>.lora_b``.

    The node joins a network unlinked and is saved and loaded with it, or with a network of
    adapter nodes alone. :meth:`attach` makes a layer's weights use the factors, which loading
    a network does for the adapter nodes whose layers it holds. ``enabled`` says whether the layer
    computes with them; it is saved with the node when it is False.
    """

    def __init__(
        self,
        name: str,
        *,
        target: str,
        rank: int,
        alpha: float,
        shapes: Mapping[str, Sequence[int]],
        adapter: str = "lora",
        enabled: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        """Create the adapters of ``shapes`` and draw their first factors from ``generator``."""

        super().__init__(name=name)
        self.type = "lora"
        self.target = str(target)
        self.adapter = str(adapter)
        self.rank = _validate_size("rank", rank)
        self.alpha = validate_positive_number("alpha", alpha)
        unknown = sorted(set(shapes) - set(_SLOT_ORDER))
        if unknown:
            raise ValueError(f"LoRA node {self.name!r}: unknown slots {unknown}; the slots are {list(_SLOT_ORDER)}")
        if not shapes:
            raise ValueError(f"LoRA node {self.name!r} needs at least one slot")
        for slot, shape in shapes.items():
            if len(shape) != 2:
                raise ValueError(
                    f"LoRA node {self.name!r}: slot {slot!r} needs (out_features, in_features), got {list(shape)}"
                )
        self.shapes: dict[str, tuple[int, int]] = {
            slot: (int(shapes[slot][0]), int(shapes[slot][1])) for slot in _SLOT_ORDER if slot in shapes
        }
        self.model = torch.nn.ModuleDict(
            {
                slot: LoRAWeight(
                    out_features=out_features,
                    in_features=in_features,
                    rank=self.rank,
                    alpha=self.alpha,
                    generator=generator,
                )
                for slot, (out_features, in_features) in self.shapes.items()
            }
        )
        self.trainable = True
        self.set_enabled(validate_flag("enabled", enabled))

    @classmethod
    def for_layer(
        cls,
        layer: Node,
        *,
        name: str,
        rank: int,
        alpha: float,
        slots: str | Iterable[str] | None = None,
        adapter: str = "lora",
        generator: torch.Generator | None = None,
    ) -> LoRANode:
        """Build adapters sized for the weights of ``layer`` in ``slots``, by default all its slots.

        The node is not attached yet (see :meth:`attach`). ``slots`` holds slot names and groups,
        as in :func:`~neubau.lora.add_lora_adapters`.
        """

        available = _layer_slots(layer)
        return cls(
            name=name,
            target=str(layer.name),
            rank=rank,
            alpha=alpha,
            shapes={slot: available[slot].shape for slot in _resolve_slots(layer, slots)},
            adapter=adapter,
            generator=generator,
        )

    def to_persisted_config(self) -> dict[str, Any]:
        """Return the target, the adapter set, the rank, ``alpha`` and the slots' shapes; ``enabled`` when False."""

        config: dict[str, Any] = {
            "target": self.target,
            "adapter": self.adapter,
            "rank": self.rank,
            "alpha": self.alpha,
            "shapes": {slot: list(shape) for slot, shape in self.shapes.items()},
        }
        if not self.enabled:
            config["enabled"] = False
        return config

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> LoRANode:
        """Rebuild the node from its saved configuration; loading its weights follows."""

        return cls(
            name=name,
            target=str(payload["target"]),
            adapter=str(payload["adapter"]),
            rank=int(payload["rank"]),
            alpha=float(payload["alpha"]),
            shapes={str(slot): tuple(shape) for slot, shape in dict(payload["shapes"]).items()},
            enabled=bool(payload.get("enabled", True)),
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Refuse a link: the node only holds factors and takes no part in the graph."""

        _ = input_schemas
        raise ValueError(
            f"LoRA node {self.name!r} holds the low-rank adapters of {self.target!r} and computes nothing "
            "itself: leave it unlinked"
        )

    def weights(self) -> dict[str, LoRAWeight]:
        """Return the adapters by slot."""

        return {
            slot: module
            for slot, module in cast(torch.nn.ModuleDict, self.model).items()
            if isinstance(module, LoRAWeight)
        }

    def _slots_of(self, layer: Node) -> dict[str, _Slot]:
        """Return the slots of ``layer`` that this node adapts, after checking that it fits the layer."""

        if str(layer.name) != self.target:
            raise ValueError(f"LoRA node {self.name!r} adapts {self.target!r}, not {layer.name!r}")
        available = _layer_slots(layer)
        for slot, shape in self.shapes.items():
            if slot not in available:
                raise ValueError(
                    f"LoRA node {self.name!r} adapts the slot {slot!r}, which layer {layer.name!r} lacks; "
                    f"its slots are {list(available)}"
                )
            if available[slot].shape != shape:
                raise ValueError(
                    f"LoRA node {self.name!r} adapts a weight of shape {shape} in the slot {slot!r}, and that "
                    f"of layer {layer.name!r} has the shape {available[slot].shape}"
                )
        return {slot: available[slot] for slot in self.shapes}

    def attach(self, layer: Node) -> None:
        """Make the weights of ``layer`` in this node's slots add its updates.

        ``layer`` is the node named ``target``, with weights of the slots' shapes; anything else
        raises ``ValueError`` before the layer changes. The factors stay on their device and in
        their dtype, so move the node to the layer's device first. Attaching twice changes nothing.
        """

        slots = self._slots_of(layer)
        for name, adapter in self.weights().items():
            slot = slots[name]
            _attach(slot.module, slot.parameter, slot.start, slot.stop, adapter)

    def detach(self, layer: Node) -> None:
        """Take this node's updates off the weights of ``layer``, which then computes without them."""

        if str(layer.name) != self.target:
            raise ValueError(f"LoRA node {self.name!r} adapts {self.target!r}, not {layer.name!r}")
        # The layer's modules and those of its child nodes: a layer that shares another layer's
        # attention reads it from that layer, a child node
        models = [visit.node.model for visit in walk_child_nodes([layer]) if visit.node.model is not None]
        for module in [module for model in models for module in model.modules()]:
            for parameter in list(module.__dict__.get(_ADAPTERS_ATTRIBUTE, {})):
                for adapter in self.weights().values():
                    _detach(module, parameter, adapter)

    def attached_to(self, layer: Node) -> bool:
        """Return whether the weights of ``layer`` use this node's factors."""

        attached = {id(adapter) for adapter in _attached_adapters(layer)}
        return any(id(adapter) in attached for adapter in self.weights().values())

    @property
    def enabled(self) -> bool:
        """Whether the layer computes with the adapters; True if any of them is switched on."""

        return any(adapter.enabled for adapter in self.weights().values())

    def set_enabled(self, enabled: bool) -> None:
        """Switch the adapters on or off. A compiled network is compiled again for the other setting."""

        for adapter in self.weights().values():
            adapter.enabled = bool(enabled)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Start new adapters: each ``lora_a`` drawn afresh, slot by slot, and each ``lora_b`` zero."""

        for adapter in self.weights().values():
            adapter.reset_parameters(generator)

    def merge_into(self, layer: Node) -> None:
        """Fold the adapters that are switched on into the weights of ``layer``, zero their ``lora_b`` and switch off.

        The layer computes the same afterwards, up to rounding, with the updates in its stored
        weights. ``layer`` must be the one the node is attached to.
        """

        slots = self._slots_of(layer)
        if not self.attached_to(layer):
            raise ValueError(f"LoRA node {self.name!r} is not attached to layer {layer.name!r}")
        with torch.no_grad():
            for name, adapter in self.weights().items():
                if not adapter.enabled:
                    continue
                slot = slots[name]
                weight = slot.weight
                weight[slot.start : slot.stop].add_(adapter.delta().to(device=weight.device, dtype=weight.dtype))
                adapter.lora_b.zero_()
        self.set_enabled(False)


__all__ = ["LoRANode", "LoRAWeight", "lora_slots"]
