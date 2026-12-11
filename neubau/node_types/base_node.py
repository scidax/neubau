from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal
import contextvars
import copy
import hashlib
import secrets
import uuid
import weakref

import torch

from neubau.utils import clone_node_mapping, ensure_int_list, walk_child_nodes

Schema = list[int]
Schemas = list[Schema]


def validate_batch_sequence_hidden(x: torch.Tensor, *, name: str, d_model: int | None = None) -> tuple[int, int, int]:
    """Validate `(B, S, D)` tensors and optionally enforce `D == d_model`."""

    if not isinstance(x, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(x)!r}")
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (batch, seq_len, d_model), got shape {tuple(x.shape)}")

    batch_size, seq_len, hidden_size = map(int, x.shape)
    if d_model is not None and int(hidden_size) != int(d_model):
        raise ValueError(f"{name} last dim must be d_model={int(d_model)}, got {int(hidden_size)}")

    return batch_size, seq_len, hidden_size


def validate_batch_sequence_mask(
    mask: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    seq_len: int,
) -> None:
    """Validate `(B, S)` boolean masks where True indicates padding."""

    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(mask)!r}")
    if mask.ndim != 2:
        raise ValueError(f"{name} must have shape (batch, seq_len), got {tuple(mask.shape)}")
    if mask.dtype != torch.bool:
        raise ValueError(f"{name} must be dtype=bool, got {mask.dtype}")
    if int(mask.shape[0]) != int(batch_size) or int(mask.shape[1]) != int(seq_len):
        raise ValueError(f"{name} must have shape ({batch_size}, {seq_len}), got {tuple(mask.shape)}")


# Bounded caches of masks whose content check already passed, keyed by
# (id(mask), mask._version, ...) so a mask reused across an N-layer stack is
# content-validated once, avoiding a GPU->CPU sync per layer per step. A
# mutated mask misses the cache and is re-validated. Each entry keeps a weak
# reference to its mask, so a new mask that reuses a freed mask's id misses
# too. Bounded to prevent unbounded growth under changing masks.
# id of the outermost Network whose forward pass is running (None outside one), so that nodes
# shared by several networks can keep per-network records such as the right-padding check's
_RUNNING_NETWORK: contextvars.ContextVar[int | None] = contextvars.ContextVar("neubau_running_network", default=None)

# Data that the calls of one forward pass of the outermost network share, keyed by the node code
# that keeps it (None outside a forward pass); a shared mixture keeps its stacked expert weights here
_FORWARD_PASS: contextvars.ContextVar[dict[Any, Any] | None] = contextvars.ContextVar(
    "neubau_forward_pass", default=None
)

# Masks that passed a content check, keyed by mask tensor and version, with the check's result
_CAUSAL_MASK_VALIDATED: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]] = {}
_RIGHT_PADDED_VALIDATED: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]] = {}
_MASK_CACHE_LIMIT = 1024


def _mask_cache_key(mask: torch.Tensor, *extra: Any) -> tuple[Any, ...] | None:
    """Return the cache key of a mask's content check, or None for a mask that is not cached.

    Inference tensors (created under ``torch.inference_mode``) have no version counter, so
    an in-place change cannot be detected and their checks are not cached.
    """

    if mask.is_inference():
        return None
    return (id(mask), mask._version, str(mask.device), *extra)


def _cached_mask_check(
    cache: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]],
    key: tuple[Any, ...] | None,
    mask: torch.Tensor,
) -> bool | None:
    """Return the cached result of `mask`'s content check under `key`, or None if there is none."""

    entry = None if key is None else cache.get(key)
    if entry is None or entry[0]() is not mask:
        return None
    return entry[1]


def _cache_mask_check(
    cache: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]],
    key: tuple[Any, ...] | None,
    mask: torch.Tensor,
    result: bool,
) -> None:
    """Remember that `mask` passed a content check in its current version, with its result."""

    if key is None:
        return
    if len(cache) >= _MASK_CACHE_LIMIT:
        cache.clear()
    cache[key] = (weakref.ref(mask), result)


def validate_causal_mask(causal_mask: torch.Tensor, *, tgt_len: int, exact: bool = False) -> None:
    """Validate `(T, T)` boolean causal attention masks; True blocks a key.

    The mask must block every future position. With ``exact=True`` it must block only
    those, as layers that attend with ``is_causal=True`` instead of the mask need. The
    content check costs a host sync, so it runs once per mask tensor and version (every
    time for a tensor created under ``torch.inference_mode``, which has no version), and
    it is skipped for a mask on the meta device and while ``torch.compile`` traces the
    caller, which keeps the traced graph whole. A caller that compiles a network can run
    this check on its causal mask once, before the compiled calls.
    """

    # Cheap structural checks always run; no allocation, no host sync.
    if not isinstance(causal_mask, torch.Tensor):
        raise ValueError(f"causal_mask must be a torch.Tensor, got {type(causal_mask)!r}")
    if causal_mask.ndim != 2:
        raise ValueError(f"causal_mask must have shape (tgt_len, tgt_len), got {tuple(causal_mask.shape)}")
    if causal_mask.dtype != torch.bool:
        raise ValueError(f"causal_mask must be dtype=bool, got {causal_mask.dtype}")
    if int(causal_mask.shape[0]) != int(tgt_len) or int(causal_mask.shape[1]) != int(tgt_len):
        raise ValueError(f"causal_mask must have shape ({tgt_len}, {tgt_len}), got {tuple(causal_mask.shape)}")
    if torch.compiler.is_compiling() or causal_mask.is_meta:
        return

    # Skip the expensive triangle-content check (triu + gather + host sync)
    # for masks already validated in their current version.
    cache_key = _mask_cache_key(causal_mask, int(tgt_len), bool(exact))
    if _cached_mask_check(_CAUSAL_MASK_VALIDATED, cache_key, causal_mask) is not None:
        return

    future_positions = torch.triu(torch.ones_like(causal_mask, dtype=torch.bool), diagonal=1)
    if not bool(causal_mask[future_positions].all()):
        raise ValueError("causal_mask must block every future sequence position")
    if exact:
        blocked_other = int(causal_mask[~future_positions].sum())
        if blocked_other:
            raise ValueError(
                "causal_mask must block only future sequence positions for a layer that attends "
                f"with is_causal=True, but it blocks {blocked_other} past or current positions"
            )

    _cache_mask_check(_CAUSAL_MASK_VALIDATED, cache_key, causal_mask, True)


def _empty_attention_output(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor | None:
    """Return the output of attention without a query or without a key, else None.

    ``torch.nn.MultiheadAttention`` cannot reshape a tensor that has no elements, so it fails
    on an empty batch or a zero-length sequence. Such an input gets what a query that sees no
    key gets in NEUBAU: zeros, shaped like ``query``. The empty reduction keeps an autograd
    edge to ``query`` without reading any of its values.
    """

    if query.shape[0] and query.shape[1] and key.shape[1]:
        return None
    return torch.zeros_like(query) + query.reshape(-1)[:0].sum()


def validate_right_padded(pad_mask: torch.Tensor) -> bool:
    """Validate that a boolean `(B, S)` pad mask (True marks padding) is right-padded.

    Right-padded means no real token follows padding in any row; unpadded and fully
    padded rows qualify. Returns whether the mask contains any padding, read with the
    same host sync, since a mask without padding passes whatever side a collator pads.
    The content check runs once per mask tensor and version (every time for a tensor
    created under ``torch.inference_mode``, which has no version), and it is skipped,
    returning False, for a mask on the meta device and while ``torch.compile`` traces the
    caller, which keeps the traced graph whole. A caller that compiles a network with
    ``padding_side="right"`` layers can run this check on a batch before the compiled call.
    """

    # Cheap structural checks always run; no allocation, no host sync.
    if not isinstance(pad_mask, torch.Tensor):
        raise ValueError(f"pad_mask must be a torch.Tensor, got {type(pad_mask)!r}")
    if pad_mask.ndim != 2:
        raise ValueError(f"pad_mask must have shape (batch, seq_len), got {tuple(pad_mask.shape)}")
    if pad_mask.dtype != torch.bool:
        raise ValueError(f"pad_mask must be dtype=bool, got {pad_mask.dtype}")
    if torch.compiler.is_compiling() or pad_mask.is_meta:
        return False

    cache_key = _mask_cache_key(pad_mask)
    cached = _cached_mask_check(_RIGHT_PADDED_VALIDATED, cache_key, pad_mask)
    if cached is not None:
        return cached

    # A real position right after a padded one breaks right padding; one host sync reads
    # that and whether the mask has padding at all.
    real_after_padding = (pad_mask[:, :-1] & ~pad_mask[:, 1:]).any(dim=1)
    violated, has_padding = torch.stack((real_after_padding.any(), pad_mask.any())).tolist()
    if violated:
        rows = real_after_padding.nonzero().flatten().tolist()
        shown_rows = f"{rows[:8]} and {len(rows) - 8} more" if len(rows) > 8 else f"{rows}"
        raise ValueError(
            "pad_mask must be right-padded (no real token after padding), but rows "
            f"{shown_rows} have a real token after padding; left-padded or packed sequences "
            "need padding_side='any'"
        )

    _cache_mask_check(_RIGHT_PADDED_VALIDATED, cache_key, pad_mask, bool(has_padding))
    return bool(has_padding)


def format_device_mismatch(
    *,
    context: str,
    entity: str,
    actual: torch.device,
    expected: torch.device,
    network_name: str | None = None,
) -> str:
    """Build a consistent device mismatch error message."""

    prefix = f"{context}: "
    if network_name is not None:
        prefix = f"{context} for network {network_name!r}: "
    return f"{prefix}{entity} is on {actual}, expected {expected}"


class Node:
    """Reusable computation unit wrapping a callable or `torch.nn.Module`."""

    # The run settings this node type takes, with their defaults: attributes of these names
    # that a network sets (see `Network.set_run_settings`). They are no part of the state ID.
    RUN_SETTINGS: ClassVar[dict[str, Any]] = {}

    def __init__(self, name: str, func: Callable[..., Any] | None = None) -> None:
        """Create a node with optional callable behaviour."""

        self.name = str(name)
        self.object_id = uuid.uuid4().hex
        self.id: int | None = None
        self.set_id()
        self.type: str | None = None
        self.func = func
        self.model: torch.nn.Module | None = None
        self.trainable = False
        self.input_schema: Schema | None = None
        self.input_schemas: Schemas | None = None
        self.output_schema: Schema | None = None
        self.output_schemas: Schemas | None = None
        self.initialized_in_network = False
        self.description = ""
        self.metadata: dict[str, Any] = {}
        self.schema_reuse: Literal["strict", "tolerant"] = "strict"
        self.used_in_networks: set[str] = set()
        self.configured_schema: tuple[Schemas, Schemas] | None = None
        self.last_saved_state_id: str | None = None
        # Version-keyed cache of this node's own-weight digest. Invalidated when
        # any owned parameter/buffer changes (tracked via tensor `_version`),
        # so training steps transparently force a recompute on next save.
        self._weight_digest_cache: str | None = None
        self._weight_digest_key: tuple[Any, ...] | None = None

    @property
    def device(self) -> torch.device | None:
        """Return the device of the first model parameter, if present."""

        if self.model is None:
            return None
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return None

    def to(self, device: torch.device | str) -> Node:
        """Move this node and all child-node modules to `device`."""

        seen_model_ids: set[int] = set()
        for visit in walk_child_nodes([self]):
            model = getattr(visit.node, "model", None)
            if model is None or id(model) in seen_model_ids:
                continue
            seen_model_ids.add(id(model))
            model.to(device)
        return self

    def child_nodes(self) -> list[Node]:
        """Return internally-owned child nodes."""

        return []

    def _run_settings_warning(self) -> str | None:
        """Return a warning about run settings of this node that have no effect together, if any."""

        return None

    def include_own_parameters_with_children(self) -> bool:
        """Return whether own parameters should be collected with children."""

        return True

    def persisted_config_base(self) -> dict[str, Any]:
        """Return persisted config fields shared by all core nodes."""

        return {}

    def to_persisted_config(self) -> dict[str, Any]:
        """Return JSON-serialisable configuration for this node."""

        return self.persisted_config_base()

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> Node:
        """Construct a node from persisted configuration."""

        if payload:
            raise ValueError(
                f"{cls.__module__}.{cls.__qualname__} does not support payload keys: " f"{sorted(payload)}"
            )
        return cls(name=name)

    @property
    def state_id(self) -> str:
        """Return the deterministic content identity used by core persistence."""

        from neubau.persistence.nodes import compute_node_state_id

        return compute_node_state_id(self)

    def save(self, *, parts_dir: Path | None = None, overwrite: bool = True) -> str:
        """Save this node through core persistence and return its object id."""

        from neubau.persistence.nodes import save_node

        state_id = save_node(
            self,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            overwrite=overwrite,
        )
        self.last_saved_state_id = state_id
        return self.object_id

    @classmethod
    def load(
        cls,
        object_id: str,
        *,
        parts_dir: Path | None = None,
        map_location: torch.device | str | None = "cpu",
    ) -> Node:
        """Load a node through core persistence."""

        from neubau.persistence.nodes import load_node

        node = load_node(
            object_id,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            map_location=map_location,
        )
        if not isinstance(node, cls):
            raise TypeError(f"Loaded node is {type(node).__name__}, cannot return as {cls.__name__}")
        return node

    def set_id(self) -> int:
        """Set and return a non-persistent runtime id."""

        if self.id is not None:
            return self.id
        hasher = hashlib.sha256()
        hasher.update(self.name.encode("utf-8"))
        hasher.update(secrets.token_bytes(8))
        self.id = int.from_bytes(hasher.digest()[:8], "big", signed=False)
        return self.id

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Configure a schema-preserving single-input/single-output node."""

        schema = ensure_int_list(input_schema)
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(schema)
        self.output_schemas = [list(schema)]
        self.initialized_in_network = True
        return list(schema)

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure this node from all input-port schemas."""

        if not input_schemas:
            raise ValueError(f"Node {self.name!r} received no input schemas")
        first = ensure_int_list(input_schemas[0])
        for schema in input_schemas[1:]:
            if ensure_int_list(schema) != first:
                raise ValueError(f"Node {self.name!r} received mismatched input schemas: {input_schemas}")
        return [self.configure_from_schema(first)]

    def _capture_schema_state(self) -> dict[str, Any]:
        """Return a detached snapshot of mutable graph-schema state."""

        return {
            "input_schema": copy.deepcopy(self.input_schema),
            "input_schemas": copy.deepcopy(self.input_schemas),
            "output_schema": copy.deepcopy(self.output_schema),
            "output_schemas": copy.deepcopy(self.output_schemas),
            "initialized_in_network": self.initialized_in_network,
            "used_in_networks": set(self.used_in_networks),
            "configured_schema": copy.deepcopy(self.configured_schema),
        }

    def _restore_schema_state(self, state: dict[str, Any]) -> None:
        """Restore mutable graph-schema state from a captured snapshot."""

        self.input_schema = copy.deepcopy(state["input_schema"])
        self.input_schemas = copy.deepcopy(state["input_schemas"])
        self.output_schema = copy.deepcopy(state["output_schema"])
        self.output_schemas = copy.deepcopy(state["output_schemas"])
        self.initialized_in_network = bool(state["initialized_in_network"])
        self.used_in_networks = set(state["used_in_networks"])
        self.configured_schema = copy.deepcopy(state["configured_schema"])

    def shared_node_attribute_names(self) -> list[str]:
        """Return node-reference attributes that remain shared during cloning.

        Clone logic temporarily detaches these attributes before deep-copying and
        then restores either a clone in the same group or the external reference.
        """

        return []

    def clone(self) -> Node:
        """Return a deep copy with fresh persistence and graph state.

        The whole node graph is deep-copied so internal module aliasing (for
        example an aggregate ``ModuleDict`` that also exposes its submodules as
        attributes) stays consistent between the clone's ``model`` and its
        attributes. Nodes listed by ``shared_node_attribute_names`` remain shared
        by reference instead of being duplicated.
        """

        return clone_node_mapping({"node": self})["node"]

    def architecture(self) -> dict[str, Any]:
        """Return a JSON-friendly node architecture summary."""

        param_count = 0
        model_class = None
        if self.model is not None:
            param_count = sum(int(parameter.numel()) for parameter in self.model.parameters())
            model_class = f"{self.model.__class__.__module__}.{self.model.__class__.__qualname__}"
        return {
            "name": self.name,
            "type": self.type,
            "id": self.id,
            "description": self.description,
            "trainable": self.trainable,
            "interfaces": {
                "input_schemas": copy.deepcopy(self.input_schemas),
                "output_schemas": copy.deepcopy(self.output_schemas),
            },
            "model": {"class": model_class, "param_count": param_count},
            "metadata": copy.deepcopy(self.metadata),
        }

    def __call__(self, *args: Any) -> tuple[Any, ...]:
        """Execute the callable or return the first argument unchanged."""

        if self.func is None:
            if len(args) != 1:
                raise ValueError(f"Node {self.name!r} expected one input, got {len(args)}")
            return (args[0],)
        value = self.func(*args)
        return value if isinstance(value, tuple) else (value,)


BaseNode = Node

__all__ = [
    "BaseNode",
    "Node",
    "Schema",
    "Schemas",
    "format_device_mismatch",
    "validate_batch_sequence_hidden",
    "validate_batch_sequence_mask",
    "validate_causal_mask",
    "validate_right_padded",
]
