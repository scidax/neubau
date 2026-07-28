from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
import copy
import hashlib
import secrets
import uuid

import torch

from baukasten_core.utils import ensure_int_list

Schema = list[int]
Schemas = list[Schema]


def validate_batch_sequence_hidden(
    x: torch.Tensor, *, name: str, d_model: int | None = None
) -> tuple[int, int, int]:
    """Validate `(B, S, D)` tensors and optionally enforce `D == d_model`."""

    if not isinstance(x, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(x)!r}")
    if x.ndim != 3:
        raise ValueError(
            f"{name} must have shape (batch, seq_len, d_model), got shape {tuple(x.shape)}"
        )

    batch_size, seq_len, hidden_size = map(int, x.shape)
    if d_model is not None and int(hidden_size) != int(d_model):
        raise ValueError(
            f"{name} last dim must be d_model={int(d_model)}, got {int(hidden_size)}"
        )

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
        raise ValueError(
            f"{name} must have shape (batch, seq_len), got {tuple(mask.shape)}"
        )
    if mask.dtype != torch.bool:
        raise ValueError(f"{name} must be dtype=bool, got {mask.dtype}")
    if int(mask.shape[0]) != int(batch_size) or int(mask.shape[1]) != int(seq_len):
        raise ValueError(
            f"{name} must have shape ({batch_size}, {seq_len}), got {tuple(mask.shape)}"
        )


def validate_causal_mask(causal_mask: torch.Tensor, *, tgt_len: int) -> None:
    """Validate `(T, T)` boolean causal attention masks."""

    if not isinstance(causal_mask, torch.Tensor):
        raise ValueError(
            f"causal_mask must be a torch.Tensor, got {type(causal_mask)!r}"
        )
    if causal_mask.ndim != 2:
        raise ValueError(
            f"causal_mask must have shape (tgt_len, tgt_len), got {tuple(causal_mask.shape)}"
        )
    if causal_mask.dtype != torch.bool:
        raise ValueError(f"causal_mask must be dtype=bool, got {causal_mask.dtype}")
    if int(causal_mask.shape[0]) != int(tgt_len) or int(causal_mask.shape[1]) != int(
        tgt_len
    ):
        raise ValueError(
            f"causal_mask must have shape ({tgt_len}, {tgt_len}), got {tuple(causal_mask.shape)}"
        )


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

    def __init__(self, name: str, func: Callable[..., Any] | None = None) -> None:
        """Create a node with optional callable behavior."""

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
        """Move the wrapped module to `device` when this node has one."""

        if self.model is not None:
            self.model.to(device)
        return self

    def child_nodes(self) -> list[Node]:
        """Return internally-owned child nodes."""

        return []

    def include_own_parameters_with_children(self) -> bool:
        """Return whether own parameters should be collected with children."""

        return True

    def persisted_config_base(self) -> dict[str, Any]:
        """Return persisted config fields shared by all core nodes."""

        return {}

    def to_persisted_config(self) -> dict[str, Any]:
        """Return JSON-serializable configuration for this node."""

        return self.persisted_config_base()

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> Node:
        """Construct a node from persisted configuration."""

        if payload:
            raise ValueError(
                f"{cls.__module__}.{cls.__qualname__} does not support payload keys: "
                f"{sorted(payload)}"
            )
        return cls(name=name)

    @property
    def state_id(self) -> str:
        """Return the deterministic content identity used by core persistence."""

        from baukasten_core.persistence.nodes import compute_node_state_id

        return compute_node_state_id(self)

    def save(self, *, parts_dir: Path | None = None, overwrite: bool = True) -> str:
        """Save this node through core persistence and return its object id."""

        from baukasten_core.persistence.nodes import save_node

        state_id = save_node(
            self,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            overwrite=overwrite,
        )
        self.last_saved_state_id = state_id
        return self.object_id

    @classmethod
    def load(cls, object_id: str, *, parts_dir: Path | None = None) -> Node:
        """Load a node through core persistence."""

        from baukasten_core.persistence.nodes import load_node

        node = load_node(object_id, parts_dir=Path(".parts") if parts_dir is None else parts_dir)
        if not isinstance(node, cls):
            raise TypeError(
                f"Loaded node is {type(node).__name__}, cannot return as {cls.__name__}"
            )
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
                raise ValueError(
                    f"Node {self.name!r} received mismatched input schemas: {input_schemas}"
                )
        return [self.configure_from_schema(first)]

    def rebind_shared_nodes(self, nodes_by_object_id: dict[str, Node]) -> None:
        """Rebind shared node dependencies to canonical instances after load.

        Subclasses holding references to shared nodes (e.g. a tied embedding)
        override this to adopt the network's already-loaded instance, preserving
        object identity and weight sharing. Default is a no-op.
        """

        return None

    def clone_shared_attrs(self) -> list[str]:
        """Return attribute names holding shared nodes excluded from deep copy.

        Attributes named here (e.g. an attached FFN child or tied embedding) are
        rebound by reference on the clone so weight sharing and node identity are
        preserved rather than duplicated.
        """

        return []

    def clone(self) -> Node:
        """Return a deep copy with fresh persistence and graph state.

        The whole node graph is deep-copied so internal module aliasing (for
        example an aggregate ``ModuleDict`` that also exposes its submodules as
        attributes) stays consistent between the clone's ``model`` and its
        attributes. Shared nodes listed by ``clone_shared_attrs`` are rebound by
        reference instead of duplicated.
        """

        # Detach shared nodes so deepcopy does not duplicate them.
        shared_names = self.clone_shared_attrs()
        detached: dict[str, Any] = {}
        for attr_name in shared_names:
            if hasattr(self, attr_name):
                detached[attr_name] = getattr(self, attr_name)
                setattr(self, attr_name, None)
        try:
            cloned = copy.deepcopy(self)
        finally:
            # Restore originals on self and rebind by reference on the clone.
            for attr_name, value in detached.items():
                setattr(self, attr_name, value)
                setattr(cloned, attr_name, value)

        # Reset identity and graph state on the clone.
        cloned.object_id = uuid.uuid4().hex
        cloned.last_saved_state_id = None
        cloned.used_in_networks = set()
        cloned.configured_schema = None
        cloned.input_schemas = None
        cloned.output_schemas = None
        return cloned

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
]
