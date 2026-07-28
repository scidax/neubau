from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import importlib
import json
from pathlib import Path
import shutil
from typing import Any

import torch

from baukasten_core.callables import callable_id_for, resolve_callable
from baukasten_core.constants import NODE_PART_FORMAT, NODE_WEIGHTS_BACKEND_FORMAT
from baukasten_core.persistence.backend import DEFAULT_BACKEND


def _canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON in a canonical hash-stable form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    """Return SHA-256 hex digest."""

    return hashlib.sha256(data).hexdigest()


def _class_path(cls: type[Any]) -> str:
    """Return an import path for a class."""

    return f"{cls.__module__}.{cls.__qualname__}"


def _import_class(import_path: str) -> type[Any]:
    """Import a class from a fully qualified path."""

    parts = import_path.split(".")
    for index in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:index])
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        obj: Any = module
        for attr in parts[index:]:
            obj = getattr(obj, attr)
        return obj
    raise ValueError(f"Cannot import class from path: {import_path!r}")


def _state_dict_digest(state: dict[str, Any]) -> str | None:
    """Return a deterministic digest for tensor state."""

    if not state:
        return None
    hasher = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        hasher.update(str(key).encode("utf-8"))
        hasher.update(b"|")
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            hasher.update(str(tensor.dtype).encode("utf-8"))
            hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
            hasher.update(tensor.numpy().tobytes())
        else:
            hasher.update(repr(value).encode("utf-8"))
    return hasher.hexdigest()


def _child_owned_storage_ptrs(node: Any) -> set[int]:
    """Return storage pointers of tensors owned by child-node models."""

    owned: set[int] = set()
    for child_node in node.child_nodes() if hasattr(node, "child_nodes") else []:
        child_model = getattr(child_node, "model", None)
        if child_model is None:
            continue
        for tensor in child_model.state_dict().values():
            if isinstance(tensor, torch.Tensor):
                owned.add(tensor.data_ptr())
    return owned


def _weight_state(node: Any) -> dict[str, torch.Tensor]:
    """Return the node-owned model state, excluding child-owned tensors."""

    model = getattr(node, "model", None)
    if model is None:
        return {}
    excluded = _child_owned_storage_ptrs(node)
    return {
        key: value
        for key, value in model.state_dict().items()
        if not (isinstance(value, torch.Tensor) and value.data_ptr() in excluded)
    }



def _clean_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove training-era fields from node config."""

    cleaned = dict(config)
    cleaned.pop("training_options", None)
    return cleaned


def _interfaces(node: Any) -> dict[str, Any]:
    """Serialize node interfaces."""

    persisted = getattr(node, "schema_reuse", "strict") == "strict"
    return {
        "persisted": persisted,
        "input_schema": None if node.input_schema is None else list(node.input_schema),
        "input_schemas": None if node.input_schemas is None else [list(schema) for schema in node.input_schemas],
        "output_schema": None if node.output_schema is None else list(node.output_schema),
        "output_schemas": None if node.output_schemas is None else [list(schema) for schema in node.output_schemas],
    }


def nodes_dir(parts_dir: Path) -> Path:
    """Return node storage root."""

    return parts_dir / ".nodes"


def node_part_dir(parts_dir: Path, object_id: str) -> Path:
    """Return node object directory."""

    return nodes_dir(parts_dir) / object_id


def node_state_part_dir(parts_dir: Path, object_id: str, state_id: str) -> Path:
    """Return node state directory."""

    return node_part_dir(parts_dir, object_id) / "states" / state_id


def _write_current_pointer(object_dir: Path, *, object_id: str, state_id: str) -> None:
    object_dir.mkdir(parents=True, exist_ok=True)
    (object_dir / "current.json").write_text(
        json.dumps({"object_id": object_id, "state_id": state_id}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_current_state_id(object_dir: Path, *, object_id: str) -> str:
    payload = json.loads((object_dir / "current.json").read_text(encoding="utf-8"))
    if payload.get("object_id") != object_id:
        raise ValueError(f"Current pointer object_id mismatch for {object_id!r}")
    state_id = payload.get("state_id")
    if not isinstance(state_id, str):
        raise ValueError(f"Current pointer for {object_id!r} is missing state_id")
    return state_id


def _is_composite_node(node: Any) -> bool:
    """Return whether a node is a composite (reference-based) node."""

    return getattr(node, "type", None) == "composite_node"


def _uses_child_storage(node: Any) -> bool:
    """Return whether a node owns child nodes reconstructed via storage refs.

    Composite nodes reference an internal network and are handled separately.
    """

    if _is_composite_node(node):
        return False
    children = node.child_nodes() if hasattr(node, "child_nodes") else []
    return bool(children) and hasattr(type(node), "from_persisted_storage")


def _child_node_refs(node: Any) -> list[dict[str, str]]:
    """Return persisted child-node references in child-node order."""

    refs: list[dict[str, str]] = []
    for child_node in node.child_nodes():
        state_id = child_node.last_saved_state_id or compute_node_state_id(child_node)
        refs.append(
            {
                "name": str(child_node.name),
                "object_id": str(child_node.object_id),
                "state_id": str(state_id),
            }
        )
    return refs


def build_node_spec(node: Any, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the persisted node manifest."""

    callable_id = None
    if getattr(node, "func", None) is not None:
        callable_id = callable_id_for(node.func)
        if callable_id is None:
            raise ValueError(
                f"Node {node.name!r} uses an unregistered callable and cannot be saved"
            )
    config = _clean_config(node.to_persisted_config())
    if _uses_child_storage(node):
        config["child_node_refs"] = _child_node_refs(node)
    weight_state = _weight_state(node)
    weights_digest = _state_dict_digest(weight_state)
    interfaces = _interfaces(node)
    state_payload = {
        "format": "baukasten_core.node_state_payload.v1",
        "node_class": _class_path(node.__class__),
        "name": str(node.name),
        "type": getattr(node, "type", None),
        "schema_reuse": getattr(node, "schema_reuse", "strict"),
        "interfaces": interfaces if interfaces["persisted"] else None,
        "config": config,
        "callable_id": callable_id,
        "metadata": dict(metadata or getattr(node, "metadata", {}) or {}),
        "weights_digest": weights_digest,
    }
    state_id = _sha256_hex(_canonical_json_bytes(state_payload))
    parameter_count = sum(int(value.numel()) for value in weight_state.values())
    return {
        "format": NODE_PART_FORMAT,
        "object_id": str(node.object_id),
        "state_id": state_id,
        "name": str(node.name),
        "node_type": getattr(node, "type", None),
        "node_class": _class_path(node.__class__),
        "trainable": bool(getattr(node, "trainable", False)),
        "schema_reuse": getattr(node, "schema_reuse", "strict"),
        "interfaces": interfaces,
        "config": config,
        "callable_id": callable_id,
        "weights": {
            "num_params": parameter_count,
            "format": NODE_WEIGHTS_BACKEND_FORMAT if parameter_count > 0 else None,
            "path": "weights.pt" if parameter_count > 0 else None,
        },
        "metadata": dict(metadata or getattr(node, "metadata", {}) or {}),
        "written_at": datetime.now(UTC).isoformat(),
    }


def compute_node_state_id(node: Any) -> str:
    """Compute the deterministic node state id."""

    return str(build_node_spec(node)["state_id"])


def _state_sort_key(state_dir: Path, *, manifest_name: str) -> tuple[str, str]:
    """Return a newest-last sort key (written_at, then state id) for a state dir."""

    written_at = ""
    manifest_path = state_dir / manifest_name
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_written_at = manifest.get("written_at")
        if isinstance(raw_written_at, str):
            written_at = raw_written_at
    return written_at, state_dir.name


def prune_object_state_history(
    root: Path,
    *,
    manifest_name: str,
    keep_n_previous_states: int,
    protected_state_ids: dict[str, set[str]] | None = None,
) -> None:
    """Prune each object's state history to the current state plus N backups.

    Applies uniformly to node, network, and checkpoint state directories, which
    share the `<root>/<object_id>/states/<state_id>/` + `current.json` layout.
    The current state is always retained. States listed in `protected_state_ids`
    (keyed by object id) are retained regardless of recency so that states pinned
    by retained checkpoints are never removed.
    """

    if int(keep_n_previous_states) < 0:
        raise ValueError(f"keep_n_previous_states must be >= 0, got {keep_n_previous_states}")
    if not root.exists():
        return

    protected = protected_state_ids or {}
    max_states = int(keep_n_previous_states) + 1
    for object_dir in root.iterdir():
        states_dir = object_dir / "states"
        if not object_dir.is_dir() or not states_dir.exists():
            continue
        object_protected = protected.get(object_dir.name, set())
        state_dirs = [state_dir for state_dir in states_dir.iterdir() if state_dir.is_dir()]
        if len(state_dirs) <= max_states and not object_protected:
            continue

        current_state_id: str | None = None
        current_path = object_dir / "current.json"
        if current_path.exists():
            current_payload = json.loads(current_path.read_text(encoding="utf-8"))
            raw_current = current_payload.get("state_id")
            if isinstance(raw_current, str):
                current_state_id = raw_current

        # Newest last; keep the newest `max_states`, always keep current.
        ordered = sorted(state_dirs, key=lambda item: _state_sort_key(item, manifest_name=manifest_name))
        keep = set(ordered[-max_states:])
        for state_dir in ordered:
            if state_dir.name == current_state_id or state_dir.name in object_protected:
                keep.add(state_dir)
        for state_dir in ordered:
            if state_dir not in keep:
                shutil.rmtree(state_dir, ignore_errors=True)


def _saved_state_complete(parts_dir: Path, *, object_id: str, state_id: str, expects_weights: bool) -> bool:
    """Return whether a node state is already fully written to disk."""

    state_dir = node_state_part_dir(parts_dir, object_id, state_id)
    if not (state_dir / "node.json").exists():
        return False
    if expects_weights and not (state_dir / "weights.pt").exists():
        return False
    return True


def save_node(
    node: Any,
    *,
    parts_dir: Path = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
) -> str:
    """Save one node and return its state id.

    Child nodes (MoE/population experts and gating) are saved first and referenced
    by object/state id. Composite nodes save their internal network. Old state
    history is pruned to the current state plus `keep_n_previous_states` backups.
    """

    # Persist dependencies first so child/internal refs resolve on load.
    if _is_composite_node(node):
        from baukasten_core.persistence.networks import save_network

        save_network(
            node.network,
            parts_dir=parts_dir,
            overwrite=overwrite,
            keep_n_previous_states=keep_n_previous_states,
        )
    else:
        for child_node in node.child_nodes() if hasattr(node, "child_nodes") else []:
            save_node(
                child_node,
                parts_dir=parts_dir,
                overwrite=overwrite,
                keep_n_previous_states=keep_n_previous_states,
            )

    spec = build_node_spec(node, metadata=metadata)
    object_id = str(spec["object_id"])
    state_id = str(spec["state_id"])
    weight_state = _weight_state(node)
    expects_weights = bool(weight_state)

    # Idempotent skip when the identical state is already fully written.
    if not overwrite and _saved_state_complete(
        parts_dir, object_id=object_id, state_id=state_id, expects_weights=expects_weights
    ):
        _write_current_pointer(node_part_dir(parts_dir, object_id), object_id=object_id, state_id=state_id)
        node.last_saved_state_id = state_id
        return state_id

    state_dir = node_state_part_dir(parts_dir, object_id, state_id)
    DEFAULT_BACKEND.write_manifest(path=state_dir / "node.json", payload=spec)
    if weight_state:
        DEFAULT_BACKEND.write_state_dict(path=state_dir / "weights.pt", state_dict=weight_state)
    _write_current_pointer(node_part_dir(parts_dir, object_id), object_id=object_id, state_id=state_id)
    node.last_saved_state_id = state_id
    from baukasten_core.persistence.gc import reachable_state_refs

    _, protected_nodes = reachable_state_refs(parts_dir)
    protected_by_object: dict[str, set[str]] = {}
    for object_id_ref, state_id_ref in protected_nodes:
        protected_by_object.setdefault(object_id_ref, set()).add(state_id_ref)
    prune_object_state_history(
        nodes_dir(parts_dir),
        manifest_name="node.json",
        keep_n_previous_states=keep_n_previous_states,
        protected_state_ids=protected_by_object,
    )
    return state_id


def load_node(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    node_cache: dict[str, Any] | None = None,
) -> Any:
    """Load one node by object id."""

    resolved_state_id = state_id or _read_current_state_id(node_part_dir(parts_dir, object_id), object_id=object_id)
    cache_key = f"{object_id}:{resolved_state_id}"
    if node_cache is not None and cache_key in node_cache:
        return node_cache[cache_key]
    state_dir = node_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=state_dir / "node.json")
    if spec.get("format") != NODE_PART_FORMAT:
        raise ValueError(f"Unsupported node format: {spec.get('format')!r}")
    node_cls = _import_class(str(spec["node_class"]))
    config = dict(spec.get("config") or {})
    callable_id = spec.get("callable_id")
    class_name = str(spec["node_class"])
    child_ref_list = config.get("child_node_refs")
    has_child_storage = (
        isinstance(child_ref_list, list) and hasattr(node_cls, "from_persisted_storage")
    )
    is_composite = class_name.endswith(".CompositeNode")
    if class_name.endswith(".TiedTokenProjectionNode"):
        embedding_ref = config.get("embedding_node_ref")
        if not isinstance(embedding_ref, dict):
            raise ValueError("TiedTokenProjectionNode persisted payload missing embedding_node_ref")
        embedding_node = load_node(
            str(embedding_ref["object_id"]),
            parts_dir=parts_dir,
            state_id=str(embedding_ref["state_id"]),
            node_cache=node_cache,
        )
        node = node_cls(
            name=str(spec["name"]),
            embedding_node=embedding_node,
            d_model=int(config.get("d_model", embedding_node.d_model)),
        )
        node.set_embedding_node_ref({str(k): str(v) for k, v in embedding_ref.items()})
    elif class_name.endswith(".MultiTokenPredictionHeadNode"):
        embedding_ref = config.get("embedding_node_ref")
        if not isinstance(embedding_ref, dict):
            raise ValueError("MultiTokenPredictionHeadNode persisted payload missing embedding_node_ref")
        embedding_node = load_node(
            str(embedding_ref["object_id"]),
            parts_dir=parts_dir,
            state_id=str(embedding_ref["state_id"]),
            node_cache=node_cache,
        )
        node = node_cls(
            name=str(spec["name"]),
            embedding_node=embedding_node,
            d_model=int(config["d_model"]),
            adapter_hidden_dim=int(config["adapter_hidden_dim"]),
            adapter_type=str(config["adapter_type"]),
        )
        node.set_embedding_node_ref({str(k): str(v) for k, v in embedding_ref.items()})
    elif is_composite:
        node = node_cls.from_persisted_storage(
            name=str(spec["name"]),
            payload=dict(config),
            parts_dir=parts_dir,
            node_cache=node_cache,
        )
    elif has_child_storage:
        child_ref_items = child_ref_list if isinstance(child_ref_list, list) else []
        child_nodes = [
            load_node(
                str(ref["object_id"]),
                parts_dir=parts_dir,
                state_id=str(ref["state_id"]),
                node_cache=node_cache,
            )
            for ref in child_ref_items
            if isinstance(ref, dict)
        ]
        node = node_cls.from_persisted_storage(
            name=str(spec["name"]),
            payload=dict(config),
            parts_dir=parts_dir,
            node_cache=node_cache,
            child_nodes=child_nodes,
        )
    elif callable_id is not None:
        node = node_cls(name=str(spec["name"]), func=resolve_callable(str(callable_id)))
    else:
        node = node_cls.from_persisted_config(name=str(spec["name"]), payload=dict(config))
    node.object_id = str(spec["object_id"])
    node.last_saved_state_id = str(spec["state_id"])
    node.metadata = dict(spec.get("metadata") or {})
    node.schema_reuse = str(spec.get("schema_reuse") or "strict")
    raw_interfaces = spec.get("interfaces")
    interfaces: dict[str, Any] = raw_interfaces if isinstance(raw_interfaces, dict) else {}
    node.input_schema = interfaces.get("input_schema")
    node.input_schemas = interfaces.get("input_schemas")
    node.output_schema = interfaces.get("output_schema")
    node.output_schemas = interfaces.get("output_schemas")
    if node.input_schemas is not None or node.output_schemas is not None:
        node.initialized_in_network = True
    raw_weights = spec.get("weights")
    weights: dict[str, Any] = raw_weights if isinstance(raw_weights, dict) else {}
    if weights.get("path") and getattr(node, "model", None) is not None:
        state = DEFAULT_BACKEND.read_state_dict(path=state_dir / str(weights["path"]))
        # Child/internal modules are restored via their own refs, so parent
        # weight state is a partial (own-tensors-only) load.
        strict = not (is_composite or has_child_storage)
        node.model.load_state_dict(state, strict=strict)
    if node_cache is not None:
        node_cache[cache_key] = node
    return node
