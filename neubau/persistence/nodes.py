from __future__ import annotations

from datetime import UTC, datetime
import importlib
import os
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import weakref

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from neubau.callables import callable_id_for, resolve_callable
from neubau.constants import (
    NODE_PART_FORMAT,
    NODE_PART_FORMAT_WITH_REQUIREMENTS,
    NODE_STATE_PAYLOAD_FORMAT,
    NODE_WEIGHTS_BACKEND_FORMAT,
)
from neubau.history import NodeHistory, StateRef
from neubau.node_types.base_node import Node
from neubau.persistence.backend import (
    DEFAULT_BACKEND,
    STATE_WEIGHTS_FILE,
    content_state_id,
    object_dir,
    persistence_transaction,
    read_current_state_id,
    resolve_contained_path,
    state_dir,
    store_dir,
    stored_weights_path,
    validate_keep_n_previous_states,
    weights_file,
    write_current_pointer,
)
from neubau.persistence.gc import SaveContext
from neubau.persistence.requirements import node_requirements
from neubau.persistence.validation import (
    node_weights_identity,
    state_dict_digest,
    validate_node_manifest,
    validate_state_dict_digest,
)
from neubau.quantization import restore_quantization, saved_quantization
from neubau.utils import walk_child_nodes


def _class_path(cls: type[Any]) -> str:
    """Return an import path for a class."""

    return f"{cls.__module__}.{cls.__qualname__}"


def _import_class(import_path: str) -> type[Any]:
    """Import a node class from a fully qualified path stored in a manifest.

    Rejects anything that is not a `Node` subclass, so a manifest cannot make loading
    call arbitrary importable classes or functions.
    """

    parts = import_path.split(".")
    for index in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:index])
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        obj: Any = module
        try:
            for attr in parts[index:]:
                obj = getattr(obj, attr)
        except AttributeError:
            raise ValueError(f"Cannot import class from path: {import_path!r}") from None
        if not (isinstance(obj, type) and issubclass(obj, Node)):
            raise ValueError(f"Persisted node class must be a Node subclass, got {import_path!r}")
        return obj
    raise ValueError(f"Cannot import class from path: {import_path!r}")


def _sync_aggregate_model(node: Any) -> None:
    """Rebuild a node's aggregate model from live children when supported.

    Nodes such as MoE layers hold an aggregate `ModuleDict` that can drift from
    their live child modules after expert/gating swaps. Rebuilding before reading
    weight state keeps parent/child tensor ownership classification correct.
    """

    rebuild = getattr(node, "rebuild_model", None)
    if callable(rebuild):
        rebuild()


def _child_owned_storage_ptrs(node: Any, *, save_context: SaveContext | None = None) -> set[int]:
    """Return storage pointers of tensors owned by child-node models."""

    if save_context is not None:
        cached = save_context.child_ptrs_cache.get(id(node))
        if cached is not None:
            return cached
    owned: set[int] = set()
    for visit in walk_child_nodes([node]):
        child_node = visit.node
        if child_node is node:
            continue
        child_model = getattr(child_node, "model", None)
        if child_model is None:
            continue
        for tensor in child_model.state_dict().values():
            if isinstance(tensor, torch.Tensor):
                owned.add(tensor.data_ptr())
    if save_context is not None:
        save_context.child_ptrs_cache[id(node)] = owned
    return owned


def _weight_state(node: Any, *, save_context: SaveContext | None = None) -> dict[str, torch.Tensor]:
    """Return the node-owned model state, excluding child-owned tensors."""

    model = getattr(node, "model", None)
    if model is None:
        return {}
    _sync_aggregate_model(node)
    model = getattr(node, "model", None)
    if model is None:
        return {}
    state = model.state_dict()
    # A sharded network's nodes hold shards (DTensors), which only exist once DTensor is imported
    tensor_module = sys.modules.get("torch.distributed.tensor")
    if tensor_module is not None:
        sharded = sorted(key for key, value in state.items() if isinstance(value, tensor_module.DTensor))
        if sharded:
            raise ValueError(
                f"Node {node.name!r} holds sharded weights {sharded}; save it or its network, or work out "
                "their state IDs, inside neubau.distributed.gathered_weights"
            )
    excluded = _child_owned_storage_ptrs(node, save_context=save_context)
    return {
        key: value
        for key, value in state.items()
        if not (isinstance(value, torch.Tensor) and value.data_ptr() in excluded)
    }


def _weight_version_key(weight_state: dict[str, torch.Tensor]) -> tuple[Any, ...] | None:
    """Return a cheap fingerprint of the owned weights' storage and versions (no hashing or sync).

    Each tensor's ``_version``, which autograd and optimisers bump on in-place mutation, changes
    the key at every training step. A weak reference to each tensor's storage changes it when
    another tensor takes a weight's place, whatever its version: a new parameter, an assignment
    to ``.data`` or ``torch.utils.swap_tensors``. The weak reference keeps the storage's
    bookkeeping alive, not its data, so no later storage can take its address while the key
    exists. In-place writes that bypass the version counter, such as through ``weight.data`` or
    a NumPy view of a weight, change neither, so a state ID read after them is out of date;
    saving hashes the weights afresh (see ``_cached_weight_digest``), so it writes them under
    the right state. Returns None for tensors without a storage, such as sparse ones, whose
    digest is then computed every time.
    """

    key = []
    for name in sorted(weight_state):
        tensor = weight_state[name]
        try:
            storage = StorageWeakRef(tensor.untyped_storage())
            layout = (tensor.storage_offset(), tuple(tensor.stride()))
        except (NotImplementedError, RuntimeError):
            return None
        key.append((name, tuple(tensor.shape), str(tensor.dtype), tensor._version, layout, storage))
    return tuple(key)


# The digest of each node's own weights and the key it was computed under (see
# _weight_version_key), apart from the nodes, so that copying or pickling a node copies no weak
# reference to a storage, which PyTorch would release twice
_WEIGHT_DIGESTS: weakref.WeakKeyDictionary[Any, tuple[tuple[Any, ...], str | None]] = weakref.WeakKeyDictionary()


def _cached_weight_digest(node: Any, weight_state: dict[str, torch.Tensor], *, fresh: bool = False) -> str | None:
    """Return the node-owned weight digest, reusing a cache keyed by the weights' storage and versions.

    With ``fresh``, as when saving, it hashes the weights whatever the cache holds and caches the
    result, since in-place writes that bypass the version counter leave the key as it was.
    """

    version_key = _weight_version_key(weight_state)
    try:
        cached = _WEIGHT_DIGESTS.get(node)
        if not fresh and version_key is not None and cached is not None and cached[0] == version_key:
            return cached[1]
        digest = state_dict_digest(weight_state)
        if version_key is None:
            _WEIGHT_DIGESTS.pop(node, None)
        else:
            _WEIGHT_DIGESTS[node] = (version_key, digest)
    except TypeError:
        # A node without weak references keeps no digest
        digest = state_dict_digest(weight_state)
    return digest


def _tensor_alias_groups(
    named_tensors: list[tuple[str, torch.Tensor]],
) -> list[list[str]]:
    """Return names sharing one Parameter or buffer object."""

    names_by_id: dict[int, list[str]] = {}
    for name, tensor in named_tensors:
        names_by_id.setdefault(id(tensor), []).append(name)
    return [names for names in names_by_id.values() if len(names) > 1]


def _restore_tensor_alias_groups(
    model: torch.nn.Module,
    alias_groups: list[list[str]],
) -> None:
    """Restore module attribute identity for aliases split by assigned loading."""

    for names in alias_groups:
        canonical_name = names[0]
        canonical_parent_name, _, canonical_attribute = canonical_name.rpartition(".")
        canonical_parent = model.get_submodule(canonical_parent_name) if canonical_parent_name else model
        canonical_tensor = getattr(canonical_parent, canonical_attribute)
        for alias_name in names[1:]:
            parent_name, _, attribute = alias_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attribute, canonical_tensor)


def _clean_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove training-era fields from node config."""

    cleaned = dict(config)
    cleaned.pop("training_options", None)
    return cleaned


def _interfaces(node: Any) -> dict[str, Any]:
    """Serialise node interfaces."""

    persisted = getattr(node, "schema_reuse", "strict") == "strict"
    return {
        "persisted": persisted,
        "input_schema": None if node.input_schema is None else list(node.input_schema),
        "input_schemas": None if node.input_schemas is None else [list(schema) for schema in node.input_schemas],
        "output_schema": None if node.output_schema is None else list(node.output_schema),
        "output_schemas": None if node.output_schemas is None else [list(schema) for schema in node.output_schemas],
    }


def nodes_dir(parts_dir: str | os.PathLike[str]) -> Path:
    """Return node storage root."""

    return store_dir(parts_dir, "nodes")


def node_part_dir(parts_dir: str | os.PathLike[str], object_id: str) -> Path:
    """Return node object directory."""

    return object_dir(nodes_dir(parts_dir), object_id)


def node_state_part_dir(parts_dir: str | os.PathLike[str], object_id: str, state_id: str) -> Path:
    """Return node state directory."""

    return state_dir(node_part_dir(parts_dir, object_id), state_id)


def node_weights_file(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
) -> Path | None:
    """Return the file that holds the weights of a saved node state, or None for a state without weights.

    ``state_id`` defaults to the node's current state. The file lies in the weights store under
    the digest of its tensors, so states with equal weights, such as a node's before and after
    it was frozen, or a node's and its copy's, name the same file. A state written up to 0.3.0
    has a file of its own in its directory.
    """

    parts_dir = Path(parts_dir)
    with persistence_transaction(parts_dir, read_only=True):
        resolved_state_id = state_id or read_current_state_id(node_part_dir(parts_dir, object_id), object_id=object_id)
        state_path = node_state_part_dir(parts_dir, object_id, resolved_state_id)
        spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "node.json"))
        validate_node_manifest(spec, expected_object_id=object_id, expected_state_id=resolved_state_id)
        path, digest, _ = node_weights_identity(spec, context=f"Node state {object_id}:{resolved_state_id}")
        if path is None or digest is None:
            return None
        return _weights_file(parts_dir, state_path, path, digest)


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
    direct_children = node.child_nodes() if hasattr(node, "child_nodes") else []
    for child_node in direct_children:
        # The child's current state, which saving writes before its parent: the state it last
        # saved is out of date once its weights have changed since
        state_id = compute_node_state_id(child_node)
        refs.append(
            {
                "name": str(child_node.name),
                "object_id": str(child_node.object_id),
                "state_id": str(state_id),
            }
        )
    return refs


def _build_node_spec(
    node: Any,
    *,
    metadata: dict[str, Any] | None = None,
    save_context: SaveContext | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Build the persisted node manifest and return it with its weight state."""

    callable_id = None
    if getattr(node, "func", None) is not None:
        callable_id = callable_id_for(node.func)
        if callable_id is None:
            raise ValueError(f"Node {node.name!r} uses an unregistered callable and cannot be saved")
    config = _clean_config(node.to_persisted_config())
    # Quantised modules (see neubau.quantization), which loading rebuilds before it loads the weights
    quantization = saved_quantization(node)
    if quantization is not None:
        config["quantization"] = quantization
    if _uses_child_storage(node):
        config["child_node_refs"] = _child_node_refs(node)
    weight_state = _weight_state(node, save_context=save_context)
    # The saved weights that do not train, which loading freezes again
    frozen = _frozen_parameters(node, weight_state)
    if frozen:
        config["frozen"] = frozen
    # Saving hashes the weights it writes afresh
    weights_digest = _cached_weight_digest(node, weight_state, fresh=save_context is not None)
    interfaces = _interfaces(node)
    state_payload = {
        "format": NODE_STATE_PAYLOAD_FORMAT,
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
    state_id = content_state_id(state_payload)
    parameter_count = sum(int(value.numel()) for value in weight_state.values())
    has_weights = weights_digest is not None
    # What older versions would load as something else; no part of the state ID, which the
    # configuration already decides (see neubau.persistence.requirements)
    requires = node_requirements(config)
    spec: dict[str, Any] = {
        "format": NODE_PART_FORMAT_WITH_REQUIREMENTS if requires else NODE_PART_FORMAT,
        **({"requires": requires} if requires else {}),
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
            "format": NODE_WEIGHTS_BACKEND_FORMAT if has_weights else None,
            # Where the weights lie is decided by their digest, so states with equal weights share a file
            "path": stored_weights_path(weights_digest) if weights_digest is not None else None,
            "digest": weights_digest,
        },
        "metadata": dict(metadata or getattr(node, "metadata", {}) or {}),
        "written_at": datetime.now(UTC).isoformat(),
    }
    return spec, weight_state


def _frozen_parameters(node: Any, weight_state: dict[str, torch.Tensor]) -> list[str]:
    """Return, sorted, the names of the parameters in ``weight_state`` that do not train."""

    model = getattr(node, "model", None)
    if model is None:
        return []
    return sorted(
        name
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if not parameter.requires_grad and name in weight_state
    )


def _freeze_saved_parameters(node: Any, frozen: Any, context: str) -> None:
    """Freeze the parameters of ``node`` that the saved list ``frozen`` names."""

    model = getattr(node, "model", None)
    parameters = dict(model.named_parameters(remove_duplicate=False)) if model is not None else {}
    if not isinstance(frozen, list) or not all(isinstance(name, str) and name in parameters for name in frozen):
        raise ValueError(f"{context} freezes {frozen!r}, which are not all parameters of the node")
    for name in frozen:
        parameters[name].requires_grad_(False)


def build_node_spec(node: Any, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the persisted node manifest, without the history that saving adds to it."""

    spec, _ = _build_node_spec(node, metadata=metadata)
    return spec


def compute_node_state_id(node: Any) -> str:
    """Compute the deterministic node state id."""

    return str(build_node_spec(node)["state_id"])


def _weights_file(parts_dir: Path, state_path: Path, path: str, digest: str) -> Path:
    """Return the file of a node state's weights, whose manifest records ``path`` and ``digest``.

    The weights store's file of the digest, or for a state written up to 0.3.0 the file in the
    state's own directory. ``path`` is one that :func:`node_weights_identity` accepts.
    """

    if path == STATE_WEIGHTS_FILE:
        return resolve_contained_path(state_path, path)
    return weights_file(parts_dir, digest)


def _store_weights(path: Path, digest: str, weight_state: dict[str, torch.Tensor], *, context: str) -> bool:
    """Write ``weight_state`` to ``path`` unless a sound file of it is there; return whether the file is new.

    A file that is there, in the weights store under the ``digest``, is read and hashed again,
    as the weights of a state saved before are (see :func:`_saved_state_manifest`), and written
    again if it is truncated or holds something else, which repairs it for every state that
    refers to it.
    """

    existed = path.is_file()
    if existed:
        try:
            validate_state_dict_digest(
                DEFAULT_BACKEND.read_state_dict(path=path), expected_digest=digest, context=context
            )
        except Exception:
            pass
        else:
            return False
    DEFAULT_BACKEND.write_atomic_state_dict(path=path, state_dict=weight_state)
    return not existed


def _saved_state_manifest(
    parts_dir: Path,
    *,
    object_id: str,
    state_id: str,
    expects_weights: bool,
) -> dict[str, Any] | None:
    """Return the manifest of a node state that is already fully written to disk, else None.

    The on-disk weight file is re-read and re-hashed so out-of-band corruption
    (a truncated file, or one with other content) is detected and repaired by the
    caller. This validation only runs when the content-addressed state directory
    already exists, i.e. on re-saves, not on the first write of a state.
    """

    state_path = node_state_part_dir(parts_dir, object_id, state_id)
    try:
        spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "node.json"))
        validate_node_manifest(
            spec,
            expected_object_id=object_id,
            expected_state_id=state_id,
        )
    except (json.JSONDecodeError, OSError, ValueError):
        return None
    path, expected_digest, weight_format = node_weights_identity(spec, context=f"Node state {object_id}:{state_id}")
    if expects_weights:
        if path is None or expected_digest is None:
            return None
        weights_path = _weights_file(parts_dir, state_path, path, expected_digest)
        if not weights_path.is_file():
            return None
        try:
            weight_state = DEFAULT_BACKEND.read_state_dict(path=weights_path)
            validate_state_dict_digest(
                weight_state,
                expected_digest=expected_digest,
                context=f"Node state {object_id}:{state_id}",
                weight_format=str(weight_format),
            )
        except Exception:
            return None
    else:
        if path is not None or expected_digest is not None:
            return None
    return spec


def save_node(
    node: Any,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> str:
    """Save one node under a transaction spanning state, pointer, and pruning."""

    parts_dir = Path(parts_dir)
    if _save_context is not None:
        return _save_node(
            node,
            parts_dir=parts_dir,
            overwrite=overwrite,
            metadata=metadata,
            keep_n_previous_states=keep_n_previous_states,
            _save_context=_save_context,
        )
    with persistence_transaction(parts_dir):
        return _save_node(
            node,
            parts_dir=parts_dir,
            overwrite=overwrite,
            metadata=metadata,
            keep_n_previous_states=keep_n_previous_states,
        )


def _save_node(
    node: Any,
    *,
    parts_dir: Path = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> str:
    """Save one node and return its state id.

    Child nodes (MoE/population experts and gating) are saved first and referenced
    by object/state id. Composite nodes save their internal network. Old state
    history is pruned to the current state plus `keep_n_previous_states` backups.
    """

    is_top_level_save = _save_context is None
    save_context = SaveContext() if _save_context is None else _save_context
    retention = validate_keep_n_previous_states(keep_n_previous_states)

    # Persist dependencies first so child/internal refs resolve on load.
    if _is_composite_node(node):
        from neubau.persistence.networks import save_network

        save_network(
            node.network,
            parts_dir=parts_dir,
            overwrite=overwrite,
            keep_n_previous_states=retention,
            _save_context=save_context,
        )
    else:
        for child_node in node.child_nodes() if hasattr(node, "child_nodes") else []:
            save_node(
                child_node,
                parts_dir=parts_dir,
                overwrite=overwrite,
                keep_n_previous_states=retention,
                _save_context=save_context,
            )

    spec, weight_state = _build_node_spec(node, metadata=metadata, save_context=save_context)
    object_id = str(spec["object_id"])
    state_id = str(spec["state_id"])
    expects_weights = bool(weight_state)
    state = StateRef(object_id, state_id)

    # A state's history is written with the state, once: a state saved before keeps its own
    saved_spec = _saved_state_manifest(
        parts_dir,
        object_id=object_id,
        state_id=state_id,
        expects_weights=expects_weights,
    )
    if saved_spec is not None:
        history = NodeHistory.from_manifest(saved_spec.get("history"), context=f"Node state {object_id}:{state_id}")
    else:
        history = node._history_to_save(state)
        spec["history"] = history.to_manifest()
        final_state_path = node_state_part_dir(parts_dir, object_id, state_id)
        state_path_existed = final_state_path.exists()
        weights_path: Path | None = None
        new_weights_file = False
        try:
            if weight_state:
                weights_digest = str(spec["weights"]["digest"])
                weights_path = _weights_file(parts_dir, final_state_path, str(spec["weights"]["path"]), weights_digest)
                # Once for all states with these weights: a state that differs only in what
                # trains, or a copy's, writes its manifest alone
                new_weights_file = _store_weights(
                    weights_path, weights_digest, weight_state, context=f"Node state {object_id}:{state_id}"
                )
            DEFAULT_BACKEND.write_atomic_manifest(
                path=resolve_contained_path(final_state_path, "node.json"),
                payload=spec,
            )
        except BaseException:
            if not state_path_existed:
                shutil.rmtree(final_state_path, ignore_errors=True)
            if new_weights_file and weights_path is not None:
                weights_path.unlink(missing_ok=True)
            raise
    write_current_pointer(
        node_part_dir(parts_dir, object_id),
        object_id=object_id,
        state_id=state_id,
        keep_n_previous_states=retention,
    )
    node.last_saved_state_id = state_id
    node._history_saved(state, history)
    save_context.touched_stores.add("nodes")
    if is_top_level_save:
        from neubau.persistence.gc import prune_saved_state_history

        prune_saved_state_history(
            parts_dir,
            context=save_context,
            keep_n_previous_states=retention,
        )
    return state_id


def load_node(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    node_cache: dict[str, Any] | None = None,
    _within_transaction: bool = False,
) -> Any:
    """Load one node while preventing concurrent pruning of referenced state.

    The weights, and the tensors that saving leaves out, load to ``map_location``; with None
    each saved tensor loads to the device it was saved from, and those left out stay on the CPU
    (see :func:`~neubau.persistence.networks.load_network`). Weights saved frozen, with
    ``requires_grad=False``, load frozen again.
    """

    parts_dir = Path(parts_dir)
    if _within_transaction:
        return _load_node(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
        )
    with persistence_transaction(parts_dir, read_only=True):
        return _load_node(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
        )


def _load_node(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    node_cache: dict[str, Any] | None = None,
) -> Any:
    """Load one node by object id."""

    node_cache = {} if node_cache is None else node_cache
    resolved_state_id = state_id or read_current_state_id(node_part_dir(parts_dir, object_id), object_id=object_id)
    cache_key = f"{object_id}:{resolved_state_id}"
    if cache_key in node_cache:
        return node_cache[cache_key]
    state_path = node_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "node.json"))
    validate_node_manifest(
        spec,
        expected_object_id=object_id,
        expected_state_id=resolved_state_id,
    )
    weight_path, weight_digest, weight_format = node_weights_identity(
        spec, context=f"Node state {object_id}:{resolved_state_id}"
    )
    weight_state: dict[str, torch.Tensor] | None = None
    if weight_path is not None and weight_digest is not None:
        weight_state = DEFAULT_BACKEND.read_state_dict(
            path=_weights_file(parts_dir, state_path, weight_path, weight_digest),
            map_location=map_location,
        )
        validate_state_dict_digest(
            weight_state,
            expected_digest=weight_digest,
            context=f"Node state {object_id}:{resolved_state_id}",
            weight_format=str(weight_format),
        )

    node_cls = _import_class(str(spec["node_class"]))
    config = dict(spec.get("config") or {})
    quantization = config.pop("quantization", None)
    frozen = config.pop("frozen", None)
    callable_id = spec.get("callable_id")
    class_name = str(spec["node_class"])
    child_ref_list = config.get("child_node_refs")
    has_child_storage = isinstance(child_ref_list, list) and hasattr(node_cls, "from_persisted_storage")
    is_composite = class_name.endswith(".CompositeNode")
    if is_composite:
        node = node_cls.from_persisted_storage(
            name=str(spec["name"]),
            payload=dict(config),
            parts_dir=parts_dir,
            node_cache=node_cache,
            map_location=map_location,
        )
    elif has_child_storage:
        child_ref_items = child_ref_list if isinstance(child_ref_list, list) else []
        child_nodes = [
            load_node(
                str(ref["object_id"]),
                parts_dir=parts_dir,
                state_id=str(ref["state_id"]),
                map_location=map_location,
                node_cache=node_cache,
                _within_transaction=True,
            )
            for ref in child_ref_items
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
    if quantization is not None:
        restore_quantization(node, quantization)
    node.object_id = object_id
    node.last_saved_state_id = resolved_state_id
    node._history_saved(
        StateRef(object_id, resolved_state_id),
        NodeHistory.from_manifest(spec.get("history"), context=f"Node state {object_id}:{resolved_state_id}"),
    )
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
    if weight_state is not None and getattr(node, "model", None) is None:
        raise ValueError(
            f"Node state {object_id}:{resolved_state_id} has weights but reconstructed " "node has no model"
        )
    if weight_state is not None:
        parameter_aliases = _tensor_alias_groups(list(node.model.named_parameters(remove_duplicate=False)))
        buffer_aliases = _tensor_alias_groups(list(node.model.named_buffers(remove_duplicate=False)))
        # Child/internal modules are restored via their own refs, so parent
        # weight state is a partial (own-tensors-only) load.
        strict = not (is_composite or has_child_storage)
        node.model.load_state_dict(weight_state, strict=strict, assign=True)
        _restore_tensor_alias_groups(node.model, parameter_aliases)
        _restore_tensor_alias_groups(node.model, buffer_aliases)
    if map_location is not None and getattr(node, "model", None) is not None:
        # The tensors the state does not hold, such as sinusoidal positions, were made on the CPU
        node.model.to(map_location)
    if frozen is not None:
        _freeze_saved_parameters(node, frozen, f"Node state {object_id}:{resolved_state_id}")
    node_cache[cache_key] = node
    return node


def load_node_history(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
) -> NodeHistory:
    """Return the history saved with a node state, by default the node's current state.

    A state saved without a history, as by neubau 0.2.0 and earlier, has an empty one.
    """

    parts_dir = Path(parts_dir)
    with persistence_transaction(parts_dir, read_only=True):
        resolved_state_id = state_id or read_current_state_id(node_part_dir(parts_dir, object_id), object_id=object_id)
        return _read_node_history(parts_dir, StateRef(object_id, resolved_state_id))


def node_lineage(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
) -> list[tuple[StateRef, NodeHistory]]:
    """Return a saved node state and its history, then the state it was trained from and its history, and so on.

    The states start with ``state_id``, by default the node's current state, and follow each
    history's parent while that state is saved in ``parts_dir``. The list ends with a state without
    a parent, or with one whose parent is not there, because saving pruned it (see
    ``keep_n_previous_states``) or it was saved elsewhere; that state's history still names it. The
    first history's ``total`` covers the training of the whole recorded lineage either way.
    """

    parts_dir = Path(parts_dir)
    lineage: list[tuple[StateRef, NodeHistory]] = []
    with persistence_transaction(parts_dir, read_only=True):
        resolved_state_id = state_id or read_current_state_id(node_part_dir(parts_dir, object_id), object_id=object_id)
        state: StateRef | None = StateRef(object_id, resolved_state_id)
        seen: set[StateRef] = set()
        while state is not None and state not in seen:
            if lineage and not node_state_part_dir(parts_dir, state.object_id, state.state_id).is_dir():
                break
            seen.add(state)
            history = _read_node_history(parts_dir, state)
            lineage.append((state, history))
            state = history.parent
    return lineage


def _read_node_history(parts_dir: Path, state: StateRef) -> NodeHistory:
    """Read and validate the manifest of ``state`` and return the history it holds."""

    manifest_path = resolve_contained_path(node_state_part_dir(parts_dir, state.object_id, state.state_id), "node.json")
    if not manifest_path.is_file():
        raise ValueError(f"No saved node state {state.object_id}:{state.state_id} in {parts_dir}")
    spec = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    validate_node_manifest(spec, expected_object_id=state.object_id, expected_state_id=state.state_id)
    return NodeHistory.from_manifest(spec.get("history"), context=f"Node state {state.object_id}:{state.state_id}")
