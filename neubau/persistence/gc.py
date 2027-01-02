from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, Literal

from neubau.persistence.backend import (
    DEFAULT_BACKEND,
    WEIGHTS_STORE,
    object_dir as persistence_object_dir,
    retained_state_ids,
    resolve_contained_path,
    state_dir as persistence_state_dir,
    store_dir as persistence_store_dir,
    stored_weights_path,
    validate_object_id,
    validate_keep_n_previous_states,
    validate_state_id,
)
from neubau.persistence.validation import (
    node_weights_identity,
    validate_checkpoint_manifest,
    validate_network_manifest,
    validate_node_manifest,
)

# A reference is an (object_id, state_id) pair identifying one persisted state.
StateRef = tuple[str, str]
StoreName = Literal["nodes", "networks", "checkpoints"]


@dataclass
class SaveContext:
    """Track stores written by one top-level save operation."""

    touched_stores: set[StoreName] = field(default_factory=set)
    # Per-save memo of child-owned tensor storage pointers, keyed by id(node).
    # Avoids each ancestor re-walking the same descendant subtree during a
    # single save transaction. Scoped to one save, so it cannot go stale.
    child_ptrs_cache: dict[int, set[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class _RetainedStates:
    """State references retained locally or through persisted dependencies."""

    checkpoints: set[StateRef]
    networks: set[StateRef]
    nodes: set[StateRef]
    # The digests of the weights in the weights store that the retained node states refer to
    weights: set[str]


_STORE_MANIFESTS: dict[StoreName, str] = {
    "nodes": "node.json",
    "networks": "network.json",
    "checkpoints": "checkpoint.json",
}


def _read_manifest(state_path: Path, manifest_name: str) -> dict[str, Any]:
    """Read a retained manifest or raise an integrity error."""

    manifest_path = state_path / manifest_name
    try:
        resolved_manifest_path = resolve_contained_path(state_path, manifest_name)
        return DEFAULT_BACKEND.read_manifest(path=resolved_manifest_path)
    except (json.JSONDecodeError, OSError, ValueError) as error:
        raise ValueError(f"Cannot validate retained manifest at {manifest_path}: {error}") from error


def _all_state_dirs(parts_dir: Path, store_name: StoreName) -> list[tuple[str, str, Path]]:
    """Return `(object_id, state_id, state_path)` for every stored state."""

    store_path = persistence_store_dir(parts_dir, store_name)
    result: list[tuple[str, str, Path]] = []
    if not store_path.exists():
        return result
    for object_path in store_path.iterdir():
        states_path = object_path / "states"
        if not object_path.is_dir() or not states_path.exists():
            continue
        object_id = validate_object_id(object_path.name)
        expected_object_path = persistence_object_dir(store_path, object_id)
        if object_path.resolve(strict=False) != expected_object_path:
            raise ValueError(f"Persistence object path {object_path} does not resolve canonically")
        for state_path in states_path.iterdir():
            if state_path.is_dir() and not state_path.name.startswith("."):
                state_id = validate_state_id(state_path.name)
                expected_state_path = persistence_state_dir(expected_object_path, state_id)
                if state_path.resolve(strict=False) != expected_state_path:
                    raise ValueError(f"Persistence state path {state_path} does not resolve canonically")
                result.append((object_id, state_id, expected_state_path))
    return result


def _locally_retained_refs(parts_dir: Path, store_name: StoreName) -> set[StateRef]:
    """Return current and recency-retained states for every object in a store."""

    store_path = persistence_store_dir(parts_dir, store_name)
    if not store_path.exists():
        return set()
    manifest_name = _STORE_MANIFESTS[store_name]
    retained: set[StateRef] = set()
    for object_path in store_path.iterdir():
        if not object_path.is_dir():
            continue
        validate_object_id(object_path.name)
        expected_object_path = persistence_object_dir(store_path, object_path.name)
        if object_path.resolve(strict=False) != expected_object_path:
            raise ValueError(f"Persistence object path {object_path} does not resolve canonically")
        for state_id in retained_state_ids(expected_object_path, manifest_name=manifest_name):
            retained.add((object_path.name, state_id))
    return retained


def _state_path(parts_dir: Path, store_name: StoreName, ref: StateRef) -> Path:
    """Return the directory for one persisted state reference."""

    object_id, state_id = ref
    return persistence_state_dir(
        persistence_object_dir(persistence_store_dir(parts_dir, store_name), object_id),
        state_id,
    )


def _retained_state_closure(parts_dir: Path) -> _RetainedStates:
    """Compute local retention plus full checkpoint/network/node dependency closure.

    Raises before deletion when any retained state is missing or inconsistent.
    """

    checkpoint_refs = _locally_retained_refs(parts_dir, "checkpoints")
    network_refs = _locally_retained_refs(parts_dir, "networks")
    node_refs = _locally_retained_refs(parts_dir, "nodes")

    pending_networks = list(network_refs)
    pending_nodes = list(node_refs)
    for checkpoint_ref in checkpoint_refs:
        manifest = _read_manifest(
            _state_path(parts_dir, "checkpoints", checkpoint_ref),
            _STORE_MANIFESTS["checkpoints"],
        )
        referenced_networks = validate_checkpoint_manifest(
            manifest,
            expected_object_id=checkpoint_ref[0],
            expected_state_id=checkpoint_ref[1],
        )
        pending_networks.extend(referenced_networks)

    visited_networks: set[StateRef] = set()
    visited_nodes: set[StateRef] = set()
    weights: set[str] = set()
    while pending_networks or pending_nodes:
        while pending_networks:
            network_ref = pending_networks.pop()
            if network_ref in visited_networks:
                continue
            visited_networks.add(network_ref)
            manifest = _read_manifest(
                _state_path(parts_dir, "networks", network_ref),
                _STORE_MANIFESTS["networks"],
            )
            referenced_nodes = validate_network_manifest(
                manifest,
                expected_object_id=network_ref[0],
                expected_state_id=network_ref[1],
            )
            pending_nodes.extend(referenced_nodes)

        while pending_nodes:
            node_ref = pending_nodes.pop()
            if node_ref in visited_nodes:
                continue
            visited_nodes.add(node_ref)
            manifest = _read_manifest(
                _state_path(parts_dir, "nodes", node_ref),
                _STORE_MANIFESTS["nodes"],
            )
            referenced_nodes, referenced_networks = validate_node_manifest(
                manifest,
                expected_object_id=node_ref[0],
                expected_state_id=node_ref[1],
            )
            pending_nodes.extend(referenced_nodes)
            pending_networks.extend(referenced_networks)
            path, digest, _ = node_weights_identity(manifest, context=f"Node state {node_ref[0]}:{node_ref[1]}")
            if digest is not None and path == stored_weights_path(digest):
                weights.add(digest)

    return _RetainedStates(
        checkpoints=checkpoint_refs,
        networks=visited_networks,
        nodes=visited_nodes,
        weights=weights,
    )


def reachable_state_refs(parts_dir: Path) -> tuple[set[StateRef], set[StateRef]]:
    """Return network and node states retained locally or by dependencies."""

    retained = _retained_state_closure(parts_dir)
    return retained.networks, retained.nodes


def _prune_store(state_dirs: list[tuple[str, str, Path]], retained_refs: set[StateRef]) -> None:
    """Delete states outside one store's local and transitive retention closure."""

    for object_id, state_id, state_path in state_dirs:
        if (object_id, state_id) not in retained_refs:
            shutil.rmtree(state_path, ignore_errors=True)


def _prune_weights(parts_dir: Path, retained: set[str]) -> None:
    """Delete the files of the weights store that no retained node state refers to.

    Also what an interrupted write left behind: under the persistence lock nothing else writes.
    """

    store_path = persistence_store_dir(parts_dir, WEIGHTS_STORE)
    if not store_path.is_dir():
        return
    for path in store_path.iterdir():
        name = path.name
        if name.startswith(".") and ".tmp-" in name:
            path.unlink(missing_ok=True)
        elif name.endswith(".pt") and _is_state_id(name[: -len(".pt")]) and name[: -len(".pt")] not in retained:
            path.unlink(missing_ok=True)


def _is_state_id(value: str) -> bool:
    try:
        validate_state_id(value)
    except ValueError:
        return False
    return True


def collect_unreachable_states(parts_dir: Path) -> None:
    """Delete states outside object-local retention and dependency reachability, and the weights only they held."""

    if not parts_dir.exists():
        return
    retained = _retained_state_closure(parts_dir)
    state_dirs = {
        store_name: _all_state_dirs(parts_dir, store_name) for store_name in ("checkpoints", "networks", "nodes")
    }
    _prune_store(state_dirs["checkpoints"], retained.checkpoints)
    _prune_store(state_dirs["networks"], retained.networks)
    _prune_store(state_dirs["nodes"], retained.nodes)
    _prune_weights(parts_dir, retained.weights)


def prune_saved_state_history(
    parts_dir: Path,
    *,
    context: SaveContext,
    keep_n_previous_states: int,
) -> None:
    """Prune once after a complete top-level save hierarchy is written."""

    validate_keep_n_previous_states(keep_n_previous_states)
    if context.touched_stores:
        collect_unreachable_states(parts_dir)


__all__ = [
    "SaveContext",
    "collect_unreachable_states",
    "prune_saved_state_history",
    "reachable_state_refs",
]
