from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, Literal

from baukasten_core.persistence.backend import (
    DEFAULT_BACKEND,
    object_dir as persistence_object_dir,
    retained_state_ids,
    state_dir as persistence_state_dir,
    store_dir as persistence_store_dir,
    validate_keep_n_previous_states,
)

# A reference is an (object_id, state_id) pair identifying one persisted state.
StateRef = tuple[str, str]
StoreName = Literal["nodes", "networks", "checkpoints"]


@dataclass
class SaveContext:
    """Track stores written by one top-level save operation."""

    touched_stores: set[StoreName] = field(default_factory=set)


@dataclass(frozen=True)
class _RetainedStates:
    """State references retained locally or through persisted dependencies."""

    checkpoints: set[StateRef]
    networks: set[StateRef]
    nodes: set[StateRef]


_STORE_MANIFESTS: dict[StoreName, str] = {
    "nodes": "node.json",
    "networks": "network.json",
    "checkpoints": "checkpoint.json",
}


def _read_manifest(state_path: Path, manifest_name: str) -> dict[str, Any] | None:
    """Return a parsed state manifest, or None when absent or unreadable."""

    manifest_path = state_path / manifest_name
    if not manifest_path.exists():
        return None
    try:
        payload = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    except (json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _all_state_dirs(store_path: Path) -> list[tuple[str, str, Path]]:
    """Return `(object_id, state_id, state_path)` for every stored state."""

    result: list[tuple[str, str, Path]] = []
    if not store_path.exists():
        return result
    for object_path in store_path.iterdir():
        states_path = object_path / "states"
        if not object_path.is_dir() or not states_path.exists():
            continue
        for state_path in states_path.iterdir():
            if state_path.is_dir() and not state_path.name.startswith("."):
                result.append((object_path.name, state_path.name, state_path))
    return result


def _all_state_refs(parts_dir: Path, store_name: StoreName) -> set[StateRef]:
    """Return all state references in one store."""

    return {
        (object_id, state_id)
        for object_id, state_id, _ in _all_state_dirs(
            persistence_store_dir(parts_dir, store_name)
        )
    }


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
        for state_id in retained_state_ids(
            object_path, manifest_name=manifest_name
        ):
            retained.add((object_path.name, state_id))
    return retained


def _state_path(parts_dir: Path, store_name: StoreName, ref: StateRef) -> Path:
    """Return the directory for one persisted state reference."""

    object_id, state_id = ref
    return persistence_state_dir(
        persistence_object_dir(
            persistence_store_dir(parts_dir, store_name), object_id
        ),
        state_id,
    )


def _network_refs_from_checkpoint(manifest: dict[str, Any]) -> list[StateRef] | None:
    """Extract network references from a checkpoint manifest."""

    raw_refs = manifest.get("networks")
    if not isinstance(raw_refs, list):
        return None
    refs: list[StateRef] = []
    for raw_ref in raw_refs:
        if not isinstance(raw_ref, dict):
            return None
        object_id = raw_ref.get("object_id")
        state_id = raw_ref.get("state_id")
        if not isinstance(object_id, str) or not isinstance(state_id, str):
            return None
        refs.append((object_id, state_id))
    return refs


def _node_refs_from_network(manifest: dict[str, Any]) -> list[StateRef] | None:
    """Extract node references from a network manifest."""

    raw_refs = manifest.get("nodes")
    if not isinstance(raw_refs, dict):
        return None
    refs: list[StateRef] = []
    for raw_ref in raw_refs.values():
        if not isinstance(raw_ref, dict):
            return None
        object_id = raw_ref.get("object_id")
        state_id = raw_ref.get("state_id")
        if not isinstance(object_id, str) or not isinstance(state_id, str):
            return None
        refs.append((object_id, state_id))
    return refs


def _refs_from_node(
    manifest: dict[str, Any],
) -> tuple[list[StateRef], list[StateRef]] | None:
    """Extract child-node and internal-network references from a node manifest."""

    config = manifest.get("config")
    if not isinstance(config, dict):
        return None

    node_refs: list[StateRef] = []
    raw_child_refs = config.get("child_node_refs", [])
    if not isinstance(raw_child_refs, list):
        return None
    for raw_ref in raw_child_refs:
        if not isinstance(raw_ref, dict):
            return None
        object_id = raw_ref.get("object_id")
        state_id = raw_ref.get("state_id")
        if not isinstance(object_id, str) or not isinstance(state_id, str):
            return None
        node_refs.append((object_id, state_id))

    network_refs: list[StateRef] = []
    internal_object_id = config.get("internal_network_object_id")
    internal_state_id = config.get("internal_network_state_id")
    if internal_object_id is not None or internal_state_id is not None:
        if not isinstance(internal_object_id, str) or not isinstance(
            internal_state_id, str
        ):
            return None
        network_refs.append((internal_object_id, internal_state_id))
    return node_refs, network_refs


def _retained_state_closure(parts_dir: Path) -> _RetainedStates | None:
    """Compute local retention plus full checkpoint/network/node dependency closure.

    Returns None when a retained manifest is missing or malformed. Callers then
    skip deletion so corrupt or partially-written storage cannot trigger data loss.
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
        if manifest is None:
            return None
        referenced_networks = _network_refs_from_checkpoint(manifest)
        if referenced_networks is None:
            return None
        pending_networks.extend(referenced_networks)

    visited_networks: set[StateRef] = set()
    visited_nodes: set[StateRef] = set()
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
            if manifest is None:
                return None
            referenced_nodes = _node_refs_from_network(manifest)
            if referenced_nodes is None:
                return None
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
            if manifest is None:
                return None
            referenced = _refs_from_node(manifest)
            if referenced is None:
                return None
            referenced_nodes, referenced_networks = referenced
            pending_nodes.extend(referenced_nodes)
            pending_networks.extend(referenced_networks)

    return _RetainedStates(
        checkpoints=checkpoint_refs,
        networks=visited_networks,
        nodes=visited_nodes,
    )


def reachable_state_refs(parts_dir: Path) -> tuple[set[StateRef], set[StateRef]]:
    """Return network and node states retained locally or by dependencies."""

    retained = _retained_state_closure(parts_dir)
    if retained is None:
        return (
            _all_state_refs(parts_dir, "networks"),
            _all_state_refs(parts_dir, "nodes"),
        )
    return retained.networks, retained.nodes


def _prune_store(
    parts_dir: Path, store_name: StoreName, retained_refs: set[StateRef]
) -> None:
    """Delete states outside one store's local and transitive retention closure."""

    store_path = persistence_store_dir(parts_dir, store_name)
    for object_id, state_id, state_path in _all_state_dirs(store_path):
        if (object_id, state_id) not in retained_refs:
            shutil.rmtree(state_path, ignore_errors=True)


def collect_unreachable_states(parts_dir: Path) -> None:
    """Delete states outside object-local retention and dependency reachability."""

    if not parts_dir.exists():
        return
    retained = _retained_state_closure(parts_dir)
    if retained is None:
        return
    _prune_store(parts_dir, "checkpoints", retained.checkpoints)
    _prune_store(parts_dir, "networks", retained.networks)
    _prune_store(parts_dir, "nodes", retained.nodes)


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
