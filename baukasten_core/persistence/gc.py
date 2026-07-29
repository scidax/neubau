from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, Literal

from baukasten_core.persistence.backend import (
    DEFAULT_BACKEND,
    object_dir as persistence_object_dir,
    prune_object_state_history,
    read_current_state_id,
    state_dir as persistence_state_dir,
    store_dir as persistence_store_dir,
)

# A reference is a (object_id, state_id) pair identifying one persisted state.
StateRef = tuple[str, str]
StoreName = Literal["nodes", "networks", "checkpoints"]


@dataclass
class SaveContext:
    """Track stores written by one top-level save operation."""

    touched_stores: set[StoreName] = field(default_factory=set)


def _read_manifest(state_dir: Path, manifest_name: str) -> dict[str, Any] | None:
    """Return a parsed state manifest, or None when absent/unreadable."""

    manifest_path = state_dir / manifest_name
    if not manifest_path.exists():
        return None
    try:
        payload = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    except (json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _all_state_dirs(store_dir: Path) -> list[tuple[str, str, Path]]:
    """Return `(object_id, state_id, state_dir)` for every state in a store."""

    result: list[tuple[str, str, Path]] = []
    if not store_dir.exists():
        return result
    for object_dir in store_dir.iterdir():
        states_dir = object_dir / "states"
        if not object_dir.is_dir() or not states_dir.exists():
            continue
        for state_dir in states_dir.iterdir():
            if state_dir.is_dir():
                result.append((object_dir.name, state_dir.name, state_dir))
    return result


def _node_refs_from_config(config: dict[str, Any]) -> list[StateRef]:
    """Extract nested node/network state refs from a node manifest config."""

    refs: list[StateRef] = []
    # Child-node references (tied embeddings, MoE / population experts, gating).
    child_refs = config.get("child_node_refs")
    if isinstance(child_refs, list):
        for child_ref in child_refs:
            if isinstance(child_ref, dict):
                object_id = child_ref.get("object_id")
                state_id = child_ref.get("state_id")
                if isinstance(object_id, str) and isinstance(state_id, str):
                    refs.append((object_id, state_id))
    return refs


def reachable_state_refs(parts_dir: Path) -> tuple[set[StateRef], set[StateRef]]:
    """Public wrapper returning `(network_refs, node_refs)` pinned by checkpoints."""

    return _reachable_states(parts_dir)


def prune_saved_state_history(
    parts_dir: Path,
    *,
    context: SaveContext,
    keep_n_previous_states: int,
) -> None:
    """Prune stores touched by one completed top-level save operation."""

    if "checkpoints" in context.touched_stores:
        prune_object_state_history(
            persistence_store_dir(parts_dir, "checkpoints"),
            manifest_name="checkpoint.json",
            keep_n_previous_states=keep_n_previous_states,
        )

    reachable_networks, reachable_nodes = _reachable_states(parts_dir)
    if "networks" in context.touched_stores:
        prune_object_state_history(
            persistence_store_dir(parts_dir, "networks"),
            manifest_name="network.json",
            keep_n_previous_states=keep_n_previous_states,
            protected_state_ids=_group_state_ids_by_object(reachable_networks),
        )
    if "nodes" in context.touched_stores:
        prune_object_state_history(
            persistence_store_dir(parts_dir, "nodes"),
            manifest_name="node.json",
            keep_n_previous_states=keep_n_previous_states,
            protected_state_ids=_group_state_ids_by_object(reachable_nodes),
        )

    if "checkpoints" in context.touched_stores and (reachable_networks or reachable_nodes):
        _prune_store(
            persistence_store_dir(parts_dir, "networks"),
            "network.json",
            reachable_networks,
        )
        _prune_store(
            persistence_store_dir(parts_dir, "nodes"),
            "node.json",
            reachable_nodes,
        )


def _group_state_ids_by_object(refs: set[StateRef]) -> dict[str, set[str]]:
    """Group state ids by their object id for history protection."""

    grouped: dict[str, set[str]] = {}
    for object_id, state_id in refs:
        grouped.setdefault(object_id, set()).add(state_id)
    return grouped


def _reachable_states(parts_dir: Path) -> tuple[set[StateRef], set[StateRef]]:
    """Return reachable network and node state refs pinned by retained checkpoints.

    Walks every retained checkpoint manifest to its networks, then each network
    to its nodes, recursing through composite internal networks. Returns
    `(network_refs, node_refs)` that must never be pruned.
    """

    network_refs: set[StateRef] = set()
    node_refs: set[StateRef] = set()

    # Roots: all retained checkpoint states point at network states.
    checkpoint_roots: list[StateRef] = []
    for object_id, state_id, state_path in _all_state_dirs(
        persistence_store_dir(parts_dir, "checkpoints")
    ):
        manifest = _read_manifest(state_path, "checkpoint.json")
        if manifest is None:
            continue
        for ref in manifest.get("networks") or []:
            if isinstance(ref, dict):
                network_object = ref.get("object_id")
                network_state = ref.get("state_id")
                if isinstance(network_object, str) and isinstance(network_state, str):
                    checkpoint_roots.append((network_object, network_state))
        _ = object_id, state_id

    # BFS over network refs, collecting node refs and recursing composites.
    pending_networks = list(checkpoint_roots)
    while pending_networks:
        network_ref = pending_networks.pop()
        if network_ref in network_refs:
            continue
        network_refs.add(network_ref)
        network_object, network_state = network_ref
        state_path = persistence_state_dir(
            persistence_object_dir(
                persistence_store_dir(parts_dir, "networks"), network_object
            ),
            network_state,
        )
        manifest = _read_manifest(state_path, "network.json")
        if manifest is None:
            continue
        node_manifest_refs = manifest.get("nodes")
        if not isinstance(node_manifest_refs, dict):
            continue
        for node_ref in node_manifest_refs.values():
            if not isinstance(node_ref, dict):
                continue
            node_object = node_ref.get("object_id")
            node_state = node_ref.get("state_id")
            if not (isinstance(node_object, str) and isinstance(node_state, str)):
                continue
            pending_networks.extend(
                _expand_node(parts_dir, (node_object, node_state), node_refs)
            )

    return network_refs, node_refs


def _expand_node(
    parts_dir: Path, node_ref: StateRef, node_refs: set[StateRef]
) -> list[StateRef]:
    """Mark a node state reachable and return any composite network refs it holds."""

    if node_ref in node_refs:
        return []
    node_refs.add(node_ref)
    object_id, state_id = node_ref
    state_path = persistence_state_dir(
        persistence_object_dir(persistence_store_dir(parts_dir, "nodes"), object_id),
        state_id,
    )
    manifest = _read_manifest(state_path, "node.json")
    if manifest is None:
        return []
    config = manifest.get("config")
    if not isinstance(config, dict):
        return []

    # Nested node refs (tied embeddings, child nodes) are followed immediately.
    for nested_ref in _node_refs_from_config(config):
        _expand_node(parts_dir, nested_ref, node_refs)

    # Composite nodes reference an internal network to revisit in the BFS.
    internal_object = config.get("internal_network_object_id")
    internal_state = config.get("internal_network_state_id")
    if isinstance(internal_object, str) and isinstance(internal_state, str):
        return [(internal_object, internal_state)]
    return []


def collect_unreachable_states(parts_dir: Path) -> None:
    """Delete network/node states unreachable from any retained checkpoint.

    Checkpoints are authoritative: every network and node state referenced
    (directly or transitively) by a retained checkpoint is pinned and never
    deleted. Non-referenced states remain subject to normal recency pruning and
    are removed here only when they are not the object's current pointer.
    """

    if not parts_dir.exists():
        return
    reachable_networks, reachable_nodes = _reachable_states(parts_dir)

    # If no checkpoints pin anything, leave stores untouched (recency prune owns them).
    if not reachable_networks and not reachable_nodes:
        return

    _prune_store(
        persistence_store_dir(parts_dir, "networks"),
        "network.json",
        reachable_networks,
    )
    _prune_store(
        persistence_store_dir(parts_dir, "nodes"), "node.json", reachable_nodes
    )


def _current_state_id(object_dir: Path, object_id: str) -> str | None:
    """Return the object's current state id, if a valid pointer exists."""

    if not (object_dir / "current.json").exists():
        return None
    try:
        return read_current_state_id(object_dir, object_id=object_id)
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def _prune_store(store_dir: Path, manifest_name: str, reachable: set[StateRef]) -> None:
    """Remove states not reachable and not the current pointer for their object."""

    _ = manifest_name
    if not store_dir.exists():
        return
    for object_dir in store_dir.iterdir():
        states_dir = object_dir / "states"
        if not object_dir.is_dir() or not states_dir.exists():
            continue
        object_id = object_dir.name
        current_state_id = _current_state_id(object_dir, object_id)
        for state_dir in states_dir.iterdir():
            if not state_dir.is_dir():
                continue
            state_id = state_dir.name
            if (object_id, state_id) in reachable:
                continue
            if state_id == current_state_id:
                continue
            shutil.rmtree(state_dir, ignore_errors=True)


__all__ = [
    "SaveContext",
    "collect_unreachable_states",
    "prune_saved_state_history",
    "reachable_state_refs",
]
