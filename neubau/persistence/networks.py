from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
from typing import Any

import torch

from neubau.constants import NETWORK_PART_FORMAT, NETWORK_STATE_PAYLOAD_FORMAT
from neubau.network import Connection, Network
from neubau.persistence.backend import (
    DEFAULT_BACKEND,
    content_state_id,
    object_dir,
    persistence_transaction,
    read_current_state_id,
    resolve_contained_path,
    state_dir,
    store_dir,
    validate_keep_n_previous_states,
    write_current_pointer,
)
from neubau.persistence.gc import SaveContext
from neubau.persistence.nodes import (
    compute_node_state_id,
    load_node,
    save_node,
)
from neubau.persistence.validation import validate_network_manifest


def networks_dir(parts_dir: str | os.PathLike[str]) -> Path:
    """Return network storage root."""

    return store_dir(parts_dir, "networks")


def network_part_dir(parts_dir: str | os.PathLike[str], object_id: str) -> Path:
    """Return network object directory."""

    return object_dir(networks_dir(parts_dir), object_id)


def network_state_part_dir(parts_dir: str | os.PathLike[str], object_id: str, state_id: str) -> Path:
    """Return network state directory."""

    return state_dir(network_part_dir(parts_dir, object_id), state_id)


def build_network_spec(
    network: Network,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    save_node_states: bool = True,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = True,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> dict[str, Any]:
    """Build a lightweight network manifest."""

    parts_dir = Path(parts_dir)
    if save_node_states and _save_context is None:
        save_context = SaveContext()
        with persistence_transaction(parts_dir):
            spec = build_network_spec(
                network,
                parts_dir=parts_dir,
                save_node_states=True,
                metadata=metadata,
                overwrite=overwrite,
                keep_n_previous_states=keep_n_previous_states,
                _save_context=save_context,
            )
            from neubau.persistence.gc import prune_saved_state_history

            prune_saved_state_history(
                parts_dir,
                context=save_context,
                keep_n_previous_states=keep_n_previous_states,
            )
            return spec
    save_context = SaveContext() if _save_context is None else _save_context
    retention = validate_keep_n_previous_states(keep_n_previous_states)
    if network.execution_order is None:
        raise ValueError(f"Network '{network.name}' is not initialised")
    network._update_graph_state(strict=True)
    # Fall back to the network's own metadata when the caller does not override it.
    effective_metadata = dict(metadata) if metadata is not None else dict(getattr(network, "metadata", {}) or {})

    node_refs: dict[str, dict[str, str]] = {}
    # Persist every registered node, not only connected ones. Disconnected nodes
    # still hold trained parameters and must survive a save/load round-trip.
    ordered_keys = list(network.execution_order)
    ordered_keys += [key for key in network.nodes if key not in set(ordered_keys)]
    for node_key in ordered_keys:
        node = network.nodes[node_key]
        if save_node_states:
            save_node(
                node,
                parts_dir=parts_dir,
                overwrite=overwrite,
                keep_n_previous_states=retention,
                _save_context=save_context,
            )
            state_id = getattr(node, "last_saved_state_id", None)
            if state_id is None:
                raise ValueError(f"Node {node.name!r} did not report a saved state id")
        else:
            state_id = compute_node_state_id(node)
        node_refs[str(node_key)] = {
            "object_id": str(node.object_id),
            "state_id": str(state_id),
            "name": str(node.name),
            "type": str(getattr(node, "type", None) or "node"),
        }

    edges: list[dict[str, Any]] = []
    for source, connections in sorted(network.connections.items()):
        for connection in connections:
            edges.append(
                {
                    "source": source,
                    "target": connection.target,
                    "output_index": int(connection.output_index),
                    "input_index": int(connection.input_index),
                }
            )
    state_payload: dict[str, Any] = {
        "format": NETWORK_STATE_PAYLOAD_FORMAT,
        "name": str(network.name),
        "nodes": node_refs,
        "edges": edges,
        "metadata": effective_metadata,
    }
    # Run settings enter the payload only when there are any, so a network without them keeps
    # the state ID NEUBAU 0.1.0 gave it.
    run_settings, node_run_settings = network._run_settings_to_save()
    if run_settings:
        state_payload["run_settings"] = run_settings
    if node_run_settings:
        state_payload["node_run_settings"] = node_run_settings
    state_id = content_state_id(state_payload)
    spec = {
        "format": NETWORK_PART_FORMAT,
        "object_id": str(network.object_id),
        "state_id": state_id,
        **{key: value for key, value in state_payload.items() if key != "format"},
        "written_at": datetime.now(UTC).isoformat(),
    }
    return spec


def compute_network_state_id(network: Network) -> str:
    """Compute a network state id without writing the network manifest."""

    spec = build_network_spec(network, save_node_states=False)
    return str(spec["state_id"])


def _saved_state_complete(parts_dir: Path, *, object_id: str, state_id: str) -> bool:
    """Return whether a network state is already fully written to disk."""

    state_path = network_state_part_dir(parts_dir, object_id, state_id)
    try:
        spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "network.json"))
        validate_network_manifest(
            spec,
            expected_object_id=object_id,
            expected_state_id=state_id,
        )
    except (json.JSONDecodeError, OSError, ValueError):
        return False
    return True


def save_network(
    network: Network,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> str:
    """Save one network under a transaction spanning state, pointer, and pruning."""

    parts_dir = Path(parts_dir)
    if _save_context is not None:
        return _save_network(
            network,
            parts_dir=parts_dir,
            overwrite=overwrite,
            metadata=metadata,
            keep_n_previous_states=keep_n_previous_states,
            _save_context=_save_context,
        )
    with persistence_transaction(parts_dir):
        return _save_network(
            network,
            parts_dir=parts_dir,
            overwrite=overwrite,
            metadata=metadata,
            keep_n_previous_states=keep_n_previous_states,
        )


def _save_network(
    network: Network,
    *,
    parts_dir: Path = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> str:
    """Save a network and return its state id.

    Node states are saved and referenced by object/state id. Old network state
    history is pruned to the current state plus `keep_n_previous_states` backups.
    """

    is_top_level_save = _save_context is None
    save_context = SaveContext() if _save_context is None else _save_context
    retention = validate_keep_n_previous_states(keep_n_previous_states)
    spec = build_network_spec(
        network,
        parts_dir=parts_dir,
        metadata=metadata,
        overwrite=overwrite,
        keep_n_previous_states=retention,
        _save_context=save_context,
    )
    object_id = str(spec["object_id"])
    state_id = str(spec["state_id"])
    if not _saved_state_complete(parts_dir, object_id=object_id, state_id=state_id):
        final_state_path = network_state_part_dir(parts_dir, object_id, state_id)
        DEFAULT_BACKEND.write_atomic_manifest(
            path=resolve_contained_path(final_state_path, "network.json"),
            payload=spec,
        )
    write_current_pointer(
        network_part_dir(parts_dir, object_id),
        object_id=object_id,
        state_id=state_id,
        keep_n_previous_states=retention,
    )
    network.last_saved_state_id = state_id
    save_context.touched_stores.add("networks")
    if is_top_level_save:
        from neubau.persistence.gc import prune_saved_state_history

        prune_saved_state_history(
            parts_dir,
            context=save_context,
            keep_n_previous_states=retention,
        )
    return state_id


def load_network(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    node_cache: dict[str, Any] | None = None,
    _within_transaction: bool = False,
) -> Network:
    """Load one network while preventing concurrent pruning of referenced state."""

    parts_dir = Path(parts_dir)
    if _within_transaction:
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
        )
    with persistence_transaction(parts_dir, read_only=True):
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
        )


def _load_network(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    node_cache: dict[str, Any] | None = None,
) -> Network:
    """Load a network by object id."""

    node_cache = {} if node_cache is None else node_cache
    resolved_state_id = state_id or read_current_state_id(network_part_dir(parts_dir, object_id), object_id=object_id)
    state_path = network_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "network.json"))
    validate_network_manifest(
        spec,
        expected_object_id=object_id,
        expected_state_id=resolved_state_id,
    )
    nodes: dict[str, Any] = {}
    node_refs = spec.get("nodes")
    if not isinstance(node_refs, dict):
        raise ValueError("Network manifest is missing nodes")
    for node_key, node_ref in node_refs.items():
        if not isinstance(node_ref, dict):
            raise ValueError(f"Invalid node ref for {node_key!r}")
        nodes[str(node_key)] = load_node(
            str(node_ref["object_id"]),
            parts_dir=parts_dir,
            state_id=str(node_ref["state_id"]),
            map_location=map_location,
            node_cache=node_cache,
            _within_transaction=True,
        )

    network = Network(name=str(spec["name"]), nodes=nodes)
    network.object_id = object_id
    network.metadata = dict(spec.get("metadata") or {})
    network.connections = {}
    edges = spec.get("edges")
    if not isinstance(edges, list):
        raise ValueError("Network manifest is missing edges")
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = str(edge["source"])
        network.connections.setdefault(source, []).append(
            Connection(
                source=source,
                target=str(edge["target"]),
                output_index=int(edge.get("output_index", 0)),
                input_index=int(edge.get("input_index", 0)),
            )
        )
    network._update_graph_state()
    network._restore_run_settings(
        dict(spec.get("run_settings") or {}),
        {str(key): dict(value) for key, value in (spec.get("node_run_settings") or {}).items()},
    )
    network.last_saved_state_id = resolved_state_id
    return network
