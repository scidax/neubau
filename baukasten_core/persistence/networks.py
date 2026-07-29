from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

from baukasten_core.constants import NETWORK_PART_FORMAT
from baukasten_core.network import Connection, Network
from baukasten_core.persistence.backend import (
    DEFAULT_BACKEND,
    content_state_id,
    object_dir,
    persistence_transaction,
    publish_state_directory,
    read_current_state_id,
    state_dir,
    store_dir,
    temporary_state_directory,
    validate_keep_n_previous_states,
    write_current_pointer,
)
from baukasten_core.persistence.gc import SaveContext
from baukasten_core.persistence.nodes import (
    compute_node_state_id,
    load_node,
    save_node,
)


def networks_dir(parts_dir: Path) -> Path:
    """Return network storage root."""

    return store_dir(parts_dir, "networks")


def network_part_dir(parts_dir: Path, object_id: str) -> Path:
    """Return network object directory."""

    return object_dir(networks_dir(parts_dir), object_id)


def network_state_part_dir(parts_dir: Path, object_id: str, state_id: str) -> Path:
    """Return network state directory."""

    return state_dir(network_part_dir(parts_dir, object_id), state_id)


def build_network_spec(
    network: Network,
    *,
    parts_dir: Path = Path(".parts"),
    save_node_states: bool = True,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = True,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> dict[str, Any]:
    """Build a lightweight network manifest."""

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
            from baukasten_core.persistence.gc import prune_saved_state_history

            prune_saved_state_history(
                parts_dir,
                context=save_context,
                keep_n_previous_states=keep_n_previous_states,
            )
            return spec
    save_context = SaveContext() if _save_context is None else _save_context
    retention = validate_keep_n_previous_states(keep_n_previous_states)
    if network.execution_order is None:
        raise ValueError(f"Network '{network.name}' is not initialized")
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
    state_payload = {
        "format": "baukasten_core.network_state_payload.v1",
        "name": str(network.name),
        "nodes": node_refs,
        "edges": edges,
        "metadata": effective_metadata,
    }
    state_id = content_state_id(state_payload)
    spec = {
        "format": NETWORK_PART_FORMAT,
        "object_id": str(network.object_id),
        "state_id": state_id,
        "name": str(network.name),
        "nodes": node_refs,
        "edges": edges,
        "metadata": effective_metadata,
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
        spec = DEFAULT_BACKEND.read_manifest(path=state_path / "network.json")
    except (json.JSONDecodeError, OSError):
        return False
    if not isinstance(spec, dict) or spec.get("format") != NETWORK_PART_FORMAT:
        return False
    return spec.get("object_id") == object_id and spec.get("state_id") == state_id


def save_network(
    network: Network,
    *,
    parts_dir: Path = Path(".parts"),
    overwrite: bool = True,
    metadata: dict[str, Any] | None = None,
    keep_n_previous_states: int = 2,
    _save_context: SaveContext | None = None,
) -> str:
    """Save one network under a transaction spanning state, pointer, and pruning."""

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
        with temporary_state_directory(final_state_path) as staged_state_path:
            DEFAULT_BACKEND.write_manifest(
                path=staged_state_path / "network.json", payload=spec
            )
            publish_state_directory(
                staged_state_path,
                final_state_path,
                existing_state_complete=lambda: _saved_state_complete(
                    parts_dir, object_id=object_id, state_id=state_id
                ),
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
        from baukasten_core.persistence.gc import prune_saved_state_history

        prune_saved_state_history(
            parts_dir,
            context=save_context,
            keep_n_previous_states=retention,
        )
    return state_id


def load_network(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    node_cache: dict[str, Any] | None = None,
    _transaction_locked: bool = False,
) -> Network:
    """Load one network while preventing concurrent pruning of referenced state."""

    if _transaction_locked:
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            node_cache={} if node_cache is None else node_cache,
        )
    with persistence_transaction(parts_dir, read_only=True):
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            node_cache={} if node_cache is None else node_cache,
        )


def _load_network(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    node_cache: dict[str, Any] | None = None,
) -> Network:
    """Load a network by object id."""

    node_cache = {} if node_cache is None else node_cache
    resolved_state_id = state_id or read_current_state_id(
        network_part_dir(parts_dir, object_id), object_id=object_id
    )
    state_dir = network_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=state_dir / "network.json")
    if spec.get("format") != NETWORK_PART_FORMAT:
        raise ValueError(f"Unsupported network format: {spec.get('format')!r}")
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
            node_cache=node_cache,
            _transaction_locked=True,
        )

    network = Network(name=str(spec["name"]), nodes=nodes)
    network.object_id = str(spec["object_id"])
    network.metadata = dict(spec.get("metadata") or {})
    # Reconcile shared-node identity: rebind dependencies (e.g. tied embeddings)
    # to the network's canonical instances so save/train/reload keeps sharing.
    nodes_by_object_id = {node.object_id: node for node in nodes.values()}
    for node in nodes.values():
        node.rebind_shared_nodes(nodes_by_object_id)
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
    network.last_saved_state_id = str(spec["state_id"])
    return network
