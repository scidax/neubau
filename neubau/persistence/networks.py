from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path
from typing import Any

import torch

from neubau.constants import NETWORK_PART_FORMAT, NETWORK_PART_FORMAT_WITH_PLACEMENT, NETWORK_STATE_PAYLOAD_FORMAT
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
from neubau.node_types.base_node import _device_exists
from neubau.node_types.lora import LoRANode
from neubau.node_types.moe import SparseTopKMoELayerNode
from neubau.utils import validate_flag, walk_child_nodes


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
    # A network without links is saved as its nodes, such as the adapter nodes of an adapter set
    if network.execution_order is None and not network.nodes:
        raise ValueError(f"Network '{network.name}' is not initialised")
    network._update_graph_state(strict=True)
    # Fall back to the network's own metadata when the caller does not override it.
    effective_metadata = dict(metadata) if metadata is not None else dict(getattr(network, "metadata", {}) or {})

    node_refs: dict[str, dict[str, str]] = {}
    # Persist every registered node, not only connected ones. Disconnected nodes
    # still hold trained parameters and must survive a save/load round-trip.
    ordered_keys = list(network.execution_order or [])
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
    # So does the placement of experts on devices of their own, with a format NEUBAU 0.2.0 refuses
    placement = _expert_placement(network)
    if placement:
        state_payload["expert_placement"] = placement
    state_id = content_state_id(state_payload)
    spec = {
        "format": NETWORK_PART_FORMAT_WITH_PLACEMENT if placement else NETWORK_PART_FORMAT,
        "object_id": str(network.object_id),
        "state_id": state_id,
        **{key: value for key, value in state_payload.items() if key != "format"},
        "written_at": datetime.now(UTC).isoformat(),
    }
    return spec


def _expert_placement(network: Network) -> dict[str, list[str | None]]:
    """Return the device of each expert of the mixtures of ``network`` that placed experts, by mixture object ID.

    None stands for an expert that stays with its router (see ``SparseTopKMoELayerNode.place_experts``).
    The mixtures may be child nodes and nodes of composite nodes.
    """

    placement: dict[str, list[str | None]] = {}
    for visit in walk_child_nodes(network.nodes.values()):
        node = visit.node
        if isinstance(node, SparseTopKMoELayerNode):
            devices = node._expert_placement()
            if devices is not None:
                placement[str(node.object_id)] = [None if device is None else str(device) for device in devices]
    return dict(sorted(placement.items()))


def _place_saved_experts(network: Network, placement: dict[str, list[str | None]]) -> None:
    """Place the experts of the mixtures of ``network`` as ``placement`` (see ``_expert_placement``) says.

    Every mixture and device is checked before any expert moves.
    """

    mixtures = {
        str(visit.node.object_id): visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    }
    targets: list[tuple[SparseTopKMoELayerNode, list[str | None]]] = []
    for object_id, devices in placement.items():
        mixture = mixtures.get(object_id)
        if mixture is None or len(devices) != len(mixture.expert_nodes):
            raise ValueError(
                f"Network '{network.name}' saved a placement of {len(devices)} experts for the mixture "
                f"{object_id!r}, which it does not hold with as many experts"
            )
        missing = sorted({device for device in devices if device is not None and not _device_exists(device)})
        if missing:
            raise ValueError(
                f"Network '{network.name}' was saved with experts of {mixture.name!r} on {', '.join(missing)}, "
                "which this machine lacks; load it with place_experts=False and place the experts with "
                "place_experts or spread_experts"
            )
        targets.append((mixture, devices))
    for mixture, devices in targets:
        mixture.place_experts(devices)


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
    place_experts: bool = True,
    _within_transaction: bool = False,
) -> Network:
    """Load one network while preventing concurrent pruning of referenced state.

    The weights load to ``map_location``, and so do the tensors that saving leaves out, such as
    the table of sinusoidal positions. With ``map_location=None`` each saved tensor loads to the
    device it was saved from, and those left out stay on the CPU, where the nodes make them, so
    give a network saved from another device its device. Weights saved frozen, with
    ``requires_grad=False``, load frozen again. A network saved with experts placed on
    devices of their own places them there again (see ``SparseTopKMoELayerNode.place_experts``),
    unless ``place_experts`` is False: then they stay with the rest. A saved placement on a
    device this machine lacks raises a ``ValueError`` before any expert moves.

    ``node_cache`` keeps the loaded nodes by object and state ID. Networks loaded with the same
    dict, which starts empty, share the node objects of the saved node states they have in
    common, as the networks of one checkpoint do: several extensions of one model then hold its
    nodes once in memory, as they are saved once. A node found in the dict is the object that
    was loaded first, on the device it was loaded to and with the weights it holds by then, so
    load such networks together, to the same ``map_location``, before any of them trains.
    """

    parts_dir = Path(parts_dir)
    place_experts = validate_flag("place_experts", place_experts)
    if _within_transaction:
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
            place_experts=place_experts,
        )
    with persistence_transaction(parts_dir, read_only=True):
        return _load_network(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            map_location=map_location,
            node_cache={} if node_cache is None else node_cache,
            place_experts=place_experts,
        )


def _load_network(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    node_cache: dict[str, Any] | None = None,
    place_experts: bool = True,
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

    edges = spec.get("edges")
    if not isinstance(edges, list):
        raise ValueError("Network manifest is missing edges")
    connections: dict[str, list[Connection]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = str(edge["source"])
        connections.setdefault(source, []).append(
            Connection(
                source=source,
                target=str(edge["target"]),
                output_index=int(edge.get("output_index", 0)),
                input_index=int(edge.get("input_index", 0)),
            )
        )
    network = Network(name=str(spec["name"]), nodes=nodes, connections=connections)
    network.object_id = object_id
    network.metadata = dict(spec.get("metadata") or {})
    network._restore_run_settings(
        dict(spec.get("run_settings") or {}),
        {str(key): dict(value) for key, value in (spec.get("node_run_settings") or {}).items()},
    )
    # The layers that the network holds compute with their low-rank adapters again. The nodes of
    # an adapter set saved on its own have no layer here and stay as they are.
    nodes_by_name = {str(node.name): node for node in nodes.values()}
    for node in nodes.values():
        if isinstance(node, LoRANode) and node.target in nodes_by_name:
            node.attach(nodes_by_name[node.target])
    if place_experts:
        _place_saved_experts(network, dict(spec.get("expert_placement") or {}))
    network.last_saved_state_id = resolved_state_id
    return network
