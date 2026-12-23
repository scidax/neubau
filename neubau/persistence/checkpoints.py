from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from typing import Any, Iterable, Literal
import uuid

import torch

from neubau.constants import (
    CHECKPOINT_PART_FORMAT,
    CHECKPOINT_STATE_PAYLOAD_FORMAT,
)
from neubau.network import Network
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
from neubau.persistence.networks import load_network, save_network
from neubau.persistence.validation import validate_checkpoint_manifest


CheckpointPhase = Literal["final", "in_progress"]


@dataclass(slots=True)
class LoadedCheckpoint:
    """A loaded checkpoint with its restored networks and manifest metadata."""

    name: str
    phase: str
    networks: dict[str, Network]
    metadata: dict[str, Any] = field(default_factory=dict)


def checkpoints_dir(parts_dir: str | os.PathLike[str]) -> Path:
    """Return checkpoint storage root."""

    return store_dir(parts_dir, "checkpoints")


def checkpoint_part_dir(parts_dir: str | os.PathLike[str], object_id: str) -> Path:
    """Return checkpoint object directory."""

    return object_dir(checkpoints_dir(parts_dir), object_id)


def checkpoint_state_part_dir(parts_dir: str | os.PathLike[str], object_id: str, state_id: str) -> Path:
    """Return checkpoint state directory."""

    return state_dir(checkpoint_part_dir(parts_dir, object_id), state_id)


def _saved_state_complete(parts_dir: Path, *, object_id: str, state_id: str) -> bool:
    """Return whether a checkpoint state is already fully written to disk."""

    state_path = checkpoint_state_part_dir(parts_dir, object_id, state_id)
    try:
        spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "checkpoint.json"))
        validate_checkpoint_manifest(
            spec,
            expected_object_id=object_id,
            expected_state_id=state_id,
        )
    except (json.JSONDecodeError, OSError, ValueError):
        return False
    return True


def save_checkpoint(
    *,
    name: str,
    networks: dict[str, Network] | Iterable[Network],
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    checkpoint_object_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    phase: CheckpointPhase = "final",
    keep_n_previous_states: int = 2,
) -> str:
    """Save one checkpoint under a transaction spanning all referenced state."""

    parts_dir = Path(parts_dir)
    with persistence_transaction(parts_dir):
        return _save_checkpoint(
            name=name,
            networks=networks,
            parts_dir=parts_dir,
            checkpoint_object_id=checkpoint_object_id,
            metadata=metadata,
            phase=phase,
            keep_n_previous_states=keep_n_previous_states,
        )


def _save_checkpoint(
    *,
    name: str,
    networks: dict[str, Network] | Iterable[Network],
    parts_dir: Path = Path(".parts"),
    checkpoint_object_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    phase: CheckpointPhase = "final",
    keep_n_previous_states: int = 2,
) -> str:
    """Save a lightweight checkpoint as a collection of network refs.

    `phase` records whether the checkpoint was written after training finished
    (`"final"`) or while training was still in progress (`"in_progress"`). Old
    checkpoint state history is pruned to the current state plus
    `keep_n_previous_states` backups.
    """

    if phase not in ("final", "in_progress"):
        raise ValueError(f"phase must be 'final' or 'in_progress', got {phase!r}")
    retention = validate_keep_n_previous_states(keep_n_previous_states)
    if isinstance(networks, dict):
        network_items = list(networks.items())
    else:
        network_items = [(network.name, network) for network in networks]
    if not network_items:
        raise ValueError("checkpoint must include at least one network")

    save_context = SaveContext()
    network_refs: list[dict[str, str]] = []
    for slot, network in network_items:
        state_id = save_network(
            network,
            parts_dir=parts_dir,
            keep_n_previous_states=retention,
            _save_context=save_context,
        )
        network_refs.append(
            {
                "slot": str(slot),
                "name": str(network.name),
                "object_id": str(network.object_id),
                "state_id": str(state_id),
            }
        )
    object_id = checkpoint_object_id or uuid.uuid4().hex
    state_payload = {
        "format": CHECKPOINT_STATE_PAYLOAD_FORMAT,
        "name": str(name),
        "phase": str(phase),
        "networks": network_refs,
        "metadata": dict(metadata or {}),
    }
    state_id = content_state_id(state_payload)
    spec = {
        "format": CHECKPOINT_PART_FORMAT,
        "object_id": object_id,
        "state_id": state_id,
        "name": str(name),
        "phase": str(phase),
        "networks": network_refs,
        "metadata": dict(metadata or {}),
        "written_at": datetime.now(UTC).isoformat(),
    }
    if not _saved_state_complete(parts_dir, object_id=object_id, state_id=state_id):
        final_state_path = checkpoint_state_part_dir(parts_dir, object_id, state_id)
        DEFAULT_BACKEND.write_atomic_manifest(
            path=resolve_contained_path(final_state_path, "checkpoint.json"),
            payload=spec,
        )
    write_current_pointer(
        checkpoint_part_dir(parts_dir, object_id),
        object_id=object_id,
        state_id=state_id,
        keep_n_previous_states=retention,
    )
    save_context.touched_stores.add("checkpoints")
    from neubau.persistence.gc import prune_saved_state_history

    prune_saved_state_history(
        parts_dir,
        context=save_context,
        keep_n_previous_states=retention,
    )
    return object_id


def load_checkpoint(
    object_id: str,
    *,
    parts_dir: str | os.PathLike[str] = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    place_experts: bool = True,
) -> LoadedCheckpoint:
    """Load a checkpoint while preventing concurrent pruning of referenced state.

    ``map_location`` and ``place_experts`` apply to every network (see ``load_network``).
    """

    parts_dir = Path(parts_dir)
    with persistence_transaction(parts_dir, read_only=True):
        return _load_checkpoint(
            object_id,
            parts_dir=parts_dir,
            state_id=state_id,
            place_experts=place_experts,
            map_location=map_location,
        )


def _load_checkpoint(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
    map_location: torch.device | str | None = "cpu",
    place_experts: bool = True,
) -> LoadedCheckpoint:
    """Load a checkpoint, restoring its networks plus name/phase/metadata."""

    resolved_state_id = state_id or read_current_state_id(
        checkpoint_part_dir(parts_dir, object_id), object_id=object_id
    )
    state_path = checkpoint_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(state_path, "checkpoint.json"))
    validate_checkpoint_manifest(
        spec,
        expected_object_id=object_id,
        expected_state_id=resolved_state_id,
    )
    refs = spec.get("networks")
    if not isinstance(refs, list):
        raise ValueError("Checkpoint manifest is missing networks")
    node_cache: dict[str, Any] = {}
    loaded: dict[str, Network] = {}
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError("Invalid checkpoint network ref")
        loaded[str(ref["slot"])] = load_network(
            str(ref["object_id"]),
            parts_dir=parts_dir,
            state_id=str(ref["state_id"]),
            map_location=map_location,
            node_cache=node_cache,
            place_experts=place_experts,
            _within_transaction=True,
        )
    return LoadedCheckpoint(
        name=str(spec.get("name", "")),
        phase=str(spec.get("phase", "final")),
        networks=loaded,
        metadata=dict(spec.get("metadata") or {}),
    )
