from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Literal
import uuid

from baukasten_core.constants import CHECKPOINT_PART_FORMAT
from baukasten_core.network import Network
from baukasten_core.persistence.backend import DEFAULT_BACKEND
from baukasten_core.persistence.networks import load_network, save_network
from baukasten_core.persistence.nodes import prune_object_state_history


CheckpointPhase = Literal["final", "in_progress"]


@dataclass(slots=True)
class LoadedCheckpoint:
    """A loaded checkpoint with its restored networks and manifest metadata."""

    name: str
    phase: str
    networks: dict[str, Network]
    metadata: dict[str, Any] = field(default_factory=dict)


def _canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON in a canonical hash-stable form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    """Return SHA-256 hex digest."""

    return hashlib.sha256(data).hexdigest()


def checkpoints_dir(parts_dir: Path) -> Path:
    """Return checkpoint storage root."""

    return parts_dir / ".checkpoints"


def checkpoint_part_dir(parts_dir: Path, object_id: str) -> Path:
    """Return checkpoint object directory."""

    return checkpoints_dir(parts_dir) / object_id


def checkpoint_state_part_dir(parts_dir: Path, object_id: str, state_id: str) -> Path:
    """Return checkpoint state directory."""

    return checkpoint_part_dir(parts_dir, object_id) / "states" / state_id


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


def save_checkpoint(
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
    if isinstance(networks, dict):
        network_items = list(networks.items())
    else:
        network_items = [(network.name, network) for network in networks]
    if not network_items:
        raise ValueError("checkpoint must include at least one network")

    network_refs: list[dict[str, str]] = []
    for slot, network in network_items:
        state_id = save_network(
            network, parts_dir=parts_dir, keep_n_previous_states=keep_n_previous_states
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
        "format": "baukasten_core.checkpoint_state_payload.v1",
        "name": str(name),
        "networks": network_refs,
        "metadata": dict(metadata or {}),
    }
    state_id = _sha256_hex(_canonical_json_bytes(state_payload))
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
    state_dir = checkpoint_state_part_dir(parts_dir, object_id, state_id)
    DEFAULT_BACKEND.write_manifest(path=state_dir / "checkpoint.json", payload=spec)
    _write_current_pointer(checkpoint_part_dir(parts_dir, object_id), object_id=object_id, state_id=state_id)
    prune_object_state_history(
        checkpoints_dir(parts_dir),
        manifest_name="checkpoint.json",
        keep_n_previous_states=keep_n_previous_states,
    )
    # Reachability-aware sweep: drop network/node states no retained checkpoint
    # references so pruning stays consistent across stores.
    from baukasten_core.persistence.gc import collect_unreachable_states

    collect_unreachable_states(parts_dir)
    return object_id


def load_checkpoint(
    object_id: str,
    *,
    parts_dir: Path = Path(".parts"),
    state_id: str | None = None,
) -> LoadedCheckpoint:
    """Load a checkpoint, restoring its networks plus name/phase/metadata."""

    resolved_state_id = state_id or _read_current_state_id(checkpoint_part_dir(parts_dir, object_id), object_id=object_id)
    state_dir = checkpoint_state_part_dir(parts_dir, object_id, resolved_state_id)
    spec = DEFAULT_BACKEND.read_manifest(path=state_dir / "checkpoint.json")
    if spec.get("format") != CHECKPOINT_PART_FORMAT:
        raise ValueError(f"Unsupported checkpoint format: {spec.get('format')!r}")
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
            node_cache=node_cache,
        )
    return LoadedCheckpoint(
        name=str(spec.get("name", "")),
        phase=str(spec.get("phase", "final")),
        networks=loaded,
        metadata=dict(spec.get("metadata") or {}),
    )
