from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import torch


class PersistenceBackend:
    """Small JSON + torch-state persistence backend."""

    def write_manifest(self, *, path: Path, payload: dict[str, Any]) -> None:
        """Write one JSON manifest."""

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def read_manifest(self, *, path: Path) -> dict[str, Any]:
        """Read one JSON manifest."""

        return json.loads(path.read_text(encoding="utf-8"))

    def write_state_dict(self, *, path: Path, state_dict: dict[str, Any]) -> None:
        """Write a tensor state dict."""

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, path)

    def read_state_dict(self, *, path: Path) -> dict[str, Any]:
        """Read a tensor state dict."""

        return torch.load(path, map_location="cpu", weights_only=False)


DEFAULT_BACKEND = PersistenceBackend()


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON in a canonical hash-stable form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def content_state_id(payload: Any) -> str:
    """Return the canonical JSON content hash used for persisted state IDs."""

    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def store_dir(parts_dir: Path, store_name: str) -> Path:
    """Return a named persistence store directory."""

    return parts_dir / f".{store_name}"


def object_dir(store_path: Path, object_id: str) -> Path:
    """Return an object directory within a persistence store."""

    return store_path / object_id


def state_dir(object_path: Path, state_id: str) -> Path:
    """Return a content-addressed state directory for an object."""

    return object_path / "states" / state_id


def validate_keep_n_previous_states(keep_n_previous_states: int) -> int:
    """Validate and normalize an object-local history retention count."""

    value = int(keep_n_previous_states)
    if value < 0:
        raise ValueError(
            f"keep_n_previous_states must be >= 0, got {keep_n_previous_states}"
        )
    return value


def write_current_pointer(
    object_path: Path,
    *,
    object_id: str,
    state_id: str,
    keep_n_previous_states: int,
) -> None:
    """Write an object's current-state pointer."""

    retention = validate_keep_n_previous_states(keep_n_previous_states)
    DEFAULT_BACKEND.write_manifest(
        path=object_path / "current.json",
        payload={
            "object_id": object_id,
            "state_id": state_id,
            "keep_n_previous_states": retention,
        },
    )


def read_current_pointer(
    object_path: Path, *, object_id: str
) -> tuple[str, int | None]:
    """Read current state and optional object-local retention policy."""

    payload = DEFAULT_BACKEND.read_manifest(path=object_path / "current.json")
    if payload.get("object_id") != object_id:
        raise ValueError(f"Current pointer object_id mismatch for {object_id!r}")
    state_id = payload.get("state_id")
    if not isinstance(state_id, str):
        raise ValueError(f"Current pointer for {object_id!r} is missing state_id")
    raw_retention = payload.get("keep_n_previous_states")
    if raw_retention is None:
        return state_id, None
    if not isinstance(raw_retention, int) or isinstance(raw_retention, bool):
        raise ValueError(
            f"Current pointer for {object_id!r} has invalid keep_n_previous_states: "
            f"{raw_retention!r}"
        )
    return state_id, validate_keep_n_previous_states(raw_retention)


def read_current_state_id(object_path: Path, *, object_id: str) -> str:
    """Read and validate an object's current-state pointer."""

    state_id, _ = read_current_pointer(object_path, object_id=object_id)
    return state_id


def _state_sort_key(state_path: Path, *, manifest_name: str) -> tuple[str, str]:
    """Return a newest-last sort key for a persisted state directory."""

    written_at = ""
    manifest_path = state_path / manifest_name
    if manifest_path.exists():
        manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
        raw_written_at = manifest.get("written_at")
        if isinstance(raw_written_at, str):
            written_at = raw_written_at
    return written_at, state_path.name


def retained_state_ids(object_path: Path, *, manifest_name: str) -> set[str]:
    """Return states retained by one object's current pointer and history policy.

    Objects written before retention was stored in ``current.json`` keep all
    existing states until their next save records an explicit policy.
    """

    states_path = object_path / "states"
    if not states_path.exists():
        return set()
    state_paths = [path for path in states_path.iterdir() if path.is_dir()]
    all_state_ids = {path.name for path in state_paths}
    current_path = object_path / "current.json"
    if not current_path.exists():
        return all_state_ids
    try:
        current_state_id, keep_n_previous_states = read_current_pointer(
            object_path, object_id=object_path.name
        )
        if keep_n_previous_states is None:
            return all_state_ids
        ordered = sorted(
            state_paths,
            key=lambda path: _state_sort_key(path, manifest_name=manifest_name),
        )
    except (json.JSONDecodeError, OSError, ValueError):
        return all_state_ids

    retained = {
        path.name for path in ordered[-(keep_n_previous_states + 1) :]
    }
    retained.add(current_state_id)
    return retained


def prune_object_state_history(
    root: Path,
    *,
    manifest_name: str,
    keep_n_previous_states: int,
    protected_state_ids: dict[str, set[str]] | None = None,
) -> None:
    """Prune object histories to current state plus retained and protected states."""

    retention = validate_keep_n_previous_states(keep_n_previous_states)
    if not root.exists():
        return

    protected = protected_state_ids or {}
    max_states = retention + 1
    for object_path in root.iterdir():
        states_path = object_path / "states"
        if not object_path.is_dir() or not states_path.exists():
            continue
        object_protected = protected.get(object_path.name, set())
        state_paths = [path for path in states_path.iterdir() if path.is_dir()]
        if len(state_paths) <= max_states and not object_protected:
            continue

        current_state_id: str | None = None
        current_path = object_path / "current.json"
        if current_path.exists():
            current_payload = DEFAULT_BACKEND.read_manifest(path=current_path)
            raw_current = current_payload.get("state_id")
            if isinstance(raw_current, str):
                current_state_id = raw_current

        ordered = sorted(
            state_paths,
            key=lambda path: _state_sort_key(path, manifest_name=manifest_name),
        )
        keep = set(ordered[-max_states:])
        for path in ordered:
            if path.name == current_state_id or path.name in object_protected:
                keep.add(path)
        for path in ordered:
            if path not in keep:
                shutil.rmtree(path, ignore_errors=True)
