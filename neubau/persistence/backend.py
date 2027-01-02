from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, BinaryIO, Iterator

import torch


_OBJECT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_STATE_ID_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class PersistenceBackend:
    """Small JSON + torch-state persistence backend."""

    def write_manifest(self, *, path: Path, payload: dict[str, Any]) -> None:
        """Write and flush one JSON manifest."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as manifest_file:
            manifest_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            manifest_file.flush()
            os.fsync(manifest_file.fileno())

    def write_atomic_manifest(self, *, path: Path, payload: dict[str, Any]) -> None:
        """Atomically replace one flushed JSON manifest."""

        parent_existed = path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        published = False
        try:
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
            temporary_path = Path(temporary_name)
            with os.fdopen(descriptor, "w", encoding="utf-8") as manifest_file:
                manifest_file.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
                manifest_file.flush()
                os.fsync(manifest_file.fileno())
            os.replace(temporary_path, path)
            published = True
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if not published and not parent_existed:
                try:
                    path.parent.rmdir()
                except OSError:
                    pass

    def read_manifest(self, *, path: Path) -> dict[str, Any]:
        """Read one JSON manifest."""

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Manifest at {path} must contain a JSON object, " f"got {type(payload).__name__}")
        return payload

    def write_state_dict(self, *, path: Path, state_dict: dict[str, Any]) -> None:
        """Write and flush a tensor state dict."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as state_file:
            torch.save(state_dict, state_file)
            state_file.flush()
            os.fsync(state_file.fileno())

    def write_atomic_state_dict(self, *, path: Path, state_dict: dict[str, Any]) -> None:
        """Atomically replace one flushed tensor state dict."""

        parent_existed = path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        published = False
        try:
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
            temporary_path = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as state_file:
                torch.save(state_dict, state_file)
                state_file.flush()
                os.fsync(state_file.fileno())
            os.replace(temporary_path, path)
            published = True
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if not published and not parent_existed:
                try:
                    path.parent.rmdir()
                except OSError:
                    pass

    def read_state_dict(
        self,
        *,
        path: Path,
        map_location: torch.device | str | None = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Read a tensor state dict."""

        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"State dict at {path} must be a dict, got {type(payload).__name__}")
        for key, value in payload.items():
            if not isinstance(key, str):
                raise ValueError(f"State dict at {path} has non-string key: {key!r}")
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"State dict entry {key!r} at {path} must be a Tensor, " f"got {type(value).__name__}")
        return payload


DEFAULT_BACKEND = PersistenceBackend()


def _lock_file(lock_file: Any) -> None:
    """Acquire an exclusive cross-process file lock."""

    if os.name == "nt":
        msvcrt = importlib.import_module("msvcrt")
        lock_file.seek(0)
        while True:
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.05)
    fcntl = importlib.import_module("fcntl")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)


def _unlock_file(lock_file: Any) -> None:
    """Release a file lock acquired by `_lock_file`."""

    lock_file.seek(0)
    if os.name == "nt":
        msvcrt = importlib.import_module("msvcrt")
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        return
    fcntl = importlib.import_module("fcntl")
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def persistence_transaction(parts_dir: Path, *, read_only: bool = False) -> Iterator[None]:
    """Serialise persistence saves and loads against pruning."""

    if not read_only:
        parts_dir.mkdir(parents=True, exist_ok=True)
    lock_path = resolve_contained_path(parts_dir, ".persistence.lock")
    lock_file: BinaryIO
    if read_only:
        try:
            lock_file = lock_path.open("a+b")
        except (FileNotFoundError, PermissionError):
            try:
                lock_file = lock_path.open("rb")
            except (FileNotFoundError, PermissionError):
                # No writable lock and no readable existing lock means this
                # storage cannot participate in a cooperating write transaction.
                yield
                return
    else:
        lock_file = lock_path.open("a+b")
    with lock_file:
        if lock_path.stat().st_size == 0:
            if read_only:
                yield
                return
            lock_file.write(b"\0")
            lock_file.flush()
        _lock_file(lock_file)
        try:
            yield
        finally:
            _unlock_file(lock_file)


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialise JSON in a canonical hash-stable form."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def content_state_id(payload: Any) -> str:
    """Return the canonical JSON content hash used for persisted state IDs."""

    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def validate_object_id(object_id: str) -> str:
    """Validate an object ID as one safe portable path component."""

    if not isinstance(object_id, str) or _OBJECT_ID_PATTERN.fullmatch(object_id) is None:
        raise ValueError("object_id must match [A-Za-z0-9][A-Za-z0-9._-]*, " f"got {object_id!r}")
    return object_id


def validate_state_id(state_id: str) -> str:
    """Validate a canonical lowercase SHA-256 state ID."""

    if not isinstance(state_id, str) or _STATE_ID_PATTERN.fullmatch(state_id) is None:
        raise ValueError(f"state_id must be 64 lowercase hexadecimal characters, got {state_id!r}")
    return state_id


def resolve_contained_path(root: Path, *components: str) -> Path:
    """Resolve a path and require it to remain below its resolved root."""

    resolved_root = root.resolve(strict=False)
    resolved_path = resolved_root.joinpath(*components).resolve(strict=False)
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"Resolved persistence path {resolved_path} escapes root {resolved_root}")
    return resolved_path


def store_dir(parts_dir: str | os.PathLike[str], store_name: str) -> Path:
    """Return a named persistence store directory."""

    if _OBJECT_ID_PATTERN.fullmatch(store_name) is None:
        raise ValueError(f"Invalid persistence store name: {store_name!r}")
    return resolve_contained_path(Path(parts_dir), f".{store_name}")


WEIGHTS_STORE = "weights"
STATE_WEIGHTS_FILE = "weights.pt"


def stored_weights_path(digest: str) -> str:
    """Return the path of the weights with ``digest`` as a manifest records it, relative to the persistence root."""

    return f".{WEIGHTS_STORE}/{validate_state_id(digest)}.pt"


def weights_file(parts_dir: str | os.PathLike[str], digest: str) -> Path:
    """Return the file that holds the weights with ``digest``, whichever node states refer to them."""

    return resolve_contained_path(store_dir(parts_dir, WEIGHTS_STORE), f"{validate_state_id(digest)}.pt")


def object_dir(store_path: Path, object_id: str) -> Path:
    """Return an object directory within a persistence store."""

    return resolve_contained_path(store_path, validate_object_id(object_id))


def state_dir(object_path: Path, state_id: str) -> Path:
    """Return a content-addressed state directory for an object."""

    return resolve_contained_path(
        object_path,
        "states",
        validate_state_id(state_id),
    )


def validate_keep_n_previous_states(keep_n_previous_states: int) -> int:
    """Validate and normalise an object-local history retention count."""

    value = int(keep_n_previous_states)
    if value < 0:
        raise ValueError(f"keep_n_previous_states must be >= 0, got {keep_n_previous_states}")
    return value


def write_current_pointer(
    object_path: Path,
    *,
    object_id: str,
    state_id: str,
    keep_n_previous_states: int,
) -> None:
    """Write an object's current-state pointer."""

    validate_object_id(object_id)
    validate_state_id(state_id)
    retention = validate_keep_n_previous_states(keep_n_previous_states)
    DEFAULT_BACKEND.write_atomic_manifest(
        path=resolve_contained_path(object_path, "current.json"),
        payload={
            "object_id": object_id,
            "state_id": state_id,
            "keep_n_previous_states": retention,
        },
    )


def read_current_pointer(object_path: Path, *, object_id: str) -> tuple[str, int | None]:
    """Read current state and optional object-local retention policy."""

    validate_object_id(object_id)
    payload = DEFAULT_BACKEND.read_manifest(path=resolve_contained_path(object_path, "current.json"))
    if payload.get("object_id") != object_id:
        raise ValueError(f"Current pointer object_id mismatch for {object_id!r}")
    state_id = payload.get("state_id")
    if not isinstance(state_id, str):
        raise ValueError(f"Current pointer for {object_id!r} is missing state_id")
    validate_state_id(state_id)
    raw_retention = payload.get("keep_n_previous_states")
    if raw_retention is None:
        return state_id, None
    if not isinstance(raw_retention, int) or isinstance(raw_retention, bool):
        raise ValueError(f"Current pointer for {object_id!r} has invalid keep_n_previous_states: " f"{raw_retention!r}")
    return state_id, validate_keep_n_previous_states(raw_retention)


def read_current_state_id(object_path: Path, *, object_id: str) -> str:
    """Read and validate an object's current-state pointer."""

    state_id, _ = read_current_pointer(object_path, object_id=object_id)
    return state_id


def _state_sort_key(state_path: Path, *, manifest_name: str) -> tuple[str, str]:
    """Return a newest-last sort key for a persisted state directory."""

    written_at = ""
    manifest_path = resolve_contained_path(state_path, manifest_name)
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
    validate_object_id(object_path.name)
    state_paths: list[Path] = []
    for path in states_path.iterdir():
        if path.is_dir() and not path.name.startswith("."):
            validate_state_id(path.name)
            state_paths.append(path)
    all_state_ids = {path.name for path in state_paths}
    current_path = resolve_contained_path(object_path, "current.json")
    if not current_path.exists():
        return all_state_ids
    current_state_id, keep_n_previous_states = read_current_pointer(object_path, object_id=object_path.name)
    if keep_n_previous_states is None:
        return all_state_ids
    ordered = sorted(
        state_paths,
        key=lambda path: _state_sort_key(path, manifest_name=manifest_name),
    )

    retained = {path.name for path in ordered[-(keep_n_previous_states + 1) :]}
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
        state_paths = [path for path in states_path.iterdir() if path.is_dir() and not path.name.startswith(".")]
        if len(state_paths) <= max_states and not object_protected:
            continue

        current_state_id: str | None = None
        current_path = resolve_contained_path(object_path, "current.json")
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
