from __future__ import annotations

from pathlib import Path

import pytest

import baukasten_core.persistence.backend as persistence_backend
from baukasten_core.persistence.backend import (
    DEFAULT_BACKEND,
    publish_state_directory,
    read_current_state_id,
    temporary_state_directory,
    write_current_pointer,
)


def test_atomic_current_pointer_failure_preserves_previous_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    object_path = tmp_path / "object"
    write_current_pointer(
        object_path,
        object_id="object",
        state_id="old",
        keep_n_previous_states=2,
    )

    def fail_replace(source: Path, destination: Path) -> None:
        _ = source, destination
        raise OSError("injected pointer publish failure")

    monkeypatch.setattr(persistence_backend.os, "replace", fail_replace)

    with pytest.raises(OSError, match="injected pointer publish failure"):
        write_current_pointer(
            object_path,
            object_id="object",
            state_id="new",
            keep_n_previous_states=2,
        )

    assert read_current_state_id(object_path, object_id="object") == "old"
    assert not list(object_path.glob(".current.json.tmp-*"))


def test_publish_replaces_incomplete_state_only_after_staging(tmp_path: Path) -> None:
    final_path = tmp_path / "states" / "state-id"
    final_path.mkdir(parents=True)
    (final_path / "legacy-partial").write_text("partial", encoding="utf-8")

    with temporary_state_directory(final_path) as staged_path:
        DEFAULT_BACKEND.write_manifest(
            path=staged_path / "state.json", payload={"complete": True}
        )
        publish_state_directory(staged_path, final_path)

    assert DEFAULT_BACKEND.read_manifest(path=final_path / "state.json") == {
        "complete": True
    }
    assert not (final_path / "legacy-partial").exists()
    assert not [
        path
        for path in final_path.parent.iterdir()
        if ".tmp-" in path.name or ".incomplete-" in path.name
    ]


def test_publish_does_not_replace_existing_complete_state(tmp_path: Path) -> None:
    final_path = tmp_path / "states" / "state-id"
    final_path.mkdir(parents=True)
    DEFAULT_BACKEND.write_manifest(
        path=final_path / "state.json", payload={"version": "original"}
    )

    with temporary_state_directory(final_path) as staged_path:
        DEFAULT_BACKEND.write_manifest(
            path=staged_path / "state.json", payload={"version": "replacement"}
        )
        publish_state_directory(
            staged_path,
            final_path,
            existing_state_complete=lambda: True,
        )

    assert DEFAULT_BACKEND.read_manifest(path=final_path / "state.json") == {
        "version": "original"
    }
