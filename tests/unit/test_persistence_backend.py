from __future__ import annotations

from pathlib import Path

import pytest

import baukasten_core.persistence.backend as persistence_backend
from baukasten_core.persistence.backend import (
    read_current_state_id,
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
