from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import baukasten_core.persistence.backend as persistence_backend
from baukasten_core.persistence.backend import (
    DEFAULT_BACKEND,
    object_dir,
    read_current_state_id,
    state_dir,
    store_dir,
    validate_object_id,
    validate_state_id,
    write_current_pointer,
)


def test_atomic_current_pointer_failure_preserves_previous_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    object_path = tmp_path / "object"
    old_state_id = "0" * 64
    new_state_id = "1" * 64
    write_current_pointer(
        object_path,
        object_id="object",
        state_id=old_state_id,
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
            state_id=new_state_id,
            keep_n_previous_states=2,
        )

    assert read_current_state_id(object_path, object_id="object") == old_state_id
    assert not list(object_path.glob(".current.json.tmp-*"))


@pytest.mark.parametrize(
    "object_id",
    ["", ".hidden", "../escape", "nested/path", r"nested\path", "name:stream"],
)
def test_validate_object_id_rejects_unsafe_components(object_id: str) -> None:
    with pytest.raises(ValueError, match="object_id"):
        validate_object_id(object_id)


@pytest.mark.parametrize(
    "state_id",
    ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64, "../escape"],
)
def test_validate_state_id_requires_canonical_sha256(state_id: str) -> None:
    with pytest.raises(ValueError, match="state_id"):
        validate_state_id(state_id)


def test_path_builders_reject_symlink_escape(tmp_path: Path) -> None:
    store_path = store_dir(tmp_path, "nodes")
    store_path.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (store_path / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="escapes root"):
        object_dir(store_path, "escape")


def test_state_path_requires_canonical_hash(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="state_id"):
        state_dir(tmp_path / "object", "not-a-hash")


def test_read_state_dict_uses_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[bool] = []

    def fake_load(
        path: Path,
        *,
        map_location: torch.device | str | None,
        weights_only: bool,
    ) -> dict[str, torch.Tensor]:
        _ = path, map_location
        calls.append(weights_only)
        return {"weight": torch.ones(1)}

    monkeypatch.setattr(persistence_backend.torch, "load", fake_load)

    state = DEFAULT_BACKEND.read_state_dict(path=tmp_path / "weights.pt")

    assert calls == [True]
    assert torch.equal(state["weight"], torch.ones(1))


@pytest.mark.parametrize(
    "payload, message",
    [
        ([torch.ones(1)], "must be a dict"),
        ({1: torch.ones(1)}, "non-string key"),
        ({"weight": "not-a-tensor"}, "must be a Tensor"),
    ],
)
def test_read_state_dict_rejects_non_tensor_dicts(
    tmp_path: Path, payload: Any, message: str
) -> None:
    path = tmp_path / "weights.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match=message):
        DEFAULT_BACKEND.read_state_dict(path=path)
