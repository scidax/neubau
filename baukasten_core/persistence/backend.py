from __future__ import annotations

import json
from pathlib import Path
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
