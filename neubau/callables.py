from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RegisteredCallable:
    """Callable registered under a stable persistence id."""

    callable_id: str
    func: Callable[..., Any]


_CALLABLES: dict[str, RegisteredCallable] = {}
_FUNC_TO_ID: dict[int, str] = {}


def register_callable(callable_id: str, func: Callable[..., Any]) -> None:
    """Register a callable under a stable id for callable-backed nodes."""

    if not isinstance(callable_id, str) or not callable_id:
        raise ValueError(f"callable_id must be a non-empty string, got {callable_id!r}")
    if not callable(func):
        raise ValueError(f"func must be callable, got {type(func)!r}")

    existing = _CALLABLES.get(callable_id)
    if existing is not None and existing.func is not func:
        raise ValueError(
            f"callable_id {callable_id!r} is already registered for {existing.func!r}"
        )

    _CALLABLES[callable_id] = RegisteredCallable(callable_id=callable_id, func=func)
    _FUNC_TO_ID[id(func)] = callable_id


def resolve_callable(callable_id: str) -> Callable[..., Any]:
    """Resolve a registered callable id."""

    registered = _CALLABLES.get(callable_id)
    if registered is None:
        raise KeyError(f"Callable id {callable_id!r} is not registered")
    return registered.func


def callable_id_for(func: Callable[..., Any]) -> str | None:
    """Return the registered id for a callable, if present."""

    return _FUNC_TO_ID.get(id(func))
