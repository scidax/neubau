"""Run settings: options that choose how a network runs its nodes, not what they compute.

A run setting leaves a node's weights and outputs unchanged (up to floating-point
rounding), so it is no part of the node's state ID. A network records the run settings
it sets on its nodes and saves them in its own manifest; see
:meth:`neubau.network.Network.set_run_settings`. A node type lists the run settings it
takes, with their defaults, in its ``RUN_SETTINGS`` class attribute.
"""

from __future__ import annotations

from typing import Any

from neubau.node_types.moe import validate_dispatch
from neubau.node_types.transformer_blocks import PADDING_SIDES, RIGHT_PADDING_CHECKS
from neubau.utils import validate_flag

RUN_SETTING_NAMES: tuple[str, ...] = ("activation_checkpointing", "padding_side", "right_padding_check", "dispatch")


def validate_run_setting(name: str, value: Any) -> Any:
    """Return ``value`` if it is a valid value of the run setting ``name``."""

    if name == "activation_checkpointing":
        return validate_flag(name, value)
    if name == "padding_side":
        if value not in PADDING_SIDES:
            raise ValueError(f"padding_side must be 'any' or 'right', got {value!r}")
        return value
    if name == "right_padding_check":
        if value not in RIGHT_PADDING_CHECKS:
            raise ValueError(f"right_padding_check must be one of {list(RIGHT_PADDING_CHECKS)}, got {value!r}")
        return value
    if name == "dispatch":
        return validate_dispatch(value)
    raise ValueError(f"Unknown run setting {name!r}; the run settings are {list(RUN_SETTING_NAMES)}")


def validate_run_settings(settings: Any, *, context: str) -> dict[str, Any]:
    """Return a mapping of run-setting names to values, validated and sorted by name."""

    if not isinstance(settings, dict):
        raise ValueError(f"{context}: run settings must be a mapping, got {type(settings).__name__}")
    validated: dict[str, Any] = {}
    for name in sorted(settings):
        try:
            validated[str(name)] = validate_run_setting(str(name), settings[name])
        except ValueError as error:
            raise ValueError(f"{context}: {error}") from None
    return validated


__all__ = ["RUN_SETTING_NAMES", "validate_run_setting", "validate_run_settings"]
