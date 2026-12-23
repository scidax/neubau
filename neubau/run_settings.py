"""Run settings: options that choose how a network runs its nodes, not what they compute.

A run setting leaves a node's weights and outputs unchanged (up to floating-point
rounding), so it is no part of the node's state ID. A network records the run settings
it sets on its nodes and saves them in its own manifest; see
:meth:`neubau.network.Network.set_run_settings`. A node type lists the run settings it
takes, with their defaults, in its ``RUN_SETTINGS`` class attribute.

``kv_cache`` holds a :class:`~neubau.generation.KVCache`, which belongs to one session, so a
network never saves it (``UNSAVED_RUN_SETTINGS``). With it a network computes only the new
positions of each call, which equal those of the whole sequence up to rounding; a sparse
mixture applies no capacity limit then (see :class:`~neubau.node_types.moe.SparseTopKMoELayerNode`).
"""

from __future__ import annotations

from typing import Any

from neubau.node_types.base_node import validate_kv_cache
from neubau.node_types.moe import validate_dispatch
from neubau.node_types.transformer_blocks import validate_padding_side, validate_right_padding_check
from neubau.sequence_attention import validate_attention_kernel
from neubau.utils import validate_flag

RUN_SETTING_NAMES: tuple[str, ...] = (
    "activation_checkpointing",
    "padding_side",
    "right_padding_check",
    "dispatch",
    "attention_kernel",
    "kv_cache",
)
# Run settings that hold objects of one session, which a network never saves
UNSAVED_RUN_SETTINGS: tuple[str, ...] = ("kv_cache",)


def validate_run_setting(name: str, value: Any) -> Any:
    """Return ``value`` if it is a valid value of the run setting ``name``."""

    if name == "activation_checkpointing":
        return validate_flag(name, value)
    if name == "padding_side":
        return validate_padding_side(value)
    if name == "right_padding_check":
        return validate_right_padding_check(value)
    if name == "dispatch":
        return validate_dispatch(value)
    if name == "attention_kernel":
        return validate_attention_kernel(value)
    if name == "kv_cache":
        return validate_kv_cache(value)
    raise ValueError(f"Unknown run setting {name!r}; the run settings are {list(RUN_SETTING_NAMES)}")


def validate_run_settings(settings: Any, *, context: str) -> dict[str, Any]:
    """Return a mapping of saved run-setting names to values, validated and sorted by name.

    A setting in ``UNSAVED_RUN_SETTINGS`` raises ``ValueError``, since no network saves it.
    """

    if not isinstance(settings, dict):
        raise ValueError(f"{context}: run settings must be a mapping, got {type(settings).__name__}")
    validated: dict[str, Any] = {}
    for name in sorted(settings):
        if name in UNSAVED_RUN_SETTINGS:
            raise ValueError(f"{context}: the run setting {name!r} is never saved")
        try:
            validated[str(name)] = validate_run_setting(str(name), settings[name])
        except ValueError as error:
            raise ValueError(f"{context}: {error}") from None
    return validated


__all__ = ["RUN_SETTING_NAMES", "UNSAVED_RUN_SETTINGS", "validate_run_setting", "validate_run_settings"]
