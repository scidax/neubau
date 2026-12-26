"""What a saved node requires of the NEUBAU version that loads it.

NEUBAU 0.2.0 rebuilds a node from the configuration keys it knows and passes over the others, so a
layer saved with rotary positions or a ``norm_eps`` of its own loaded there as a layer without
them, which computes something else. The options added since are saved only when they are set,
so a node's configuration says what the node needs, and :func:`node_requirements` names it. A node
that requires something is saved in the format ``neubau.node.v3``, with a ``requires`` list:
NEUBAU 0.2.0 refuses that format, and this version and later ones refuse a file that requires
something they do not know (:func:`check_node_requirements`). A node that requires nothing is
saved as ``neubau.node.v2``, as before, and 0.2.0 loads it.

A version that adds an option, or a value of one, that older versions would load as something
else adds its requirement here, so that they refuse the nodes that use it. A node class that an
older version lacks needs no requirement: loading it there fails on the class.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from neubau.constants import NODE_PART_FORMAT_WITH_REQUIREMENTS

#: The options of the layers of open models (see ``EncoderLayer``), each saved only when it is
#: set; ``rotary_base`` comes with ``rotary``. Experts (``FFNExpertNode``) save ``gated_ffn``
#: and ``ffn_bias`` in the same way.
LAYER_OPTIONS: tuple[str, ...] = (
    "num_kv_heads",
    "head_dim",
    "qk_norm",
    "rotary",
    "rotary_scaling",
    "attention_bias",
    "attention_out_bias",
    "norm",
    "norm_eps",
    "gated_ffn",
    "ffn_bias",
    "sliding_window",
    "rotary_dim",
)
# Values that NEUBAU 0.2.0 did not have
_NEW_ACTIVATIONS = ("silu",)
_NEW_POSITIONAL_ENCODINGS = ("none",)

#: Everything a node file may require that this version can load.
KNOWN_REQUIREMENTS: frozenset[str] = frozenset(
    {f"layer_option:{key}" for key in LAYER_OPTIONS}
    | {f"activation:{name}" for name in _NEW_ACTIVATIONS}
    | {f"positional_encoding:{name}" for name in _NEW_POSITIONAL_ENCODINGS}
    | {"quantization", "shared_layer"}
)


def node_requirements(config: Mapping[str, Any]) -> list[str]:
    """Return, sorted, what a node saved with ``config`` requires beyond what NEUBAU 0.2.0 loads."""

    requirements = {f"layer_option:{key}" for key in LAYER_OPTIONS if key in config}
    activation = config.get("activation")
    if activation in _NEW_ACTIVATIONS:
        requirements.add(f"activation:{activation}")
    encoding = config.get("encoding")
    if encoding in _NEW_POSITIONAL_ENCODINGS:
        requirements.add(f"positional_encoding:{encoding}")
    if "quantization" in config:
        requirements.add("quantization")
    # A layer that computes with another layer's attention and norms, its last child node
    if config.get("shares_layer"):
        requirements.add("shared_layer")
    return sorted(requirements)


def check_node_requirements(manifest: Mapping[str, Any], *, context: str) -> None:
    """Refuse a node manifest that requires something this version does not know.

    Only ``neubau.node.v3`` manifests carry a ``requires`` list, and it must name at least one
    requirement; older formats must not carry one.
    """

    file_format = manifest.get("format")
    requires = manifest.get("requires")
    if file_format != NODE_PART_FORMAT_WITH_REQUIREMENTS:
        if requires is not None:
            raise ValueError(f"{context} has a 'requires' list, which format {file_format!r} does not take")
        return
    if (
        not isinstance(requires, list)
        or not requires
        or not all(isinstance(requirement, str) for requirement in requires)
    ):
        raise ValueError(f"{context} field 'requires' must be a non-empty list of strings, got {requires!r}")
    unknown = sorted(set(requires) - KNOWN_REQUIREMENTS)
    if unknown:
        named = ", ".join(repr(requirement) for requirement in unknown)
        raise ValueError(
            f"{context} requires {named}, which this NEUBAU version does not know; a file written by a "
            "newer NEUBAU version needs that version"
        )
