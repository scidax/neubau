from __future__ import annotations

import hashlib
import io
import json
import sys
from typing import Any

import torch

from neubau.constants import (
    CHECKPOINT_PART_FORMAT,
    CHECKPOINT_STATE_PAYLOAD_FORMAT,
    NETWORK_PART_FORMAT_WITH_PLACEMENT,
    READABLE_NETWORK_PART_FORMATS,
    NETWORK_STATE_PAYLOAD_FORMAT,
    READABLE_NODE_PART_FORMATS,
    NODE_STATE_PAYLOAD_FORMAT,
    NODE_WEIGHTS_BACKEND_FORMAT,
    READABLE_NODE_WEIGHTS_BACKEND_FORMATS,
    SERIALIZED_DIGEST_WEIGHTS_FORMAT,
)
from neubau.history import NodeHistory
from neubau.persistence.backend import (
    STATE_WEIGHTS_FILE,
    content_state_id,
    stored_weights_path,
    validate_object_id,
    validate_state_id,
)
from neubau.persistence.requirements import check_node_requirements


StateRef = tuple[str, str]


def _element_bytes(tensor: torch.Tensor, *, byteorder: str = sys.byteorder) -> memoryview:
    """Return a tensor's elements as bytes: row-major, each element little-endian.

    A complex element is its real part, then its imaginary part. A tensor of
    another layout than strided is read as the dense tensor it stands for.
    """

    tensor = tensor.detach().resolve_conj().resolve_neg()
    if tensor.layout != torch.strided:
        tensor = tensor.to_dense()
    if tensor.is_complex():
        tensor = torch.view_as_real(tensor)
    flat = tensor.cpu().contiguous().reshape(-1)
    octets = flat.view(torch.uint8)
    if byteorder == "big" and flat.element_size() > 1:
        octets = octets.reshape(-1, flat.element_size()).flip(-1).reshape(-1)
    return memoryview(octets.numpy())


def state_dict_digest(state: dict[str, torch.Tensor]) -> str | None:
    """Return a digest of tensor state: of each tensor's name, dtype, shape, layout and elements.

    Per tensor, in the order of the names: the JSON list of name, dtype, shape
    and layout, then the elements as bytes in a fixed order (see
    ``_element_bytes``), each of the two preceded by its length. The digest is
    thus that of the values alone: the same on every platform and for every
    build of PyTorch, and a view, a copy and a tensor read from a file give
    the digest of the tensor they equal.
    """

    if not state:
        return None
    hasher = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        elements = _element_bytes(tensor)
        header = json.dumps([key, str(tensor.dtype), list(tensor.shape), str(tensor.layout)]).encode("ascii")
        # Each part is preceded by its length, so no two states give the same bytes
        hasher.update(len(header).to_bytes(8, "little"))
        hasher.update(header)
        hasher.update(elements.nbytes.to_bytes(8, "little"))
        hasher.update(elements)
    return hasher.hexdigest()


def serialized_state_dict_digest(state: dict[str, torch.Tensor]) -> str | None:
    """Return the digest that neubau up to 0.3.0 recorded: of each tensor as ``torch.save`` writes it.

    Kept to check files of the format ``torch.state_dict.v1``. What
    ``torch.save`` writes holds PyTorch's ``serialization_id``, and half of
    that is a hash from the C++ standard library PyTorch was built with. The
    digest of one tensor therefore differs between builds for Linux, macOS
    and Windows, and may differ between versions of PyTorch.
    """

    if not state:
        return None
    hasher = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu()
        hasher.update(key.encode("utf-8"))
        hasher.update(b"|")
        hasher.update(str(tensor.dtype).encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        hasher.update(str(tensor.layout).encode("utf-8"))
        buffer = io.BytesIO()
        torch.save(tensor, buffer)
        hasher.update(buffer.getvalue())
    return hasher.hexdigest()


def validate_state_dict_digest(
    state: dict[str, torch.Tensor],
    *,
    expected_digest: str,
    context: str,
    weight_format: str = NODE_WEIGHTS_BACKEND_FORMAT,
) -> None:
    """Require tensor state to match the digest persisted with it, as ``weight_format`` computes it."""

    validate_state_id(expected_digest)
    if weight_format == SERIALIZED_DIGEST_WEIGHTS_FORMAT:
        actual_digest = serialized_state_dict_digest(state)
        if actual_digest != expected_digest:
            raise ValueError(
                f"{context} weight digest mismatch: expected {expected_digest!r}, got {actual_digest!r}. "
                f"The file has the format {weight_format!r} of neubau 0.3.0 and earlier, whose digest covers "
                "how PyTorch serialises a tensor and so depends on the build of PyTorch: it is checked only "
                "by a build like the one that wrote it (the same operating system, and a version that "
                "serialises alike). Load the file there and save it again, which writes a digest of the "
                "tensors' contents; if it was written by this build, its weights have changed"
            )
        return
    actual_digest = state_dict_digest(state)
    if actual_digest != expected_digest:
        raise ValueError(f"{context} weight digest mismatch: expected {expected_digest!r}, " f"got {actual_digest!r}")


def _require_dict(value: Any, *, field: str, context: str) -> dict[str, Any]:
    """Require one manifest field to be a JSON object."""

    if not isinstance(value, dict):
        raise ValueError(f"{context} field {field!r} must be an object, " f"got {type(value).__name__}")
    return value


def _require_list(value: Any, *, field: str, context: str) -> list[Any]:
    """Require one manifest field to be a JSON array."""

    if not isinstance(value, list):
        raise ValueError(f"{context} field {field!r} must be an array, " f"got {type(value).__name__}")
    return value


def _require_str(value: Any, *, field: str, context: str) -> str:
    """Require one manifest field to be a string."""

    if not isinstance(value, str):
        raise ValueError(f"{context} field {field!r} must be a string, " f"got {type(value).__name__}")
    return value


def _validate_manifest_identity(
    manifest: dict[str, Any],
    *,
    expected_formats: tuple[str, ...],
    expected_object_id: str,
    expected_state_id: str,
    context: str,
) -> None:
    """Validate persisted format and path-bound embedded identities."""

    validate_object_id(expected_object_id)
    validate_state_id(expected_state_id)
    if manifest.get("format") not in expected_formats:
        readable = " or ".join(repr(name) for name in expected_formats)
        raise ValueError(
            f"{context} format mismatch: this neubau version reads {readable}, got "
            f"{manifest.get('format')!r}; a file written by a newer neubau version needs that version"
        )
    object_id = _require_str(manifest.get("object_id"), field="object_id", context=context)
    state_id = _require_str(manifest.get("state_id"), field="state_id", context=context)
    validate_object_id(object_id)
    validate_state_id(state_id)
    if object_id != expected_object_id:
        raise ValueError(f"{context} object_id mismatch: expected {expected_object_id!r}, " f"got {object_id!r}")
    if state_id != expected_state_id:
        raise ValueError(f"{context} state_id mismatch: expected {expected_state_id!r}, " f"got {state_id!r}")


def _validate_content_identity(payload: dict[str, Any], *, expected_state_id: str, context: str) -> None:
    """Require canonical manifest content to match its state identity."""

    actual_state_id = content_state_id(payload)
    if actual_state_id != expected_state_id:
        raise ValueError(
            f"{context} content hash mismatch: expected {expected_state_id!r}, " f"got {actual_state_id!r}"
        )


def validate_state_ref(value: Any, *, context: str) -> StateRef:
    """Validate and return one persisted object/state reference."""

    ref = _require_dict(value, field="reference", context=context)
    object_id = _require_str(ref.get("object_id"), field="object_id", context=context)
    state_id = _require_str(ref.get("state_id"), field="state_id", context=context)
    return validate_object_id(object_id), validate_state_id(state_id)


def node_weights_identity(manifest: dict[str, Any], *, context: str) -> tuple[str | None, str | None, str | None]:
    """Validate and return a node's canonical weight path, its digest and the format the digest is in.

    The path is that of the weights store, relative to the persistence root and decided by the
    digest (:func:`~neubau.persistence.backend.stored_weights_path`), or ``weights.pt`` in the
    state's own directory, where files up to 0.3.0 keep their weights. All three are None for a
    node without weights.
    """

    weights = _require_dict(manifest.get("weights"), field="weights", context=context)
    num_params = weights.get("num_params")
    if not isinstance(num_params, int) or isinstance(num_params, bool) or num_params < 0:
        raise ValueError(f"{context} field 'weights.num_params' must be a non-negative integer, " f"got {num_params!r}")
    path = weights.get("path")
    digest = weights.get("digest")
    weight_format = weights.get("format")
    if digest is None:
        if path is not None or weight_format is not None or num_params != 0:
            raise ValueError(f"{context} has inconsistent empty weight metadata")
        return None, None, None
    if not isinstance(digest, str):
        raise ValueError(f"{context} field 'weights.digest' must be a string or null")
    validate_state_id(digest)
    if weight_format not in READABLE_NODE_WEIGHTS_BACKEND_FORMATS:
        raise ValueError(
            f"{context} weight format mismatch: expected one of "
            f"{list(READABLE_NODE_WEIGHTS_BACKEND_FORMATS)}, got {weight_format!r}"
        )
    stored = stored_weights_path(digest)
    if path != STATE_WEIGHTS_FILE and not (path == stored and weight_format == NODE_WEIGHTS_BACKEND_FORMAT):
        raise ValueError(f"{context} weight path must be 'weights.pt' or {stored!r}, got {path!r}")
    return path, digest, weight_format


def validate_node_manifest(
    manifest: dict[str, Any], *, expected_object_id: str, expected_state_id: str
) -> tuple[list[StateRef], list[StateRef]]:
    """Validate node manifest identity and return node/network dependencies."""

    context = f"Node state {expected_object_id}:{expected_state_id}"
    _validate_manifest_identity(
        manifest,
        expected_formats=READABLE_NODE_PART_FORMATS,
        expected_object_id=expected_object_id,
        expected_state_id=expected_state_id,
        context=context,
    )
    check_node_requirements(manifest, context=context)
    node_class = _require_str(manifest.get("node_class"), field="node_class", context=context)
    name = _require_str(manifest.get("name"), field="name", context=context)
    node_type = manifest.get("node_type")
    if node_type is not None and not isinstance(node_type, str):
        raise ValueError(f"{context} field 'node_type' must be a string or null")
    schema_reuse = _require_str(manifest.get("schema_reuse"), field="schema_reuse", context=context)
    interfaces = _require_dict(manifest.get("interfaces"), field="interfaces", context=context)
    if not isinstance(interfaces.get("persisted"), bool):
        raise ValueError(f"{context} field 'interfaces.persisted' must be boolean")
    config = _require_dict(manifest.get("config"), field="config", context=context)
    callable_id = manifest.get("callable_id")
    if callable_id is not None and not isinstance(callable_id, str):
        raise ValueError(f"{context} field 'callable_id' must be a string or null")
    metadata = _require_dict(manifest.get("metadata"), field="metadata", context=context)
    _, weights_digest, _ = node_weights_identity(manifest, context=context)
    # The history is no part of the state ID, but must be well formed
    NodeHistory.from_manifest(manifest.get("history"), context=context)
    state_payload = {
        "format": NODE_STATE_PAYLOAD_FORMAT,
        "node_class": node_class,
        "name": name,
        "type": node_type,
        "schema_reuse": schema_reuse,
        "interfaces": interfaces if interfaces["persisted"] else None,
        "config": config,
        "callable_id": callable_id,
        "metadata": metadata,
        "weights_digest": weights_digest,
    }
    _validate_content_identity(state_payload, expected_state_id=expected_state_id, context=context)

    node_refs: list[StateRef] = []
    raw_child_refs = config.get("child_node_refs", [])
    for index, raw_ref in enumerate(_require_list(raw_child_refs, field="config.child_node_refs", context=context)):
        node_refs.append(validate_state_ref(raw_ref, context=f"{context} child ref {index}"))

    network_refs: list[StateRef] = []
    internal_object_id = config.get("internal_network_object_id")
    internal_state_id = config.get("internal_network_state_id")
    if internal_object_id is not None or internal_state_id is not None:
        network_refs.append(
            validate_state_ref(
                {
                    "object_id": internal_object_id,
                    "state_id": internal_state_id,
                },
                context=f"{context} internal network ref",
            )
        )
    return node_refs, network_refs


def validate_network_manifest(
    manifest: dict[str, Any], *, expected_object_id: str, expected_state_id: str
) -> list[StateRef]:
    """Validate network manifest identity and return node dependencies."""

    context = f"Network state {expected_object_id}:{expected_state_id}"
    _validate_manifest_identity(
        manifest,
        expected_formats=READABLE_NETWORK_PART_FORMATS,
        expected_object_id=expected_object_id,
        expected_state_id=expected_state_id,
        context=context,
    )
    name = _require_str(manifest.get("name"), field="name", context=context)
    nodes = _require_dict(manifest.get("nodes"), field="nodes", context=context)
    edges = _require_list(manifest.get("edges"), field="edges", context=context)
    metadata = _require_dict(manifest.get("metadata"), field="metadata", context=context)
    refs: list[StateRef] = []
    for node_key, raw_ref in nodes.items():
        refs.append(validate_state_ref(raw_ref, context=f"{context} node ref {node_key!r}"))
    for index, raw_edge in enumerate(edges):
        edge = _require_dict(raw_edge, field=f"edges[{index}]", context=context)
        _require_str(edge.get("source"), field="source", context=context)
        _require_str(edge.get("target"), field="target", context=context)
        for field in ("output_index", "input_index"):
            value = edge.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{context} edge field {field!r} must be a non-negative integer, " f"got {value!r}")
    from neubau.run_settings import validate_run_settings

    payload: dict[str, Any] = {
        "format": NETWORK_STATE_PAYLOAD_FORMAT,
        "name": name,
        "nodes": nodes,
        "edges": edges,
        "metadata": metadata,
    }
    if "run_settings" in manifest:
        run_settings = _require_dict(manifest.get("run_settings"), field="run_settings", context=context)
        validate_run_settings(run_settings, context=context)
        payload["run_settings"] = run_settings
    if "node_run_settings" in manifest:
        node_run_settings = _require_dict(manifest.get("node_run_settings"), field="node_run_settings", context=context)
        for object_id, values in node_run_settings.items():
            validate_object_id(object_id)
            validate_run_settings(values, context=f"{context} node {object_id!r}")
        payload["node_run_settings"] = node_run_settings
    with_placement = manifest.get("format") == NETWORK_PART_FORMAT_WITH_PLACEMENT
    if with_placement or "expert_placement" in manifest:
        if not with_placement:
            raise ValueError(
                f"{context} has an 'expert_placement', which format {manifest.get('format')!r} does not take"
            )
        payload["expert_placement"] = _validate_expert_placement(manifest.get("expert_placement"), context=context)
    _validate_content_identity(payload, expected_state_id=expected_state_id, context=context)
    return refs


def _validate_expert_placement(placement: Any, *, context: str) -> dict[str, Any]:
    """Return a network's saved expert placement if it maps mixture object IDs to the devices of their experts.

    Each list names a device, or null for an expert with its router, per expert, and at least one device.
    """

    if not isinstance(placement, dict) or not placement:
        raise ValueError(
            f"{context} field 'expert_placement' must map mixtures to the devices of their experts, got {placement!r}"
        )
    for object_id, devices in placement.items():
        validate_object_id(object_id)
        if (
            not isinstance(devices, list)
            or not all(device is None or isinstance(device, str) for device in devices)
            or all(device is None for device in devices)
        ):
            raise ValueError(
                f"{context} expert placement of {object_id!r} must list a device name or null per expert, "
                f"with at least one device, got {devices!r}"
            )
        for device in devices:
            try:
                _ = device is None or torch.device(device)
            except RuntimeError as error:
                raise ValueError(f"{context} expert placement of {object_id!r}: {device!r} is not a device") from error
    return placement


def validate_checkpoint_manifest(
    manifest: dict[str, Any], *, expected_object_id: str, expected_state_id: str
) -> list[StateRef]:
    """Validate checkpoint manifest identity and return network dependencies."""

    context = f"Checkpoint state {expected_object_id}:{expected_state_id}"
    _validate_manifest_identity(
        manifest,
        expected_formats=(CHECKPOINT_PART_FORMAT,),
        expected_object_id=expected_object_id,
        expected_state_id=expected_state_id,
        context=context,
    )
    name = _require_str(manifest.get("name"), field="name", context=context)
    phase = _require_str(manifest.get("phase"), field="phase", context=context)
    if phase not in ("final", "in_progress"):
        raise ValueError(f"{context} has invalid phase: {phase!r}")
    networks = _require_list(manifest.get("networks"), field="networks", context=context)
    if not networks:
        raise ValueError(f"{context} must include at least one network")
    metadata = _require_dict(manifest.get("metadata"), field="metadata", context=context)
    refs: list[StateRef] = []
    slots: set[str] = set()
    for index, raw_ref in enumerate(networks):
        ref_context = f"{context} network ref {index}"
        ref = _require_dict(raw_ref, field="reference", context=ref_context)
        slot = _require_str(ref.get("slot"), field="slot", context=ref_context)
        _require_str(ref.get("name"), field="name", context=ref_context)
        if slot in slots:
            raise ValueError(f"{context} contains duplicate network slot {slot!r}")
        slots.add(slot)
        refs.append(validate_state_ref(ref, context=ref_context))
    _validate_content_identity(
        {
            "format": CHECKPOINT_STATE_PAYLOAD_FORMAT,
            "name": name,
            "phase": phase,
            "networks": networks,
            "metadata": metadata,
        },
        expected_state_id=expected_state_id,
        context=context,
    )
    return refs
