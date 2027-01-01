from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal
import contextlib
import contextvars
import copy
import hashlib
import os
import secrets
import threading
import uuid
import weakref

import torch

from neubau.history import NodeHistory, StateRef, _HistoryState, record_training
from neubau.utils import _is_traced, clone_node_mapping, ensure_int_list, validate_flag, walk_child_nodes

if TYPE_CHECKING:
    from neubau.node_types.layer_modules import SplitProjectionAttention

Schema = list[int]
Schemas = list[Schema]


def validate_batch_sequence_hidden(x: torch.Tensor, *, name: str, d_model: int | None = None) -> tuple[int, int, int]:
    """Validate `(B, S, D)` tensors and optionally enforce `D == d_model`."""

    if not isinstance(x, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(x)!r}")
    if x.ndim != 3:
        raise ValueError(f"{name} must have shape (batch, seq_len, d_model), got shape {tuple(x.shape)}")

    # The sizes as they are, not as Python integers, which would fix them in a torch.export program
    batch_size, seq_len, hidden_size = x.shape
    if d_model is not None and hidden_size != d_model:
        raise ValueError(f"{name} last dim must be d_model={int(d_model)}, got {int(hidden_size)}")

    return batch_size, seq_len, hidden_size


def validate_batch_sequence_mask(
    mask: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    seq_len: int,
) -> None:
    """Validate `(B, S)` boolean masks where True indicates padding."""

    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(mask)!r}")
    if mask.ndim != 2:
        raise ValueError(f"{name} must have shape (batch, seq_len), got {tuple(mask.shape)}")
    if mask.dtype != torch.bool:
        raise ValueError(f"{name} must be dtype=bool, got {mask.dtype}")
    # Sizes compared as they are, not as Python integers, which would fix them in a torch.export program
    if mask.shape[0] != batch_size or mask.shape[1] != seq_len:
        raise ValueError(f"{name} must have shape ({batch_size}, {seq_len}), got {tuple(mask.shape)}")


def validate_documents(documents: torch.Tensor, *, batch_size: int, seq_len: int, name: str = "documents") -> None:
    """Validate a ``(B, S)`` integer index of the tokens: the document or, as ``name`` says, the continuation of each."""

    if not isinstance(documents, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(documents)!r}")
    if documents.dtype == torch.bool or documents.is_floating_point() or documents.is_complex():
        raise ValueError(f"{name} must have an integer dtype, got {documents.dtype}")
    if documents.ndim != 2 or documents.shape[0] != batch_size or documents.shape[1] != seq_len:
        raise ValueError(f"{name} must have shape ({batch_size}, {seq_len}), got {tuple(documents.shape)}")


def validate_documents_schema(
    node: Node, documents_schema: Schema, seq_len: int | None, name: str = "documents"
) -> None:
    """Validate the schema of ``node``'s port for the index ``name``: ``[seq_len]``, a wildcard matching any length."""

    matches = len(documents_schema) == 1 and (
        seq_len is None or -1 in (seq_len, documents_schema[0]) or documents_schema == [seq_len]
    )
    if not matches:
        raise ValueError(
            f"{type(node).__name__} {node.name!r} expected {name} schema [{seq_len}], got {documents_schema}"
        )


# Bounded caches of masks whose content check already passed, keyed by
# (id(mask), mask._version, ...) so a mask reused across an N-layer stack is
# content-validated once, avoiding a GPU->CPU sync per layer per step. A
# mutated mask misses the cache and is re-validated. Each entry keeps a weak
# reference to its mask, so a new mask that reuses a freed mask's id misses
# too. Bounded to prevent unbounded growth under changing masks.


# The run settings of a forward pass: the network-wide values, and the key under which the nodes
# of the network keep the values it sets for them alone (see `_record_run_settings`)
_PassRunSettings = tuple[dict[str, Any], str]


class _RunState(threading.local):
    """The forward pass that the outermost network runs in this thread, if any.

    ``network`` is that network, or None outside a forward pass, so that nodes shared by several
    networks can keep per-network records such as the right-padding check's, keyed by the
    network's ``_run_key``. ``settings`` holds the run settings of the forward pass, which the
    properties made with ``run_setting`` read, or None outside a forward pass.
    ``counts_statistics`` is False while the nodes count no statistics (see
    ``counting_no_statistics``), and ``capacity_limits`` while mixtures of experts apply no
    capacity limit (see ``applying_no_capacity_limits``).

    The state belongs to the thread, so networks that share nodes run with their own settings in
    several threads at once. It is a ``threading.local`` rather than a context variable because
    ``torch.compile`` traces reads and writes of its attributes, in one graph: it specialises the
    graph on the values read, guards on them with the state of the calling thread and compiles
    again when they change. The settings hold values and a string key, and the nodes are reached
    from the network rather than from the settings, so the guards compare values rather than
    objects, and networks of the same structure and settings share their compiled graphs.
    """

    def __init__(self) -> None:
        # Set on the first use in each thread; torch.compile needs the attributes on the instance
        self.network: Any = None
        self.settings: _PassRunSettings | None = None
        # False while generate runs the network, whose calls count no statistics
        self.counts_statistics = True
        # False while generate runs the network without a cache, whose mixtures apply no capacity limit
        self.capacity_limits = True


@contextlib.contextmanager
def counting_no_statistics() -> Iterator[None]:
    """Have the nodes count no statistics in this thread inside the block, as in generation."""

    state = _RUN_STATE
    before = state.counts_statistics
    state.counts_statistics = False
    try:
        yield
    finally:
        state.counts_statistics = before


@contextlib.contextmanager
def applying_no_capacity_limits() -> Iterator[None]:
    """Have the mixtures of experts apply no capacity limit in this thread inside the block, as under a cache.

    Generation without a cache runs its calls in such a block. It changes no node, so other threads,
    and the networks that share the mixtures there, keep their limits.
    """

    state = _RUN_STATE
    before = state.capacity_limits
    state.capacity_limits = False
    try:
        yield
    finally:
        state.capacity_limits = before


def _record_run_settings(signature: Any, members: list[tuple[Any, dict[str, Any]]]) -> str:
    """Keep each node's values in ``members`` under a key, and return the key.

    ``members`` lists the nodes of a network that take run settings, each with the values the
    network sets for it alone. Each node keeps them in ``_network_run_records`` under the key,
    which marks it as a node of the network in forward passes with that key. The key comes from
    ``signature``, which describes the network's structure, and from the values, so networks of
    the same structure and settings get the same key, and their compiled graphs, which guard on
    the key, fit all of them. Where a node already keeps other values under that key, for
    another network that shares it in another place, the network gets a key of its own.
    """

    def token(value: Any) -> str:
        """Return ``value`` as it enters the key: its repr for plain values, else its type and object ID."""

        if value is None or isinstance(value, (bool, int, float, str)):
            return repr(value)
        return f"{type(value).__qualname__}@{id(value):x}"

    description = repr(
        (
            signature,
            [
                (type(node).__module__, type(node).__qualname__, sorted((name, token(v)) for name, v in values.items()))
                for node, values in members
            ],
        )
    )
    key = hashlib.blake2b(description.encode(), digest_size=16).hexdigest()
    if any(node._network_run_records.get(key, values) != values for node, values in members):
        key = f"{key}.{uuid.uuid4().hex}"
    for node, values in members:
        node.__dict__.setdefault("_network_run_records", {}).setdefault(key, values)
    return key


_RUN_STATE = _RunState()

# The run-settings plan of the network whose values every node holds outside forward passes, as
# ``Network.apply_run_settings`` set them last, or None when that is unknown; a network that runs
# again in eager mode then leaves the values as they are
_HELD_RUN_SETTINGS_PLAN: list[object | None] = [None]


class _RunKey:
    """Identifies a network in records that nodes keep per network, which hold it weakly."""

    __slots__ = ("__weakref__",)


# Stands for running outside any network in those records
_NO_NETWORK = _RunKey()

# Data that the calls of one forward pass of the outermost network share, keyed by the node code
# that keeps it (None outside a forward pass); a shared mixture keeps its stacked expert weights here
_FORWARD_PASS: contextvars.ContextVar[dict[Any, Any] | None] = contextvars.ContextVar(
    "neubau_forward_pass", default=None
)

# Replaced by a new object, in the whole process, whenever tensors of neubau nodes may have moved to
# another device: when a network moves (``to``, ``cuda``, ``half`` and every other call that runs
# ``Network._apply``), when a node moves with ``Node.to`` and when a network's nodes change. A network
# keeps the device it checks its inputs against with the marker it worked it out under, and works it
# out again once the marker has been replaced (see ``Network._input_device``). A copied or unpickled
# network holds a copy of the marker, which is never the current one, so it works it out again too.
_DEVICE_MARKER: list[object] = [object()]


def _note_device_change() -> None:
    """Replace the device marker, so that every network works out its device again before its next check."""

    _DEVICE_MARKER[0] = object()


def _device_exists(name: torch.device | str) -> bool:
    """Return whether this machine has the device ``name``, such as ``"cuda:1"``."""

    device = torch.device(name)
    if device.type in ("cpu", "meta"):
        return True
    if device.type == "cuda":
        return torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    try:
        torch.empty(0, device=device)
    except (RuntimeError, AssertionError):
        return False
    return True


# Masks that passed a content check, keyed by mask tensor and version, with the check's result
_CAUSAL_MASK_VALIDATED: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]] = {}
_RIGHT_PADDED_VALIDATED: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]] = {}
_MASK_CACHE_LIMIT = 1024


def _mask_cache_key(mask: torch.Tensor, *extra: Any) -> tuple[Any, ...] | None:
    """Return the cache key of a mask's content check, or None for a mask that is not cached.

    Inference tensors (created under ``torch.inference_mode``) have no version counter, so
    an in-place change cannot be detected and their checks are not cached.
    """

    if mask.is_inference():
        return None
    return (id(mask), mask._version, str(mask.device), *extra)


def _cached_mask_check(
    cache: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]],
    key: tuple[Any, ...] | None,
    mask: torch.Tensor,
) -> bool | None:
    """Return the cached result of `mask`'s content check under `key`, or None if there is none."""

    entry = None if key is None else cache.get(key)
    if entry is None or entry[0]() is not mask:
        return None
    return entry[1]


def _cache_mask_check(
    cache: dict[tuple[Any, ...], tuple[weakref.ref[torch.Tensor], bool]],
    key: tuple[Any, ...] | None,
    mask: torch.Tensor,
    result: bool,
) -> None:
    """Remember that `mask` passed a content check in its current version, with its result."""

    if key is None:
        return
    if len(cache) >= _MASK_CACHE_LIMIT:
        cache.clear()
    cache[key] = (weakref.ref(mask), result)


def validate_causal_mask(causal_mask: torch.Tensor, *, tgt_len: int, exact: bool = False) -> None:
    """Validate `(T, T)` boolean causal attention masks; True blocks a key.

    The mask must block every future position. With ``exact=True`` it must block only
    those, as layers that attend with ``is_causal=True`` instead of the mask need. The
    content check costs a host sync, so it runs once per mask tensor and version (every
    time for a tensor created under ``torch.inference_mode``, which has no version; a change that bypasses the version
    counter, as through ``.data``, goes unnoticed), and
    it is skipped for a mask on the meta device and while ``torch.compile`` traces the
    caller, which keeps the traced graph whole. A caller that compiles a network can run
    this check on its causal mask once, before the compiled calls.
    """

    # Cheap structural checks always run; no allocation, no host sync.
    if not isinstance(causal_mask, torch.Tensor):
        raise ValueError(f"causal_mask must be a torch.Tensor, got {type(causal_mask)!r}")
    if causal_mask.ndim != 2:
        raise ValueError(f"causal_mask must have shape (tgt_len, tgt_len), got {tuple(causal_mask.shape)}")
    if causal_mask.dtype != torch.bool:
        raise ValueError(f"causal_mask must be dtype=bool, got {causal_mask.dtype}")
    if causal_mask.shape[0] != tgt_len or causal_mask.shape[1] != tgt_len:
        raise ValueError(f"causal_mask must have shape ({tgt_len}, {tgt_len}), got {tuple(causal_mask.shape)}")
    if _is_traced() or causal_mask.is_meta:
        return

    # Skip the expensive triangle-content check (triu + gather + host sync)
    # for masks already validated in their current version.
    cache_key = _mask_cache_key(causal_mask, int(tgt_len), bool(exact))
    if _cached_mask_check(_CAUSAL_MASK_VALIDATED, cache_key, causal_mask) is not None:
        return

    future_positions = torch.triu(torch.ones_like(causal_mask, dtype=torch.bool), diagonal=1)
    if not bool(causal_mask[future_positions].all()):
        raise ValueError("causal_mask must block every future sequence position")
    if exact:
        blocked_other = int(causal_mask[~future_positions].sum())
        if blocked_other:
            raise ValueError(
                "causal_mask must block only future sequence positions for a layer that attends "
                f"with is_causal=True, but it blocks {blocked_other} past or current positions"
            )

    _cache_mask_check(_CAUSAL_MASK_VALIDATED, cache_key, causal_mask, True)


def _empty_attention_output(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor | None:
    """Return the output of attention without a query or without a key, else None.

    ``torch.nn.MultiheadAttention`` cannot reshape a tensor that has no elements, so it fails
    on an empty batch or a zero-length sequence. Such an input gets what a query that sees no
    key gets in neubau: zeros, shaped like ``query``. The empty reduction keeps an autograd
    edge to ``query`` without reading any of its values.
    """

    if query.shape[0] and query.shape[1] and key.shape[1]:
        return None
    return torch.zeros_like(query) + query.reshape(-1)[:0].sum()


def _attend(
    attention: torch.nn.MultiheadAttention | SplitProjectionAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    key_padding_mask: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply batch-first ``attention``; a query row with no visible key gets a zero output.

    ``attention`` is a ``torch.nn.MultiheadAttention``, or the
    :class:`~neubau.node_types.layer_modules.SplitProjectionAttention` that quantisation puts in
    its place, which takes the same arguments.

    ``key_padding_mask`` is a boolean ``(B, S)`` mask and ``attn_mask`` a boolean ``(T, S)``
    mask, True blocking a key. A query whose keys are all masked, such as a padded position of
    a left-padded or fully padded sequence, would take a softmax over only ``-inf``: the
    ``MultiheadAttention`` fast path (self-attention in eval mode without gradients) returns
    NaN for it, which the next layer spreads to the whole sequence, and the other paths the
    output projection's bias. Such rows attend to every key instead and their output is
    replaced by zeros, so rows with a visible key get the same result, up to rounding. Masks of
    other dtypes or shapes go to ``attention`` as they are.
    """

    masks = [mask for mask in (key_padding_mask, attn_mask) if mask is not None]
    if not masks or any(mask.dtype != torch.bool for mask in masks) or (attn_mask is not None and attn_mask.ndim != 2):
        output, _ = attention(
            query, key, value, key_padding_mask=key_padding_mask, attn_mask=attn_mask, need_weights=False
        )
        return output

    # Unmask every key for query rows that would otherwise see none
    merged_mask: torch.Tensor | None = None
    if attn_mask is None:
        assert key_padding_mask is not None
        empty_rows = key_padding_mask.all(dim=-1, keepdim=True)  # (B, 1): fully padded sequences
        key_padding_mask = key_padding_mask & ~empty_rows
    else:
        blocked = attn_mask.unsqueeze(0)
        if key_padding_mask is not None:
            blocked = blocked | key_padding_mask.unsqueeze(1)  # (B, T, S)
        empty_rows = blocked.all(dim=-1)  # (B, T), or (1, T) without a pad mask
        blocked = blocked & ~empty_rows.unsqueeze(-1)
        # MultiheadAttention takes a per-sample mask as (B * num_heads, T, S); it builds a mask
        # of that size itself when it merges a pad mask with an attention mask.
        merged_mask = blocked[0] if key_padding_mask is None else blocked.repeat_interleave(attention.num_heads, dim=0)
        key_padding_mask = None

    # Core computation
    output, _ = attention(
        query, key, value, key_padding_mask=key_padding_mask, attn_mask=merged_mask, need_weights=False
    )
    # The rows were unmasked above, so they hold no NaN and a product zeroes them. Unlike
    # masked_fill, which returns a contiguous copy, the product keeps MultiheadAttention's
    # memory layout in eager and compiled code, so the dropout that follows draws the same
    # mask for the same seed as neubau 0.1.0 and as a compiled network.
    return output * (~empty_rows).unsqueeze(-1).to(output.dtype)


def validate_right_padded(pad_mask: torch.Tensor) -> bool:
    """Validate that a boolean `(B, S)` pad mask (True marks padding) is right-padded.

    Right-padded means no real token follows padding in any row; unpadded and fully
    padded rows qualify. Returns whether a row holds both real tokens and padding, read with
    the same host sync, since only such a row tells the padding side: a mask without one
    passes whatever side a collator pads.
    The content check runs once per mask tensor and version (every time for a tensor
    created under ``torch.inference_mode``, which has no version; a change that bypasses the version
    counter, as through ``.data``, goes unnoticed), and it is skipped,
    returning False, for a mask on the meta device and while ``torch.compile`` traces the
    caller, which keeps the traced graph whole. A caller that compiles a network with
    ``padding_side="right"`` layers can run this check on a batch before the compiled call.
    """

    # Cheap structural checks always run; no allocation, no host sync.
    if not isinstance(pad_mask, torch.Tensor):
        raise ValueError(f"pad_mask must be a torch.Tensor, got {type(pad_mask)!r}")
    if pad_mask.ndim != 2:
        raise ValueError(f"pad_mask must have shape (batch, seq_len), got {tuple(pad_mask.shape)}")
    if pad_mask.dtype != torch.bool:
        raise ValueError(f"pad_mask must be dtype=bool, got {pad_mask.dtype}")
    if _is_traced() or pad_mask.is_meta:
        return False

    cache_key = _mask_cache_key(pad_mask)
    cached = _cached_mask_check(_RIGHT_PADDED_VALIDATED, cache_key, pad_mask)
    if cached is not None:
        return cached

    # A real position right after a padded one breaks right padding; one host sync reads
    # that and whether a row holds both real tokens and padding.
    real_after_padding = (pad_mask[:, :-1] & ~pad_mask[:, 1:]).any(dim=1)
    partly_padded = (pad_mask.any(dim=1) & ~pad_mask.all(dim=1)).any()
    violated, has_padding = torch.stack((real_after_padding.any(), partly_padded)).tolist()
    if violated:
        rows = real_after_padding.nonzero().flatten().tolist()
        shown_rows = f"{rows[:8]} and {len(rows) - 8} more" if len(rows) > 8 else f"{rows}"
        raise ValueError(
            "pad_mask must be right-padded (no real token after padding), but rows "
            f"{shown_rows} have a real token after padding; left-padded or packed sequences "
            "need padding_side='any'"
        )

    _cache_mask_check(_RIGHT_PADDED_VALIDATED, cache_key, pad_mask, bool(has_padding))
    return bool(has_padding)


def format_device_mismatch(
    *,
    context: str,
    entity: str,
    actual: torch.device,
    expected: torch.device,
    network_name: str | None = None,
) -> str:
    """Build a consistent device mismatch error message."""

    prefix = f"{context}: "
    if network_name is not None:
        prefix = f"{context} for network {network_name!r}: "
    return f"{prefix}{entity} is on {actual}, expected {expected}"


def run_setting(name: str, validate: Callable[[Any], Any], doc: str) -> Any:
    """Return a property for the run setting ``name`` of a node type that lists it in ``RUN_SETTINGS``.

    Assigning to it, in the constructor or later, validates the value and makes it the node's own
    value. Reading it returns the value the node runs with. In a forward pass of an outermost
    network that holds the node, that is the network's value, or the node's own value where the
    network sets none (see ``Network.set_run_settings``), which the property reads from the state
    of the running thread, also inside a graph that ``torch.compile`` traces. Elsewhere it is the
    value the node holds, which the network that ran it or set its values last gave it.
    """

    def get(node: Any) -> Any:
        """Return the value ``node`` runs with: the running network's in its forward passes, else the held one."""

        settings = _RUN_STATE.settings
        if settings is not None:
            network_values, key = settings
            values = node._network_run_records.get(key)
            if values is not None:
                value = values[name] if name in values else network_values.get(name)
                return node._own_run_setting(name) if value is None else value
        return node._run_setting_values[name]

    def set_value(node: Any, value: Any) -> None:
        """Validate ``value`` and make it the node's own value of the setting, and the one it holds."""

        value = validate(value)
        node.__dict__.setdefault("_own_run_settings", {})[name] = value
        node.__dict__.setdefault("_run_setting_values", dict(type(node).RUN_SETTINGS))[name] = value
        # Networks that run the node set the values it holds again (see `Network.apply_run_settings`)
        _HELD_RUN_SETTINGS_PLAN[0] = None

    return property(get, set_value, doc=doc)


@contextlib.contextmanager
def keeping_placed_nodes(
    roots: Iterable[Any], convert: Callable[[torch.Tensor], torch.Tensor] | None = None
) -> Iterator[None]:
    """Leave the placed child nodes of ``roots`` on their devices while modules move.

    Inside the block, a move of a module of a node that some node of the hierarchy of ``roots``
    placed on a device of its own (see ``Node.placed_child_nodes``) applies ``convert`` to its
    tensors instead, such as the change of dtype of the move, which must leave them on their
    device; without ``convert`` it leaves them alone.
    """

    patched: list[torch.nn.Module] = []
    try:
        for visit in walk_child_nodes(roots):
            placed = getattr(visit.node, "placed_child_nodes", None)
            for child, _ in placed() if placed is not None else ():
                for child_visit in walk_child_nodes([child]):
                    module = getattr(child_visit.node, "model", None)
                    if not isinstance(module, torch.nn.Module) or "_apply" in module.__dict__:
                        continue
                    module.__dict__["_apply"] = _apply_instead(module, convert)
                    patched.append(module)
        yield
    finally:
        for module in patched:
            module.__dict__.pop("_apply", None)


def _apply_instead(
    module: torch.nn.Module, convert: Callable[[torch.Tensor], torch.Tensor] | None
) -> Callable[..., torch.nn.Module]:
    """Return an ``_apply`` for ``module`` that applies ``convert``, or nothing, in place of what it is given."""

    apply = type(module)._apply

    def apply_instead(fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> torch.nn.Module:
        """Apply ``convert`` to the tensors of ``module``, or nothing without it, whatever ``fn`` is."""

        _ = fn
        return module if convert is None else apply(module, convert, recurse)

    return apply_instead


def validate_kv_cache(value: Any) -> Any:
    """Return ``value`` if it is a valid ``kv_cache`` run setting: None or a :class:`~neubau.generation.KVCache`."""

    from neubau.generation import KVCache

    if value is not None and not isinstance(value, KVCache):
        raise ValueError(f"kv_cache must be None or a KVCache, got {type(value).__name__}")
    return value


def _recompute_contexts(
    node: Any,
) -> tuple[contextlib.AbstractContextManager[None], contextlib.AbstractContextManager[None]]:
    """Return the contexts in which ``torch.utils.checkpoint`` runs ``node`` and recomputes it.

    Backward recomputes a checkpointed node later, possibly in another thread or after the node's
    own values or those its network gives it have changed. The recomputation runs with the run
    settings of the forward pass, read now, and inside its outermost network.
    """

    members = [
        (visit.node, {name: getattr(visit.node, name) for name in visit.node.RUN_SETTINGS})
        for visit in walk_child_nodes([node])
        if getattr(visit.node, "RUN_SETTINGS", None)
    ]
    return contextlib.nullcontext(), _recompute_run_settings(_RUN_STATE.network, members)


@contextlib.contextmanager
def _recompute_run_settings(network: Any, members: list[tuple[Any, dict[str, Any]]]) -> Iterator[None]:
    """Run as a forward pass of ``network`` in which each node of ``members`` runs with its values."""

    key = f"recompute.{uuid.uuid4().hex}"
    for member, values in members:
        member.__dict__.setdefault("_network_run_records", {})[key] = values
    try:
        with _forward_run_settings(network, ({}, key)):
            yield
    finally:
        for member, _ in members:
            member._network_run_records.pop(key, None)


@contextlib.contextmanager
def _forward_run_settings(network: Any, settings: _PassRunSettings) -> Iterator[None]:
    """Run as a forward pass of ``network`` with the run ``settings``, then restore the thread's state."""

    state = _RUN_STATE
    previous = state.network, state.settings
    state.network, state.settings = network, settings
    try:
        yield
    finally:
        state.network, state.settings = previous


class Node:
    """Reusable computation unit wrapping a callable or `torch.nn.Module`."""

    # The run settings this node type takes, with their defaults: properties of these names made
    # with `run_setting`, which a network sets (see `Network.set_run_settings`). They are no part
    # of the state ID.
    RUN_SETTINGS: ClassVar[dict[str, Any]] = {}
    _own_run_settings: dict[str, Any]
    _run_setting_values: dict[str, Any]
    # The values the networks that hold this node set for it alone, by the key of their forward
    # passes (see `_record_run_settings`); the class's empty mapping until a network sets some
    _network_run_records: dict[str, dict[str, Any]] = {}
    # The statistics this node type counts while it trains (see `statistics`); none by default.
    # They are no part of the state ID or the weights.
    STATISTICS: ClassVar[tuple[str, ...]] = ()
    _statistics_enabled: bool = False
    _statistics_counters: dict[str, torch.Tensor]

    def __init__(self, name: str, func: Callable[..., Any] | None = None) -> None:
        """Create a node with optional callable behaviour."""

        self.name = str(name)
        self.object_id = uuid.uuid4().hex
        self.id: int | None = None
        self.set_id()
        self.type: str | None = None
        self.func = func
        self.model: torch.nn.Module | None = None
        self.trainable = False
        self.input_schema: Schema | None = None
        self.input_schemas: Schemas | None = None
        self.output_schema: Schema | None = None
        self.output_schemas: Schemas | None = None
        self.initialized_in_network = False
        self.description = ""
        self.metadata: dict[str, Any] = {}
        self.schema_reuse: Literal["strict", "tolerant"] = "strict"
        self.used_in_networks: set[str] = set()
        self.configured_schema: tuple[Schemas, Schemas] | None = None
        self.last_saved_state_id: str | None = None
        # Run settings: the values this node got from its constructor or an assignment, and the
        # values it holds and runs with outside the forward passes of networks that hold it, which
        # the network that ran it or set its values last gave it (see `run_setting`). A subclass
        # may assign a run setting before calling this constructor.
        self.__dict__.setdefault("_own_run_settings", {})
        self.__dict__.setdefault("_run_setting_values", dict(type(self).RUN_SETTINGS))

    @property
    def device(self) -> torch.device | None:
        """Return the device of the first model parameter, if present."""

        if self.model is None:
            return None
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return None

    def to(self, device: torch.device | str) -> Node:
        """Move this node and all child-node modules to `device`.

        Child nodes that a node placed on devices of their own (see :meth:`placed_child_nodes`),
        such as the placed experts of a mixture, stay there; moving such a child by itself moves it.
        """

        seen_model_ids: set[int] = set()
        try:
            with keeping_placed_nodes([self]):
                for visit in walk_child_nodes([self]):
                    model = getattr(visit.node, "model", None)
                    if model is None or id(model) in seen_model_ids:
                        continue
                    seen_model_ids.add(id(model))
                    model.to(device)
        finally:
            # Also after a move that failed part of the way: the networks that hold this node
            # work out their device again
            _note_device_change()
        return self

    def child_nodes(self) -> list[Node]:
        """Return internally-owned child nodes."""

        return []

    def idle_child_nodes(self) -> list[Node]:
        """Return the child nodes that this node holds without running them in its forward pass.

        None by default; an encoder layer returns the layer whose attention and norms it computes
        with (``shared_layer``). What follows a forward pass through the nodes, such as a
        network's statistics and a key-value cache, leaves them out
        (``walk_child_nodes(..., run_only=True)``).
        """

        return []

    def per_position_inputs(self) -> tuple[int, ...]:
        """Return the input ports that this node maps along their last dimension only.

        A node names a port here if each of its outputs, at an index of the dimensions before
        the last, depends on that port's entries at the same index only, and on its other
        ports as a whole: picking positions of the port's tensor before the node gives what
        picking them from its outputs gives, up to rounding. A network then computes outputs
        at chosen positions only, by picking them before the last such nodes (see
        ``Network.outputs_at``); it does so where the port's schema has a dimension before its
        last, so the node need not look at the schema. None by default; a norm over the last
        dimension, a linear layer and a projection onto a vocabulary name their input. A
        subclass inherits what its base class returns: one that makes an output depend on
        other positions, or adds an output without positions, returns its own.
        """

        return ()

    def placed_child_nodes(self) -> list[tuple[Node, torch.device]]:
        """Return the child nodes that this node placed on devices of their own, with those devices.

        A network holds the tensors of each such child to its device and all other tensors to
        the network's device (see ``Network.device``). None by default; a sparse mixture
        returns the experts it placed (see ``SparseTopKMoELayerNode.place_experts``).
        """

        return []

    def _run_settings_warning(self) -> str | None:
        """Return a warning about run settings of this node that have no effect together, if any."""

        return None

    def _own_run_setting(self, name: str) -> Any:
        """Return the value of run setting ``name`` from this node's constructor or an assignment."""

        return self._own_run_settings.get(name, type(self).RUN_SETTINGS[name])

    def _apply_run_setting(self, name: str, value: Any) -> None:
        """Hold ``value`` for run setting ``name``, as a network sets it; None holds the own value."""

        self._run_setting_values[name] = self._own_run_setting(name) if value is None else value

    def include_own_parameters_with_children(self) -> bool:
        """Return whether own parameters should be collected with children."""

        return True

    def persisted_config_base(self) -> dict[str, Any]:
        """Return persisted config fields shared by all core nodes."""

        return {}

    def to_persisted_config(self) -> dict[str, Any]:
        """Return JSON-serialisable configuration for this node."""

        return self.persisted_config_base()

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> Node:
        """Construct a node from persisted configuration."""

        if payload:
            raise ValueError(
                f"{cls.__module__}.{cls.__qualname__} does not support payload keys: " f"{sorted(payload)}"
            )
        return cls(name=name)

    @property
    def state_id(self) -> str:
        """Return the deterministic content identity used by core persistence."""

        from neubau.persistence.nodes import compute_node_state_id

        return compute_node_state_id(self)

    def save(self, *, parts_dir: str | os.PathLike[str] | None = None, overwrite: bool = True) -> str:
        """Save this node through core persistence and return its object id."""

        from neubau.persistence.nodes import save_node

        state_id = save_node(
            self,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            overwrite=overwrite,
        )
        self.last_saved_state_id = state_id
        return self.object_id

    @classmethod
    def load(
        cls,
        object_id: str,
        *,
        parts_dir: str | os.PathLike[str] | None = None,
        map_location: torch.device | str | None = "cpu",
    ) -> Node:
        """Load a node through core persistence."""

        from neubau.persistence.nodes import load_node

        node = load_node(
            object_id,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            map_location=map_location,
        )
        if not isinstance(node, cls):
            raise TypeError(f"Loaded node is {type(node).__name__}, cannot return as {cls.__name__}")
        return node

    def set_id(self) -> int:
        """Set and return a non-persistent runtime id."""

        if self.id is not None:
            return self.id
        hasher = hashlib.sha256()
        hasher.update(self.name.encode("utf-8"))
        hasher.update(secrets.token_bytes(8))
        self.id = int.from_bytes(hasher.digest()[:8], "big", signed=False)
        return self.id

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Configure a schema-preserving single-input/single-output node."""

        schema = ensure_int_list(input_schema)
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(schema)
        self.output_schemas = [list(schema)]
        self.initialized_in_network = True
        return list(schema)

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure this node from all input-port schemas."""

        if not input_schemas:
            raise ValueError(f"Node {self.name!r} received no input schemas")
        first = ensure_int_list(input_schemas[0])
        for schema in input_schemas[1:]:
            if ensure_int_list(schema) != first:
                raise ValueError(f"Node {self.name!r} received mismatched input schemas: {input_schemas}")
        return [self.configure_from_schema(first)]

    def _capture_schema_state(self) -> dict[str, Any]:
        """Return a detached snapshot of mutable graph-schema state."""

        return {
            "input_schema": copy.deepcopy(self.input_schema),
            "input_schemas": copy.deepcopy(self.input_schemas),
            "output_schema": copy.deepcopy(self.output_schema),
            "output_schemas": copy.deepcopy(self.output_schemas),
            "initialized_in_network": self.initialized_in_network,
            "used_in_networks": set(self.used_in_networks),
            "configured_schema": copy.deepcopy(self.configured_schema),
        }

    def _restore_schema_state(self, state: dict[str, Any]) -> None:
        """Restore mutable graph-schema state from a captured snapshot."""

        self.input_schema = copy.deepcopy(state["input_schema"])
        self.input_schemas = copy.deepcopy(state["input_schemas"])
        self.output_schema = copy.deepcopy(state["output_schema"])
        self.output_schemas = copy.deepcopy(state["output_schemas"])
        self.initialized_in_network = bool(state["initialized_in_network"])
        self.used_in_networks = set(state["used_in_networks"])
        self.configured_schema = copy.deepcopy(state["configured_schema"])

    def shared_node_attribute_names(self) -> list[str]:
        """Return node-reference attributes that remain shared during cloning.

        Cloning leaves their targets shared rather than copying them, unless the cloned group
        reaches a target otherwise, such as a tied embedding cloned with its head, which then
        gets the target's copy. It changes no original node.
        """

        return []

    def clone(self) -> Node:
        """Return a deep copy with fresh persistence and graph state.

        The whole node graph is deep-copied so internal module aliasing (for
        example an aggregate ``ModuleDict`` that also exposes its submodules as
        attributes) stays consistent between the clone's ``model`` and its
        attributes. Nodes listed by ``shared_node_attribute_names`` remain shared
        by reference instead of being duplicated.
        """

        return clone_node_mapping({"node": self})["node"]

    def architecture(self) -> dict[str, Any]:
        """Return a JSON-friendly node architecture summary."""

        param_count = 0
        model_class = None
        if self.model is not None:
            param_count = sum(int(parameter.numel()) for parameter in self.model.parameters())
            model_class = f"{self.model.__class__.__module__}.{self.model.__class__.__qualname__}"
        return {
            "name": self.name,
            "type": self.type,
            "id": self.id,
            "description": self.description,
            "trainable": self.trainable,
            "interfaces": {
                "input_schemas": copy.deepcopy(self.input_schemas),
                "output_schemas": copy.deepcopy(self.output_schemas),
            },
            "model": {"class": model_class, "param_count": param_count},
            "metadata": copy.deepcopy(self.metadata),
        }

    def record_training(
        self,
        tokens: int,
        *,
        sources: str | Iterable[str] = (),
        tasks: str | Iterable[str] = (),
        steps: int = 1,
    ) -> None:
        """Record that this node trained on ``tokens`` tokens of the data ``sources`` for ``tasks``.

        The record goes into the history (see :attr:`history`) of this node and of each of its child
        nodes that trains, once each: a node trains if it or one of its child nodes has a parameter
        that requires gradients. ``tokens`` counts the tokens of the training data, not those that
        reached the node, which a mixture's statistics count. ``steps`` is the number of optimiser
        steps the record covers. Records of the same sources and tasks add up until the node is saved
        as a new state, whose history then holds them. Record each batch once, on the node or
        network that trained on it (see :meth:`neubau.network.Network.record_training`).
        """

        record_training([self], tokens=tokens, sources=sources, tasks=tasks, steps=steps)

    @property
    def history(self) -> NodeHistory:
        """Return the history that saving this node as a new state would record with it.

        Its parent is the state this node was last saved as or loaded from, or that its original was,
        for a copy; None for a node that has never been either. Its training is what was recorded
        since (see :meth:`record_training`), its total adds that to the parent's total, and its
        statistics are those counted since the parent state was saved or loaded, whatever resets came
        between; reading them waits for the device. Saving the node as a new state writes this
        history with the state, and the state becomes the parent of the training to come. Saving it
        unchanged, as its parent state, keeps that state's history and the records since. A state's
        history is written once, when the state is: it is no part of the state ID, which depends on
        the node's configuration and weights alone.
        """

        return self._history_state.history(self._describe_counts(self._statistics_since_parent()))

    def continue_history(self, source: Node) -> None:
        """Continue the history of ``source``, whose weights this node has been given.

        A history follows a node through saving, loading and copying (see :meth:`clone`). Weights
        that are copied from one node's module into another's, as ``load_state_dict`` does for a
        node built anew, take no history with them, and this call hands it over: this node then
        holds what a copy of ``source`` would, its parent state, the history saved with that state
        and the records since, in place of its own. Saved as a new state, it continues the lineage
        of ``source`` under its own object ID. Each child node takes the history of the child node
        of ``source`` in the same place, so the two need child nodes of the same classes in the
        same places; a child node that both share keeps its history. The statistics that the
        histories record count from zero again, and ``source`` is left as it is.
        """

        # Validate before any node changes
        sources = {visit.child_path: visit.node for visit in walk_child_nodes([source])}
        targets = {visit.child_path: visit.node for visit in walk_child_nodes([self])}
        classes = {path: type(node).__name__ for path, node in targets.items()}
        source_classes = {path: type(node).__name__ for path, node in sources.items()}
        if classes != source_classes:
            raise ValueError(
                f"Node {self.name!r} can continue the history of a node with the same child nodes only: it has "
                f"{classes} by child path, and {source.name!r} has {source_classes}"
            )

        for path, node in targets.items():
            if node is sources[path]:
                continue
            node.__dict__["_history"] = copy.deepcopy(sources[path]._history_state)
            node.__dict__["_statistics_reset"] = {}
            node.__dict__["_statistics_saved"] = node._statistics_counter_values()

    @property
    def _history_state(self) -> _HistoryState:
        """Return what this node keeps of its history in memory, created on first use."""

        state = self.__dict__.get("_history")
        if state is None:
            state = self.__dict__["_history"] = _HistoryState()
        return state

    def _history_to_save(self, state: StateRef) -> NodeHistory:
        """Return the history to write with this node's state ``state``, which saving computed."""

        if state == self._history_state.parent:
            return self._history_state.parent_history
        return self.history

    def _history_saved(self, state: StateRef, history: NodeHistory) -> None:
        """Note that this node was saved as, or loaded from, ``state`` with ``history``.

        Unless ``state`` is the parent state already, it becomes the parent of the training to come,
        whose records and statistics start from zero.
        """

        if state == self._history_state.parent:
            return
        self._history_state.saved(state, history)
        self.__dict__["_statistics_reset"] = {}
        self.__dict__["_statistics_saved"] = self._statistics_counter_values()

    @property
    def statistics_enabled(self) -> bool:
        """Whether this node counts its statistics while it trains; False by default (see :meth:`statistics`)."""

        return self._statistics_enabled

    @statistics_enabled.setter
    def statistics_enabled(self, value: bool) -> None:
        enabled = validate_flag("statistics_enabled", value)
        if enabled and not type(self).STATISTICS:
            raise ValueError(f"{type(self).__name__} {self.name!r} counts no statistics")
        self.__dict__.setdefault("_statistics_counters", {})
        if enabled:
            # Made here, outside compiled code, on the node's device
            device = self.device or torch.device("cpu")
            for name, shape in self._statistics_counter_shapes().items():
                self._statistics_counter(name, shape, device, self._statistics_counter_dtype(name))
        self._statistics_enabled = enabled

    def statistics(self) -> dict[str, Any]:
        """Return the statistics this node counted while it trained, since they were last reset.

        Node types that count statistics list them in ``STATISTICS``, such as the tokens each expert
        of a :class:`~neubau.node_types.moe.SparseTopKMoELayerNode` received; for the others this is
        empty. A node counts while ``statistics_enabled`` is set and its module is in training mode,
        so evaluation leaves the counts unchanged, and so do calls with a key-value cache and
        :func:`~neubau.generation.generate`, also in training mode. It adds to counters on its device in
        place, so counting copies nothing to the host and adds no graph break under
        ``torch.compile``; reading the statistics copies the counters to the host, which waits for
        the device. Enabling the statistics makes the counters on the node's device, and a call on
        another device moves them there, except inside a compiled graph with activation
        checkpointing, which cannot: enable them after moving the node or network to its device.
        The counters are no part of the node's weights or state ID; the history of each state that
        saving writes records the statistics counted since its parent state.
        """

        if not type(self).STATISTICS:
            return {}
        return self._describe_counts(self._statistics_counter_values()) or self._describe_statistics({})

    def reset_statistics(self) -> None:
        """Set this node's statistics to zero, in place.

        The counts since the parent state stay with the node's history all the same, so the next
        state that saving writes records them.
        """

        counters: dict[str, torch.Tensor] = self.__dict__.get("_statistics_counters", {})
        if not counters:
            return
        self.__dict__["_statistics_reset"] = self._statistics_since_parent()
        self.__dict__["_statistics_saved"] = {}
        for counter in counters.values():
            counter.zero_()

    def _counts_statistics(self) -> bool:
        """Return whether this node counts its statistics in the current call: enabled, and training.

        A call that backward runs, as activation checkpointing recomputes a forward pass, counts
        nothing, since its forward pass counted already. Compiled code recomputes inside the compiled
        backward pass, which leaves the counters alone. Calls with a key-value cache and the calls
        of :func:`~neubau.generation.generate` count nothing either.
        """

        if not (self._statistics_enabled and self.model is not None and self.model.training):
            return False
        state = _RUN_STATE
        if not state.counts_statistics or (
            state.settings is not None and state.settings[0].get("kv_cache") is not None
        ):
            return False
        return _is_traced() or torch._C._current_graph_task_id() == -1

    def _statistics_counter(
        self, name: str, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype = torch.long
    ) -> torch.Tensor:
        """Return the counter ``name`` to add a call's counts to in place, zeros of ``shape`` at first.

        Counters hold whole counts (``torch.long``) or sums (``torch.float64``, or ``torch.float32``
        on devices without double precision, such as Apple's MPS). A counter of another shape, or
        of whole counts where sums are asked for or the other way round, after a change of the
        node's structure, starts again from zero; one on another device moves there with its counts,
        sums in that device's precision. Only a node with ``statistics_enabled`` set counts, and
        setting it made the mapping of counters and the counters that ``_statistics_counter_shapes``
        names.
        """

        if dtype == torch.float64 and device.type == "mps":
            dtype = torch.float32
        counters = self._statistics_counters
        counter = counters.get(name)
        if (
            counter is None
            or tuple(counter.shape) != shape
            or counter.dtype.is_floating_point != dtype.is_floating_point
        ):
            counter = counters[name] = torch.zeros(shape, dtype=dtype, device=device)
        elif counter.device != device or counter.dtype != dtype:
            # Cast the sums where the device holds both precisions, which MPS does not
            counter = counters[name] = (
                counter.to(device).to(dtype) if counter.device.type == "mps" else counter.to(dtype).to(device)
            )
        return counter

    def _statistics_counter_values(self) -> dict[str, torch.Tensor]:
        """Return copies of this node's counters on the host."""

        counters: dict[str, torch.Tensor] = self.__dict__.get("_statistics_counters", {})
        return {name: counter.to("cpu", copy=True) for name, counter in counters.items()}

    def _statistics_since_parent(self) -> dict[str, torch.Tensor]:
        """Return the counts since the parent state, on the host.

        They are the counts that resets since have set aside, and the counters less what the
        parent's history holds of them. Counts of another shape than the counter's are dropped.
        """

        reset: dict[str, torch.Tensor] = self.__dict__.get("_statistics_reset", {})
        saved: dict[str, torch.Tensor] = self.__dict__.get("_statistics_saved", {})
        counts: dict[str, torch.Tensor] = {}
        for name, value in self._statistics_counter_values().items():
            if name in saved and saved[name].shape == value.shape:
                value = value - saved[name]
            if name in reset and reset[name].shape == value.shape:
                value = value + reset[name]
            counts[name] = value
        for name, value in reset.items():
            counts.setdefault(name, value)
        return counts

    def _describe_counts(self, counts: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Return the statistics that the host counts ``counts`` give, or an empty mapping for none."""

        if not counts:
            return {}
        return self._describe_statistics({name: value.tolist() for name, value in counts.items()})

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the names and shapes of the counters this node counts its statistics in.

        Node types that count statistics override this.
        """

        return {}

    def _statistics_counter_dtype(self, name: str) -> torch.dtype:
        """Return the dtype of the counter ``name``: ``torch.long`` for whole counts, unless overridden."""

        _ = name
        return torch.long

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the statistics named in ``STATISTICS`` from the counters' values as Python numbers.

        ``counts`` maps counter names to values, and lacks the counters that have not counted yet.
        Node types that count statistics override this.
        """

        return dict(counts)

    def __call__(self, *args: Any) -> tuple[Any, ...]:
        """Execute the callable or return the first argument unchanged."""

        if self.func is None:
            if len(args) != 1:
                raise ValueError(f"Node {self.name!r} expected one input, got {len(args)}")
            return (args[0],)
        value = self.func(*args)
        return value if isinstance(value, tuple) else (value,)


BaseNode = Node

__all__ = [
    "BaseNode",
    "Node",
    "Schema",
    "Schemas",
    "format_device_mismatch",
    "validate_batch_sequence_hidden",
    "validate_batch_sequence_mask",
    "validate_causal_mask",
    "validate_documents",
    "validate_documents_schema",
    "validate_kv_cache",
    "validate_right_padded",
]
