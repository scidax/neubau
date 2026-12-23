"""What layers and attention nodes count as statistics: attention entropy, update sizes and active hidden units.

The node types count with these functions while they train (see
:meth:`~neubau.node_types.base_node.Node.statistics`), without gradients, and describe the counts
with the functions at the end.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor

from neubau.node_types.layer_modules import (
    GatedFeedForward,
    GroupedQueryAttention,
    SplitProjectionAttention,
    _additive_mask,
)
from neubau.node_types.moe import _global_module_hooks, _runs_class_forward

# The most attention scores that counting their entropy holds at once
ENTROPY_CHUNK_SCORES = 1 << 24

AttentionModule = torch.nn.MultiheadAttention | SplitProjectionAttention | GroupedQueryAttention


def attention_queries_and_keys(
    attention: AttentionModule, x: Tensor, memory: Tensor | None = None, *, positions: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return the queries ``(B, heads, T, head_dim)`` and keys ``(B, kv_heads, S, head_dim)`` that ``attention`` makes.

    The queries come from ``x``, and the keys from ``memory`` or, without it, from ``x``. Rotary
    positions are ``positions``, ``(B, T)``, or count from 0 without them, as in the layers'
    calls without a key-value cache; a :class:`GroupedQueryAttention` attends only to ``x``.
    """

    if isinstance(attention, GroupedQueryAttention):
        if memory is not None:
            raise ValueError("GroupedQueryAttention attends to its own input only")
        query, key, _ = attention.project_qkv(x, positions)
        return query, key
    source = x if memory is None else memory
    heads = attention.num_heads
    if isinstance(attention, SplitProjectionAttention):
        query, key = attention.q_proj(x), attention.k_proj(source)
    else:
        weights = attention.in_proj_weight.chunk(3)
        biases = (None, None) if attention.in_proj_bias is None else attention.in_proj_bias.chunk(3)
        query = torch.nn.functional.linear(x, weights[0], biases[0])
        key = torch.nn.functional.linear(source, weights[1], biases[1])
    return (
        query.view(int(x.shape[0]), int(x.shape[1]), heads, -1).transpose(1, 2),
        key.view(int(source.shape[0]), int(source.shape[1]), heads, -1).transpose(1, 2),
    )


def score_mask(
    query_len: int, key_len: int, num_heads: int, key_padding_mask: Tensor | None, attn_mask: Tensor | None
) -> Tensor | None:
    """Return what attention adds to its scores, ``(B or 1, heads or 1, T, S)`` in float32, or None.

    A boolean mask blocks a key with -inf where it is True; a float mask adds its values, as
    ``MultiheadAttention`` does. ``attn_mask`` is ``(T, S)`` or ``(B * heads, T, S)``, and
    ``key_padding_mask`` ``(B, S)``.
    """

    mask: Tensor | None = None
    if attn_mask is not None:
        additive = _additive_mask(attn_mask, torch.float32)
        mask = (
            additive.view(1, 1, query_len, key_len)
            if additive.ndim == 2
            else additive.view(-1, num_heads, query_len, key_len)
        )
    if key_padding_mask is not None:
        padding = _additive_mask(key_padding_mask, torch.float32).view(-1, 1, 1, key_len)
        mask = padding if mask is None else mask + padding
    return mask


def entropy_sums(query: Tensor, key: Tensor, mask: Tensor | None, weight: Tensor) -> Tensor:
    """Return each query head's summed entropy of the attention weights of the queries ``weight`` marks with 1.

    ``query`` is ``(B, heads, T, head_dim)``, ``key`` ``(B, kv_heads, S, head_dim)``, ``mask``
    what :func:`score_mask` gives and ``weight`` ``(B, T)``. The weights are computed in float32,
    scaled by ``head_dim ** -0.5``, in chunks of at most :data:`ENTROPY_CHUNK_SCORES` scores. A
    query without a visible key has no weights, and so no entropy.
    """

    batch_size, heads, query_len = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
    key_len = int(key.shape[2])
    with torch.autocast(device_type=query.device.type, enabled=False):
        query, key = query.float(), key.float()
        if key.shape[1] != heads:
            # Grouped-query attention: consecutive query heads share a key head
            key = key.repeat_interleave(heads // int(key.shape[1]), dim=1)
        keys = key.transpose(-1, -2) * query.shape[-1] ** -0.5
        rows = max(1, ENTROPY_CHUNK_SCORES // max(1, batch_size * heads * key_len))
        totals = []
        for start in range(0, query_len, rows):
            scores = torch.matmul(query[:, :, start : start + rows], keys)
            if mask is not None:
                scores = scores + mask[..., start : start + rows, :]
            # A row without a visible key is NaN: no weights, so no entropy
            entropy = torch.special.entr(torch.softmax(scores, dim=-1)).sum(dim=-1).nan_to_num(nan=0.0)
            totals.append((entropy * weight[:, None, start : start + rows]).sum(dim=(0, 2)))
        return torch.stack(totals).sum(dim=0)


def mean_square_sums(updates: Sequence[Tensor], weight: Tensor) -> Tensor:
    """Return, for each update ``(B, T, d_model)``, the sum over the tokens ``weight`` marks of its features' mean square."""

    return torch.stack([(update.float().square().mean(dim=-1) * weight).sum() for update in updates])


def feed_forward_with_activity(stack: torch.nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
    """Return what calling a feed-forward ``stack`` on ``x`` gives, and where its hidden units are active.

    The stack is dense, ``Linear, activation, Dropout, Linear``, or a :class:`GatedFeedForward`. A
    unit is active where its activation, of the gate in a gated stack, is above zero; the mask is
    ``(..., d_ff)``. A stack that runs its class's ``forward`` without hooks, while no global
    module hooks are registered, runs here module by module, the same operations in the same
    order, which ``torch.compile`` traces into the graph. Any other, such as one with hooks or
    another ``forward``, is called as a module (see :func:`_called_with_activity`).
    """

    # The module whose output tells which units are active
    activation: torch.nn.Module
    if isinstance(stack, GatedFeedForward):
        activation = stack.activation
    elif isinstance(stack, torch.nn.Sequential) and len(stack) == 4:
        activation = stack[1]
    else:
        raise ValueError(
            "statistics count the active units of a Linear, activation, Dropout, Linear stack or of a "
            f"GatedFeedForward, got a feed-forward stack of type {type(stack).__name__}"
        )

    # A plain stack: its modules one by one, as its own forward runs them
    if not _global_module_hooks():
        if _runs_class_forward(stack, GatedFeedForward):
            gated = cast(GatedFeedForward, stack)
            gate, up = gated.gate_up_proj(x).split(gated.d_ff, dim=-1)
            activated = activation(gate)
            return gated.down_proj(gated.dropout(activated * up)), activated > 0
        if _runs_class_forward(stack, torch.nn.Sequential):
            first, _, dropout, second = cast(torch.nn.Sequential, stack)
            activated = activation(first(x))
            return second(dropout(activated)), activated > 0

    return _called_with_activity(stack, activation, x)


@torch.compiler.disable
def _called_with_activity(stack: torch.nn.Module, activation: torch.nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
    """Call ``stack`` on ``x``, hooks and all, and return its output and where its ``activation`` is above zero.

    A forward hook on ``activation`` sees its output for the length of the call. Since the hook is
    made and removed in each call, this runs eagerly, also in compiled code, around which it
    breaks the graph, so ``torch.compile(..., fullgraph=True)`` refuses it.
    """

    seen: list[Tensor] = []
    thread = threading.get_ident()

    def note_active(module: torch.nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
        """Keep where the activation's output is above zero, in this thread's call of the stack only."""

        _ = module, args
        if threading.get_ident() == thread:
            seen.append(output > 0)

    handle = activation.register_forward_hook(note_active)
    try:
        output = stack(x)
    finally:
        handle.remove()
    if len(seen) != 1:
        raise ValueError(
            "statistics count the active units of a feed-forward stack that runs its activation module once, "
            f"but the {type(stack).__name__} ran its {type(activation).__name__} {len(seen)} times"
        )
    return output, seen[0]


def active_counts(active: Tensor, real: Tensor | None) -> Tensor:
    """Return how many of the tokens ``real`` marks, ``(...)``, each unit is active for, ``(d_ff,)``; all without ``real``."""

    if real is not None:
        active = active & real[..., None]
    return active.reshape(-1, int(active.shape[-1])).sum(dim=0)


def describe_mean(total: float, tokens: int) -> float:
    """Return ``total / tokens``, or 0 without tokens; sums since an earlier state may round below zero."""

    return max(total / tokens, 0.0) if tokens else 0.0


def describe_rms(total: float, tokens: int) -> float:
    """Return the root of the mean square whose sum over ``tokens`` is ``total``."""

    return math.sqrt(describe_mean(total, tokens))


def describe_activity(counts: Any, tokens: int, units: int) -> list[float]:
    """Return the share of the ``tokens`` each of ``units`` hidden units was active for."""

    counts = list(counts) if counts is not None else [0] * units
    return [describe_mean(float(count), tokens) for count in counts]


__all__ = [
    "ENTROPY_CHUNK_SCORES",
    "active_counts",
    "attention_queries_and_keys",
    "describe_activity",
    "describe_mean",
    "describe_rms",
    "entropy_sums",
    "feed_forward_with_activity",
    "mean_square_sums",
    "score_mask",
]
