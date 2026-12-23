"""Flex attention over whole sequences under block masks, for padded batches, sliding windows and prompts.

Scaled dot-product attention takes the mask of a batch padded anywhere, which merges each
sequence's padding into the causal mask, that of a sliding window, or that of several documents
packed into one row, as a dense boolean tensor. No fused kernel skips what such a mask blocks, so
the memory-efficient kernel computes the scores above the diagonal, those of a left-padded
sequence's padding, those between packed documents and, with a window much shorter than the
sequence, those outside it, only to discard them; a cached prompt likewise computes scores for
every position of the cache's buffers. Flex attention takes a block mask instead,
which lists per sequence the blocks of 128 queries and 128 keys to compute with the mask, those
to compute without it and, by leaving them out, those to skip, so its work follows the positions
each query sees. Causal layers attend with it under the run setting ``attention_kernel="flex"``
(see :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`) where it can run:
compiled on a CUDA device, without attention dropout, which flex attention does not apply.
Uncompiled, flex attention computes the whole score matrix, and its compiled CPU path computes
no gradients. Elsewhere the layers attend with scaled dot-product attention and say so with a
:class:`FlexAttentionFallbackWarning`.
"""

from __future__ import annotations

from typing import Literal, cast

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from neubau.decode_attention import BLOCK_SIZE
from neubau.utils import _is_traced

AttentionKernel = Literal["sdpa", "flex"]
ATTENTION_KERNELS: tuple[AttentionKernel, ...] = ("sdpa", "flex")
# The device types on which attention_kernel="flex" runs flex attention
FLEX_ATTENTION_DEVICE_TYPES: tuple[str, ...] = ("cuda",)


def validate_attention_kernel(value: object) -> AttentionKernel:
    """Return ``value`` if it is a valid ``attention_kernel``."""

    if value not in ATTENTION_KERNELS:
        raise ValueError(f"attention_kernel must be 'sdpa' or 'flex', got {value!r}")
    return cast(AttentionKernel, value)


class FlexAttentionFallbackWarning(UserWarning):
    """Warned where a causal layer under ``attention_kernel="flex"`` attends with scaled dot-product attention.

    The message names the layer and the reasons, those of :func:`flex_attention_obstacles` and
    those of the layer's call (see
    :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`). Filter it, for example
    with ``warnings.filterwarnings("ignore", category=FlexAttentionFallbackWarning)``, where the
    fallback is expected.
    """


def flex_attention_obstacles(head_dim: int, device: torch.device, *, dropout_p: float) -> list[str]:
    """Return why a call of several queries with heads of ``head_dim`` dimensions on ``device`` cannot run flex attention.

    Each reason is a clause for :class:`FlexAttentionFallbackWarning`; the list is empty where
    the call can run it: while ``torch.compile`` traces it, on a device type in
    ``FLEX_ATTENTION_DEVICE_TYPES``, without dropout, with heads of a power of two of at least 16
    dimensions, as the kernel's blocks need.
    """

    reasons: list[str] = []
    if not _is_traced():
        reasons.append("it is not compiled, and flex attention runs only where torch.compile traces it")
    if device.type not in FLEX_ATTENTION_DEVICE_TYPES:
        allowed = " and ".join(FLEX_ATTENTION_DEVICE_TYPES)
        reasons.append(f"it runs on a {device.type} device, and flex attention runs on {allowed} devices only")
    if dropout_p != 0.0:
        reasons.append(f"it trains with attention dropout {dropout_p}, which flex attention does not apply")
    if head_dim < 16 or head_dim & (head_dim - 1) != 0:
        reasons.append(f"its heads have {head_dim} dimensions, and flex attention needs a power of two of at least 16")
    return reasons


def use_flex_attention(seq_len: int, head_dim: int, device: torch.device, *, dropout_p: float) -> bool:
    """Return whether a call of ``seq_len`` queries with heads of ``head_dim`` dimensions on ``device`` can run flex attention.

    Only calls of several queries that :func:`flex_attention_obstacles` finds nothing against:
    while ``torch.compile`` traces them, on a device type in ``FLEX_ATTENTION_DEVICE_TYPES``,
    without dropout, with heads of a power of two of at least 16 dimensions. One-token steps of
    a cache have a kernel of their own (:mod:`neubau.decode_attention`).
    """

    return seq_len > 1 and not flex_attention_obstacles(head_dim, device, dropout_p=dropout_p)


def sequence_block_mask(
    batch: int,
    seq_len: int,
    device: torch.device,
    *,
    pad_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    window: int | None = None,
    documents: Tensor | None = None,
) -> BlockMask:
    """Return the block mask of self-attention over ``seq_len`` positions of ``batch`` sequences.

    A query sees a key unless ``attn_mask``, a boolean ``(seq_len, seq_len)`` mask, blocks it
    (True blocks), ``pad_mask``, a boolean ``(batch, seq_len)`` mask, marks the key as padding,
    ``documents``, an integer ``(batch, seq_len)`` document index, puts the key in another
    document than the query, or, with ``window``, the key lies after the query or ``window``
    positions or more before it. The mask reads ``pad_mask``, ``attn_mask`` and ``documents``
    themselves: ``torch.compile`` lowers flex attention for a mask that reads inputs of the
    graph (see :func:`~neubau.decode_attention.decode_block_mask`). Without ``pad_mask`` and
    ``documents`` every sequence has the same mask.
    """

    def visible(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        """Return whether query ``q`` of sequence ``b`` sees key ``kv`` under the masks and the window."""

        seen = kv >= 0
        if attn_mask is not None:
            seen = seen & ~attn_mask[q, kv]
        if window is not None:
            seen = seen & (kv <= q) & (q - kv < window)
        if pad_mask is not None:
            seen = seen & ~pad_mask[b, kv]
        if documents is not None:
            seen = seen & (documents[b, q] == documents[b, kv])
        return seen

    per_sequence = pad_mask is not None or documents is not None
    return create_block_mask(
        visible, batch if per_sequence else None, None, seq_len, seq_len, device=device, BLOCK_SIZE=BLOCK_SIZE
    )


def cached_block_mask(
    lengths: Tensor, seq_len: int, max_len: int, window: int | None = None, starts: Tensor | None = None
) -> BlockMask:
    """Return the block mask under which ``seq_len`` new tokens of each sequence see the cache's positions up to their own.

    ``lengths`` is ``(batch,)``: how many positions each sequence held before the call, so its
    first new token's position; the cache's buffers hold ``max_len`` positions. With ``window``
    a new token sees only the positions fewer than ``window`` before its own, and with
    ``starts``, ``(batch, seq_len)``, only those from the start of its document on (see
    :meth:`~neubau.generation.KVCache.document_starts`). The mask reads ``lengths`` itself, so
    the caller advances the cache's lengths after the attention.
    """

    def visible(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        """Return whether new token ``q`` of sequence ``b`` sees position ``kv``: up to its own, in the window and its document."""

        position = lengths[b] + q
        seen = kv <= position
        if window is not None:
            seen = seen & (kv > position - window)
        if starts is not None:
            seen = seen & (kv >= starts[b, q])
        return seen

    return create_block_mask(
        visible, int(lengths.shape[0]), None, seq_len, max_len, device=lengths.device, BLOCK_SIZE=BLOCK_SIZE
    )


def flex_sequence_attention(query: Tensor, keys: Tensor, values: Tensor, block_mask: BlockMask) -> Tensor:
    """Attend from ``query``, ``(batch, heads, T, head_dim)``, to ``keys`` and ``values`` under ``block_mask``.

    ``keys`` and ``values`` are ``(batch, kv_heads, S, head_dim)`` in the query's dtype, with
    ``kv_heads`` dividing ``heads``. Returns ``(batch, heads, T, head_dim)``, the same as scaled
    dot-product attention with the block mask's mask, up to rounding; a query that sees no key
    gets zeros.
    """

    attended = flex_attention(
        query, keys, values, block_mask=block_mask, enable_gqa=int(query.shape[1]) != int(keys.shape[1])
    )
    assert isinstance(attended, Tensor)
    return attended


__all__ = [
    "ATTENTION_KERNELS",
    "FLEX_ATTENTION_DEVICE_TYPES",
    "AttentionKernel",
    "FlexAttentionFallbackWarning",
    "cached_block_mask",
    "flex_attention_obstacles",
    "flex_sequence_attention",
    "sequence_block_mask",
    "use_flex_attention",
    "validate_attention_kernel",
]
