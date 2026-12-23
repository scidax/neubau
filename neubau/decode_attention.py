"""Attention of a cached one-token step with flex attention, for compiled steps on CUDA devices.

A cached step attends from one new token per sequence to the cache's buffers of ``max_len``
positions, of which each sequence holds its own number. Scaled dot-product attention with a
boolean mask over the whole buffer selects the memory-efficient kernel, which reads every
position of the buffer and splits the work only among sequences and heads: for one sequence,
12 heads leave most of a GPU idle. Compiled, :func:`flex_decode_attention` runs PyTorch's flex
attention decoding kernel, which also splits the positions among the GPU's units and skips the
blocks of 128 positions that lie past a sequence's own, so its time follows the positions held
rather than the size of the buffer.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from neubau.utils import _is_traced

# Flex attention's default block size: the mask says, per sequence, which blocks of this many
# positions to read in full, which to read with the mask applied, and which to skip
BLOCK_SIZE = 128


def use_flex_decoding(query: Tensor, *, dropout_p: float) -> bool:
    """Return whether a cached call with ``query``, ``(batch, heads, seq_len, head_dim)``, runs :func:`flex_decode_attention`.

    Only one-token steps while ``torch.compile`` traces them, on a CUDA device, without dropout,
    with heads of a power of two of at least 16 dimensions, as the kernel's blocks need:
    uncompiled, flex attention computes the whole score matrix, and its compiled CPU path does
    not lower calls of one query.
    """

    head_dim = int(query.shape[3])
    return (
        _is_traced()
        and query.is_cuda
        and int(query.shape[2]) == 1
        and dropout_p == 0.0
        and head_dim >= 16
        and head_dim & (head_dim - 1) == 0
    )


def decode_block_mask(lengths: Tensor, max_len: int, window: int | None = None) -> BlockMask:
    """Return the block mask under which the new token of each sequence sees its positions up to ``lengths[b]``.

    ``lengths`` is ``(batch,)``: how many positions each sequence held before the call, which
    is the position of its new token. The blocks wholly at or before that position are read
    without the mask; the block it falls in, if it is not whole, with the mask; the rest not at
    all. With ``window``, a sliding window, the token sees only the positions fewer than
    ``window`` before its own: the blocks wholly inside the window are read without the mask,
    the one or two at its ends that are not whole with it. The mask reads ``lengths`` itself:
    ``torch.compile`` lowers flex attention only for a mask that reads an input of the graph, not
    a tensor computed in it (PyTorch 2.15).
    """

    if window is not None:
        return _window_block_mask(lengths, max_len, window)
    batch = int(lengths.shape[0])
    blocks = -(-max_len // BLOCK_SIZE)
    position = lengths
    # Blocks wholly visible, and blocks holding any visible position: the difference is 0 or 1
    full = torch.div(position + 1, BLOCK_SIZE, rounding_mode="floor")
    touched = torch.div(position + BLOCK_SIZE, BLOCK_SIZE, rounding_mode="floor")
    order = torch.arange(blocks, device=lengths.device)
    full_indices = order.to(torch.int32).expand(batch, 1, 1, blocks).contiguous()
    # The partial block first; the indices after a row's count are not read
    partial_indices = (order + full[:, None]).clamp(max=blocks - 1)[:, None, None, :].to(torch.int32)

    def visible(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        """Return whether the new token of sequence ``b`` sees position ``kv``: up to its own."""

        return kv <= lengths[b]

    return BlockMask.from_kv_blocks(
        (touched - full)[:, None, None].to(torch.int32),
        partial_indices,
        full[:, None, None].to(torch.int32),
        full_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=visible,
        seq_lengths=(1, max_len),
        compute_q_blocks=False,
    )


def _window_block_mask(lengths: Tensor, max_len: int, window: int) -> BlockMask:
    """Return :func:`decode_block_mask` for a sliding window of ``window`` positions."""

    blocks = -(-max_len // BLOCK_SIZE)
    order = torch.arange(blocks, device=lengths.device)
    # The new token sees the positions from lowest to its own, lengths[b]
    lowest = (lengths - (window - 1)).clamp(min=0)
    full_first = torch.div(lowest + BLOCK_SIZE - 1, BLOCK_SIZE, rounding_mode="floor")
    full_count = (torch.div(lengths + 1, BLOCK_SIZE, rounding_mode="floor") - full_first).clamp(min=0)
    full_indices = (full_first[:, None] + order).clamp(max=blocks - 1)[:, None, None, :].to(torch.int32)
    # A block that the window's start or the new token cuts is read with the mask, once
    first_block = torch.div(lowest, BLOCK_SIZE, rounding_mode="floor")
    last_block = torch.div(lengths, BLOCK_SIZE, rounding_mode="floor")
    head = lowest % BLOCK_SIZE != 0
    tail = ((lengths + 1) % BLOCK_SIZE != 0) & ~(head & (first_block == last_block))
    partial_count = head.to(torch.int32) + tail.to(torch.int32)
    partial_indices = torch.where(order == 0, torch.where(head, first_block, last_block)[:, None], last_block[:, None])

    def visible(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        """Return whether the new token of sequence ``b`` sees position ``kv``: up to its own, within the window."""

        return (kv <= lengths[b]) & (kv > lengths[b] - window)

    return BlockMask.from_kv_blocks(
        partial_count[:, None, None],
        partial_indices[:, None, None, :].to(torch.int32),
        full_count[:, None, None].to(torch.int32),
        full_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=visible,
        seq_lengths=(1, max_len),
        compute_q_blocks=False,
    )


def flex_decode_attention(
    query: Tensor, keys: Tensor, values: Tensor, lengths: Tensor, *, window: int | None = None
) -> Tensor:
    """Attend from one new token per sequence to the cached positions up to each one's own.

    ``query`` is ``(batch, heads, 1, head_dim)``; ``keys`` and ``values`` are the cache's
    buffers, ``(batch, kv_heads, max_len, head_dim)``, in the query's dtype, with ``kv_heads``
    dividing ``heads``; ``lengths`` is ``(batch,)``, the positions each sequence held before
    the call, so its new token's position. Returns ``(batch, heads, 1, head_dim)``, the same as
    scaled dot-product attention with the mask ``positions_in_buffer <= lengths[b]``, and
    with ``window`` also ``positions_in_buffer > lengths[b] - window``, up to rounding.
    """

    block_mask = decode_block_mask(lengths, int(keys.shape[2]), window)
    attended = flex_attention(
        query, keys, values, block_mask=block_mask, enable_gqa=int(query.shape[1]) != int(keys.shape[1])
    )
    assert isinstance(attended, Tensor)
    return attended


__all__ = ["BLOCK_SIZE", "decode_block_mask", "flex_decode_attention", "use_flex_decoding"]
