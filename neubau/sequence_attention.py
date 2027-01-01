"""The attention kernels of whole sequences beside scaled dot-product attention: flex attention and a variable-length kernel.

Scaled dot-product attention takes the mask of a batch padded anywhere, which merges each
sequence's padding into the causal mask, that of a sliding window, or that of several documents
packed into one row, as a dense boolean tensor. No fused kernel skips what such a mask blocks, so
the memory-efficient kernel computes the scores above the diagonal, those of a left-padded
sequence's padding, those between packed documents and, with a window much shorter than the
sequence, those outside it, only to discard them; a cached prompt likewise computes scores for
every position of the cache's buffers. Causal layers attend with one of two other kernels under
the run setting ``attention_kernel`` (see
:class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`).

Flex attention (``"flex"``) takes a block mask instead, which lists per sequence the blocks of 128
queries and 128 keys to compute with the mask, those to compute without it and, by leaving them
out, those to skip, so its work follows the positions each query sees. It runs where it can:
compiled on a CUDA device, without attention dropout, which flex attention does not apply.
Uncompiled, flex attention computes the whole score matrix, and its compiled CPU path computes
no gradients.

The variable-length kernel (``"varlen"``), PyTorch's ``varlen_attn``, serves rows that pack
documents. It takes the tokens of all rows one after another and where each document starts among
them (:func:`~neubau.utils.document_boundaries`), and attends causally within each document: no
mask, no scores between documents and no blocks that two documents share, compiled or not. It
runs on a CUDA device in float16 or bfloat16, without attention dropout, on rows padded on the
right (see :func:`varlen_attention_obstacles`).

Elsewhere the layers attend with scaled dot-product attention and say so with a
:class:`FlexAttentionFallbackWarning` or a :class:`VarlenAttentionFallbackWarning`, both of the
class :class:`AttentionKernelFallbackWarning`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, Literal, cast

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, create_mask, flex_attention
from torch.nn.attention.varlen import varlen_attn

from neubau.decode_attention import BLOCK_SIZE
from neubau.utils import _is_traced

AttentionKernel = Literal["sdpa", "flex", "varlen"]
ATTENTION_KERNELS: tuple[AttentionKernel, ...] = ("sdpa", "flex", "varlen")
# How a warning names the kernels that can fall back to scaled dot-product attention
KERNEL_NAMES: dict[str, str] = {"flex": "flex attention", "varlen": "the variable-length kernel"}
# The device types on which attention_kernel="flex" runs flex attention
FLEX_ATTENTION_DEVICE_TYPES: tuple[str, ...] = ("cuda",)
# The device types on which attention_kernel="varlen" runs the variable-length kernel, which
# PyTorch builds for CUDA devices only, and the floating-point types its flash kernel takes
VARLEN_ATTENTION_DEVICE_TYPES: tuple[str, ...] = ("cuda",)
VARLEN_ATTENTION_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)
# The widest head the flash kernel takes
VARLEN_ATTENTION_MAX_HEAD_DIM = 256
# The arguments of the installed varlen_attn: PyTorch 2.10's takes is_causal, later releases
# window_size, which also gives sliding windows, and enable_gqa for grouped heads
VARLEN_ATTENTION_ARGUMENTS: frozenset[str] = frozenset(inspect.signature(varlen_attn).parameters)


def validate_attention_kernel(value: object) -> AttentionKernel:
    """Return ``value`` if it is a valid ``attention_kernel``."""

    if value not in ATTENTION_KERNELS:
        raise ValueError(f"attention_kernel must be 'sdpa', 'flex' or 'varlen', got {value!r}")
    return cast(AttentionKernel, value)


class AttentionKernelFallbackWarning(UserWarning):
    """Warned where a causal layer attends with scaled dot-product attention, not the kernel its network was set to.

    The class of :class:`FlexAttentionFallbackWarning` and :class:`VarlenAttentionFallbackWarning`:
    a filter of this class takes the warnings of every kernel, for example
    ``warnings.filterwarnings("ignore", category=AttentionKernelFallbackWarning)`` where the
    fallback is expected.
    """


class FlexAttentionFallbackWarning(AttentionKernelFallbackWarning):
    """Warned where a causal layer under ``attention_kernel="flex"`` attends with scaled dot-product attention.

    The message names the layer and the reasons, those of :func:`flex_attention_obstacles` and
    those of the layer's call (see :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`).
    Filter it, for example with
    ``warnings.filterwarnings("ignore", category=FlexAttentionFallbackWarning)``, where the
    fallback is expected.
    """


class VarlenAttentionFallbackWarning(AttentionKernelFallbackWarning):
    """Warned where a causal layer under ``attention_kernel="varlen"`` attends under the dense mask of its documents.

    The message names the layer and the reasons, those of :func:`varlen_attention_obstacles` and
    those of the layer's call (see :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`).
    Filter it, for example with
    ``warnings.filterwarnings("ignore", category=VarlenAttentionFallbackWarning)``, where the
    fallback is expected.
    """


# The warning of each kernel that a layer may fall back from
KERNEL_FALLBACK_WARNINGS: dict[str, type[AttentionKernelFallbackWarning]] = {
    "flex": FlexAttentionFallbackWarning,
    "varlen": VarlenAttentionFallbackWarning,
}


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


def _ordered_blocks(blocks: Tensor) -> tuple[Tensor, Tensor]:
    """Return how many blocks each row of ``blocks`` marks, and the blocks' indices, the marked ones first.

    ``blocks`` is a boolean ``(batch, 1, rows, columns)`` tensor. Both results are int32,
    ``(batch, 1, rows)`` and ``(batch, 1, rows, columns)``: a pair of lists as a ``BlockMask``
    holds them.
    """

    marked = blocks.to(torch.int32)
    # Counted along a running sum. sum() is a reduction, which Inductor fuses on a CUDA device
    # with the operations around it, and for a number of blocks that follows a symbolic sequence
    # length it cannot: PyTorch's create_block_mask, which counts with sum(), stops there with
    # CantSplit for sequences of several blocks (PyTorch 2.13 and 2.15), and in PyTorch 2.15 with
    # an assertion for sequences of one block
    counts = marked.cumsum(dim=-1, dtype=torch.int32)[..., -1]
    indices = torch.argsort(marked, dim=-1, descending=True, stable=True)
    return counts.contiguous(), indices.to(torch.int32).contiguous()


def block_mask_of(
    visible: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor],
    batch: int | None,
    query_len: int,
    key_len: int,
    device: torch.device,
) -> BlockMask:
    """Return the block mask of ``visible`` over ``query_len`` queries and ``key_len`` keys of ``batch`` sequences.

    ``visible(b, h, q, kv)`` says whether query ``q`` of sequence ``b`` sees key ``kv``; without
    ``batch`` every sequence has the same mask. The block mask lists, per block of
    ``BLOCK_SIZE`` queries, the blocks of keys that the mask blocks in part and those it leaves
    whole, and the same per block of keys, which the backward pass reads. It holds the tensors
    of PyTorch's ``create_block_mask``, and unlike it compiles on CUDA devices for sequences
    whose length ``torch.compile`` keeps symbolic (see the comment in the code): a network
    compiles one graph for the first length it meets, one for all other lengths of several
    blocks and one for those of a single block.
    """

    mask = create_mask(visible, batch, None, query_len, key_len, device)  # (batch or 1, 1, query_len, key_len)
    rows, _, queries, keys = mask.shape
    mask = torch.nn.functional.pad(mask, (0, -keys % BLOCK_SIZE, 0, -queries % BLOCK_SIZE))
    mask = mask.view(rows, 1, mask.shape[2] // BLOCK_SIZE, BLOCK_SIZE, mask.shape[3] // BLOCK_SIZE, BLOCK_SIZE)
    seen = mask.permute(0, 1, 2, 4, 3, 5).sum(dim=[-2, -1])  # the visible pairs of each block of queries and keys
    whole = seen == BLOCK_SIZE * BLOCK_SIZE
    partial = (seen > 0) & ~whole
    key_counts, key_indices = _ordered_blocks(partial)
    whole_key_counts, whole_key_indices = _ordered_blocks(whole)
    query_counts, query_indices = _ordered_blocks(partial.transpose(-2, -1))
    whole_query_counts, whole_query_indices = _ordered_blocks(whole.transpose(-2, -1))
    return BlockMask(
        seq_lengths=(query_len, key_len),
        kv_num_blocks=key_counts,
        kv_indices=key_indices,
        full_kv_num_blocks=whole_key_counts,
        full_kv_indices=whole_key_indices,
        q_num_blocks=query_counts,
        q_indices=query_indices,
        full_q_num_blocks=whole_query_counts,
        full_q_indices=whole_query_indices,
        BLOCK_SIZE=(BLOCK_SIZE, BLOCK_SIZE),
        mask_mod=visible,
    )


def sequence_block_mask(
    batch: int,
    seq_len: int,
    device: torch.device,
    *,
    pad_mask: Tensor | None = None,
    attn_mask: Tensor | None = None,
    window: int | None = None,
    documents: Tensor | None = None,
    continuations: Tensor | None = None,
    positions: Tensor | None = None,
) -> BlockMask:
    """Return the block mask of self-attention over ``seq_len`` positions of ``batch`` sequences.

    A query sees a key unless ``attn_mask``, a boolean ``(seq_len, seq_len)`` mask, blocks it
    (True blocks), ``pad_mask``, a boolean ``(batch, seq_len)`` mask, marks the key as padding,
    ``documents``, an integer ``(batch, seq_len)`` document index, puts the key in another
    document than the query, ``continuations``, an integer ``(batch, seq_len)`` tensor, puts the
    key in another continuation than the query, where 0 marks a token that all continuations
    see, or, with ``window``, the key lies after the query or ``window`` positions or more
    before it. The window counts the tokens along the row or, with ``positions``, an integer
    ``(batch, seq_len)`` tensor, the difference of the two positions, as rows with
    continuations need (see :func:`~neubau.utils.document_positions`). The mask reads
    ``pad_mask``, ``attn_mask``, ``documents``, ``continuations`` and ``positions`` themselves:
    ``torch.compile`` lowers flex attention for a mask that reads inputs of the graph (see
    :func:`~neubau.decode_attention.decode_block_mask`). Without ``pad_mask``, ``documents``,
    ``continuations`` and ``positions`` every sequence has the same mask.
    """

    def visible(b: Tensor, h: Tensor, q: Tensor, kv: Tensor) -> Tensor:
        """Return whether query ``q`` of sequence ``b`` sees key ``kv`` under the masks and the window."""

        seen = kv >= 0
        if attn_mask is not None:
            seen = seen & ~attn_mask[q, kv]
        if window is not None:
            distance = q - kv if positions is None else positions[b, q] - positions[b, kv]
            seen = seen & (kv <= q) & (distance < window)
        if pad_mask is not None:
            seen = seen & ~pad_mask[b, kv]
        if documents is not None:
            seen = seen & (documents[b, q] == documents[b, kv])
        if continuations is not None:
            seen = seen & ((continuations[b, kv] == 0) | (continuations[b, kv] == continuations[b, q]))
        return seen

    per_sequence = any(index is not None for index in (pad_mask, documents, continuations, positions))
    return block_mask_of(visible, batch if per_sequence else None, seq_len, seq_len, device)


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

    return block_mask_of(visible, int(lengths.shape[0]), seq_len, max_len, lengths.device)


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


def varlen_attention_obstacles(
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    dropout_p: float,
    window: int | None = None,
    grouped: bool = False,
) -> list[str]:
    """Return why a call with heads of ``head_dim`` dimensions in ``dtype`` on ``device`` cannot run the variable-length kernel.

    Each reason is a clause for :class:`VarlenAttentionFallbackWarning`; the list is empty where
    the call can run it: on a device type in ``VARLEN_ATTENTION_DEVICE_TYPES``, in a dtype of
    ``VARLEN_ATTENTION_DTYPES``, as bfloat16 autocast gives, without dropout, with heads of at
    most ``VARLEN_ATTENTION_MAX_HEAD_DIM`` dimensions. A sliding window (``window``) and fewer key
    and value heads than query heads (``grouped``) need the arguments that ``varlen_attn`` takes
    in PyTorch 2.13 and lacks in 2.10.
    """

    reasons: list[str] = []
    if device.type not in VARLEN_ATTENTION_DEVICE_TYPES:
        allowed = " and ".join(VARLEN_ATTENTION_DEVICE_TYPES)
        reasons.append(
            f"it runs on a {device.type} device, and the variable-length kernel runs on {allowed} devices only"
        )
    if dtype not in VARLEN_ATTENTION_DTYPES:
        allowed = " and ".join(str(allowed_dtype).removeprefix("torch.") for allowed_dtype in VARLEN_ATTENTION_DTYPES)
        reasons.append(
            f"it computes in {str(dtype).removeprefix('torch.')}, and the variable-length kernel takes {allowed} only"
        )
    if dropout_p != 0.0:
        reasons.append(f"it trains with attention dropout {dropout_p}, which the variable-length kernel does not apply")
    if head_dim > VARLEN_ATTENTION_MAX_HEAD_DIM:
        reasons.append(
            f"its heads have {head_dim} dimensions, and the variable-length kernel takes at most "
            f"{VARLEN_ATTENTION_MAX_HEAD_DIM}"
        )
    if window is not None and "window_size" not in VARLEN_ATTENTION_ARGUMENTS:
        reasons.append(f"it has a sliding window, which varlen_attn of PyTorch {torch.__version__} does not take")
    if grouped and "enable_gqa" not in VARLEN_ATTENTION_ARGUMENTS:
        reasons.append(
            "it has fewer key and value heads than query heads, which varlen_attn of PyTorch "
            f"{torch.__version__} does not take"
        )
    return reasons


def varlen_document_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    boundaries: Tensor,
    longest: int,
    *,
    window: int | None = None,
) -> Tensor:
    """Attend from ``query``, ``(batch, heads, T, head_dim)``, causally within each document of rows that pack documents.

    ``key`` and ``value`` are ``(batch, kv_heads, T, head_dim)`` in the query's dtype, with
    ``kv_heads`` dividing ``heads``. ``boundaries``, ``(N + 1,)`` in int32, says where each of the
    ``N`` documents starts among the ``batch * T`` tokens of the rows one after another (see
    :func:`~neubau.utils.document_boundaries`), and ``longest`` is the length of the longest
    document or a bound above it, such as ``T``. A query sees the keys of its document up to its
    own position, and with ``window`` only the last ``window`` of them. Returns ``(batch, heads,
    T, head_dim)``, the same as scaled dot-product attention with that mask, up to rounding.
    PyTorch's ``varlen_attn`` computes it, a flash kernel that reads no mask: see
    :func:`varlen_attention_obstacles` for where it runs.
    """

    batch, seq_len = query.shape[0], query.shape[2]  # as they are, symbolic when traced for any size
    grouped = int(query.shape[1]) != int(key.shape[1])
    # How the installed varlen_attn takes the causal order, the window and grouped heads
    options: dict[str, Any] = {}
    if "window_size" in VARLEN_ATTENTION_ARGUMENTS:
        # (left, right): the keys before and after a query that it sees, -1 for all of them
        options["window_size"] = (-1 if window is None else window - 1, 0)
    elif window is None:
        options["is_causal"] = True
    else:
        raise ValueError(f"varlen_attn of PyTorch {torch.__version__} takes no sliding window, got window={window}")
    if "enable_gqa" in VARLEN_ATTENTION_ARGUMENTS:
        options["enable_gqa"] = grouped
    elif grouped:
        raise ValueError(
            f"varlen_attn of PyTorch {torch.__version__} needs as many key and value heads as query heads, "
            f"got {int(key.shape[1])} and {int(query.shape[1])}"
        )

    # (batch, heads, T, head_dim) -> (batch * T, heads, head_dim): the rows one after another,
    # each tensor in one block of memory
    tokens = [states.transpose(1, 2).flatten(0, 1).contiguous() for states in (query, key, value)]
    # Called through a name without a signature: the arguments differ between PyTorch's releases
    kernel: Callable[..., Any] = varlen_attn
    attended = kernel(*tokens, boundaries, boundaries, longest, longest, **options)
    assert isinstance(attended, Tensor)
    return attended.unflatten(0, (batch, seq_len)).transpose(1, 2)


__all__ = [
    "ATTENTION_KERNELS",
    "FLEX_ATTENTION_DEVICE_TYPES",
    "KERNEL_NAMES",
    "VARLEN_ATTENTION_ARGUMENTS",
    "VARLEN_ATTENTION_DEVICE_TYPES",
    "VARLEN_ATTENTION_DTYPES",
    "VARLEN_ATTENTION_MAX_HEAD_DIM",
    "AttentionKernel",
    "KERNEL_FALLBACK_WARNINGS",
    "AttentionKernelFallbackWarning",
    "FlexAttentionFallbackWarning",
    "VarlenAttentionFallbackWarning",
    "block_mask_of",
    "cached_block_mask",
    "flex_attention_obstacles",
    "flex_sequence_attention",
    "sequence_block_mask",
    "use_flex_attention",
    "validate_attention_kernel",
    "varlen_attention_obstacles",
    "varlen_document_attention",
]
