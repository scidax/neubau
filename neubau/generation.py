"""Key-value caching and text generation for causal networks.

A :class:`KVCache` keeps the keys and values that the causal attention layers of a network
computed for earlier positions, so that the network runs on new tokens only: a batch of
prompts once, then one token per sequence and call. :func:`generate` extends a batch of
prompts with a cache, or without one, greedily or by sampling.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import itertools
import math
from numbers import Integral, Real
from typing import Any, Literal, NoReturn, cast, overload

import torch
import torch._inductor.config as inductor_config
from torch import Tensor

from neubau.constants import WILDCARD_DIM
from neubau.network import Network
from neubau.node_types.attention import CrossAttentionNode, MultiHeadAttentionNode, SelfAttentionNode
from neubau.node_types.base_node import (
    _RUN_STATE,
    Node,
    _PassRunSettings,
    _record_run_settings,
    applying_no_capacity_limits,
    counting_no_statistics,
    validate_right_padded,
)
from neubau.node_types.composite import CompositeNode
from neubau.node_types.embeddings import PositionalEncodingNode
from neubau.node_types.io import InputNode, OutputNode
from neubau.node_types.pooling import MaskedTokenMeanPoolNode
from neubau.node_types.transformer_blocks import CausalEncoderLayer, DecoderLayer, EncoderLayer
from neubau.quantization import QuantizedLinear
from neubau.utils import _is_traced, make_causal_mask, walk_child_nodes

# Node types that combine positions without a cache; a network with one cannot run with a cache.
# Causal encoder layers, population layers included, are encoder layers that take the cache.
_POSITION_MIXING_TYPES = (
    EncoderLayer,
    DecoderLayer,
    MultiHeadAttentionNode,
    SelfAttentionNode,
    CrossAttentionNode,
    MaskedTokenMeanPoolNode,
)

# The most sequences for which an uncompiled cache on a CUDA device steps its mixtures with the
# fixed dispatch (see KVCache.compile). Each expert's block then holds at most this many rows,
# and a matrix multiplication of so few rows takes about as long as reading the expert's weights,
# which the other dispatches do as well.
_EAGER_FIXED_DISPATCH_MAX_BATCH = 128


class KVCache:
    """Keys and values of a causal network's attention layers, so that it runs on new tokens only.

    ``KVCache(network, batch_size=B, max_len=L)`` allocates, for every
    :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer` of ``network``
    (population layers included), a key and a value buffer of shape
    ``(B, num_kv_heads, L, head_dim)``, with only the key and value heads of a layer with
    grouped-query attention, and ``lengths``, a ``(B,)`` tensor with the number of
    positions each sequence holds. ``cache.network`` is a network over the same nodes whose
    inputs take any sequence length, and it runs them with the cache: it sets the run setting
    ``kv_cache``. Each call of it takes the next tokens of every sequence, the prompts first
    and then one token per sequence, and returns outputs for those tokens only, equal up to
    rounding to the outputs of the whole sequence at their positions:

    - positional encodings continue from each sequence's length, and so do the rotary positions
      of causal layers;
    - each causal layer writes the keys and values of the new tokens at their positions and
      attends from each new token to the cached positions up to its own;
    - a sparse mixture applies no capacity limit (see
      :class:`~neubau.node_types.moe.SparseTopKMoELayerNode`), since a limit counts the tokens
      of one call. A model with a capacity limit therefore generates what the whole sequence
      computes with ``capacity_factor=0``.

    Padding is on the right, with per-sequence lengths. The new tokens of sequence ``b`` take
    positions ``lengths[b]``, ``lengths[b] + 1`` and so on, and padding in a call must follow
    the sequence's real tokens, as in a right-padded training batch; the causal order then
    keeps it from every real token. After a call each length grows by the sequence's real
    tokens in the call, not by its padding, so the next real token overwrites a padded
    position. Prompts of different lengths form one right-padded batch, and a sequence that
    has stopped keeps its row with padding in later calls, so every call has the same shapes.
    Left padding would shift the positions of shorter prompts, which a model with absolute
    positions cannot take.

    The buffers have their full size from the start, so every one-token call has the same
    shapes, and a network compiled once (:meth:`compile`) serves every step. In eager mode a
    call that does not fit into ``max_len`` raises ``ValueError``, and so does a prompt with a
    real token after padding. Both checks read tensors on the host, so they are skipped while
    ``torch.compile`` traces the network, as neubau's other content checks are: a compiled
    call is not checked. :func:`generate` sizes its cache so that every call fits into
    ``max_len``.

    Cached calls must not compute gradients: run them under ``torch.no_grad()``, otherwise a
    layer raises ``ValueError``. Dropout acts in training mode, so call ``network.eval()``
    first unless it is wanted. ``cache.network`` runs its nodes with the run settings that
    ``network`` had when the cache was made, and ``kv_cache``, and leaves the values the nodes
    hold as they are, so the nodes run as before outside its calls. ``network`` itself is not
    changed, and the cache is never saved. The cache runs the nodes and connections ``network``
    has when it is made: after a change of them, such as by
    :func:`~neubau.growing.deepen_network` or :func:`~neubau.transformations.replace_node`,
    make a new cache, as :func:`generate` refuses the old one. Changes of the nodes' weights or
    modules, such as by :func:`~neubau.quantization.quantize`, need none. The buffers are on
    the devices of the layers' weights when the cache is made, in their dtype or in ``dtype``,
    for example ``torch.bfloat16`` under autocast.

    With ``dtype=torch.int8`` (``cache.quantized``) the cache keeps keys and values in 8 bits:
    each vector of ``head_dim`` keys or values of a position and head is stored as ``int8``
    values with one scale in the dtype of the layer's weights, its largest magnitude over 127
    rounded up to that dtype, and multiplied back by it when a layer attends. A vector then takes ``head_dim + s`` bytes
    for scales of ``s`` bytes instead of ``head_dim * e`` in a dtype of ``e`` bytes: 51.6 % of
    bfloat16 with heads of 64 dimensions, as GPT-2's, and 26.6 % of float32 (:attr:`nbytes`
    gives the total). Rounding moves each key and value by at most half a step of its scale
    (the product is then rounded to the weights' dtype, as the keys and values were), and the
    logits by less than 1 % of their range in the tests. The layers attend to the
    keys and values multiplied back, a copy of the whole buffer in each call, so the cache saves
    memory, not time.

    Call ``cache.network`` directly, and compile it with :meth:`compile`. A network sets its
    run settings only when it runs as the outermost network, so called inside another
    network's forward pass, ``cache.network`` would run without the cache, and it raises
    ``ValueError``. Wrapped with ``torch.compile(cache.network)``, it raises ``ValueError``
    while PyTorch traces it, since the wrapper would compile prompts and steps alike and step
    with the mixtures' own dispatch: with ``fullgraph=True`` PyTorch reports the error, and
    otherwise PyTorch runs the frames that raised it without compiling them.

    With ``rolling_windows=True`` a layer with a ``sliding_window`` shorter than ``max_len``
    keeps only the positions its window can reach, in a rolling buffer of
    ``sliding_window + 1`` positions instead of ``max_len``: position ``p`` goes to
    ``p % sliding_window``, where it takes the place of position ``p - sliding_window``, which
    no later token sees, and the last position takes what a call need not keep, such as its
    padding. A one-token call writes its keys and values and attends to the buffer; a call of
    more tokens, such as a prompt longer than the window, attends to the buffer as it was and
    to its own keys and values, and then keeps the last ``sliding_window`` positions of each
    sequence. The outputs are those of a buffer of ``max_len`` positions, up to rounding, and
    the other layers keep buffers of ``max_len``. Layers with a rolling buffer attend with
    ``scaled_dot_product_attention`` in every call, compiled one-token steps on CUDA devices
    included (see :meth:`compile`).

    With ``block_size``, the cache is paged: sequences of different lengths share the memory of
    the keys and values. Each layer without a rolling buffer keeps a pool of ``num_blocks``
    blocks of ``block_size`` positions instead of ``max_len`` positions per sequence, and one
    block more for padding (below): ``(num_blocks + 1, num_kv_heads, block_size, head_dim)``,
    as :attr:`nbytes` counts. ``block_table``, ``(batch_size,
    ceil(max_len / block_size))``, says which block of the pools holds each sequence's
    positions from ``j * block_size`` on; all layers use the same table. A call hands each
    sequence the free blocks that the positions of its real tokens need, and :meth:`reset`
    takes them back, all of them or those of some rows, so the pools need room for the
    positions the sequences hold together rather than for ``batch_size * max_len``:
    ``num_blocks`` defaults to the latter, in blocks, and a smaller one saves the difference.
    Padding takes no blocks: a padded position that no block of its sequence holds goes to a
    block that no sequence holds, so a sequence that stopped, or a short prompt in a batch of
    longer ones, takes no blocks for its padding. ``free_blocks`` counts the blocks left. The
    blocks are handed out on the device, without reading anything on the host, so compiled
    steps keep their shapes and can run as CUDA graphs. In eager mode a call for which too few
    blocks are free raises ``ValueError`` before any layer writes. A compiled call is not
    checked: one that runs out of blocks overwrites blocks of other sequences, which makes the
    outputs wrong without an error, and leaves ``free_blocks`` negative. The next eager call
    then raises ``ValueError``, so give a compiled cache the blocks its calls need;
    :func:`generate` checks before every call that the free blocks hold the positions it adds,
    and preempts sequences where they do not, so it never runs out. Each layer attends to its
    sequences' blocks gathered into the layout of an unpaged buffer, ``(batch_size,
    num_kv_heads, max_len, head_dim)``, which exists for one layer at a time, so the outputs are
    those of an unpaged cache, at the real tokens: padding attends to what other sequences'
    padding wrote.

    With ``documents=True`` a row may hold several documents one after another, as packed
    batches do (see :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`), and calls
    may pass a document index, an integer ``(batch, seq_len)`` tensor, to a network with the
    ``documents`` input. The cache keeps each cached position's document and the position where
    that document starts. A call's first token continues its row's last document if its index
    equals that document's and the row holds positions, and starts a new document otherwise; a
    later token starts one where its index differs from the token's before it, and a call
    without an index continues each row's last document throughout. Each new token attends to
    the positions of its own document up to its own, and learned, sinusoidal and rotary
    positions count from its document's start, so each document computes what it would alone and
    the outputs are those of the whole packed row without a cache, up to rounding. This holds for
    paged and rolling buffers, after :meth:`truncate` and :meth:`reset` and within
    :meth:`for_rows`. Cached prompts attend with flex attention under ``attention_kernel="flex"``
    as without documents; compiled one-token steps attend with scaled dot-product attention,
    not the flex decoding kernel (see :meth:`compile`). Each document's tokens must be consecutive in
    its row, as :func:`~neubau.utils.document_positions` requires. Without ``documents=True`` a
    call with a document index raises ``ValueError``.

    A cache of a sharded network (:func:`~neubau.distributed.shard_network`) runs the nodes
    through the network's FSDP units, which gather each node's weights around its call, as
    the network's own calls do, and gathers the weights the network shards itself, such as a
    tied token embedding, around each of its calls. Make it after sharding, on every process:
    each process extends its own prompts, and all of them must call the cache's network
    equally often, since each call gathers weights from all of them. :func:`generate` stops
    early on a process whose sequences have all stopped, so give the processes the same
    ``max_new_tokens`` and no ``stop_token``, or prompts that stop together. Continuous
    batching (fewer rows than prompts), a paged cache too small for every sequence at its longest
    and ``continuation`` also make the number of calls depend on each process's prompts, so give a
    sharded network's cache a row for every prompt and, when paged, blocks for every sequence at
    its longest, and no ``continuation``.

    A row can start a new sequence while the others go on: :meth:`reset` with ``rows`` empties
    some rows, and calls inside :meth:`for_rows` run for some rows only, such as the prompts
    of the new sequences. :func:`generate` batches continuously this way. :meth:`truncate`
    shortens the sequences, which :func:`generate` does to drop the tokens that a draft
    network proposed and the network did not keep. :meth:`copy_rows` gives rows the positions
    of other rows, so that several continuations of one context share its pass.

    Copying a node or network does not copy its cache: the copy holds the same cache, which
    has buffers for the original layers only, so a copy of ``cache.network`` raises
    ``ValueError`` when it runs. Make a new cache from a copied network, and give no copy the
    original's cache: the buffers go by the layers' object IDs, which ``copy.deepcopy`` keeps.
    For the same reason a cache refuses a network that holds a layer and its deep copy; copy
    layers with ``Node.clone()``, which gives them new IDs.

    ``network`` may contain no other node that combines positions, such as a non-causal
    encoder layer or an attention node, and it may run each causal layer once only. Every
    :class:`~neubau.node_types.embeddings.PositionalEncodingNode` needs ``max_len >= L``. A
    composite node needs an inner network whose inputs take any length; the inner inputs of
    one that :meth:`~neubau.network.Network.lock` made in a network of fixed length have that
    length, so a cache refuses it, and ``generate(..., use_cache=False)`` runs such a network.
    """

    def __init__(
        self,
        network: Network,
        *,
        batch_size: int,
        max_len: int,
        dtype: torch.dtype | None = None,
        rolling_windows: bool = False,
        block_size: int | None = None,
        num_blocks: int | None = None,
        documents: bool = False,
    ) -> None:
        """Allocate a cache for ``batch_size`` sequences of up to ``max_len`` positions each, paged with ``block_size``."""

        if not isinstance(network, Network):
            raise ValueError(f"KVCache needs a Network, got {type(network).__name__}")
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise ValueError(f"KVCache dtype must be a torch.dtype or None, got {dtype!r}")
        if dtype is not None and not dtype.is_floating_point and dtype != torch.int8:
            raise ValueError(
                f"KVCache dtype must be a floating dtype, or torch.int8 for keys and values in 8 bits, got {dtype}"
            )
        # 8 bits per key and value, with a scale per position and head
        self.quantized = dtype == torch.int8
        if not isinstance(rolling_windows, bool):
            raise ValueError(f"KVCache rolling_windows must be True or False, got {rolling_windows!r}")
        self.rolling_windows = rolling_windows
        if not isinstance(documents, bool):
            raise ValueError(f"KVCache documents must be True or False, got {documents!r}")
        # Whether rows may hold several documents, whose starts the cache keeps
        self.documents = documents
        self.batch_size = _validate_count("batch_size", batch_size, minimum=1)
        self.max_len = _validate_count("max_len", max_len, minimum=1)
        # Paging: None for buffers of max_len positions per sequence
        self.block_size = None if block_size is None else _validate_count("block_size", block_size, minimum=1)
        self._blocks_per_sequence = 0 if self.block_size is None else -(-self.max_len // self.block_size)
        if self.block_size is None and num_blocks is not None:
            raise ValueError("KVCache num_blocks needs a block_size")
        self.num_blocks = (
            self.batch_size * self._blocks_per_sequence
            if num_blocks is None
            else _validate_count("num_blocks", num_blocks, minimum=1)
        )
        # Whether release gave the buffers back
        self.released = False
        self.source = network
        if network._structure_dirty:
            network._update_graph_state(strict=True)
        # The nodes and connections the cache serves, which generate checks the network still has
        self._source_graph = _graph_of(network)
        layers = self._cached_layers()
        self._layers = layers
        self.network: Network = _CachedNetwork(network, self)

        # Buffers per layer, in the order the network runs the layers
        self._slots: dict[str, int] = {}
        self._keys: list[Tensor] = []
        self._values: list[Tensor] = []
        # In 8 bits: the scales of the keys and values of each position and head, (..., 1),
        # in the dtype of the layer's weights; empty otherwise
        self._key_scales: list[Tensor] = []
        self._value_scales: list[Tensor] = []
        # The window of each layer with a rolling buffer, None for a buffer of max_len positions
        self._windows: list[int | None] = []
        for slot, layer in enumerate(layers):
            weight = _projection_weight(layer)
            window = layer.sliding_window
            rolls = rolling_windows and window is not None and window < self.max_len
            self._windows.append(window if rolls else None)
            # Grouped-query attention caches its key and value heads only, not their copies per query head
            positions = window + 1 if rolls and window is not None else self.max_len
            shape: tuple[int, ...] = (self.batch_size, layer.num_kv_heads, positions, layer.head_dim)
            if self.block_size is not None and not rolls:
                # A pool of blocks, and one more that no sequence holds, for the table's empty entries
                shape = (self.num_blocks + 1, layer.num_kv_heads, self.block_size, layer.head_dim)
            # Zeros, not empty memory: masked positions must hold finite values, since a masked
            # NaN value would still spread through the attention weights' zeros
            buffer_dtype = weight.dtype if dtype is None else dtype
            self._keys.append(torch.zeros(shape, dtype=buffer_dtype, device=weight.device))
            self._values.append(torch.zeros(shape, dtype=buffer_dtype, device=weight.device))
            scale_shape = (*shape[:-1], 1) if self.quantized else (0,)
            self._key_scales.append(torch.zeros(scale_shape, dtype=weight.dtype, device=weight.device))
            self._value_scales.append(torch.zeros(scale_shape, dtype=weight.dtype, device=weight.device))
            self._slots[str(layer.object_id)] = slot
        device = _projection_weight(layers[0]).device
        self.lengths = torch.zeros(self.batch_size, dtype=torch.long, device=device)
        self._key_positions = torch.arange(self.max_len, device=device)
        # With documents: each position's document index and the position where its document
        # starts, of which a call reads those of each row's last position; empty otherwise
        document_shape = (self.batch_size, self.max_len) if documents else (0,)
        self._document_ids = torch.zeros(document_shape, dtype=torch.long, device=device)
        self._document_starts = torch.zeros(document_shape, dtype=torch.long, device=device)
        # Paging: the block of each sequence's positions from j * block_size on, num_blocks for
        # none, with a last column that takes the writes of entries without a new block; how
        # many blocks each sequence holds; and how many are free, blocks 0 to free_count - 1, as
        # blocks come back all at once on reset
        self._block_table = torch.full(
            (self.batch_size, self._blocks_per_sequence + 1), self.num_blocks, dtype=torch.long, device=device
        )
        self._held_blocks = torch.zeros(self.batch_size, dtype=torch.long, device=device)
        self._free_count = torch.tensor(self.num_blocks, device=device)
        # The free blocks, the first free_count entries of a stack from which calls take the top
        # ones; reset(rows) pushes the blocks of those rows. The last entry takes the pushes of
        # entries that are no block, since index_put_ writes every entry of its index
        self._free_stack = torch.arange(self.num_blocks + 1, device=device)
        # The rows of the cache that the calls run for, within for_rows, or None for all rows
        self._call_rows: Tensor | None = None
        # Whether a layer keeps a pool of blocks, so that each call hands out the blocks it needs
        self._has_pools = self.block_size is not None and any(window is None for window in self._windows)
        # The slot the next layer appends to, checked in calls that run eagerly throughout
        self._next_slot = 0
        self._checks_turns = True
        # Whether one-token calls take the fixed dispatch without compiling too (see compile)
        self._eager_fixed_dispatch = device.type == "cuda" and self.batch_size <= _EAGER_FIXED_DISPATCH_MAX_BATCH
        # The attention kernel of compiled one-token steps on CUDA devices (see compile)
        self.decode_attention = "flex"
        # Whether calls of more than one token per sequence, such as prompts, run compiled too (see compile)
        self.compiles_prompts = False
        # The numbers of tokens per sequence of the calls of all rows that a compiled cache runs as
        # steps: one, and within _steps_of those of generate's calls with a draft
        self._step_lengths: tuple[int, ...] = (1,)
        # Whether the compiled calls run with Inductor's coordinate-descent tuning (see compile)
        self.tunes_steps = False

    def _cached_layers(self) -> list[CausalEncoderLayer]:
        """Return the causal layers of the network in the order it runs them, after checking its nodes."""

        layers: list[CausalEncoderLayer] = []
        for node_key in self.source.execution_order or []:
            for node in _nodes_in_run_order(self.source.nodes[node_key]):
                if isinstance(node, CausalEncoderLayer):
                    if any(layer is node for layer in layers):
                        raise ValueError(
                            f"KVCache: network {self.source.name!r} runs the causal layer {node.name!r} more than "
                            "once, which a cache does not support"
                        )
                    layers.append(node)
                elif isinstance(node, _POSITION_MIXING_TYPES):
                    raise ValueError(
                        f"KVCache: node {node.name!r} ({type(node).__name__}) of network {self.source.name!r} "
                        "combines positions without a cache, so the network cannot run with one"
                    )
                elif isinstance(node, PositionalEncodingNode) and node.max_len < self.max_len:
                    raise ValueError(
                        f"KVCache: PositionalEncodingNode {node.name!r} encodes at most max_len={node.max_len} "
                        f"positions, fewer than the cache's max_len={self.max_len}"
                    )
        if not layers:
            raise ValueError(f"KVCache: network {self.source.name!r} has no causal encoder layer to cache")
        # The buffers go by object ID, which copy.deepcopy keeps and Node.clone renews
        names: dict[str, str] = {}
        for layer in layers:
            if str(layer.object_id) in names:
                raise ValueError(
                    f"KVCache: the causal layers {names[str(layer.object_id)]!r} and {layer.name!r} of network "
                    f"{self.source.name!r} have one object ID, as a deep copy of a layer has; copy layers with "
                    "Node.clone(), which gives a new one"
                )
            names[str(layer.object_id)] = str(layer.name)
        return layers

    def __repr__(self) -> str:
        """Return the cache's network, sizes, number of layers and, where set, its rolling and paging options."""

        in_8_bits = ", dtype=torch.int8" if self.quantized else ""
        rolling = ", rolling_windows=True" if self.rolling_windows else ""
        paged = "" if self.block_size is None else f", block_size={self.block_size}, num_blocks={self.num_blocks}"
        documents = ", documents=True" if self.documents else ""
        return (
            f"KVCache(network={self.source.name!r}, batch_size={self.batch_size}, max_len={self.max_len}, "
            f"layers={len(self._keys)}{in_8_bits}{rolling}{paged}{documents})"
        )

    @property
    def block_table(self) -> Tensor:
        """Return the block of the pools that holds each sequence's positions from ``j * block_size`` on, ``num_blocks`` for none."""

        return self._block_table[:, : self._blocks_per_sequence]

    @property
    def nbytes(self) -> int:
        """Return how many bytes the keys and values take, with their scales in 8 bits."""

        buffers = (*self._keys, *self._values, *self._key_scales, *self._value_scales)
        return sum(buffer.numel() * buffer.element_size() for buffer in buffers)

    @property
    def free_blocks(self) -> int:
        """Return how many blocks of a paged cache are free, which reads a tensor on the host.

        Negative after a compiled call ran out of blocks, until :meth:`reset`.
        """

        return int(self._free_count)

    def __deepcopy__(self, memo: dict[int, Any]) -> KVCache:
        """Return the cache itself, so that copying a node or network that holds it copies no buffers."""

        return self

    def release(self) -> None:
        """Give the buffers back at once; the cache then runs no more calls.

        A cache and its network refer to each other, so Python frees a cache that nothing else
        holds only when its cycle collector next runs, and the buffers stay allocated until
        then: several caches made one after the other, one per batch, add up, most of all on a
        GPU. ``release`` frees the keys and values of every layer, with their scales and the
        document index, and leaves the lengths and the block table. A released cache raises
        ``ValueError`` when its network is called; releasing it again does nothing. The cache is
        also a context manager that releases on the way out, and :func:`generate` releases the
        caches it makes itself.
        """

        if self.released:
            return
        self.released = True
        # Emptied in place, so that whatever else refers to the lists holds no buffer either
        for buffers in (self._keys, self._values, self._key_scales, self._value_scales):
            buffers.clear()
        self._document_ids = self._document_ids.new_zeros((0,))
        self._document_starts = self._document_starts.new_zeros((0,))

    def __enter__(self) -> KVCache:
        """Return the cache, which the end of the ``with`` block releases."""

        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the cache (see :meth:`release`)."""

        self.release()

    def reset(self, rows: Tensor | Sequence[int] | None = None) -> None:
        """Empty the cache for new sequences, or with ``rows`` only those rows, which then hold no positions.

        The buffers keep their size, and a paged cache gets the blocks of the emptied rows back
        for any sequence to take. The other rows keep their positions, so a sequence that stops
        can give its row to a new one while the others go on (see :meth:`for_rows`). ``rows``
        holds distinct row indices. Emptying some rows of a paged cache whose compiled calls ran
        out of blocks raises ``ValueError``; emptying all of it starts it afresh.
        """

        if rows is None:
            self.lengths.zero_()
            self._next_slot = 0
            self._block_table.fill_(self.num_blocks)
            self._held_blocks.zero_()
            self._free_count.fill_(self.num_blocks)
            self._free_stack.copy_(torch.arange(self.num_blocks + 1, device=self._free_stack.device))
            return
        row_index = self._validate_rows(rows, "reset")
        if self.block_size is not None:
            self._check_blocks()
            self._give_back_blocks(row_index)
        self.lengths.index_fill_(0, row_index, 0)

    def _give_back_blocks(self, row_index: Tensor) -> None:
        """Push the blocks that the rows ``row_index`` of a paged cache hold onto the stack of free blocks."""

        # Each row's blocks are the first held[b] entries of its table row
        held = self._held_blocks[row_index]  # (rows,)
        order = torch.arange(self._blocks_per_sequence, device=held.device)
        pushed = order < held[:, None]  # (rows, blocks per sequence)
        destination = self._free_count + (torch.cumsum(held, dim=0) - held)[:, None] + order
        blocks = self._block_table[row_index, : self._blocks_per_sequence]
        self._free_stack.index_put_(
            (torch.where(pushed, destination, self.num_blocks),), torch.where(pushed, blocks, self.num_blocks)
        )
        self._free_count.add_(held.sum())
        self._block_table.index_fill_(0, row_index, self.num_blocks)
        self._held_blocks.index_fill_(0, row_index, 0)

    def copy_rows(self, sources: Tensor | Sequence[int], targets: Tensor | Sequence[int]) -> None:
        """Give row ``targets[i]`` the positions of row ``sources[i]``, which keeps them.

        Each target then holds the keys and values, the length and, with ``documents=True``, the
        documents of its source in place of its own, so the next calls continue the source's
        sequence in both rows. A source may be given several times. Several continuations of
        one context then share its pass: the context runs in one row (:meth:`for_rows`), each
        further continuation gets a copy of that row, and one call of all rows takes the
        continuations. ``targets`` holds distinct row indices. Every row is read before any is
        written, so a row may be a source and a target: ``copy_rows(parents, range(batch_size))``
        reorders the rows as beam search does after a step.

        A layer with a rolling buffer (see ``rolling_windows``) copies its buffer, and a cache in
        8 bits the scales with the keys and values. In a paged cache each target gives back the
        blocks it holds and takes free ones for the positions its source holds, whose blocks are
        copied, so every row keeps blocks of its own. Too few free blocks for that raise
        ``ValueError`` before any row changes, and so does a paged cache whose compiled calls ran
        out of blocks. The buffers are written in place, so compiled steps keep their graphs;
        the copy itself reads the lengths on the host.
        """

        # Validate inputs
        source_index = self._validate_rows(sources, "copy_rows", argument="sources", distinct=False)
        target_index = self._validate_rows(targets, "copy_rows", argument="targets")
        if source_index.shape != target_index.shape:
            raise ValueError(
                f"KVCache.copy_rows needs one source for each target, got {int(source_index.shape[0])} sources and "
                f"{int(target_index.shape[0])} targets"
            )
        lengths = self.lengths.index_select(0, source_index)
        longest = int(lengths.max())

        # Blocks of their own for the targets of a paged cache
        if self._has_pools:
            self._copy_blocks(source_index, target_index, lengths)

        # The rows of the buffers that hold one row per sequence, up to the sources' positions
        for slot, window in enumerate(self._windows):
            if window is None and self.block_size is not None:
                continue
            positions = longest if window is None else window + 1
            buffers = [self._keys[slot], self._values[slot]]
            if self.quantized:
                buffers += [self._key_scales[slot], self._value_scales[slot]]
            for buffer in buffers:
                _copy_entries(buffer[:, :, :positions], source_index, target_index)
        if self.documents:
            _copy_entries(self._document_ids[:, :longest], source_index, target_index)
            _copy_entries(self._document_starts[:, :longest], source_index, target_index)

        # Update state
        self.lengths.index_copy_(0, target_index, lengths)

    def _copy_blocks(self, source_index: Tensor, target_index: Tensor, lengths: Tensor) -> None:
        """Give the rows ``target_index`` of a paged cache copies of the blocks that hold their sources' positions.

        ``lengths`` are the sources' lengths, ``(rows,)``. A source's blocks past its length,
        which :meth:`truncate` leaves it, are not copied.
        """

        block_size, blocks = cast(int, self.block_size), self._blocks_per_sequence
        self._check_blocks()
        needed = torch.div(lengths + block_size - 1, block_size, rounding_mode="floor")  # (rows,)
        free = int(self._free_count) + int(self._held_blocks[target_index].sum())
        if int(needed.sum()) > free:
            raise ValueError(
                f"KVCache.copy_rows: the copies need {int(needed.sum())} blocks, and {free} of {self.num_blocks} are "
                "free once the targets give theirs back; make a cache with more num_blocks, or reset rows"
            )
        # The sources' blocks are read before the targets, which may be sources too, give theirs back
        copied = torch.arange(blocks, device=needed.device) < needed[:, None]  # (rows, blocks per sequence)
        source_blocks = self._block_table[source_index, :blocks][copied]
        self._give_back_blocks(target_index)
        self._take_blocks(target_index, torch.zeros_like(needed), needed, most=blocks)
        target_blocks = self._block_table[target_index, :blocks][copied]
        for slot, window in enumerate(self._windows):
            if window is not None:
                continue
            buffers = [self._keys[slot], self._values[slot]]
            if self.quantized:
                buffers += [self._key_scales[slot], self._value_scales[slot]]
            for pool in buffers:
                _copy_entries(pool, source_blocks, target_blocks)

    @contextlib.contextmanager
    def for_rows(self, rows: Tensor | Sequence[int]) -> Iterator[None]:
        """Run the calls of ``cache.network`` inside for these rows of the cache only.

        The inputs of such a call hold ``len(rows)`` sequences, the ``i``-th of which continues
        row ``rows[i]``; the other rows keep their positions. A sequence that takes the row of
        one that stopped (see :meth:`reset`) has its prompt run this way while the others
        generate in calls of all rows. These calls run as prompts do, eagerly or with the
        compiled prompts (see :meth:`compile`), whatever their length, so that the compiled
        steps keep their shapes. ``rows`` holds distinct row indices.
        """

        row_index = self._validate_rows(rows, "for_rows")
        previous = self._call_rows
        self._call_rows = row_index
        try:
            yield
        finally:
            self._call_rows = previous

    @contextlib.contextmanager
    def _steps_of(self, length: int) -> Iterator[None]:
        """Run the calls of all rows with ``length`` tokens per sequence as steps inside, as one-token calls run.

        Compiled, such a call takes a graph of its own fixed shape and the fixed dispatch, instead
        of running as a prompt; :func:`generate` runs the calls of a fixed length that decoding
        with a draft makes this way.
        """

        previous = self._step_lengths
        self._step_lengths = tuple(sorted({*previous, length}))
        try:
            yield
        finally:
            self._step_lengths = previous

    def _validate_rows(
        self, rows: Tensor | Sequence[int], caller: str, *, argument: str = "rows", distinct: bool = True
    ) -> Tensor:
        """Return ``rows`` as a ``(rows,)`` tensor of indices on the cache's device, after checking them.

        ``argument`` is the name the caller gives them; ``distinct=False`` lets a row come more than once.
        """

        if isinstance(rows, Tensor):
            if rows.ndim != 1 or rows.dtype.is_floating_point or rows.dtype == torch.bool:
                raise ValueError(
                    f"KVCache.{caller} needs {argument} as a 1-D tensor of integers, got a {rows.dtype} tensor of "
                    f"shape {list(rows.shape)}"
                )
            values = [int(row) for row in rows.tolist()]
        elif isinstance(rows, Sequence) and not isinstance(rows, str):
            values = list(rows)
        else:
            raise ValueError(f"KVCache.{caller} needs {argument} as a sequence of integers, got {type(rows).__name__}")
        if not values or any(
            isinstance(row, bool) or not isinstance(row, Integral) or not 0 <= int(row) < self.batch_size
            for row in values
        ):
            raise ValueError(
                f"KVCache.{caller} needs {argument} as integers in [0, {self.batch_size}), at least one, got {values}"
            )
        if distinct and len(set(values)) != len(values):
            raise ValueError(f"KVCache.{caller} needs distinct {argument}, got {values}")
        return torch.tensor([int(row) for row in values], dtype=torch.long, device=self.lengths.device)

    def truncate(self, lengths: Tensor) -> None:
        """Shorten each sequence to ``lengths[b]`` positions, ``(batch,)``, so that the next call continues from there.

        The positions past them stay in the buffers until later calls write over them, and no
        call sees them meanwhile, as each new token sees the positions up to its own. A paged
        cache keeps their blocks for the positions the sequence writes again. This takes back
        the tokens that a draft proposed and the network did not keep (see :func:`generate`). A
        cache with rolling buffers (see ``rolling_windows``) writes over positions that a
        shorter sequence would need again, so it raises ``ValueError``; so do, in eager mode,
        lengths that are negative or longer than the sequences.
        """

        if any(window is not None for window in self._windows):
            raise ValueError(
                "KVCache.truncate: layers with a rolling buffer have written over positions that a shorter sequence "
                "would need again; make the cache with rolling_windows=False"
            )
        if (
            not isinstance(lengths, Tensor)
            or tuple(lengths.shape) != (self.batch_size,)
            or lengths.dtype.is_floating_point
            or lengths.dtype == torch.bool
        ):
            got = (
                f"a {lengths.dtype} tensor of shape {list(lengths.shape)}"
                if isinstance(lengths, Tensor)
                else type(lengths).__name__
            )
            raise ValueError(f"KVCache.truncate needs lengths as a ({self.batch_size},) tensor of integers, got {got}")
        if not _is_traced() and bool(((lengths < 0) | (lengths > self.lengths)).any()):
            raise ValueError(
                f"KVCache.truncate needs lengths from 0 to those the sequences hold, {self.lengths.tolist()}, got "
                f"{lengths.tolist()}"
            )
        self.lengths.copy_(lengths)

    def call_lengths(self) -> Tensor:
        """Return how many positions each sequence of the current call holds, ``(batch,)``.

        That is ``lengths``, or within :meth:`for_rows` the lengths of those rows. The causal
        layers read it, rather than ``lengths``, wherever they need the lengths of the call.
        """

        return self.lengths if self._call_rows is None else self.lengths[self._call_rows]

    def _row_index(self) -> Tensor:
        """Return the rows of the cache that the current call runs for, ``(batch,)``."""

        if self._call_rows is not None:
            return self._call_rows
        return torch.arange(self.batch_size, device=self.lengths.device)

    def compile(
        self, *, decode_attention: str = "flex", prompts: bool | Mapping[str, Any] = False, **options: Any
    ) -> None:
        """Compile ``cache.network`` in place with ``torch.compile``, with ``dynamic=False`` unless given.

        A network compiled in place still sets its run settings before every call. Every
        one-token call has the same shapes, so the steps compile once. Calls of more tokens
        per sequence, such as prompts, run eagerly unless ``prompts`` compiles them too: they
        bypass the compiled call of ``cache.network`` alone, so other compiled code, in other
        threads too, runs compiled meanwhile. Other options, such as ``backend``, ``mode`` and
        ``fullgraph``, go to ``torch.compile``. The cache's buffers are marked as static
        inputs, so with ``mode="reduce-overhead"`` the steps run as CUDA graphs. Options that
        ``torch.compile`` refuses raise its error and leave the cache compiled as before.

        Once compiled, ``cache.network`` runs every call of one token per sequence with the
        run setting ``dispatch="fixed"`` on every node that takes it: the mixtures, those of
        population layers included. The grouped and loop dispatches copy the number of tokens
        per expert to the host, which breaks the graph at every mixture, while the fixed
        dispatch keeps the shapes fixed, so the step of a mixture or population language model
        is one graph too. It selects the same experts for each token, and without the capacity
        limit, which a cache lifts, it computes the same outputs up to rounding. Calls of more
        tokens, such as prompts, keep each node's own dispatch, as the fixed dispatch runs every
        expert on all tokens of the call. The value depends only on the call's length, so it
        adds no recompilation. The nodes keep holding their own dispatch.

        An uncompiled cache on a CUDA device steps with the fixed dispatch too, if it holds at
        most 128 sequences. There the grouped dispatch's copy to the host stops the host from
        queueing the next layer's work until the device has caught up, in every mixture of every
        step. The fixed dispatch runs each expert on one row per sequence instead of on its own
        tokens alone, which costs little for so few rows: the time goes into reading the
        expert's weights, which the other dispatches do as well. With more sequences, or on the
        CPU, an uncompiled cache keeps each node's own dispatch.

        All caches' networks run one function, which PyTorch compiles for at most
        ``torch._dynamo.config.recompile_limit`` shapes (8 by default). A new cache of a shape
        compiled before, the same ``batch_size`` and ``max_len`` for the same network, reuses
        that graph without compiling. Each new shape compiles another, and once the limit is
        reached, the steps of caches of further shapes run uncompiled, after a warning from
        PyTorch. Code that generates for batches of many sizes should therefore make its
        caches in a few sizes and leave the extra rows padded.

        ``decode_attention`` chooses the attention kernel of the compiled one-token steps on a
        CUDA device. With ``"flex"``, the default, the causal layers attend with flex attention's
        decoding kernel (see :mod:`neubau.decode_attention`), which reads only the blocks of 128
        positions up to each sequence's own and splits them among the GPU's units, so a step's
        attention takes time in proportion to the positions held rather than to ``max_len``.
        With ``"sdpa"`` they call ``scaled_dot_product_attention`` with a mask over all
        ``max_len`` positions, as uncompiled calls, prompts and calls on the CPU always do. The
        two give the same outputs up to rounding. Heads whose size is not a power of two of at
        least 16, layers that apply dropout, layers with a rolling buffer (see
        ``rolling_windows``), the last over their buffer's ``sliding_window + 1`` positions, and
        caches with ``documents=True`` always take ``"sdpa"``.

        ``prompts=True`` compiles the calls of more than one token per sequence as well, such
        as the prompts, which otherwise run eagerly; ``cache.compiles_prompts`` then reads
        True. They compile apart from the steps, with ``dynamic=True``, so that
        prompts of every length share one graph rather than compiling one each: the first
        prompt waits for the compilation, which takes seconds, and every later one saves the
        time the host takes to launch the prompt's kernels one at a time, a few milliseconds
        for a model of GPT-2's size on a GPU. A mapping gives the ``torch.compile`` options of
        the prompts instead, with ``dynamic=True`` unless it says otherwise. Of the options for
        the steps, the prompts take ``backend`` only: a ``mode`` such as ``"reduce-overhead"``
        would record a CUDA graph for each prompt length, and ``fullgraph`` would fail on the
        mixtures. Prompts keep each mixture's own dispatch, whose copy to the host breaks their
        graph at every mixture, and attend with ``scaled_dot_product_attention``. A call of one
        token per sequence is a step, whatever it follows, unless it runs for some rows only
        (see :meth:`for_rows`): such calls run as prompts do. Compiled prompts count towards the
        limit above as well: one more graph for each shape of cache, whatever the prompts'
        lengths, two more if calls run for some rows, one for a single row and one for several,
        and in a model with mixtures that many for each piece between the breaks.

        :func:`generate` decoding with a draft runs the network's calls of ``draft_tokens + 1``
        tokens per sequence, which check the draft's proposals, and the draft's calls of two
        tokens as steps too: a compiled cache runs them in a graph of that fixed shape with the
        fixed dispatch, a mixture's one graph, rather than as prompts. That is one more graph
        towards the limit for each of the two caches.

        A network with 8-bit layers (:func:`~neubau.quantization.quantize` with ``bits=8``)
        compiles with Inductor's coordinate-descent tuning, and ``cache.tunes_steps`` then reads
        True. One sequence's step then multiplies each 8-bit layer in one kernel that reads its
        8-bit weight, where without the tuning it writes and reads a copy of the weight in the
        input's dtype: one sequence of Qwen3 4B in 8 bits generated 72.7 tokens per second on an
        RTX 4070 with the tuning, 26.8 without it and 54.4 in bfloat16. The tuning times variants
        of each kernel, so the first step takes longer to compile. A layer chooses that form of
        its product while ``torch.compile`` traces it, from Inductor's
        ``torch._inductor.config.coordinate_descent_tuning``, so the cache turns that setting on
        for the duration of each of its calls other than prompts, and leaves it as it was
        outside them; other code that compiles in another thread meanwhile sees it on too.
        This applies with the default backend, Inductor, and whatever ``mode``; options of
        Inductor that set ``coordinate_descent_tuning`` (``options={"coordinate_descent_tuning":
        False}``) decide instead.
        """

        if decode_attention not in ("flex", "sdpa"):
            raise ValueError(f'KVCache.compile: decode_attention must be "flex" or "sdpa", got {decode_attention!r}')
        if isinstance(prompts, bool):
            prompt_options: dict[str, Any] | None = {} if prompts else None
        elif isinstance(prompts, Mapping):
            prompt_options = dict(prompts)
        else:
            raise ValueError(
                f"KVCache.compile: prompts must be a bool or a mapping of torch.compile options, got {prompts!r}"
            )
        if prompt_options is not None:
            if "backend" in options:
                prompt_options.setdefault("backend", options["backend"])
            prompt_options.setdefault("dynamic", True)
        options.setdefault("dynamic", False)
        # The cache's tensors keep their addresses for its life. Marked so, the step that writes
        # into them can run as a CUDA graph (mode="reduce-overhead"), which an input that
        # changes otherwise prevents. Unguarded: a new cache of the same shape still reuses the
        # compiled step, which CUDA graphs record again for its addresses
        paging = (self._block_table, self._held_blocks, self._free_count, self._free_stack)
        buffers = (*self._keys, *self._values, *self._key_scales, *self._value_scales)
        documents = (self._document_ids, self._document_starts)
        for tensor in (*buffers, self.lengths, self._key_positions, *paging, *documents):
            torch._dynamo.mark_static_address(tensor, guard=False)
        # torch.compile checks its options when called: compile the prompts first and give them
        # back their call if the steps' options fail, so that the cache is changed only if both pass
        network = cast(_CachedNetwork, self.network)
        prompt_call = network._prompt_call
        network.compile_prompts(prompt_options)
        try:
            network.compile(**options)
        except BaseException:
            network._prompt_call = prompt_call
            raise
        self.decode_attention = decode_attention
        self.compiles_prompts = prompt_options is not None
        self.tunes_steps = self._tunes_with(options)
        network._tunes_steps = self.tunes_steps

    def _tunes_with(self, options: Mapping[str, Any]) -> bool:
        """Return whether steps compiled with ``options`` run with coordinate-descent tuning: with 8-bit layers in Inductor, unless set."""

        if options.get("backend", "inductor") != "inductor":
            return False
        inductor_options = options.get("options") or {}
        if "coordinate_descent_tuning" in inductor_options:
            return False
        return any(
            isinstance(module, QuantizedLinear) and module.bits == 8
            for module in cast(torch.nn.Module, self.network).modules()
        )

    def rolls(self, layer: Node) -> bool:
        """Return whether ``layer`` keeps its keys and values in a rolling buffer of its window (see ``rolling_windows``)."""

        slot = self._slots.get(str(layer.object_id))
        return slot is not None and self._windows[slot] is not None

    def positions(self, x: Tensor, documents: Tensor | None = None) -> Tensor:
        """Return the positions, ``(batch, seq_len)``, of the new tokens of a call with input ``x``.

        ``x`` holds the batch and the new tokens on its first two dimensions. With
        ``documents=True`` the positions count from the start of each token's document, for the
        call's document index ``documents`` or without one (see the class docstring). Raises
        ``ValueError`` for another batch size, for a document index without ``documents=True``
        and, in eager mode, for a call that does not fit.
        """

        seq_len = int(x.shape[1])
        self._check_call(int(x.shape[0]), seq_len)
        self.check_documents(documents)
        positions = self.new_positions(seq_len)
        if not self.documents:
            return positions
        return positions - self.document_starts(documents, seq_len)

    def check_documents(self, documents: Tensor | None) -> None:
        """Raise ``ValueError`` if a call passes a document index to a cache made without ``documents=True``."""

        if documents is not None and not self.documents:
            raise ValueError(
                "KVCache: a call with a document index needs a cache made with documents=True, which keeps where "
                "each row's documents start"
            )

    def document_starts(self, documents: Tensor | None, seq_len: int) -> Tensor:
        """Return the position at which the document of each of ``seq_len`` new tokens starts, ``(batch, seq_len)``.

        For a cache with ``documents=True``, and the call's document index ``documents``,
        ``(batch, seq_len)``, or None (see the class docstring). It reads the starts the cache
        keeps for each row's last position, and checks nothing, so it reads no tensor on the
        host.
        """

        lengths = self.call_lengths()
        rows = self._row_index()
        last = (lengths - 1).clamp(min=0)
        holds = lengths > 0
        # An empty row's first token starts a document at its position, 0
        last_start = torch.where(holds, self._document_starts[rows, last], lengths)
        if documents is None:
            return last_start[:, None].expand(-1, seq_len)
        positions = lengths[:, None] + torch.arange(seq_len, device=lengths.device)
        continues = holds & (documents[:, 0] == self._document_ids[rows, last])
        begins = torch.cat((~continues[:, None], documents[:, 1:] != documents[:, :-1]), dim=1)
        # The latest start among the new tokens at or before each, -1 before the first
        latest = torch.cummax(torch.where(begins, positions, -1), dim=1).values
        return torch.where(latest >= 0, latest, last_start[:, None])

    def _record_documents(self, documents: Tensor | None, starts: Tensor, positions: Tensor) -> None:
        """Keep the document index and document start of a call's new tokens at their positions."""

        rows = self._row_index()
        if documents is None:
            # The tokens continue each row's last document, of index 0 in an empty row
            lengths = self.call_lengths()
            last = self._document_ids[rows, (lengths - 1).clamp(min=0)]
            documents = torch.where(lengths > 0, last, 0)[:, None].expand_as(positions)
        index = (rows[:, None].expand_as(positions), positions)
        self._document_ids.index_put_(index, documents.to(dtype=torch.long))
        self._document_starts.index_put_(index, starts)

    def new_positions(self, seq_len: int) -> Tensor:
        """Return the positions, ``(batch, seq_len)``, that ``seq_len`` new tokens of every sequence take.

        Unlike :meth:`positions` this checks nothing, so it reads no tensor on the host; a
        causal layer with rotary positions turns its queries and keys by these positions.
        """

        return self.call_lengths()[:, None] + torch.arange(seq_len, device=self.lengths.device)

    def append(
        self,
        layer: Node,
        key: Tensor,
        value: Tensor,
        pad_mask: Tensor | None,
        *,
        advance: bool = True,
        window: int | None = None,
        documents: Tensor | None = None,
        starts: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Write a causal layer's keys and values of the new tokens; return what the layer attends to.

        ``key`` and ``value`` are ``(batch, kv_heads, seq_len, head_dim)``, and ``pad_mask`` is
        ``(batch, seq_len)``, True for padding, or None. Returns the layer's key and value
        buffers, ``(batch, kv_heads, max_len, head_dim)``, and a boolean ``(batch, 1, seq_len,
        max_len)`` mask of the positions each new token attends to: its own and the earlier
        ones, and with ``window`` only those fewer than ``window`` positions before its own. A
        layer with a rolling buffer (see ``rolling_windows``) gets keys and values of
        ``sliding_window + 1`` positions instead, and of ``sliding_window + seq_len`` in a call of
        several tokens, which holds the buffer as it was followed by the new tokens, and the mask
        over them. In a paged cache (``block_size``) the keys and values are each sequence's
        blocks gathered into the layout of an unpaged buffer, a copy that writes do not reach.
        With ``documents=True``, ``starts`` is :meth:`document_starts` of the call's document
        index ``documents``, which the first layer keeps, and each new token attends to the
        positions of its own document only. The layers call this in the order of the network;
        the last one advances ``lengths`` (see :meth:`advance`).
        """

        slot = self._slots.get(str(layer.object_id))
        if slot is None:
            raise ValueError(f"KVCache has no buffers for layer {layer.name!r}; make the cache from its network")
        if torch.is_grad_enabled() and (key.requires_grad or value.requires_grad):
            raise ValueError(
                f"KVCache: layer {layer.name!r} computes gradients; run cached calls under torch.no_grad()"
            )
        batch_size, _, seq_len, _ = key.shape
        if not _is_traced() and self._checks_turns:
            if slot != self._next_slot:
                raise ValueError(
                    f"KVCache: layer {layer.name!r} ran out of turn; each call must run every cached layer once, "
                    "in the order of the network"
                )
            self._next_slot = (slot + 1) % len(self._keys)
        if slot == 0:
            self._check_call(batch_size, seq_len)
            if pad_mask is not None and seq_len > 1:
                # Skipped while torch.compile traces the call
                validate_right_padded(pad_mask)
            if self._has_pools:
                # Before any layer writes, so that a call refused for too few free blocks leaves
                # the rolling buffers of earlier layers as they were too
                self._hand_out_blocks(seq_len, pad_mask)

        device = self.lengths.device
        positions = self.new_positions(seq_len)
        if self.documents:
            if starts is None:
                starts = self.document_starts(documents, seq_len)
            if slot == 0:
                # The later layers read the starts of the positions before the call only
                self._record_documents(documents, starts, positions)
        else:
            self.check_documents(documents)
            starts = None
        rolling_window = self._windows[slot]
        if rolling_window is not None:
            attended = self._roll(slot, key, value, pad_mask, positions, rolling_window, starts)
            if advance:
                self.advance(layer, seq_len, pad_mask)
            return attended
        if self.block_size is not None:
            attended = self._write_paged(slot, key, value, positions, window, starts)
            if advance:
                self.advance(layer, seq_len, pad_mask)
            return attended
        # Row b, head h and new token s go to position positions[b, s]. index_put_, unlike
        # scatter_, is written in place by torch.compile; a compiled scatter_ into the buffer
        # would copy all of it in every call
        index = (
            self._row_index()[:, None, None],
            torch.arange(key.shape[1], device=device)[None, :, None],
            positions[:, None, :],
        )
        self._store(slot, index, key, value)
        rows = self._call_rows
        # A call for some rows attends to theirs alone
        keys, values = self._held(slot, lambda buffer: buffer if rows is None else buffer[rows])
        visible = self._visible(positions, window, starts)
        if advance:
            self.advance(layer, seq_len, pad_mask)
        return keys, values, visible

    def _visible(self, positions: Tensor, window: int | None, starts: Tensor | None) -> Tensor:
        """Return the boolean ``(batch, 1, seq_len, max_len)`` mask of the positions new tokens at ``positions`` see.

        Their own and the earlier ones, fewer than ``window`` before their own with a window,
        and from their document's start, ``starts``, with documents.
        """

        visible = self._key_positions <= positions[:, None, :, None]
        if window is not None:
            visible = visible & (self._key_positions > positions[:, None, :, None] - window)
        if starts is not None:
            visible = visible & (self._key_positions >= starts[:, None, :, None])
        return visible

    def _hand_out_blocks(self, seq_len: int, pad_mask: Tensor | None) -> None:
        """Give each sequence the free blocks that the real tokens of a call of ``seq_len`` tokens need.

        A sequence's real tokens take positions ``lengths[b]`` on, so it needs blocks up to the
        one that holds the last of them. Its padding, which follows them, needs none: a
        position without a block goes to the block that no sequence holds, and no real token
        reads it. The sequences take the highest free blocks in turn, worked out on the device.
        """

        block_size, blocks = cast(int, self.block_size), self._blocks_per_sequence
        rows = self._call_rows
        held = self._held_blocks if rows is None else self._held_blocks[rows]
        real = seq_len if pad_mask is None else (~pad_mask).sum(dim=1)
        needed = torch.div(self.call_lengths() + real + block_size - 1, block_size, rounding_mode="floor")
        new = (needed.clamp(max=blocks) - held).clamp(min=0)  # (batch,)
        self._take_blocks(rows, held, new, most=-(-seq_len // block_size) + 1)

    def _take_blocks(self, rows: Tensor | None, held: Tensor, new: Tensor, *, most: int) -> None:
        """Give each sequence of ``rows``, None for every row, ``new[b]`` free blocks after the ``held[b]`` it holds.

        ``most`` is at least the largest of ``new``. In eager mode too few free blocks raise
        ``ValueError`` before the table changes.
        """

        total = new.sum()
        if not _is_traced():
            self._check_blocks()
            if int(total) > int(self._free_count):
                raise ValueError(
                    f"KVCache has {int(self._free_count)} of {self.num_blocks} blocks free, too few for the "
                    f"{int(total)} that the call needs; make a cache with more num_blocks, or reset it"
                )
        # New block j of sequence b is the free block below those of the earlier sequences on
        # the stack of free blocks
        order = torch.arange(most, device=new.device)  # (most new blocks,)
        taken = new[:, None] > order  # (batch, most new blocks)
        before = torch.cumsum(new, dim=0) - new
        block = self._free_stack[(self._free_count - 1 - (before[:, None] + order)).clamp(min=0)]
        logical = torch.where(taken, held[:, None] + order, self._blocks_per_sequence)
        row_index = torch.arange(self.batch_size, device=new.device) if rows is None else rows
        table_rows = row_index[:, None].expand_as(logical)
        self._block_table.index_put_((table_rows, logical), torch.where(taken, block, self.num_blocks))
        if rows is None:
            self._held_blocks.add_(new)
        else:
            self._held_blocks.index_add_(0, rows, new)
        self._free_count.sub_(total)

    def _check_blocks(self) -> None:
        """Raise ``ValueError`` if a compiled call ran out of blocks, which left the free count negative.

        Reads the count on the host.
        """

        free = int(self._free_count)
        if free < 0:
            raise ValueError(
                f"KVCache ran out of blocks in a compiled call: its sequences took {self.num_blocks - free} "
                f"blocks of num_blocks={self.num_blocks}, so they wrote over each other's blocks and gave wrong "
                "outputs; make a cache with more num_blocks, and reset this one"
            )

    def _write_paged(
        self, slot: int, key: Tensor, value: Tensor, positions: Tensor, window: int | None, starts: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Write new keys and values into the blocks of a paged cache; return what :meth:`append` returns."""

        block_size = cast(int, self.block_size)
        pool_keys = self._keys[slot]
        rows = self._call_rows
        table_rows = self._block_table if rows is None else self._block_table[rows]
        blocks = table_rows.gather(1, torch.div(positions, block_size, rounding_mode="floor"))
        index = (
            blocks[:, None, :],
            torch.arange(key.shape[1], device=key.device)[None, :, None],
            torch.remainder(positions, block_size)[:, None, :],
        )
        self._store(slot, index, key, value)
        # Each sequence's blocks in order, as an unpaged buffer holds its positions
        table = table_rows[:, : self._blocks_per_sequence]
        batch, heads = int(table.shape[0]), int(pool_keys.shape[1])
        span = self._blocks_per_sequence * block_size
        keys, values = self._held(
            slot,
            lambda pool: pool[table].permute(0, 2, 1, 3, 4).reshape(batch, heads, span, -1)[:, :, : self.max_len],
        )
        return keys, values, self._visible(positions, window, starts)

    def _roll(
        self,
        slot: int,
        key: Tensor,
        value: Tensor,
        pad_mask: Tensor | None,
        positions: Tensor,
        window: int,
        starts: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Write new keys and values into a rolling buffer of ``window + 1`` positions; return what the layer attends to.

        Each slot ``j < window`` holds the latest position ``p`` of its sequence with
        ``p % window == j``, so which positions the slots hold follows from the sequence's
        length alone, and stale slots after :meth:`reset` are masked. The new tokens that a
        sequence need not keep, its padding and all but its last ``window`` real tokens, go to
        the last slot, which no later call reads. With documents, ``starts`` hides the positions
        before each new token's document.
        """

        batch_size, kv_heads, seq_len, _ = key.shape
        device = key.device
        steps = torch.arange(seq_len, device=device)
        # Real tokens come first in each row, so each sequence keeps the last window of them;
        # (batch, seq_len), also without a pad_mask
        real = seq_len if pad_mask is None else (~pad_mask).sum(dim=1, keepdim=True)
        kept = ((steps < real) & (steps >= real - window)).expand(batch_size, seq_len)
        rows = self._call_rows
        index = (
            self._row_index()[:, None, None],
            torch.arange(kv_heads, device=device)[None, :, None],
            torch.where(kept, positions % window, window)[:, None, :],
        )
        if seq_len == 1:
            # A step's own position takes the place of one that its window no longer reaches
            self._store(slot, index, key, value)
            held = _held_positions(positions - (~kept).long(), window)
            visible = (held >= 0) & (held > positions - window)
            if starts is not None:
                visible = visible & (held >= starts)
            keys, values = self._held(slot, lambda buffer: buffer if rows is None else buffer[rows])
            # A padded step, which keeps nothing, sees itself in the last slot
            return keys, values, torch.cat((visible, ~kept), dim=1)[:, None, None, :]
        # Several tokens may take the places of positions that earlier ones among them still
        # see, so they attend to the buffer as it was and to themselves, and are written after
        held = _held_positions(self.call_lengths()[:, None] - 1, window)[:, None, :]
        earlier = (held >= 0) & (held > positions[:, :, None] - window)
        among_new = ((steps[None, :] <= steps[:, None]) & (steps[None, :] > steps[:, None] - window)).expand(
            batch_size, -1, -1
        )
        if starts is not None:
            earlier = earlier & (held >= starts[:, :, None])
            among_new = among_new & (positions[:, None, :] >= starts[:, :, None])
        visible = torch.cat((earlier, among_new), dim=2)[:, None]
        held_keys, held_values = self._held(
            slot, lambda buffer: (buffer if rows is None else buffer[rows])[:, :, :window]
        )
        new_keys, new_values = self._as_stored(slot, key, value)
        attended_keys = torch.cat((held_keys, new_keys), dim=2)
        attended_values = torch.cat((held_values, new_values), dim=2)
        self._store(slot, index, key, value)
        return attended_keys, attended_values, visible

    def _store(self, slot: int, index: tuple[Tensor, ...], key: Tensor, value: Tensor) -> None:
        """Write ``key`` and ``value``, ``(batch, kv_heads, seq_len, head_dim)``, into the buffers of ``slot`` at ``index``.

        ``index`` gives the buffer's entry of each batch row, head and token, as ``index_put_``
        takes it. In 8 bits the scales of each token and head go to the same entries.
        """

        if not self.quantized:
            self._keys[slot].index_put_(index, key.to(dtype=self._keys[slot].dtype))
            self._values[slot].index_put_(index, value.to(dtype=self._values[slot].dtype))
            return
        for buffer, scales, new in (
            (self._keys[slot], self._key_scales[slot], key),
            (self._values[slot], self._value_scales[slot], value),
        ):
            quantized, scale = _quantize_vectors(new, scales.dtype)
            buffer.index_put_(index, quantized)
            scales.index_put_(index, scale)

    def _held(self, slot: int, select: Callable[[Tensor], Tensor]) -> tuple[Tensor, Tensor]:
        """Return ``select`` of the key and value buffers of ``slot``, in 8 bits multiplied by ``select`` of their scales.

        ``select`` takes positions apart in the same way from a buffer and from its scales,
        whose last dimension has a size of 1.
        """

        if not self.quantized:
            return select(self._keys[slot]), select(self._values[slot])
        return (
            select(self._keys[slot]).to(dtype=self._key_scales[slot].dtype) * select(self._key_scales[slot]),
            select(self._values[slot]).to(dtype=self._value_scales[slot].dtype) * select(self._value_scales[slot]),
        )

    def _as_stored(self, slot: int, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``key`` and ``value`` as the buffers of ``slot`` give them back once written."""

        if not self.quantized:
            return key.to(dtype=self._keys[slot].dtype), value.to(dtype=self._values[slot].dtype)
        dtype = self._key_scales[slot].dtype
        (key_quantized, key_scale), (value_quantized, value_scale) = (
            _quantize_vectors(key, dtype),
            _quantize_vectors(value, dtype),
        )
        return key_quantized.to(dtype=dtype) * key_scale, value_quantized.to(dtype=dtype) * value_scale

    def advance(self, layer: Node, seq_len: int, pad_mask: Tensor | None) -> None:
        """Count a call's new tokens in ``lengths`` if ``layer`` is the network's last causal layer.

        :meth:`append` calls this unless given ``advance=False``, which a layer passes that still
        reads ``lengths`` after writing its keys and values; it then calls this itself.
        """

        if self._slots.get(str(layer.object_id)) == len(self._keys) - 1:
            # Padding does not count, so the next real token takes the first padded position
            if self._call_rows is None:
                self.lengths.add_(seq_len if pad_mask is None else (~pad_mask).sum(dim=1))
                return
            real = torch.full_like(self._call_rows, seq_len) if pad_mask is None else (~pad_mask).sum(dim=1)
            self.lengths.index_add_(0, self._call_rows, real)

    def _check_call(self, batch_size: int, seq_len: int) -> None:
        """Raise ``ValueError`` for another batch size and, in eager mode, for a call that does not fit."""

        if self._call_rows is not None and batch_size != int(self._call_rows.shape[0]):
            raise ValueError(
                f"KVCache runs this call for {int(self._call_rows.shape[0])} rows (see for_rows), got a batch of "
                f"{batch_size}"
            )
        if self._call_rows is None and batch_size != self.batch_size:
            raise ValueError(f"KVCache holds batch_size={self.batch_size} sequences, got a batch of {batch_size}")
        if _is_traced():
            return
        held = int(self.call_lengths().max())
        if held + seq_len > self.max_len:
            raise ValueError(
                f"KVCache is full: a sequence holds {held} of max_len={self.max_len} positions, so {seq_len} new "
                "positions do not fit; make a cache with a larger max_len, or reset it"
            )


def _copy_entries(buffer: Tensor, sources: Tensor, targets: Tensor) -> None:
    """Write the entries ``sources`` of ``buffer`` along its first dimension over its entries ``targets``, in place.

    The sources are read before the targets are written. ``buffer`` may be a slice, whose
    tensor is then written.
    """

    if buffer.numel() == 0:
        return
    sources, targets = sources.to(buffer.device), targets.to(buffer.device)
    buffer.index_copy_(0, targets, buffer.index_select(0, sources))


def _rounded_up(exact: Tensor, dtype: torch.dtype) -> Tensor:
    """Return the smallest value of ``dtype`` at or above each value of ``exact``, float32 and not negative.

    Worked out in float32, where it is exact, so that the cast to ``dtype`` changes nothing:
    compiled code may leave out the rounding of an intermediate cast, so comparing the cast value
    with ``exact`` does not tell where it rounded down there. A 16-bit dtype keeps the leading bits
    of a float32's mantissa, so clearing the others after adding their largest value rounds up;
    below float16's smallest normal value its steps stay at the subnormal spacing.
    """

    info = torch.finfo(dtype)
    if info.bits > 16:
        return exact.to(dtype=dtype)
    # The float32 mantissa bits the dtype lacks: 16 for bfloat16, 13 for float16
    dropped = round(math.log2(info.eps / torch.finfo(torch.float32).eps))
    mask = (1 << dropped) - 1
    up = ((exact.view(torch.int32) + mask) & ~mask).view(torch.float32)
    if info.tiny > torch.finfo(torch.float32).tiny:
        step = info.tiny * info.eps  # the subnormal spacing, 2 ** -24 for float16
        up = torch.where(exact < info.tiny, torch.ceil(exact * (1.0 / step)) * step, up)
    return up.to(dtype=dtype)


def _quantize_vectors(tensor: Tensor, scale_dtype: torch.dtype = torch.float32) -> tuple[Tensor, Tensor]:
    """Return ``tensor`` in 8 bits, ``torch.int8``, and the scale of each vector along its last dimension.

    Symmetric: each vector's largest magnitude becomes at most 127 steps of its scale, and
    ``quantized * scale`` gives it back up to half a step of ``scale``. The scale is the one kept,
    in ``scale_dtype``: its largest magnitude over 127, rounded up to that dtype, and the vector is
    rounded against it, so the half step holds in any dtype (rounded to the nearest value instead,
    a bfloat16 scale moved values by up to a whole step, and a subnormal float16 one by three).
    A vector of zeros has a scale of 0. Eager and compiled code give the same scales and values.
    """

    values = tensor.float()
    exact = values.abs().amax(dim=-1, keepdim=True) / 127.0
    scale = _rounded_up(exact, scale_dtype)
    quantized = torch.round(values / scale.float().clamp(min=torch.finfo(torch.float32).tiny)).clamp(-127, 127)
    return quantized.to(dtype=torch.int8), scale


def _held_positions(last: Tensor, window: int) -> Tensor:
    """Return the positions, ``(batch, window)``, that the slots of a rolling buffer hold once position ``last`` is written.

    ``last`` is ``(batch, 1)``. Slot ``j`` holds the latest position up to ``last`` with
    ``p % window == j``, or a negative number while the sequence has no such position.
    """

    return last - torch.remainder(last - torch.arange(window, device=last.device), window)


@contextlib.contextmanager
def _coordinate_descent_tuning() -> Iterator[None]:
    """Turn on Inductor's coordinate-descent tuning inside, for tracing, guards and compiling alike."""

    previous = inductor_config.coordinate_descent_tuning
    inductor_config.coordinate_descent_tuning = True
    try:
        yield
    finally:
        inductor_config.coordinate_descent_tuning = previous


class _CachedNetwork(Network):
    """A network over the nodes of another, with inputs of any length, that runs them with a cache.

    Its inputs have wildcards in their sequence dimensions: both dimensions of a causal mask,
    and the first dimension of every other input whose first dimension has the source's
    sequence length (see ``_sequence_length``), or of every input where that is unknown.
    Once compiled, or on a CUDA device for at most 128 sequences, it runs calls of one token
    per sequence with the fixed dispatch, and once compiled, it runs calls of more tokens
    eagerly unless the cache compiles prompts (see :meth:`KVCache.compile`), apart from the
    calls of a fixed length that :func:`generate` runs as steps when decoding with a draft.
    """

    # Class defaults, as Network.__init__ already works out the run settings
    _compiled = False
    _fixed_dispatch = False
    # The key under which the nodes keep their values for one-token calls with the fixed dispatch
    _fixed_dispatch_key = ""
    # Calls leave the values the nodes hold as they were, so the nodes run as before outside them
    _leaves_run_settings = False
    # The compiled module call that runs calls of more than one token per sequence, if the
    # cache compiles prompts (see KVCache.compile); otherwise a compiled network runs them eagerly
    _prompt_call: Callable[..., Any] | None = None
    # Whether the calls run with Inductor's coordinate-descent tuning (see KVCache.compile)
    _tunes_steps = False

    def __init__(self, source: Network, cache: KVCache) -> None:
        """Make a network over the nodes of ``source``, linked as ``source`` is, that runs them with ``cache``."""

        masks = _causal_mask_inputs(source)
        nodes = _any_length_nodes(source)
        super().__init__(name=f"{source.name}_kv_cache", nodes=nodes)
        self.kv_cache = cache
        # The inputs whose second dimension, after the batch, counts the new tokens of a call
        self._sequence_inputs = [
            node.name
            for key, node in nodes.items()
            if isinstance(node, InputNode) and key not in masks and node.schema[:1] == [WILDCARD_DIM]
        ]
        _link_like(self, source)
        self._run_settings["kv_cache"] = cache
        self._plan_run_settings()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run with the cache; the nodes keep holding the run-setting values they held before."""

        if _is_traced():
            if _RUN_STATE.settings is None:
                raise ValueError(
                    f"KVCache: network {self.name!r} is traced by torch.compile as the outermost network, which "
                    "would compile its prompts and steps alike with the mixtures' own dispatch; call it directly, "
                    "and compile it with cache.compile()"
                )
            return super().__call__(*args, **kwargs)
        if _RUN_STATE.settings is not None:
            return super().__call__(*args, **kwargs)
        if self.kv_cache.released:
            raise ValueError(
                f"KVCache: network {self.name!r} was called after its cache was released, which holds no buffers "
                "any more; make a new cache"
            )
        self.kv_cache._next_slot = 0
        source = self.kv_cache.source
        # The nodes of a sharded network run through its units, which gather their weights,
        # whenever it was sharded (see shard_network)
        self._node_runners = source._node_runners
        length = self._call_length(kwargs)
        # A call for some rows of the cache (see KVCache.for_rows) runs as a prompt does
        some_rows = self.kv_cache._call_rows is not None
        # A compiled call of all rows with a step's number of tokens per sequence runs as a step,
        # one token or, within KVCache._steps_of, the calls of fixed length of decoding with a draft
        step = length in self.kv_cache._step_lengths and not some_rows
        # Known before the call, so the compiled step sees the same dispatch every time
        eager_fixed = self.kv_cache._eager_fixed_dispatch and length == 1 and not some_rows
        self._fixed_dispatch = (self._compiled and step) or eager_fixed
        # Once compiled, other calls of several tokens per sequence, such as prompts, run with the
        # prompts' compiled module call or else eagerly, with the module call itself: that
        # bypasses the compiled call of this network alone, where a stance such as force_eager
        # would hold in every thread
        prompts = self._compiled and length is not None and not step
        eager_prompt = prompts and self._prompt_call is None
        prompt_call = (self._call_impl if eager_prompt else self._prompt_call) if prompts else None
        # A compiled call that breaks its graph, as at a mixture's dispatch, may run some layers
        # eagerly and others compiled, which leaves no count of turns to check
        self.kv_cache._checks_turns = not self._compiled or eager_prompt
        try:
            # A sharded network gathers the weights it shards itself around the call
            return source._call_as_root(self._call_outermost, prompt_call, *args, **kwargs)
        finally:
            self._fixed_dispatch = False
            self.kv_cache._checks_turns = True

    def _call_outermost(self, prompt_call: Callable[..., Any] | None, *args: Any, **kwargs: Any) -> Any:
        """Run an outermost call, with ``prompt_call``, the prompts' compiled module call or the eager one, if given."""

        if prompt_call is not None:
            # As Network.__call__ runs the module call, with the prompts' own
            with self._outermost_pass():
                return prompt_call(*args, **kwargs)
        if self._tunes_steps:
            with _coordinate_descent_tuning():
                return super().__call__(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def compile(self, *args: Any, **kwargs: Any) -> None:
        """Compile in place, after which calls of one token per sequence use the fixed dispatch."""

        super().compile(*args, **kwargs)
        self._compiled = True

    def compile_prompts(self, options: dict[str, Any] | None) -> None:
        """Compile the calls of more than one token per sequence apart, with ``options``; None runs them as before."""

        self._prompt_call = None if options is None else torch.compile(self._call_impl, **options)

    def _pass_run_settings(self) -> _PassRunSettings:
        """Return the run settings of the forward pass, with ``dispatch="fixed"`` in a one-token call."""

        network_values, key = super()._pass_run_settings()
        return network_values, self._fixed_dispatch_key if self._fixed_dispatch else key

    def _plan_run_settings(self) -> list[tuple[Any, dict[str, Any]]]:
        """Work out the run settings as a network does, and those of calls with the fixed dispatch."""

        members = super()._plan_run_settings()
        fixed = [
            (node, {**values, "dispatch": "fixed"} if "dispatch" in node.RUN_SETTINGS else values)
            for node, values in members
        ]
        signature = (list(self.nodes), "fixed dispatch")
        self._fixed_dispatch_key = _record_run_settings(signature, fixed)
        return members

    def _call_length(self, inputs: dict[str, Any]) -> int | None:
        """Return the number of new tokens per sequence of a call, from its first sequence input."""

        for name in self._sequence_inputs:
            value = inputs.get(name)
            if isinstance(value, Tensor) and value.dim() >= 2:
                return int(value.shape[1])
        return None

    def forward(self, **kwargs: Any) -> dict[str, Any]:
        """Run the graph with the cache, or raise ``ValueError`` if the forward pass does not give it to the layers.

        The check reads Python attributes only, so a compiled step stays one graph.
        """

        if _RUN_STATE.settings is None:
            # Called directly: run as a call does, which gives the layers the cache
            return self(**kwargs)
        cache = self.kv_cache
        if cache.network is not self:
            raise ValueError(
                f"KVCache: network {self.name!r} is a copy of the cache's network, and the cache has no buffers "
                "for its layers; make a new cache from the copied network"
            )
        if any(layer.kv_cache is not cache for layer in cache._layers):
            raise ValueError(
                f"KVCache: network {self.name!r} would run without its cache, as it does inside another "
                "network's forward pass; call it directly, and compile it with cache.compile()"
            )
        return super().forward(**kwargs)


def _projection_weight(layer: CausalEncoderLayer) -> Tensor:
    """Return a tensor with the dtype and device of the keys and values that ``layer`` computes.

    That is the weight of its query, key and value projection, or for a quantised projection (see
    :mod:`neubau.quantization`), whose weight holds integers, its scales.
    """

    in_proj = getattr(layer.self_attn, "in_proj", None)
    return layer.self_attn.in_proj_weight if in_proj is None else in_proj.scales


def _sequence_length(network: Network) -> int | None:
    """Return the length of the hidden states that the first node with a causal layer receives, if known.

    That is the sequence length the network was configured for. It comes from the node's
    input, not its output, since a composite node over an any-length network returns any length.
    """

    for key in network.execution_order or []:
        if not any(isinstance(visit.node, CausalEncoderLayer) for visit in walk_child_nodes([network.nodes[key]])):
            continue
        connections = [] if network.reverse_connections is None else network.reverse_connections.get(key, [])
        for connection in connections:
            schemas = network._output_schemas_by_node.get(connection.source)
            if connection.input_index == 0 and schemas and schemas[connection.output_index]:
                return int(schemas[connection.output_index][0])
        return None
    return None


def _graph_of(network: Network) -> tuple[Any, ...]:
    """Return the nodes of ``network`` and their child nodes, by identity, and its connections.

    A cache holds the nodes it was made from, so their IDs stay unique while it lives.
    """

    nodes = sorted(
        (key, tuple(id(visit.node) for visit in walk_child_nodes([node]))) for key, node in network.nodes.items()
    )
    connections = sorted(
        (link.source, link.target, link.output_index, link.input_index)
        for links in network.connections.values()
        for link in links
    )
    return tuple(nodes), tuple(connections)


def _check_graph(cache: KVCache, argument: str) -> None:
    """Raise ``ValueError`` if the network of ``cache`` changed its nodes or connections since the cache was made."""

    if _graph_of(cache.source) != cache._source_graph:
        raise ValueError(
            f"generate got a {argument} made before network {cache.source.name!r} changed its nodes or connections, "
            "as deepen_network or replace_node change them; it would run the network as it was, so make a new KVCache"
        )


def _causal_mask_inputs(network: Network) -> set[str]:
    """Return the keys of the input nodes that give a causal layer its causal mask.

    Counts inputs linked to the layer's third port directly, or through composite nodes.
    """

    keys: set[str] = set()
    for target, connections in (network.reverse_connections or {}).items():
        node = network.nodes[target]
        for connection in connections:
            if not isinstance(network.nodes[connection.source], InputNode):
                continue
            if isinstance(node, CausalEncoderLayer) and connection.input_index == 2:
                keys.add(connection.source)
            elif isinstance(node, CompositeNode) and connection.input_index < len(node.input_node_names):
                if node.input_node_names[connection.input_index] in _causal_mask_inputs(node.network):
                    keys.add(connection.source)
    return keys


def _any_length_nodes(source: Network) -> dict[str, Any]:
    """Return the nodes of ``source``, with its input nodes replaced by ones for sequences of any length.

    Their schemas have wildcards in their sequence dimensions (see ``_any_length_schema``).
    """

    seq_len = _sequence_length(source)
    masks = _causal_mask_inputs(source)
    return {
        key: (
            InputNode(
                name=node.name,
                schema=_any_length_schema(node.schema, seq_len, causal_mask=key in masks),
                optional=node.optional,
            )
            if isinstance(node, InputNode)
            else node
        )
        for key, node in source.nodes.items()
    }


def _link_like(network: Network, source: Network) -> None:
    """Give ``network``, made over the nodes of ``source``, the connections and run settings of ``source``.

    The shared nodes keep the schemas ``source`` configured. The caller plans the run settings
    once it has set its own (``_plan_run_settings``).
    """

    shared = [visit.node for visit in walk_child_nodes(source.nodes.values())]
    states = [(node, node._capture_schema_state()) for node in shared]
    try:
        network._replace_connections({key: list(connections) for key, connections in source.connections.items()})
        network._update_graph_state(strict=True)
    finally:
        for node, state in states:
            node._restore_schema_state(state)
    network._run_settings = dict(source._run_settings)
    network._node_runners = source._node_runners
    network._node_run_settings = {key: dict(values) for key, values in source._node_run_settings.items()}


def _any_length_network(source: Network) -> Network:
    """Return a network over the nodes of ``source`` that takes sequences of any length, with its run settings.

    Its inputs are those of a key-value cache's network (see ``_CachedNetwork``), without the
    cache: both dimensions of a causal mask, and the sequence dimension of the other inputs of
    the source's sequence length, take any size.
    """

    network = Network(name=source.name, nodes=_any_length_nodes(source))
    _link_like(network, source)
    network._plan_run_settings()
    return network


def _any_length_schema(schema: list[int], seq_len: int | None, *, causal_mask: bool) -> list[int]:
    """Return ``schema`` with wildcards in its sequence dimensions.

    These are both dimensions of a causal mask, and otherwise the first dimension if its
    length is ``seq_len`` or ``seq_len`` is unknown. Feature dimensions keep their size, also
    when it equals the sequence length.
    """

    if not schema:
        return []
    if causal_mask:
        return [WILDCARD_DIM for _ in schema]
    if seq_len is None or schema[0] == seq_len:
        return [WILDCARD_DIM, *schema[1:]]
    return list(schema)


def _nodes_in_run_order(node: Node) -> Iterator[Node]:
    """Yield ``node`` and the nodes inside it, those of a composite node in the order its network runs them.

    A network saved and loaded lists its nodes sorted by key, so the order of ``nodes`` need not
    be the order in which they run.
    """

    yield node
    if isinstance(node, CompositeNode):
        inner = node.network
        order = inner.execution_order
        if order is None or inner._structure_dirty:
            order = inner._topological_order()
        for key in order:
            yield from _nodes_in_run_order(inner.nodes[key])
        return
    # The nodes it runs inside it, which leaves out a layer whose attention an encoder layer shares
    for visit in walk_child_nodes([node], run_only=True):
        if visit.node is not node:
            yield visit.node


@dataclasses.dataclass
class DraftStatistics:
    """How many proposals of a draft :func:`generate` checked and kept, given as ``draft_statistics``.

    ``generate`` adds to the counts, so one instance can sum several calls. ``rounds`` counts
    the network's calls that check proposals, ``proposed`` the proposals checked,
    ``draft_tokens`` for each sequence that was generating in a round, and ``accepted`` those
    the network kept, also ones after a stop token or past ``max_new_tokens``, which
    ``generate`` then drops. A sequence kept ``draft_tokens * acceptance_rate`` proposals per
    round on average, and added the network's own token after them.
    """

    rounds: int = 0
    proposed: int = 0
    accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        """Return the share of the proposals that the network kept, ``accepted / proposed``, or 0.0 before any."""

        return self.accepted / self.proposed if self.proposed else 0.0


@overload
def generate(
    network: Network,
    input_ids: Tensor,
    *,
    max_new_tokens: int | Sequence[int],
    pad_mask: Tensor | None = ...,
    temperature: float = ...,
    top_k: int | None = ...,
    top_p: float | None = ...,
    stop_token: int | None = ...,
    generator: torch.Generator | Sequence[torch.Generator] | None = ...,
    stop: Callable[[int, list[int]], bool] | None = ...,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None = ...,
    cache: KVCache | None = ...,
    max_batch_size: int | None = ...,
    draft: Network | None = ...,
    draft_tokens: int = ...,
    draft_cache: KVCache | None = ...,
    draft_statistics: DraftStatistics | None = ...,
    output_name: str = ...,
    use_cache: bool = ...,
    window: int | None = ...,
    return_log_probs: Literal[False] = ...,
) -> tuple[Tensor, Tensor]: ...


@overload
def generate(
    network: Network,
    input_ids: Tensor,
    *,
    max_new_tokens: int | Sequence[int],
    pad_mask: Tensor | None = ...,
    temperature: float = ...,
    top_k: int | None = ...,
    top_p: float | None = ...,
    stop_token: int | None = ...,
    generator: torch.Generator | Sequence[torch.Generator] | None = ...,
    stop: Callable[[int, list[int]], bool] | None = ...,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None = ...,
    cache: KVCache | None = ...,
    max_batch_size: int | None = ...,
    draft: Network | None = ...,
    draft_tokens: int = ...,
    draft_cache: KVCache | None = ...,
    draft_statistics: DraftStatistics | None = ...,
    output_name: str = ...,
    use_cache: bool = ...,
    window: int | None = ...,
    return_log_probs: Literal[True],
) -> tuple[Tensor, Tensor, Tensor]: ...


@overload
def generate(
    network: Network,
    input_ids: Tensor,
    *,
    max_new_tokens: int | Sequence[int],
    pad_mask: Tensor | None = ...,
    temperature: float = ...,
    top_k: int | None = ...,
    top_p: float | None = ...,
    stop_token: int | None = ...,
    generator: torch.Generator | Sequence[torch.Generator] | None = ...,
    stop: Callable[[int, list[int]], bool] | None = ...,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None = ...,
    cache: KVCache | None = ...,
    max_batch_size: int | None = ...,
    draft: Network | None = ...,
    draft_tokens: int = ...,
    draft_cache: KVCache | None = ...,
    draft_statistics: DraftStatistics | None = ...,
    output_name: str = ...,
    use_cache: bool = ...,
    window: int | None = ...,
    return_log_probs: bool,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]: ...


def generate(
    network: Network,
    input_ids: Tensor,
    *,
    max_new_tokens: int | Sequence[int],
    pad_mask: Tensor | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    stop_token: int | None = None,
    generator: torch.Generator | Sequence[torch.Generator] | None = None,
    stop: Callable[[int, list[int]], bool] | None = None,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None = None,
    cache: KVCache | None = None,
    max_batch_size: int | None = None,
    draft: Network | None = None,
    draft_tokens: int = 4,
    draft_cache: KVCache | None = None,
    draft_statistics: DraftStatistics | None = None,
    output_name: str = "logits",
    use_cache: bool = True,
    window: int | None = None,
    return_log_probs: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Extend a batch of prompts by up to ``max_new_tokens`` tokens each, with a :class:`KVCache` or without one.

    ``network`` is a causal language model with the inputs and output of
    :func:`~neubau.builders.build_lm_network`: ``input_ids``, ``pad_mask`` and ``causal_mask``
    in, logits ``(batch, seq_len, vocab)`` out under ``output_name``. ``input_ids`` holds the
    prompts, ``(batch, prompt_len)``, right-padded where their lengths differ, and ``pad_mask``
    marks the padding with True; every prompt needs a token. The prompts run in one call, eagerly
    unless the cache compiles prompts (see :meth:`KVCache.compile`), then each new token in a
    call of one token per sequence.

    ``temperature=0`` (the default) picks the most likely token. A positive temperature samples
    from the softmax of the logits divided by it, from the ``top_k`` most likely tokens if
    ``top_k`` is given, and from the nucleus if ``top_p`` is: the fewest most likely tokens whose
    probabilities add up to ``top_p`` or more (Holtzman et al., 2020), after ``top_k``. It draws
    with ``generator``, which must be on ``network``'s device, or with one generator per prompt
    if ``generator`` is a sequence of them, all on one device, which need not be the network's:
    each sequence then takes one number per token from its own, so that its tokens depend only
    on its prompt and its generator, whatever the other prompts, the cache's rows and the order
    in which rows take prompts. The logits stay on the network's device, where all rows find
    their tokens in one call. A sequence stops after it produces ``stop_token``, or after ``max_new_tokens``
    tokens, which may be one number for all prompts (0 returns no tokens) or one per prompt
    (each at least 1), and generation ends when every sequence has stopped.

    Returns ``(tokens, pad_mask)``, both ``(batch, n)`` with ``n`` at most the largest
    ``max_new_tokens`` (more with ``continuation``, see below): the new tokens, and True where a
    sequence had already stopped, where ``tokens`` holds ``stop_token`` (0 without one). Runs
    without gradients and leaves the training mode as it is, so call ``network.eval()`` first
    unless dropout is wanted. Without ``cache`` it makes one of as many positions as the longest
    sequence needs, its prompt and ``max_new_tokens - 1`` positions more, at least
    ``prompt_len``: ``prompt_len + max_new_tokens - 1`` for prompts of one length and one
    number of tokens. It has a row for every prompt, or for at most ``max_batch_size`` of them.
    A cache made from ``network`` with that many positions is reset and reused instead, with its
    compiled network if :meth:`KVCache.compile` was called, so that later calls do not compile
    again; one made before ``network`` changed its nodes or connections raises ``ValueError``. A paged cache also needs blocks for the positions its sequences hold together, which
    it hands out as they grow. With blocks for every sequence at its longest, its prompt and its
    ``max_new_tokens - 1`` positions more (``draft_tokens`` more with a draft), the prompts run
    as in an unpaged cache. With fewer, ``generate`` batches continuously as below, also with a
    row for every prompt, and counts the blocks on the host: a sequence starts once the free
    blocks hold its prompt and the positions of its next call (one more token, or
    ``draft_tokens + 1`` with a draft), and before each call ``generate`` checks that the free
    blocks hold the positions the call adds, so that compiled steps never run out of them. Where
    they do not, it preempts the sequence that started last, as vLLM does (Kwon et al., 2023):
    its rows are emptied and its blocks go back, and it waits, ahead of the prompts that have not
    started, to start again with its prompt and all its tokens so far in one call, after which it
    goes on as before. Its tokens are those it would have had otherwise, up to rounding: greedy
    tokens, and sampled ones with a generator per prompt, since it draws no number twice and
    skips none, while one generator for all prompts gives its numbers out in another order; their
    log-probabilities are kept as they were drawn, each once. A sequence that stops early so
    never holds blocks for positions it does not reach, and only a sequence that alone needs more
    blocks than the cache has, when it needs them, raises ``ValueError``.

    A cache with fewer rows than prompts, or a ``max_batch_size`` below their number, batches
    continuously: the rows take the first prompts, and as soon as a sequence stops, after its
    stop token or its ``max_new_tokens`` tokens, its row is emptied (see :meth:`KVCache.reset`)
    and takes the next prompt, so that no row feeds padding while prompts wait. The prompts
    that rows take in a step run together in a call for those rows (see
    :meth:`KVCache.for_rows`), eagerly unless the cache compiles prompts, and the other rows
    take their step in a call of all rows, so that compiled steps keep their shapes.
    Every sequence is extended as it would be alone, up to rounding: greedy tokens are those
    of one batch of all prompts, and so are sampled tokens with a generator per prompt, while
    one generator for all of them gives its numbers out in another order.
    A paged cache gives the blocks of a sequence that stopped to the sequences after it, and a
    row waits for its next prompt until the free blocks hold its prompt and next call (see
    above). A cache with more rows than prompts leaves the extra rows idle, so that a compiled
    cache of one size serves any number of prompts.

    ``stop`` and ``continuation`` let the caller end sequences and carry them on, as an agent's
    turns with an environment need. Both see a sequence's segment, the tokens it generated since
    its prompt or since it last went on, as a list, with the index of its prompt; calling them
    copies each step's tokens to the host. ``stop(index, segment)``, called after every new token
    of a sequence that did not stop otherwise, ends the sequence there, the new token kept, if it
    returns True. ``continuation(index, segment)``, called whenever a sequence stops, at
    ``stop_token``, after its ``max_new_tokens``, by ``stop`` or once its cache row is full,
    returns None to end it, or tokens to feed after its last one, such as an environment's
    answer: the sequence then takes them in, in one call for its row and whichever others take
    tokens in that step, without the context again, and goes on generating in its row while the
    other rows go on too. ``max_new_tokens`` counts the tokens a sequence generates, not those
    fed to it, and a sequence with none of them left may not go on. With ``continuation`` the
    returned tokens of a sequence are all that follow its prompt, those it generated and those it
    was fed, in order. It needs ``cache``, whose ``max_len`` bounds every sequence, its prompt
    and all the tokens after it: a sequence stops once its row is full, and tokens that would not
    fit raise ``ValueError``. In a paged cache the tokens fed to a sequence take blocks as its
    other tokens do, and a sequence preempted after it took them in starts again with them.

    With a ``draft`` network, a smaller language model with the same inputs and vocabulary on
    ``network``'s device, ``generate`` decodes speculatively (Leviathan et al., 2023; Chen et
    al., 2023): in each round the draft proposes ``draft_tokens`` tokens per sequence in as many
    calls, and ``network`` scores all of them in one call. Where ``network`` kept all proposals
    of a round, the draft's first call of the next takes the last of them, which it has not
    taken in, with the next token, so that the draft makes no call only to take in its last
    proposal. Greedily, ``network`` keeps the proposals up to the first one that is not its own
    most likely token, and adds that token, so the tokens are those of greedy decoding without a
    draft, up to rounding. Sampling, it keeps each proposal with probability ``min(1, p / q)``,
    for ``network``'s probability ``p`` and the draft's ``q`` after ``temperature``, ``top_k``
    and ``top_p``, and draws the token after the last one kept from ``max(0, p - q)``,
    normalised, or from ``p`` once it kept them all, so the tokens follow ``network``'s
    distribution. Each round therefore adds one to ``draft_tokens + 1`` tokens per sequence for
    one call of ``network``, whose steps take about as long for a few tokens as for one where
    reading the weights takes most of a step. Both caches then drop the
    positions of the proposals not kept (see :meth:`KVCache.truncate`), so they need ``prompt_len +
    max_new_tokens + draft_tokens - 1`` positions and no rolling buffers. ``draft_cache`` is the
    draft's cache, made as ``cache`` is otherwise, and another than ``cache``. ``network``'s calls
    of ``draft_tokens + 1`` tokens run as steps of that length: compiled, in a graph of their own
    with the fixed dispatch (see :meth:`KVCache.compile`). The draft's, of one or two tokens, are
    steps too. With fewer rows than prompts, decoding with a draft batches continuously as above,
    in both caches: the rows of the sequences that stopped in a round take the next prompts before
    the next round.
    ``draft_statistics``, a :class:`DraftStatistics`, adds up the rounds and the proposals that
    ``network`` checked and kept. How many rounds it takes depends on the proposals kept, so
    processes that share the weights of a sharded network (see :class:`KVCache`) would call it
    unequally often: decode without a draft there. A draft takes no ``stop`` or ``continuation``.

    With ``use_cache=False``, ``generate`` makes no cache: each step runs ``network`` once over the
    sequences that go on, each with its context, its prompt and all the tokens after it, or its last
    ``window`` tokens where the context is longer, right-padded, and takes the next token from the
    logits at its last one. That serves networks that a cache cannot run (see :class:`KVCache`)
    and contexts longer than the network takes, which keep their most recent tokens, at the cost of
    computing every context again for each token. ``window`` defaults to the longest input the
    network takes: the length of an ``input_ids`` input of fixed length, to which every call is
    then padded, or the fewest positions its positional encodings hold; a network with neither
    needs it given. Calls of inputs of any length are padded to the longest context in them.
    Sampling, ``stop_token``, ``max_new_tokens``, ``stop`` and ``continuation`` work as with a
    cache, the latter without one and without a ``max_len``; ``max_batch_size`` batches
    continuously, a sequence that stops making room for the next prompt in the next call. While
    the contexts fit into the window, the tokens are those of a cache, up to rounding, but for
    sampling with one generator for all prompts, which gives its numbers out in another order.
    Mixtures of experts apply no capacity limit in these calls either, in this thread only:
    ``capacity_factor`` stays as it is, so other threads, and other networks that share the
    mixtures, run with their limits meanwhile. Each step reads its tokens on the host.
    It takes neither ``cache`` nor a draft.

    With ``return_log_probs=True``, ``generate`` returns ``(tokens, pad_mask, log_probs)``:
    ``log_probs``, float32 ``(batch, n)`` on the tokens' device, holds the log-probability of each
    new token under the network's distribution at its position, the log-softmax of the logits
    divided by ``temperature`` (by 1 when greedy), before ``top_k`` and ``top_p``, as the
    objectives of reinforcement learning that weigh a sample by its probability need. With a
    draft, it is the network's probability of a token it kept, not the draft's. ``log_probs`` is 0
    where ``pad_mask`` is True, and NaN at the tokens that ``continuation`` fed, which no
    distribution chose. It is worked out on the device from the logits of each step, and reads
    nothing more on the host.
    """

    # Validate inputs
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.dtype != torch.long:
        got = (
            f"a {input_ids.dtype} tensor of shape {list(input_ids.shape)}"
            if isinstance(input_ids, Tensor)
            else type(input_ids).__name__
        )
        raise ValueError(
            f"generate needs input_ids as a (batch, prompt_len) tensor of token ids (torch.long), got {got}"
        )
    batch_size, prompt_len = (int(size) for size in input_ids.shape)
    if isinstance(max_new_tokens, Sequence) and not isinstance(max_new_tokens, str):
        budgets = [
            _validate_count("each of max_new_tokens", budget, minimum=1)
            for budget in cast(Sequence[int], max_new_tokens)
        ]
        if len(budgets) != batch_size:
            raise ValueError(
                f"generate needs one max_new_tokens per prompt, {batch_size}, or one number for all, got {len(budgets)}"
            )
    else:
        budgets = [_validate_count("max_new_tokens", max_new_tokens, minimum=0)] * batch_size
    longest = max(budgets, default=0)
    if isinstance(temperature, bool) or not isinstance(temperature, Real) or not math.isfinite(temperature):
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    temperature = float(temperature)
    if temperature < 0:
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    if top_k is not None:
        top_k = _validate_count("top_k", top_k, minimum=1)
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, Real) or not 0.0 < float(top_p) <= 1.0:
            raise ValueError(f"top_p must be a number in (0, 1], got {top_p!r}")
        top_p = float(top_p)
    sampling = _Sampling.of(temperature, top_k, top_p, generator, batch_size)
    if stop_token is not None:
        stop_token = _validate_count("stop_token", stop_token, minimum=0)
    for name, callback in (("stop", stop), ("continuation", continuation)):
        if callback is not None and not callable(callback):
            raise ValueError(f"generate needs {name} as a callable, got {type(callback).__name__}")
    if continuation is not None and cache is None and use_cache:
        raise ValueError(
            "generate carries sequences on (continuation) only in a given cache, whose max_len bounds each "
            "sequence with the tokens fed to it; pass cache"
        )
    if max_batch_size is not None:
        max_batch_size = _validate_count("max_batch_size", max_batch_size, minimum=1)
    if draft is None and draft_cache is not None:
        raise ValueError("generate got a draft_cache without a draft network")
    if draft is None and draft_statistics is not None:
        raise ValueError("generate got draft_statistics without a draft network")
    if draft_statistics is not None and not isinstance(draft_statistics, DraftStatistics):
        raise ValueError(f"generate needs draft_statistics as a DraftStatistics, got {type(draft_statistics).__name__}")
    if not isinstance(return_log_probs, bool):
        raise ValueError(f"generate needs return_log_probs as True or False, got {return_log_probs!r}")
    if not isinstance(use_cache, bool):
        raise ValueError(f"generate needs use_cache as True or False, got {use_cache!r}")
    if use_cache and window is not None:
        raise ValueError("generate takes a window only to decode without a cache; pass use_cache=False")
    if not use_cache and (cache is not None or draft is not None):
        raise ValueError(
            "generate decodes without a cache (use_cache=False) with neither a cache nor a draft; leave them out"
        )
    if window is not None:
        window = _validate_count("window", window, minimum=1)
    if draft is not None:
        if not isinstance(draft, Network):
            raise ValueError(f"generate needs draft as a Network, got {type(draft).__name__}")
        draft_tokens = _validate_count("draft_tokens", draft_tokens, minimum=1)
        if stop is not None or continuation is not None:
            raise ValueError(
                "generate decodes with a draft without stop or continuation, as a round adds several tokens at once; "
                "leave out the draft or the callbacks"
            )
    if pad_mask is None:
        pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    elif pad_mask.dtype != torch.bool or tuple(pad_mask.shape) != tuple(input_ids.shape):
        raise ValueError(
            f"generate needs pad_mask as a boolean tensor shaped like input_ids {list(input_ids.shape)}, "
            f"got {pad_mask.dtype} {list(pad_mask.shape)}"
        )
    if prompt_len == 0:
        raise ValueError(f"generate needs at least one token in every prompt, got input_ids of shape {[batch_size, 0]}")
    empty_rows = pad_mask.all(dim=1).nonzero().flatten().tolist()
    if empty_rows:
        raise ValueError(
            f"generate needs at least one token in every prompt, but pad_mask marks every position of rows "
            f"{empty_rows} as padding"
        )
    validate_right_padded(pad_mask)
    if longest == 0:
        no_log_probs = (
            torch.zeros((batch_size, 0), dtype=torch.float32, device=input_ids.device) if return_log_probs else None
        )
        return _results(input_ids.new_empty((batch_size, 0)), pad_mask.new_empty((batch_size, 0)), no_log_probs)
    if not use_cache:
        width, window = _recomputed_widths(network, window)
        return _results(
            *_generate_recomputing(
                network,
                _prompt_lists(input_ids, pad_mask),
                budgets=budgets,
                sampling=sampling,
                stop_token=stop_token,
                stop=stop,
                continuation=continuation,
                output_name=output_name,
                rows=batch_size if max_batch_size is None else min(batch_size, max_batch_size),
                window=window,
                width=width,
                device=network._input_device() or input_ids.device,
                log_probs=return_log_probs,
            )
        )

    # The prompts' call takes prompt_len positions, and a sequence its prompt and the tokens it
    # feeds; a round with a draft writes up to draft_tokens positions past the last token it keeps.
    # With continuation the cache's max_len bounds each sequence instead
    lengths = (~pad_mask).sum(dim=1).tolist()
    longest_sequences = [] if continuation is not None else [a + b - 1 for a, b in zip(lengths, budgets, strict=True)]
    needed = max([prompt_len, *longest_sequences])
    needed += 0 if draft is None else draft_tokens
    # The caches made here, which nothing else holds: released on the way out
    made: list[KVCache] = []
    if cache is None:
        rows = batch_size if max_batch_size is None else min(batch_size, max_batch_size)
        try:
            cache = KVCache(network, batch_size=rows, max_len=needed)
        except ValueError as error:
            raise ValueError(f"{error}; generate(..., use_cache=False) decodes without a cache") from error
        made.append(cache)
    else:
        if cache.source is not network:
            raise ValueError("generate got a KVCache made from another network")
        _check_graph(cache, "cache")
        if max_batch_size is not None and max_batch_size != cache.batch_size:
            raise ValueError(
                f"generate got max_batch_size={max_batch_size} and a KVCache of batch_size={cache.batch_size}; "
                "give one of them"
            )
        if cache.max_len < needed:
            raise ValueError(f"generate needs a KVCache of at least {needed} positions, got {cache!r}")
        cache.reset()
    try:
        # The positions after its prompt that a sequence takes blocks for in a paged cache at its longest
        extras = [cache.max_len if continuation is not None else budget - 1 for budget in budgets]
        if draft is not None:
            if draft_cache is None:
                draft_cache = KVCache(draft, batch_size=cache.batch_size, max_len=needed)
                made.append(draft_cache)
            elif draft_cache.source is not draft:
                raise ValueError("generate got a draft_cache made from another network than draft")
            elif draft_cache is cache:
                raise ValueError("generate needs a draft_cache of its own, and got the cache as draft_cache")
            elif draft_cache.batch_size != cache.batch_size or draft_cache.max_len < needed:
                raise ValueError(
                    f"generate needs a draft_cache of the cache's {cache.batch_size} rows and {needed} positions, got "
                    f"{draft_cache!r}"
                )
            _check_graph(draft_cache, "draft_cache")
            draft_cache.reset()
            for role, held in (("cache", cache), ("draft_cache", draft_cache)):
                if any(window is not None for window in held._windows):
                    raise ValueError(
                        f"generate decodes with a draft only with caches without rolling buffers, as it drops positions "
                        f"of proposals it does not keep; got {role}={held!r}"
                    )
            return _results(
                *_generate_speculatively(
                    cache,
                    draft_cache,
                    _prompt_lists(input_ids, pad_mask),
                    budgets=budgets,
                    draft_tokens=draft_tokens,
                    sampling=sampling,
                    stop_token=stop_token,
                    output_name=output_name,
                    statistics=draft_statistics,
                    budget=_BlockBudget((cache, draft_cache), pad_mask, [extra + draft_tokens for extra in extras]),
                    log_probs=return_log_probs,
                )
            )
        budget = _BlockBudget((cache,), pad_mask, extras)
        # A paged cache with too few blocks for every sequence at its longest counts them on the host
        # and preempts sequences, and the options that need the host each step, numbers of tokens or
        # generators per prompt, take the same path
        if (
            cache.batch_size != batch_size
            or not budget.fits_all()
            or len(set(budgets)) > 1
            or (sampling.generators is not None and temperature > 0)
            or stop is not None
            or continuation is not None
        ):
            return _results(
                *_generate_continuously(
                    cache,
                    _prompt_lists(input_ids, pad_mask),
                    budgets=budgets,
                    sampling=sampling,
                    stop_token=stop_token,
                    stop=stop,
                    continuation=continuation,
                    output_name=output_name,
                    budget=budget,
                    log_probs=return_log_probs,
                )
            )

        device = cache.lengths.device
        tokens: list[Tensor] = []
        padding: list[Tensor] = []
        log_probs: list[Tensor] = []
        every_row = list(range(batch_size))
        with torch.no_grad():
            # A compiled cache network runs the prompts eagerly, so that it compiles only the
            # one-token step, unless the cache compiles prompts apart, with dynamic shapes
            # On the cache's device, as the other paths build their calls
            pad_mask = pad_mask.to(device)
            # The logits after each prompt's last token alone, not those of every prompt position
            next_logits = _last_logits(
                cache.network,
                {
                    "input_ids": input_ids.to(device),
                    "pad_mask": pad_mask,
                    "causal_mask": make_causal_mask(prompt_len, device=device),
                },
                (~pad_mask).sum(dim=1) - 1,
                output_name,
            )
            step_causal_mask = make_causal_mask(1, device=device)
            stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
            for step in range(longest):
                token = sampling.choose(next_logits, every_row)
                if return_log_probs:
                    log_probs.append(sampling.log_probs(next_logits, token).masked_fill(stopped, 0.0))
                if stop_token is not None:
                    token = token.masked_fill(stopped, stop_token)
                tokens.append(token)
                padding.append(stopped)
                if stop_token is not None:
                    stopped = stopped | (token == stop_token)
                if step + 1 == longest or (stop_token is not None and bool(stopped.all())):
                    break
                # A sequence that has stopped feeds padding, which its length does not count
                outputs = cache.network(
                    input_ids=token[:, None], pad_mask=stopped[:, None], causal_mask=step_causal_mask
                )
                next_logits = _output(outputs, output_name)[:, -1]
        if cache.block_size is not None:
            # Compiled steps hand out blocks unchecked, so that they read nothing on the host
            cache._check_blocks()
        return _results(
            torch.stack(tokens, dim=1),
            torch.stack(padding, dim=1),
            torch.stack(log_probs, dim=1) if return_log_probs else None,
        )
    finally:
        for held in made:
            held.release()


def _results(
    tokens: Tensor, stopped: Tensor, log_probs: Tensor | None
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Return what :func:`generate` returns: the tokens and where sequences had stopped, and the log-probabilities if asked for."""

    return (tokens, stopped) if log_probs is None else (tokens, stopped, log_probs)


def _prompt_lists(input_ids: Tensor, pad_mask: Tensor) -> list[list[int]]:
    """Return each prompt's tokens, without its padding, as a list."""

    lengths = (~pad_mask).sum(dim=1).tolist()
    return [row[:length] for row, length in zip(input_ids.tolist(), lengths, strict=True)]


@dataclasses.dataclass(frozen=True)
class _Sampling:
    """How :func:`generate` picks tokens: greedily, or sampled with one generator or with one per prompt."""

    temperature: float
    top_k: int | None
    top_p: float | None
    generator: torch.Generator | None
    generators: tuple[torch.Generator, ...] | None

    @classmethod
    def of(
        cls,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        generator: torch.Generator | Sequence[torch.Generator] | None,
        num_prompts: int,
    ) -> _Sampling:
        """Return the sampling of checked numbers and ``generator``, one or one per prompt, after checking it."""

        if generator is None or isinstance(generator, torch.Generator):
            return cls(temperature, top_k, top_p, generator, None)
        if not isinstance(generator, Sequence) or not all(isinstance(each, torch.Generator) for each in generator):
            raise ValueError(
                f"generate needs generator as a torch.Generator or a sequence of them, got {type(generator).__name__}"
            )
        if len(generator) != num_prompts:
            raise ValueError(
                f"generate needs one generator per prompt, {num_prompts}, or one for all, got {len(generator)}"
            )
        if len({each.device for each in generator}) > 1:
            raise ValueError(
                f"generate needs the generators on one device, got {sorted({str(each.device) for each in generator})}"
            )
        return cls(temperature, top_k, top_p, None, tuple(generator))

    def probabilities(self, logits: Tensor) -> Tensor:
        """Return the distributions that sampling draws from, on the logits' device."""

        return _probabilities(logits, temperature=self.temperature, top_k=self.top_k, top_p=self.top_p)

    def log_probs(self, logits: Tensor, tokens: Tensor) -> Tensor:
        """Return the log-probability of each of ``tokens`` under the softmax of ``logits`` over the temperature.

        ``logits`` is ``(..., vocab)`` and ``tokens`` ``(...)``; greedy decoding takes a temperature
        of 1. Before ``top_k`` and ``top_p``, in float32 on the logits' device.
        """

        scores = logits.float() if self.temperature == 0.0 else logits.float() / self.temperature
        chosen = tokens.to(logits.device)[..., None]
        return torch.log_softmax(scores, dim=-1).gather(-1, chosen).squeeze(-1)

    def choose(self, logits: Tensor, prompts: Sequence[int | None]) -> Tensor:
        """Return the next token of every row from its logits, ``(rows, vocab)``, on their device, ``(rows,)``.

        ``prompts`` names the prompt of each row, None for a row without a sequence. With a
        generator per prompt, only the rows with a sequence draw, each from its prompt's
        generator, and the others get token 0.
        """

        if self.temperature == 0.0:
            return logits.argmax(dim=-1)
        return self.draw(self.probabilities(logits), prompts)

    def draw(self, probabilities: Tensor, prompts: Sequence[int | None]) -> Tensor:
        """Draw one token per row from ``probabilities``, ``(rows, vocab)``, on their device, ``(rows,)``.

        ``probabilities`` are weights that need not add up to 1. With one generator,
        ``torch.multinomial`` draws for all rows. With one per prompt, each row's generator gives
        one number, and the row's token is the one at which the cumulative weights pass that
        share of their sum: the weights stay on their device, and all rows find their tokens in
        one call.
        """

        if self.generators is None:
            return torch.multinomial(probabilities, 1, generator=self.generator).squeeze(-1)
        numbers = self.uniform((len(prompts), 1), prompts, probabilities.device, dtype=torch.float64)
        drawn = _tokens_at(probabilities, numbers.squeeze(-1))
        idle = torch.tensor([prompt is None for prompt in prompts], dtype=torch.bool, device=drawn.device)
        return drawn.masked_fill(idle, 0)

    def uniform(
        self,
        shape: tuple[int, int],
        prompts: Sequence[int | None],
        device: torch.device,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Return numbers drawn uniformly from [0, 1), ``(rows, n)``: a row of them from each row's generator, or all from one.

        In float32 under any default dtype, as the probabilities they are compared with, unless
        ``dtype`` names another. With a generator per prompt, the rows are drawn on the
        generators' device and moved to ``device`` together, and an idle row holds ones.
        """

        if self.generators is None:
            return torch.rand(shape, generator=self.generator, dtype=dtype, device=device)
        source = self.generators[0].device if self.generators else device
        rows = [
            torch.ones(shape[1], dtype=dtype, device=source)
            if prompt is None
            else torch.rand(shape[1], generator=self.generators[prompt], dtype=dtype, device=source)
            for prompt in prompts
        ]
        return torch.stack(rows).to(device)


def _tokens_at(weights: Tensor, numbers: Tensor) -> Tensor:
    """Return for each row the token at which its cumulative ``weights`` pass the share ``numbers`` of their sum.

    ``weights`` is ``(rows, vocab)``, not negative and not all zero in a row, and ``numbers``
    ``(rows,)`` in [0, 1]. A number drawn uniformly from [0, 1) so draws a token with the
    probability of its weight over the sum. The sums are taken in float64, so that a weight far
    below the sum still moves them, and a token of weight zero is never returned.
    """

    cumulative = weights.double().cumsum(dim=-1)
    total = cumulative[..., -1:]
    # Below the sum, so that a token remains at which the cumulative weights pass the target
    target = torch.minimum(numbers.double()[:, None] * total, torch.nextafter(total, torch.zeros_like(total)))
    tokens = torch.searchsorted(cumulative, target, right=True).clamp(max=int(weights.shape[-1]) - 1)
    # A device may add the weights up in another order for each token, so that the sums rise by a
    # rounding error at a weight of zero: such a token gives way to the most likely one
    found = weights.gather(-1, tokens) > 0
    return torch.where(found, tokens, weights.argmax(dim=-1, keepdim=True)).squeeze(-1)


def _recomputed_widths(network: Network, window: int | None) -> tuple[int | None, int]:
    """Return the width of each call of ``network`` without a cache, None for any, and the window, after checking it.

    A network whose ``input_ids`` input has a fixed length takes calls of that length, and
    contexts of at most that many tokens; one that takes any length, contexts of at most the
    positions its positional encodings hold.
    """

    node = network.nodes.get("input_ids")
    schema = node.schema if isinstance(node, InputNode) else None
    width = int(schema[0]) if schema and int(schema[0]) != WILDCARD_DIM else None
    limits = [
        int(visit.node.max_len)
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, PositionalEncodingNode)
    ]
    longest = width if width is not None else min(limits, default=None)
    if window is None:
        if longest is None:
            raise ValueError(
                f"generate cannot tell the longest input of network {network.name!r}, which takes inputs of any "
                "length and has no positional encoding; pass window"
            )
        return width, longest
    if longest is not None and window > longest:
        raise ValueError(f"generate got window={window}, more tokens than network {network.name!r} takes, {longest}")
    return width, window


def _generate_recomputing(
    network: Network,
    prompts: list[list[int]],
    *,
    budgets: list[int],
    sampling: _Sampling,
    stop_token: int | None,
    stop: Callable[[int, list[int]], bool] | None,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None,
    output_name: str,
    rows: int,
    window: int,
    width: int | None,
    device: torch.device,
    log_probs: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Extend the prompts without a cache, in a call of ``network`` over the contexts that go on per new token.

    Each call takes at most ``rows`` contexts, each its last ``window`` tokens, right-padded to
    ``width``, or to the longest of them for None. A sequence that stops makes room for the next
    prompt in the next call. Returns what :func:`generate` returns, with the log-probabilities if
    ``log_probs`` (otherwise None), for checked arguments.
    """

    num_prompts = len(prompts)
    sequences = _Sequences(budgets, stop_token=stop_token, stop=stop, continuation=continuation, log_probs=log_probs)
    # Each prompt and the tokens after it, generated and fed
    contexts = [list(prompt) for prompt in prompts]
    # The prompts of the sequences that go on, one per row of the next call
    active = list(range(min(rows, num_prompts)))
    queued = len(active)
    with torch.no_grad():
        while active:
            windows = [contexts[prompt][-window:] for prompt in active]
            lengths = [len(tokens) for tokens in windows]
            call_width = max(lengths) if width is None else width
            last = torch.tensor(lengths, dtype=torch.long, device=device)
            # The call alone, not the callbacks, runs without the capacity limits and statistics, as with a cache
            with applying_no_capacity_limits(), counting_no_statistics():
                next_logits = _last_logits(
                    network,
                    {
                        "input_ids": torch.tensor(
                            [tokens + [0] * (call_width - len(tokens)) for tokens in windows],
                            dtype=torch.long,
                            device=device,
                        ),
                        "pad_mask": torch.arange(call_width, device=device)[None, :] >= last[:, None],
                        "causal_mask": make_causal_mask(call_width, device=device),
                    },
                    last - 1,
                    output_name,
                )
            chosen = sampling.choose(next_logits, active)
            sequences.record(sampling, next_logits, chosen)
            going_on: list[int] = []
            for row, (prompt, token) in enumerate(zip(active, chosen.tolist(), strict=True)):
                more = sequences.add(prompt, token, row, held=0, max_len=None)
                if more is not None:
                    contexts[prompt] += [token, *more]
                    going_on.append(prompt)
            # The prompts that wait take the places of the sequences that stopped
            joining = min(rows - len(going_on), num_prompts - queued)
            active = going_on + list(range(queued, queued + joining))
            queued += joining
    return sequences.results(device)


class _BlockBudget:
    """The blocks of paged caches as :func:`generate` plans them on the host, without reading the caches.

    Only real tokens take blocks (see :meth:`KVCache.append`), and each call hands a sequence the
    blocks of the positions it reaches, so a sequence of ``n`` positions holds ``ceil(n /
    block_size)`` blocks of a cache with pools, at most those of ``max_len``. A sequence starts once
    the free blocks hold its tokens and the positions of its next call (:meth:`start`), and where a
    call's new positions do not fit, the sequences that started last give their blocks back and
    wait to start again (see :func:`_generate_continuously`). ``extras`` gives the positions after
    each prompt that its sequence takes at its longest: where every sequence fits at its longest at
    once, none can run out, and ``caches`` is empty, so that nothing is counted.
    """

    def __init__(self, caches: Sequence[KVCache], pad_mask: Tensor, extras: Sequence[int]) -> None:
        """Work out each prompt's blocks at its longest; raise ``ValueError`` for a prompt that alone takes more than a cache has."""

        # The caches with pools, whose blocks are counted
        self.caches = [cache for cache in caches if cache._has_pools]
        prompt_lengths = (~pad_mask).sum(dim=1).tolist() if self.caches else []
        for cache in self.caches:
            longest = max(prompt_lengths)
            if self.blocks(cache, longest) > cache.num_blocks:
                raise ValueError(
                    f"generate needs a KVCache of at least {self.blocks(cache, longest)} blocks, as a prompt of "
                    f"{longest} tokens takes as many blocks of {cache.block_size}; got {cache!r}"
                )
        self._fits_all = all(
            sum(self.blocks(cache, length + extra) for length, extra in zip(prompt_lengths, extras, strict=True))
            <= cache.num_blocks
            for cache in self.caches
        )
        if self._fits_all:
            self.caches = []

    @staticmethod
    def blocks(cache: KVCache, positions: int) -> int:
        """Return how many blocks of ``cache`` a sequence of ``positions`` positions holds."""

        return -(-min(positions, cache.max_len) // cast(int, cache.block_size))

    def fits_all(self) -> bool:
        """Return whether every prompt's sequence fits at once, at its longest."""

        return self._fits_all

    def start(self, cache: KVCache, prompt: int, positions: int, lookahead: int) -> int:
        """Return the free blocks a sequence of ``positions`` positions needs to start, with ``lookahead`` positions more.

        Those of the next call count only up to all of the cache's blocks: a sequence that needs
        more then starts alone and raises when it needs them (see :meth:`refuse`), as a sequence
        that would need more than the cache has at its longest may stop before. A sequence whose
        own positions take more raises ``ValueError`` at once.
        """

        if self.blocks(cache, positions) > cache.num_blocks:
            self.refuse(cache, prompt, positions)
        return min(self.blocks(cache, positions + lookahead), cache.num_blocks)

    def refuse(self, cache: KVCache, prompt: int, positions: int) -> NoReturn:
        """Raise ``ValueError`` for a sequence that alone needs more blocks of ``cache`` than it has."""

        raise ValueError(
            f"generate needs a KVCache of at least {self.blocks(cache, positions)} blocks, as the sequence of prompt "
            f"{prompt} reaches {positions} positions, which take as many blocks of {cache.block_size} with no other "
            f"sequence holding any; got {cache!r}"
        )


def _generate_continuously(
    cache: KVCache,
    prompts: list[list[int]],
    *,
    budgets: list[int],
    sampling: _Sampling,
    stop_token: int | None,
    stop: Callable[[int, list[int]], bool] | None,
    continuation: Callable[[int, list[int]], Sequence[int] | None] | None,
    output_name: str,
    budget: _BlockBudget,
    log_probs: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Extend the prompts in the rows of ``cache``, each row taking the next prompt once its sequence stops.

    A sequence that ``continuation`` carries on takes the tokens it returns in its own row. In a
    paged cache, a row takes the next waiting sequence once ``budget`` lets it start, and the
    calls of each round must fit into the free blocks: where they do not, the sequences that
    started last are preempted, their rows emptied, and wait ahead of the prompts to start again
    with their prompt and all their tokens so far in one call, which gives the logits of their
    next token as their step would have; the tokens and log-probabilities they had stay with
    them. The sequences, and the positions each row holds, are kept on the host, which reads the
    tokens of every step, so the blocks are counted without reading the cache. Returns what
    :func:`generate` returns, with the log-probabilities if ``log_probs`` (otherwise None), for
    checked arguments and an empty cache.
    """

    num_prompts, rows, max_len = len(prompts), cache.batch_size, cache.max_len
    device = cache.lengths.device
    sequences = _Sequences(budgets, stop_token=stop_token, stop=stop, continuation=continuation, log_probs=log_probs)
    # Each row's prompt (None while idle), the positions it holds, its last token, and when its
    # sequence started, the latest highest, which a paged cache preempts first
    row_prompts: list[int | None] = [None] * rows
    held = [0] * rows
    last = [0] * rows
    started = [0] * rows
    starts = 0
    # The sequences that wait for a row: those preempted, in the order they started, then the prompts
    free_rows, waiting = list(range(rows)), collections.deque(range(num_prompts))
    # The rows that feed their last token in the next step, and those that take tokens in a call
    # of their own (see KVCache.for_rows), with the tokens: a prompt, or a sequence's last token
    # and the tokens fed to it, or a preempted sequence's prompt and all its tokens
    stepping: list[int] = []
    passes: dict[int, list[int]] = {}
    step_causal_mask = make_causal_mask(1, device=device)

    with torch.no_grad():
        while True:
            # In a paged cache the step and the calls for rows that take tokens in must fit into
            # the free blocks, so that compiled steps never run out: the sequences that started
            # last give theirs back until they do
            room, preempted = 0, False
            while budget.caches:
                taking = {row: 1 for row in stepping}
                taking.update((row, len(fed)) for row, fed in passes.items())
                new_blocks = sum(
                    budget.blocks(cache, held[row] + count) - budget.blocks(cache, held[row])
                    for row, count in taking.items()
                )
                room = cache.num_blocks - sum(budget.blocks(cache, positions) for positions in held) - new_blocks
                if room >= 0:
                    break
                if len(taking) == 1:
                    ((row, count),) = taking.items()
                    budget.refuse(cache, cast(int, row_prompts[row]), held[row] + count)
                victim = max(taking, key=started.__getitem__)
                cache.reset(rows=[victim])
                if victim in passes:
                    del passes[victim]
                else:
                    stepping.remove(victim)
                waiting.appendleft(cast(int, row_prompts[victim]))
                row_prompts[victim] = None
                held[victim] = 0
                free_rows = sorted([*free_rows, victim])
                preempted = True
            # Free rows take the waiting sequences in turn, with their prompts and the tokens after
            # them, as many as the free blocks hold with their next step; none in a round that
            # preempted, so that a preempted sequence does not start again at once
            while free_rows and waiting and not preempted:
                next_prompt = waiting[0]
                context = prompts[next_prompt] + sequences.sequences[next_prompt]
                if budget.caches:
                    lookahead = 1 if sequences.generated[next_prompt] + 1 < budgets[next_prompt] else 0
                    blocks = budget.start(cache, next_prompt, len(context), lookahead)
                    if blocks > room:
                        break
                    room -= blocks
                waiting.popleft()
                row = free_rows.pop(0)
                row_prompts[row] = next_prompt
                passes[row] = context
                started[row] = starts
                starts += 1
            if not stepping and not passes:
                break
            # The rows that go on take their step, the others feeding padding, before any row
            # takes more tokens in, so that the step fits however many positions those take
            next_logits: Tensor | None = None
            if stepping:
                going_on = set(stepping)
                outputs = cache.network(
                    input_ids=torch.tensor(last, dtype=torch.long, device=device)[:, None],
                    pad_mask=torch.tensor([row not in going_on for row in range(rows)], device=device)[:, None],
                    causal_mask=step_causal_mask,
                )
                next_logits = _output(outputs, output_name)[:, -1]
                for row in stepping:
                    held[row] += 1
            if passes:
                pass_rows = sorted(passes)
                pass_tokens = [passes[row] for row in pass_rows]
                # In one call where the longest fits after the fullest row, otherwise a call per row
                longest = max(len(fed) for fed in pass_tokens)
                fullest = max(held[row] for row in pass_rows)
                groups = (
                    [list(range(len(pass_rows)))]
                    if fullest + longest <= max_len
                    else [[index] for index in range(len(pass_rows))]
                )
                for group in groups:
                    group_rows = [pass_rows[index] for index in group]
                    logits = _run_prompts(
                        cache,
                        group_rows,
                        [pass_tokens[index] for index in group],
                        output_name,
                        room=max_len - max(held[row] for row in group_rows),
                    )
                    if next_logits is None:
                        next_logits = logits.new_zeros((rows, int(logits.shape[-1])))
                    next_logits = next_logits.index_copy(
                        0, torch.tensor(group_rows, dtype=torch.long, device=device), logits
                    )
                for row, fed in zip(pass_rows, pass_tokens, strict=True):
                    held[row] += len(fed)
            next_logits = cast(Tensor, next_logits)

            # Choose each running row's next token, and see which sequences stop
            chosen_tokens = sampling.choose(next_logits, row_prompts)
            sequences.record(sampling, next_logits, chosen_tokens)
            chosen = chosen_tokens.tolist()
            stepping, passes = [], {}
            finished: list[int] = []
            for row, prompt in enumerate(row_prompts):
                if prompt is None:
                    continue
                token = chosen[row]
                last[row] = token
                # A full row cannot take the token in
                more = sequences.add(prompt, token, row, held=held[row], max_len=max_len)
                if more is None:
                    finished.append(row)
                elif more:
                    passes[row] = [token, *more]
                else:
                    stepping.append(row)
            if finished:
                # Emptied, the rows of stopped sequences take the next prompts, and in a paged
                # cache their blocks go to whichever sequence needs them
                cache.reset(rows=finished)
                for row in finished:
                    row_prompts[row] = None
                    held[row] = 0
                free_rows = sorted(free_rows + finished)

    if cache.block_size is not None:
        cache._check_blocks()
    return sequences.results(device)


class _Sequences:
    """The tokens that follow each prompt, generated and fed, for the loops of :func:`generate` that read them.

    ``add`` takes a sequence's next token and says whether the sequence stops, at ``stop_token``,
    after its ``max_new_tokens`` (``budgets``), once its row is full or where ``stop`` says, and
    whether ``continuation`` then carries it on. With ``log_probs``, ``record`` keeps the
    log-probabilities of each step's tokens, on the device, and ``results`` gathers them.
    """

    def __init__(
        self,
        budgets: list[int],
        *,
        stop_token: int | None,
        stop: Callable[[int, list[int]], bool] | None,
        continuation: Callable[[int, list[int]], Sequence[int] | None] | None,
        log_probs: bool,
    ) -> None:
        """Start a sequence without tokens for each of ``budgets``."""

        self.budgets = budgets
        self.stop_token = stop_token
        self.stop = stop
        self.continuation = continuation
        # The tokens after each prompt, those it generated and those fed to it, how many it
        # generated, and where the segment that stop and continuation see starts
        self.sequences: list[list[int]] = [[] for _ in budgets]
        self.generated = [0] * len(budgets)
        self.segment_starts = [0] * len(budgets)
        # With log_probs: the log-probabilities of the rows of each step, and for each token of
        # each sequence where its own is among those of all steps, -1 for a fed token
        self._recorded: list[Tensor] | None = [] if log_probs else None
        self._sources: list[list[int]] = [[] for _ in budgets]
        self._step_start = 0
        self._count = 0

    def record(self, sampling: _Sampling, logits: Tensor, tokens: Tensor) -> None:
        """Keep the log-probabilities of a step's tokens, one per row, which ``add`` then gives the sequences."""

        if self._recorded is not None:
            self._recorded.append(sampling.log_probs(logits, tokens))
            self._step_start = self._count
            self._count += int(tokens.shape[0])

    def add(self, prompt: int, token: int, row: int, *, held: int, max_len: int | None) -> list[int] | None:
        """Add the token that the sequence of ``prompt`` drew in ``row`` of the step; return what it does next.

        That is None if the sequence stops, and otherwise the tokens fed to it after ``token``:
        none if it goes on without them. ``held`` is the positions the sequence holds, before
        ``token``, of at most ``max_len``, None for no bound.
        """

        sequence = self.sequences[prompt]
        sequence.append(token)
        self.generated[prompt] += 1
        if self._recorded is not None:
            self._sources[prompt].append(self._step_start + row)
        full = max_len is not None and held >= max_len
        ends = token == self.stop_token or self.generated[prompt] >= self.budgets[prompt] or full
        callbacks = self.stop is not None or self.continuation is not None
        segment = sequence[self.segment_starts[prompt] :] if callbacks else []
        if not ends and self.stop is not None:
            ends = bool(self.stop(prompt, segment))
        if not ends:
            return []
        returned = None if self.continuation is None else self.continuation(prompt, list(segment))
        if returned is None:
            return None
        fed = _fed_tokens(returned, prompt, self.generated[prompt], self.budgets[prompt], held, max_len)
        sequence.extend(fed)
        self._sources[prompt].extend([-1] * len(fed))
        self.segment_starts[prompt] = len(sequence)
        return fed

    def results(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return the tokens, padded after each sequence, where sequences had stopped, and the log-probabilities."""

        lengths = [len(sequence) for sequence in self.sequences]
        steps = max(lengths)
        fill = 0 if self.stop_token is None else self.stop_token
        tokens = torch.tensor(
            [sequence + [fill] * (steps - len(sequence)) for sequence in self.sequences],
            dtype=torch.long,
            device=device,
        )
        stopped = torch.arange(steps, device=device)[None, :] >= torch.tensor(lengths, device=device)[:, None]
        if self._recorded is None:
            return tokens, stopped, None
        # Padding takes the 0 after the recorded values, and fed tokens the NaN after it
        values = torch.cat(
            [
                *(each.to(device) for each in self._recorded),
                torch.tensor([0.0, math.nan], dtype=torch.float32, device=device),
            ]
        )
        padding, fed = self._count, self._count + 1
        index = [
            [fed if source < 0 else source for source in sources] + [padding] * (steps - len(sources))
            for sources in self._sources
        ]
        return tokens, stopped, values[torch.tensor(index, dtype=torch.long, device=device)]


def _fed_tokens(fed: Any, prompt: int, generated: int, budget: int, held: int, max_len: int | None) -> list[int]:
    """Return the tokens that ``continuation`` returned for a sequence as a list, after checking that they fit.

    ``max_len`` bounds the positions of the sequence, ``held`` of them taken, or is None for no bound.
    """

    if not isinstance(fed, Sequence) or isinstance(fed, str):
        raise ValueError(
            f"generate needs continuation to return None or a sequence of token ids, got {type(fed).__name__} for "
            f"prompt {prompt}"
        )
    tokens = list(fed)
    if any(isinstance(token, bool) or not isinstance(token, Integral) or int(token) < 0 for token in tokens):
        raise ValueError(f"generate needs continuation to return token ids >= 0, got {tokens} for prompt {prompt}")
    if generated >= budget:
        raise ValueError(
            f"generate: continuation carried on the sequence of prompt {prompt}, which generated all its "
            f"max_new_tokens={budget} tokens; return None for a sequence without tokens left"
        )
    if max_len is not None and held + 1 + len(tokens) > max_len:
        raise ValueError(
            f"generate: the sequence of prompt {prompt} holds {held} positions, so its last token and the "
            f"{len(tokens)} tokens continuation returned do not fit into the cache's max_len={max_len}"
        )
    return [int(token) for token in tokens]


def _generate_speculatively(
    cache: KVCache,
    draft_cache: KVCache,
    prompts: list[list[int]],
    *,
    budgets: list[int],
    draft_tokens: int,
    sampling: _Sampling,
    stop_token: int | None,
    output_name: str,
    statistics: DraftStatistics | None,
    budget: _BlockBudget,
    log_probs: bool,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Extend the prompts with proposals of the draft that ``cache.source`` checks, ``draft_tokens`` at a time.

    The rows of the caches take the prompts as in :func:`_generate_continuously`: all at once
    for as many rows as prompts, otherwise each row the next prompt once its sequence stops,
    with paged caches only once ``budget`` lets it start, and where a round's positions do not
    fit into the free blocks the sequences that started last are preempted. A preempted sequence
    starts again with its prompt and all its tokens but the pending one in one call, and then
    holds what it held before, so that its next round draws what it would have drawn; its tokens
    and their log-probabilities stay where they were written. Returns what :func:`generate`
    returns, with the network's log-probabilities of the tokens if ``log_probs`` (otherwise
    None), for checked arguments and empty caches of as many rows.
    """

    num_prompts, rows = len(prompts), cache.batch_size
    device = cache.lengths.device
    row_index = torch.arange(rows, device=device)
    # The tokens of each prompt's sequence, with room for the draft_tokens + 1 tokens a round may
    # add, and how many it has; the last column takes what is not kept, the last row what idle rows write
    width = max(budgets) + draft_tokens + 1
    tokens = torch.full(
        (num_prompts + 1, width), 0 if stop_token is None else stop_token, dtype=torch.long, device=device
    )
    counts = torch.zeros(num_prompts + 1, dtype=torch.long, device=device)
    # With log_probs, the network's log-probability of each of those tokens, written where they are
    scores = torch.zeros((num_prompts + 1, width), dtype=torch.float32, device=device) if log_probs else None
    # Each prompt's max_new_tokens, and one for idle rows
    prompt_budgets = torch.tensor([*budgets, 1], dtype=torch.long, device=device)
    # Each row's prompt (num_prompts while idle), its tokens so far, whether it generates, and its
    # pending token, the last chosen, which neither cache holds yet; and each row's prompt on the
    # host, None while idle, so that a generator per prompt draws for the rows that generate alone
    row_prompt = torch.full((rows,), num_prompts, dtype=torch.long, device=device)
    row_prompts: list[int | None] = [None] * rows
    row_count = torch.zeros(rows, dtype=torch.long, device=device)
    live = torch.zeros(rows, dtype=torch.bool, device=device)
    pending = torch.zeros(rows, dtype=torch.long, device=device)
    # The rows whose draft cache lacks the last proposal of the round before, which the network
    # kept with all the others, and that proposal
    lagging = torch.zeros(rows, dtype=torch.bool, device=device)
    last_proposal = torch.zeros(rows, dtype=torch.long, device=device)
    # The sequences that wait for a row, those preempted first; when each row's sequence started,
    # the latest highest; and the tokens a preempted sequence chose, which it takes in again
    free_rows, waiting = list(range(rows)), collections.deque(range(num_prompts))
    started = [0] * rows
    starts = 0
    resumed: dict[int, list[int]] = {}
    step_causal_mask = make_causal_mask(1, device=device)
    catch_up_causal_mask = make_causal_mask(2, device=device)
    check_causal_mask = make_causal_mask(draft_tokens + 1, device=device)
    offsets = torch.arange(draft_tokens + 1, device=device)
    rounds, proposed_total, accepted_total = 0, row_count.new_zeros(()), row_count.new_zeros(())

    def empty(ended: list[int]) -> None:
        """Empty the rows of sequences that stopped in both caches, for the next prompts."""

        nonlocal free_rows
        cache.reset(rows=ended)
        draft_cache.reset(rows=ended)
        ended_index = torch.tensor(ended, dtype=torch.long, device=device)
        row_prompt.index_fill_(0, ended_index, num_prompts)
        live.index_fill_(0, ended_index, False)
        for row in ended:
            row_prompts[row] = None
        free_rows = sorted(free_rows + ended)

    def round_blocks() -> list[tuple[KVCache, list[int], list[int], int]]:
        """Return, for each paged cache, the positions each row reaches in the next round, the new blocks they take, and the free blocks.

        The network takes in the pending token and ``draft_tokens`` proposals, and the draft the
        pending token, its last proposal where it lags, and all proposals but the last: a round
        reaches ``draft_tokens + 1`` positions past the network's length and ``draft_tokens``
        past the draft's, one more where it lags. Rows without a sequence reach none. Reads the
        caches on the host, once for all of them.
        """

        if not budget.caches:
            return []
        ahead: dict[int, int | Tensor] = {id(cache): draft_tokens + 1, id(draft_cache): draft_tokens + lagging.long()}
        reaches, taken, free = [], [], []
        for held_cache in budget.caches:
            block_size = cast(int, held_cache.block_size)
            reach = (held_cache.lengths + ahead[id(held_cache)]).clamp(max=held_cache.max_len).masked_fill(~live, 0)
            blocks = torch.div(reach + block_size - 1, block_size, rounding_mode="floor")
            reaches.append(reach)
            taken.append((blocks - held_cache._held_blocks).clamp(min=0))
            free.append(held_cache._free_count.reshape(1))
        on_host = torch.cat((*reaches, *taken, *free)).tolist()
        count = len(budget.caches)
        return [
            (
                held_cache,
                on_host[index * rows : (index + 1) * rows],
                on_host[(count + index) * rows : (count + index + 1) * rows],
                on_host[2 * count * rows + index],
            )
            for index, held_cache in enumerate(budget.caches)
        ]

    def taken_in(prompt: int) -> list[int]:
        """Return the tokens a waiting sequence starts with: its prompt, and a preempted one's tokens but the pending one."""

        return prompts[prompt] + resumed.get(prompt, [0])[:-1]

    # Compiled caches run the network's checks of draft_tokens + 1 tokens, and the draft's calls
    # of two, as steps of those lengths
    with torch.no_grad(), cache._steps_of(draft_tokens + 1), draft_cache._steps_of(2):
        while True:
            # Free rows take the waiting sequences in both networks, as many as the free blocks of
            # paged caches hold with their first round. A new prompt's first token is the network's,
            # and a row whose sequence it ends takes the next one at once; a preempted sequence takes
            # in its tokens but the pending one, and goes on from there
            while free_rows and waiting:
                room = [free - sum(taken) for _, _, taken, free in round_blocks()]
                chosen: list[int] = []
                for prompt in itertools.islice(waiting, len(free_rows)):
                    positions = len(taken_in(prompt))
                    blocks = [
                        budget.start(held_cache, prompt, positions, draft_tokens + int(held_cache is cache))
                        for held_cache in budget.caches
                    ]
                    if any(need > left for need, left in zip(blocks, room, strict=True)):
                        break
                    room = [left - need for need, left in zip(blocks, room, strict=True)]
                    chosen.append(prompt)
                if not chosen:
                    break
                refilled, free_rows = free_rows[: len(chosen)], free_rows[len(chosen) :]
                for row in refilled:
                    waiting.popleft()
                    started[row] = starts
                    starts += 1
                refill_tokens = [taken_in(prompt) for prompt in chosen]
                logits = _run_prompts(cache, refilled, refill_tokens, output_name, room=cache.max_len)
                draft_logits = _run_prompts(draft_cache, refilled, refill_tokens, output_name, room=draft_cache.max_len)
                if int(draft_logits.shape[-1]) != int(logits.shape[-1]):
                    raise ValueError(
                        f"generate needs a draft with the network's vocabulary of {int(logits.shape[-1])} tokens, "
                        f"got logits of {int(draft_logits.shape[-1])}"
                    )
                refilled_index = torch.tensor(refilled, dtype=torch.long, device=device)
                row_prompt.index_copy_(0, refilled_index, torch.tensor(chosen, dtype=torch.long, device=device))
                lagging.index_fill_(0, refilled_index, False)
                fresh: list[int] = []
                for index, (row, prompt) in enumerate(zip(refilled, chosen, strict=True)):
                    row_prompts[row] = prompt
                    if prompt not in resumed:
                        fresh.append(index)
                        continue
                    # A preempted sequence goes on with the token it had chosen
                    chosen_tokens = resumed.pop(prompt)
                    row_count[row] = len(chosen_tokens)
                    pending[row] = chosen_tokens[-1]
                    live[row] = True
                if not fresh:
                    continue
                fresh_rows = [refilled[index] for index in fresh]
                fresh_prompts = [chosen[index] for index in fresh]
                if len(fresh) < len(chosen):
                    logits = logits[torch.tensor(fresh, dtype=torch.long, device=logits.device)]
                first = sampling.choose(logits, fresh_prompts)
                fresh_index = torch.tensor(fresh_rows, dtype=torch.long, device=device)
                prompt_index = torch.tensor(fresh_prompts, dtype=torch.long, device=device)
                tokens[prompt_index, 0] = first
                if scores is not None:
                    scores[prompt_index, 0] = sampling.log_probs(logits, first).to(device)
                counts.index_fill_(0, prompt_index, 1)
                row_count.index_fill_(0, fresh_index, 1)
                pending.index_copy_(0, fresh_index, first)
                ends = prompt_budgets[prompt_index] == 1
                if stop_token is not None:
                    ends = ends | (first == stop_token)
                live.index_copy_(0, fresh_index, ~ends)
                ended = [row for row, row_ends in zip(fresh_rows, ends.tolist(), strict=True) if row_ends]
                if ended:
                    empty(ended)
            if not bool(live.any()):
                break

            # Paged caches must hold every position the round reaches, so that compiled calls never
            # run out of blocks: the sequences that started last give theirs back until they do
            while True:
                short = next(
                    ((held_cache, reach) for held_cache, reach, taken, free in round_blocks() if sum(taken) > free),
                    None,
                )
                if short is None:
                    break
                running = [row for row, prompt in enumerate(row_prompts) if prompt is not None]
                if len(running) == 1:
                    budget.refuse(short[0], cast(int, row_prompts[running[0]]), short[1][running[0]])
                victim = max(running, key=started.__getitem__)
                prompt = cast(int, row_prompts[victim])
                resumed[prompt] = tokens[prompt, : int(row_count[victim])].tolist()
                empty([victim])
                waiting.appendleft(prompt)

            # The network's cache holds every token so far but the pending one, and so does the
            # draft's, but for the last proposal kept where it lags. Idle rows feed padding
            idle = ~live
            held = cache.lengths.clone()
            # The draft proposes draft_tokens tokens in as many calls: the first takes the pending
            # token, after that proposal where the draft lags, and each later one the proposal before
            fed, proposals, proposal_logits = pending, [], []
            for index in range(draft_tokens):
                if index == 0 and bool(lagging.any()):
                    outputs = draft_cache.network(
                        input_ids=torch.stack((torch.where(lagging, last_proposal, pending), pending), dim=1),
                        pad_mask=torch.stack((idle, idle | ~lagging), dim=1),
                        causal_mask=catch_up_causal_mask,
                    )
                    step_logits = _output(outputs, output_name)[row_index, lagging.long()]
                else:
                    outputs = draft_cache.network(
                        input_ids=fed[:, None], pad_mask=idle[:, None], causal_mask=step_causal_mask
                    )
                    # A copy: the logits are read after the draft's next calls, and a step compiled
                    # as a CUDA graph (mode="reduce-overhead") overwrites its outputs in the next run.
                    step_logits = _output(outputs, output_name)[:, -1].clone()
                fed = sampling.choose(step_logits, row_prompts)
                proposals.append(fed)
                proposal_logits.append(step_logits)
            proposed = torch.stack(proposals, dim=1)  # (rows, draft_tokens)

            # The network scores the pending token and the proposals in one call
            outputs = cache.network(
                input_ids=torch.cat((pending[:, None], proposed), dim=1),
                pad_mask=idle[:, None].repeat(1, draft_tokens + 1),
                causal_mask=check_causal_mask,
            )
            check_logits = _output(outputs, output_name)
            kept, next_token = _check_proposals(
                proposed,
                torch.stack(proposal_logits, dim=1),
                check_logits,
                sampling=sampling,
                prompts=row_prompts,
            )
            rounds += 1
            proposed_total += draft_tokens * live.sum()
            accepted_total += kept.masked_fill(idle, 0).sum()

            # New tokens: the proposals kept, then the network's own; up to a stop token and the
            # sequence's max_new_tokens, and none for idle rows, whose writes go to the last row
            new = torch.cat((proposed, proposed[:, :1]), dim=1).scatter(1, kept[:, None], next_token[:, None])
            row_budget = prompt_budgets[row_prompt]
            added = torch.minimum(kept + 1, row_budget - row_count)
            if stop_token is not None:
                stops = (new == stop_token) & (offsets < added[:, None])
                added = torch.where(stops.any(dim=1), stops.long().argmax(dim=1) + 1, added)
            added = added.masked_fill(idle, 0)
            written = offsets < added[:, None]
            columns = torch.where(written, row_count[:, None] + offsets, width - 1)
            tokens.index_put_((row_prompt[:, None].expand_as(columns), columns), new)
            if scores is not None:
                # The network's logits at each of the call's positions are those of the token after it
                new_scores = sampling.log_probs(check_logits, new).to(device)
                scores.index_put_((row_prompt[:, None].expand_as(columns), columns), new_scores)
            finished = live & (row_count + added >= row_budget)
            if stop_token is not None:
                finished = finished | ((new == stop_token) & written).any(dim=1)
            row_count = row_count + added
            counts.index_put_((row_prompt,), row_count)

            # Both caches keep the pending token and the proposals kept, for the sequences that go on.
            # The draft took in all proposals but the last, so it lacks that one where all were kept
            live = live & ~finished
            keep = (kept + 1).masked_fill(~live, 0)
            cache.truncate(held + keep)
            lagging = live & (kept == draft_tokens)
            draft_cache.truncate(torch.minimum(held + keep - lagging.long(), draft_cache.lengths))
            last_proposal = proposed[:, -1]
            pending = next_token
            ended = finished.nonzero().flatten().tolist()
            if ended:
                # Emptied, the rows of stopped sequences take the next prompts, and in paged caches
                # their blocks go to whichever sequence needs them
                empty(ended)

    for held_cache in (cache, draft_cache):
        if held_cache.block_size is not None:
            held_cache._check_blocks()
    if statistics is not None:
        statistics.rounds += rounds
        statistics.proposed += int(proposed_total)
        statistics.accepted += int(accepted_total)
    counts = counts[:num_prompts]
    steps = int(counts.max())
    stopped = torch.arange(steps, device=device)[None, :] >= counts[:, None]
    if scores is None:
        return tokens[:num_prompts, :steps], stopped, None
    return tokens[:num_prompts, :steps], stopped, scores[:num_prompts, :steps].masked_fill(stopped, 0.0)


def _check_proposals(
    proposed: Tensor,
    proposal_logits: Tensor,
    logits: Tensor,
    *,
    sampling: _Sampling,
    prompts: Sequence[int | None],
) -> tuple[Tensor, Tensor]:
    """Return how many proposals each sequence keeps, ``(batch,)``, and the token after them, ``(batch,)``.

    ``proposed`` is ``(batch, k)``, drawn from the draft's ``proposal_logits``, ``(batch, k,
    vocab)``, and ``logits``, ``(batch, k + 1, vocab)``, are the network's for the pending token
    and each proposal. ``prompts`` names the prompt of each row, None for an idle one, whose
    generator draws for it if there is one per prompt.
    """

    rows = torch.arange(int(proposed.shape[0]), device=proposed.device)
    if sampling.temperature == 0.0:
        # Greedily: the proposals that are the network's own choices, then its next choice
        choices = logits.argmax(dim=-1)  # (batch, k + 1)
        kept = torch.cumprod((proposed == choices[:, :-1]).long(), dim=1).sum(dim=1)
        return kept, choices[rows, kept]
    # Each proposal stays with probability min(1, p / q), as long as all before it stayed
    target = sampling.probabilities(logits)  # (batch, k + 1, vocab)
    draft = sampling.probabilities(proposal_logits)  # (batch, k, vocab)
    here = proposed.to(target.device)
    target_chance = target[:, :-1].gather(-1, here[..., None]).squeeze(-1)
    draft_chance = draft.gather(-1, here[..., None]).squeeze(-1)
    uniform = sampling.uniform((int(here.shape[0]), int(here.shape[1])), prompts, target.device)
    kept = torch.cumprod((uniform * draft_chance < target_chance).long(), dim=1).sum(dim=1)
    # The next token comes from max(0, p - q) at the first proposal not kept, or from p once all
    # were kept, which a q of zeros after the last proposal gives
    draft = torch.cat((draft, torch.zeros_like(draft[:, :1])), dim=1)
    target_rows = rows.to(target.device)
    residual = (target[target_rows, kept] - draft[target_rows, kept]).clamp(min=0)
    residual = torch.where(residual.sum(dim=-1, keepdim=True) > 0, residual, target[target_rows, kept])
    return kept.to(proposed.device), sampling.draw(residual, prompts).to(proposed.device)


def _run_prompts(cache: KVCache, rows: list[int], prompts: list[list[int]], output_name: str, *, room: int) -> Tensor:
    """Run tokens in the given rows of ``cache``; return the logits of each row's last one, ``(rows, vocab)``.

    ``prompts`` holds the tokens of each row, a prompt or tokens that follow those the row holds,
    and ``room`` the positions the fullest of the rows has left.
    """

    lengths = [len(prompt) for prompt in prompts]
    width = max(lengths)
    if cache.compiles_prompts and width == 1 and room > 1:
        # Padded to two tokens, so that compiled prompts of one token take the graph of longer ones
        width = 2
    device = cache.lengths.device
    inputs = {
        "input_ids": torch.tensor(
            [prompt + [0] * (width - len(prompt)) for prompt in prompts], dtype=torch.long, device=device
        ),
        "pad_mask": torch.arange(width, device=device)[None, :]
        >= torch.tensor(lengths, dtype=torch.long, device=device)[:, None],
        "causal_mask": make_causal_mask(width, device=device),
    }
    last = torch.tensor(lengths, dtype=torch.long, device=device) - 1
    if rows == list(range(cache.batch_size)):
        return _last_logits(cache.network, inputs, last, output_name)
    with cache.for_rows(rows):
        return _last_logits(cache.network, inputs, last, output_name)


def _probabilities(logits: Tensor, *, temperature: float, top_k: int | None, top_p: float | None = None) -> Tensor:
    """Return the distribution that sampling draws from, the softmax of ``logits / temperature``.

    Over the ``top_k`` most likely tokens if given, and then over the nucleus if ``top_p`` is:
    the most likely tokens up to and with the first at which their probabilities add up to
    ``top_p``.
    """

    scores = logits.float() / temperature
    if top_k is not None and top_k < scores.shape[-1]:
        threshold = torch.topk(scores, top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < threshold, float("-inf"))
    if top_p is not None:
        ordered, order = torch.sort(scores, dim=-1, descending=True)
        ordered_probabilities = torch.softmax(ordered, dim=-1)
        # A token is dropped where the more likely ones before it reach top_p; the first never is
        before = torch.cumsum(ordered_probabilities, dim=-1) - ordered_probabilities
        drop = before >= top_p
        drop[..., 0] = False
        scores = scores.masked_fill(drop.scatter(-1, order, drop), float("-inf"))
    return torch.softmax(scores, dim=-1)


def _last_logits(network: Network, inputs: dict[str, Any], last: Tensor, output_name: str) -> Tensor:
    """Run ``network`` on ``inputs`` and return the logits at each sequence's position ``last``, ``(batch, vocab)``.

    The nodes after the last layer that attends compute those positions alone where they can
    (see :meth:`~neubau.network.Network.outputs_at`): a prompt's other positions feed the
    layers and the cache, and their logits, of the whole vocabulary each, nobody reads.
    """

    if int(inputs["input_ids"].shape[1]) == 1:
        # One token per sequence leaves nothing to pick, and a compiled cache runs it as a step
        return _output(network(**inputs), output_name)[:, -1]
    names = sorted(node.name for node in network.nodes.values() if isinstance(node, OutputNode))
    if output_name not in names:
        raise ValueError(f"generate: the network has no output {output_name!r}; it has {names}")
    logits = network.outputs_at(last, [output_name], **inputs)[output_name]
    if not isinstance(logits, Tensor) or logits.ndim != 2:
        got = (
            f"shape {list(logits.shape)} for one position of each sequence"
            if isinstance(logits, Tensor)
            else type(logits).__name__
        )
        raise ValueError(f"generate needs logits shaped (batch, seq_len, vocab) under {output_name!r}, got {got}")
    return logits


def _output(outputs: dict[str, Any], output_name: str) -> Tensor:
    """Return the logits a network produced under ``output_name``."""

    if output_name not in outputs:
        raise ValueError(f"generate: the network has no output {output_name!r}; it has {sorted(outputs)}")
    logits = outputs[output_name]
    if not isinstance(logits, Tensor) or logits.ndim != 3:
        got = f"shape {list(logits.shape)}" if isinstance(logits, Tensor) else type(logits).__name__
        raise ValueError(f"generate needs logits shaped (batch, seq_len, vocab) under {output_name!r}, got {got}")
    return logits


def _validate_count(name: str, value: Any, *, minimum: int) -> int:
    """Return ``value`` as an ``int`` if it is an integer of at least ``minimum``."""

    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


__all__ = ["DraftStatistics", "KVCache", "generate"]
