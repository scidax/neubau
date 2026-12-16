"""Key-value caching and text generation for causal networks.

A :class:`KVCache` keeps the keys and values that the causal attention layers of a network
computed for earlier positions, so that the network runs on new tokens only: a batch of
prompts once, then one token per sequence and call.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import torch
from torch import Tensor

from neubau.constants import WILDCARD_DIM
from neubau.network import Network
from neubau.node_types.attention import CrossAttentionNode, MultiHeadAttentionNode, SelfAttentionNode
from neubau.node_types.base_node import _RUNNING_NETWORK, Node, validate_right_padded
from neubau.node_types.embeddings import PositionalEncodingNode
from neubau.node_types.io import InputNode
from neubau.node_types.pooling import MaskedTokenMeanPoolNode
from neubau.node_types.transformer_blocks import CausalEncoderLayer, DecoderLayer, EncoderLayer
from neubau.utils import walk_child_nodes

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


class KVCache:
    """Keys and values of a causal network's attention layers, so that it runs on new tokens only.

    ``KVCache(network, batch_size=B, max_len=L)`` allocates, for every
    :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer` of ``network``
    (population layers included), a key and a value buffer of shape
    ``(B, heads, L, head_dim)``, and ``lengths``, a ``(B,)`` tensor with the number of
    positions each sequence holds. ``cache.network`` is a network over the same nodes whose
    inputs take any sequence length, and it runs them with the cache: it sets the run setting
    ``kv_cache``. Each call of it takes the next tokens of every sequence, the prompts first
    and then one token per sequence, and returns outputs for those tokens only, equal up to
    rounding to the outputs of the whole sequence at their positions:

    - positional encodings continue from each sequence's length;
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
    ``torch.compile`` traces the network, as NEUBAU's other content checks are: a compiled
    call is not checked.

    Cached calls must not compute gradients: run them under ``torch.no_grad()``, otherwise a
    layer raises ``ValueError``. Dropout acts in training mode, so call ``network.eval()``
    first unless it is wanted. ``cache.network`` sets the run settings that ``network`` had
    when the cache was made, with ``kv_cache``, before every call, and afterwards leaves every
    node with the values it held before the call, so the nodes run as before in other
    networks, including networks wrapped with ``torch.compile``. ``network`` itself is not
    changed, and the cache is never saved. The buffers are on the devices of the layers'
    weights when the cache is made, in their dtype or in ``dtype``, for example
    ``torch.bfloat16`` under autocast. Copies of nodes and networks share a cache.

    ``network`` may contain no other node that combines positions, such as a non-causal
    encoder layer or an attention node, and it may run each causal layer once only. Every
    :class:`~neubau.node_types.embeddings.PositionalEncodingNode` needs ``max_len >= L``.
    """

    def __init__(
        self,
        network: Network,
        *,
        batch_size: int,
        max_len: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Allocate a cache for ``batch_size`` sequences of up to ``max_len`` positions each."""

        if not isinstance(network, Network):
            raise TypeError(f"KVCache needs a Network, got {type(network).__name__}")
        if dtype is not None and not isinstance(dtype, torch.dtype):
            raise TypeError(f"KVCache dtype must be a torch.dtype or None, got {dtype!r}")
        self.batch_size = _validate_count("batch_size", batch_size, minimum=1)
        self.max_len = _validate_count("max_len", max_len, minimum=1)
        self.source = network
        if network._structure_dirty:
            network._update_graph_state(strict=True)
        layers = self._cached_layers()
        self.network: Network = _CachedNetwork(network, self)

        # Buffers per layer, in the order the network runs the layers
        self._slots: dict[str, int] = {}
        self._keys: list[Tensor] = []
        self._values: list[Tensor] = []
        for slot, layer in enumerate(layers):
            weight = layer.self_attn.in_proj_weight
            shape = (self.batch_size, layer.num_heads, self.max_len, layer.d_model // layer.num_heads)
            # Zeros, not empty memory: masked positions must hold finite values, since a masked
            # NaN value would still spread through the attention weights' zeros
            buffer_dtype = weight.dtype if dtype is None else dtype
            self._keys.append(torch.zeros(shape, dtype=buffer_dtype, device=weight.device))
            self._values.append(torch.zeros(shape, dtype=buffer_dtype, device=weight.device))
            self._slots[str(layer.object_id)] = slot
        device = layers[0].self_attn.in_proj_weight.device
        self.lengths = torch.zeros(self.batch_size, dtype=torch.long, device=device)
        self._key_positions = torch.arange(self.max_len, device=device)
        # The slot the next layer appends to, checked in eager mode
        self._next_slot = 0

    def _cached_layers(self) -> list[CausalEncoderLayer]:
        """Return the causal layers of the network in the order it runs them, after checking its nodes."""

        network = self.source
        layers: list[CausalEncoderLayer] = []
        for node_key in network.execution_order or []:
            for visit in walk_child_nodes([network.nodes[node_key]]):
                node = visit.node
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
        return layers

    def __repr__(self) -> str:
        return (
            f"KVCache(network={self.source.name!r}, batch_size={self.batch_size}, max_len={self.max_len}, "
            f"layers={len(self._keys)})"
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> KVCache:
        """Return the cache itself: a copy of a node or network that holds it shares it."""

        return self

    def reset(self) -> None:
        """Empty the cache for new sequences; the buffers keep their size."""

        self.lengths.zero_()
        self._next_slot = 0

    def compile(self, **options: Any) -> None:
        """Compile ``cache.network`` in place with ``torch.compile``, with ``dynamic=False`` unless given.

        A network compiled in place still sets its run settings before every call. Every
        one-token call has the same shapes, so the steps compile once; calls of other
        lengths, such as a prompt, compile again unless they run eagerly, for example under
        ``torch.compiler.set_stance("force_eager")``. Other options,
        such as ``backend``, ``mode`` and ``fullgraph``, go to ``torch.compile``.
        """

        options.setdefault("dynamic", False)
        self.network.compile(**options)

    def positions(self, x: Tensor) -> Tensor:
        """Return the positions, ``(batch, seq_len)``, of the new tokens of a call with input ``x``.

        ``x`` holds the batch and the new tokens on its first two dimensions. Raises
        ``ValueError`` for another batch size and, in eager mode, for a call that does not fit.
        """

        seq_len = int(x.shape[1])
        self._check_call(int(x.shape[0]), seq_len)
        return self.lengths[:, None] + torch.arange(seq_len, device=self.lengths.device)

    def append(self, layer: Node, key: Tensor, value: Tensor, pad_mask: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        """Write a causal layer's keys and values of the new tokens; return what the layer attends to.

        ``key`` and ``value`` are ``(batch, heads, seq_len, head_dim)``, and ``pad_mask`` is
        ``(batch, seq_len)``, True for padding, or None. Returns the layer's key and value
        buffers, ``(batch, heads, max_len, head_dim)``, and a boolean ``(batch, 1, seq_len,
        max_len)`` mask of the positions each new token attends to: its own and the earlier
        ones. The layers call this in the order of the network; the last one advances
        ``lengths``.
        """

        slot = self._slots.get(str(layer.object_id))
        if slot is None:
            raise ValueError(f"KVCache has no buffers for layer {layer.name!r}; make the cache from its network")
        if torch.is_grad_enabled() and (key.requires_grad or value.requires_grad):
            raise ValueError(
                f"KVCache: layer {layer.name!r} computes gradients; run cached calls under torch.no_grad()"
            )
        batch_size, _, seq_len, _ = key.shape
        if not torch.compiler.is_compiling():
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

        positions = self.lengths[:, None] + torch.arange(seq_len, device=self.lengths.device)
        index = positions[:, None, :, None].expand(key.shape)
        keys, values = self._keys[slot], self._values[slot]
        keys.scatter_(2, index, key.to(dtype=keys.dtype))
        values.scatter_(2, index, value.to(dtype=values.dtype))
        visible = self._key_positions <= positions[:, None, :, None]
        if slot == len(self._keys) - 1:
            # Padding does not count, so the next real token takes the first padded position
            self.lengths.add_(seq_len if pad_mask is None else (~pad_mask).sum(dim=1))
        return keys, values, visible

    def _check_call(self, batch_size: int, seq_len: int) -> None:
        """Raise ``ValueError`` for another batch size and, in eager mode, for a call that does not fit."""

        if batch_size != self.batch_size:
            raise ValueError(f"KVCache holds batch_size={self.batch_size} sequences, got a batch of {batch_size}")
        if torch.compiler.is_compiling():
            return
        held = int(self.lengths.max())
        if held + seq_len > self.max_len:
            raise ValueError(
                f"KVCache is full: a sequence holds {held} of max_len={self.max_len} positions, so {seq_len} new "
                "positions do not fit; make a cache with a larger max_len, or reset it"
            )


class _CachedNetwork(Network):
    """A network over the nodes of another, with inputs of any length, that runs them with a cache.

    Its inputs have a wildcard wherever the source's inputs have the source's sequence length
    (see ``_sequence_length``), or, where that is unknown, in the first dimension.
    """

    def __init__(self, source: Network, cache: KVCache) -> None:
        seq_len = _sequence_length(source)
        nodes: dict[str, Any] = {
            key: (
                InputNode(name=node.name, schema=_any_length_schema(node.schema, seq_len))
                if isinstance(node, InputNode)
                else node
            )
            for key, node in source.nodes.items()
        }
        super().__init__(name=f"{source.name}_kv_cache", nodes=nodes)
        self.kv_cache = cache
        # The shared nodes keep the schemas their own networks configured
        shared = [visit.node for visit in walk_child_nodes(source.nodes.values())]
        states = [(node, node._capture_schema_state()) for node in shared]
        try:
            self._replace_connections({key: list(connections) for key, connections in source.connections.items()})
            self._update_graph_state(strict=True)
        finally:
            for node, state in states:
                node._restore_schema_state(state)
        self._run_settings = {**source._run_settings, "kv_cache": cache}
        self._node_run_settings = {key: dict(values) for key, values in source._node_run_settings.items()}
        self._run_settings_plan = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run with the cache; afterwards every node holds the run settings it held before."""

        if torch.compiler.is_compiling() or _RUNNING_NETWORK.get() is not None:
            return super().__call__(*args, **kwargs)
        if self._run_settings_plan is None:
            self._run_settings_plan = self._build_run_settings_plan()
        previous = [(node, name, node._run_setting_values[name]) for node, name, _ in self._run_settings_plan]
        self.kv_cache._next_slot = 0
        try:
            return super().__call__(*args, **kwargs)
        finally:
            for node, name, value in previous:
                node._run_setting_values[name] = value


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


def _any_length_schema(schema: list[int], seq_len: int | None) -> list[int]:
    """Return ``schema`` with a wildcard for every dimension of length ``seq_len``, or for the first one."""

    if seq_len is None:
        return [WILDCARD_DIM, *schema[1:]] if schema else []
    return [WILDCARD_DIM if dim == seq_len else dim for dim in schema]


def _validate_count(name: str, value: Any, *, minimum: int) -> int:
    """Return ``value`` as an ``int`` if it is an integer of at least ``minimum``."""

    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


__all__ = ["KVCache"]
