from __future__ import annotations

import copy
import functools
import warnings
import weakref
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast
import torch
import torch._guards
import torch.utils.checkpoint
from torch import Tensor
from torch._dynamo.comptime import comptime
from torch.fx.experimental.symbolic_shapes import statically_known_true

from neubau.decode_attention import flex_decode_attention, use_flex_decoding
from neubau.sequence_attention import (
    KERNEL_FALLBACK_WARNINGS,
    KERNEL_NAMES,
    cached_block_mask,
    flex_attention_obstacles,
    flex_sequence_attention,
    sequence_block_mask,
    validate_attention_kernel,
    varlen_attention_obstacles,
    varlen_document_attention,
)
from neubau.node_types.base_node import (
    Node,
    Schema,
    Schemas,
    _empty_attention_output,
    validate_batch_sequence_mask,
    validate_causal_mask,
    validate_documents,
    validate_documents_schema,
    validate_kv_cache,
    validate_right_padded,
    _MASK_CACHE_LIMIT,
    _NO_NETWORK,
    _RUN_STATE,
    _mask_cache_key,
    _recompute_contexts,
    _RunKey,
    _attend,
    run_setting,
)
from neubau.node_types.layer_modules import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROTARY_BASE,
    GatedFeedForward,
    GroupedQueryAttention,
    NormKind,
    RotaryScaling,
    _additive_mask,
    make_norm,
    validate_norm,
    validate_optional_count,
    validate_positive_number,
)
from neubau.node_types.layer_statistics import (
    active_counts,
    attention_queries_and_keys,
    describe_activity,
    describe_mean,
    describe_rms,
    entropy_sums,
    feed_forward_with_activity,
    mean_square_sums,
    score_mask,
)
from neubau.utils import (
    ActivationName,
    _is_traced,
    document_boundaries,
    document_mask,
    document_positions,
    ensure_int_list,
    get_activation_module,
    validate_activation_name,
    validate_flag,
    validate_optional_probability,
)

if TYPE_CHECKING:
    from neubau.generation import KVCache

PaddingSide = Literal["any", "right"]
PADDING_SIDES: tuple[PaddingSide, ...] = ("any", "right")
RightPaddingCheck = Literal["first", "always", "off"]
RIGHT_PADDING_CHECKS: tuple[RightPaddingCheck, ...] = ("first", "always", "off")


def validate_padding_side(value: Any) -> PaddingSide:
    """Return ``value`` if it is a valid ``padding_side``."""

    if value not in PADDING_SIDES:
        raise ValueError(f"padding_side must be 'any' or 'right', got {value!r}")
    return cast(PaddingSide, value)


def validate_right_padding_check(value: Any) -> RightPaddingCheck:
    """Return ``value`` if it is a valid ``right_padding_check``."""

    if value not in RIGHT_PADDING_CHECKS:
        raise ValueError(f"right_padding_check must be one of {list(RIGHT_PADDING_CHECKS)}, got {value!r}")
    return cast(RightPaddingCheck, value)


# The statistics an encoder layer counts (see EncoderLayer)
LAYER_STATISTICS: tuple[str, ...] = (
    "tokens",
    "attention_entropy",
    "attention_rms",
    "feed_forward_rms",
    "unit_activity",
)
# The statistics a decoder layer counts (see DecoderLayer)
DECODER_STATISTICS: tuple[str, ...] = (
    "tokens",
    "attention_entropy",
    "cross_attention_entropy",
    "attention_rms",
    "cross_attention_rms",
    "feed_forward_rms",
    "unit_activity",
)
# The statistics a feed-forward block counts (see FeedForwardBlock)
FEED_FORWARD_STATISTICS: tuple[str, ...] = ("tokens", "output_rms", "unit_activity")

# With right_padding_check="first", the most batches without padding a layer checks per network and mode
RIGHT_PADDING_BATCHES_WITHOUT_PADDING = 8


class FeedForwardBlock(Node):
    """Transformer feed-forward block preserving sequence length.

    With ``statistics_enabled`` set, the block counts statistics of every token it gets while it
    trains, padding included, since it takes no pad mask (see
    :meth:`~neubau.node_types.base_node.Node.statistics`): ``tokens``, their number;
    ``output_rms``, the root mean square of the features of its output; and ``unit_activity``,
    for each hidden unit, the share of the tokens for which its activation is above zero, so
    that units that are never active can be pruned (:func:`~neubau.transformations.prune_feed_forward`).
    """

    STATISTICS: ClassVar[tuple[str, ...]] = FEED_FORWARD_STATISTICS

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        d_ff: int,
        dropout_p: float = 0.0,
        activation: ActivationName = "relu",
    ) -> None:
        """Create a feed-forward block."""

        super().__init__(name=name)
        self.type = "feed_forward_block"
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout_p)
        self.activation = str(activation)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(self.d_model, self.d_ff),
            get_activation_module(self.activation),
            torch.nn.Dropout(self.dropout_p),
            torch.nn.Linear(self.d_ff, self.d_model),
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted FFN configuration."""

        return {
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "dropout_p": self.dropout_p,
            "activation": self.activation,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> FeedForwardBlock:
        """Create an FFN block from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            d_ff=int(payload["d_ff"]),
            dropout_p=float(payload.get("dropout_p", 0.0)),
            activation=validate_activation_name(payload.get("activation", "relu")),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve `(seq_len, d_model)` schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"FeedForwardBlock {self.name!r} expected [T, {self.d_model}], got {schema}")
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply the FFN block."""

        if self.model is None:
            raise ValueError(f"FeedForwardBlock {self.name!r} has no model")
        if not self._counts_statistics() or x.numel() == 0:
            return (self.model(x),)
        output, active = feed_forward_with_activity(self.model, x)
        with torch.no_grad():
            self._statistics_counter("tokens", (), x.device).add_(x.numel() // self.d_model)
            sums = output.float().square().mean(dim=-1).sum().reshape(1)
            self._statistics_counter("sums", (1,), x.device, torch.float64).add_(sums)
            self._statistics_counter("active", (self.d_ff,), x.device).add_(active_counts(active, None))
        return (output,)

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the counters: the tokens, the sum of their outputs' mean squares, and each unit's active tokens."""

        return {"tokens": (), "sums": (1,), "active": (self.d_ff,)}

    def _statistics_counter_dtype(self, name: str) -> torch.dtype:
        """Return the dtype of the counter ``name``: the sums are floating-point."""

        return torch.float64 if name == "sums" else torch.long

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the block's statistics (see the class docstring) from the counters' values."""

        tokens = int(counts.get("tokens", 0))
        return {
            "tokens": tokens,
            "output_rms": describe_rms(counts.get("sums", [0.0])[0], tokens),
            "unit_activity": describe_activity(counts.get("active"), tokens, self.d_ff),
        }


class EncoderLayer(Node):
    """Transformer encoder layer with residual attention and FFN blocks.

    With ``norm_first=False`` (the default) the layer is post-norm, as in the original
    Transformer: ``x = norm1(x + dropout(attn(x)))``, then ``x = norm2(x + dropout(ffn(x)))``.
    With ``norm_first=True`` it is pre-norm, as in GPT-2 and later models:
    ``x = x + dropout(attn(norm1(x)))``, then ``x = x + dropout(ffn(norm2(x)))``. A stack of
    pre-norm layers needs one final layer norm after the last layer; the encoder builders
    add it as a trailing ``LayerNormNode``.

    Dropout sites (PyTorch's ``TransformerEncoderLayer`` uses one ``dropout`` for all three;
    GPT-2 calls them ``attn_pdrop`` and ``resid_pdrop`` and has no dropout inside its MLP):

    - ``attention_dropout_p``: on the attention weights inside self-attention (``attn_pdrop``).
    - ``residual_dropout_p``: on the attention output and on the FFN output, before each is
      added to the residual stream (``resid_pdrop``; PyTorch's ``dropout1``/``dropout2``).
      ``None`` uses ``ffn_dropout_p``.
    - ``ffn_dropout_p``: on the hidden activation inside the dense FFN, between its two
      linear layers (PyTorch's ``dropout``). An attached ``ffn_node`` uses its own dropout.

    Input (embedding) dropout is not part of the layer; text inputs apply it in
    ``PositionalEncodingNode`` (GPT-2's ``embd_pdrop``).

    With ``activation_checkpointing=True`` the layer keeps no activations of its attention
    and FFN sub-layers for backward and recomputes them there instead
    (``torch.utils.checkpoint`` with ``use_reentrant=False``): one more forward pass per
    layer for less activation memory. It applies in training mode with gradients enabled
    and adds no weights. The recomputation restores the RNG state, so outputs, dropout
    masks and gradients are the same as without it. It is a run setting: a network that sets
    it (:meth:`~neubau.network.Network.set_run_settings`) saves it with the network, and it is
    no part of the layer's state ID.

    Options of open models such as Llama, Mistral and Qwen, which all keep the layer of earlier
    versions, weights and outputs included, at their defaults:

    - ``num_kv_heads``: grouped-query attention, with fewer key and value heads than query heads
      (default ``num_heads``), each serving ``num_heads // num_kv_heads`` consecutive query heads.
      It must divide ``num_heads``. A key-value cache holds these heads only.
    - ``head_dim``: the size of each head (default ``d_model // num_heads``); Qwen3's heads
      together are wider than ``d_model``.
    - ``qk_norm``: RMS normalisation of each query and key head over its ``head_dim`` features,
      with learned scales and epsilon ``norm_eps``, before the rotary positions, as in Qwen3.
    - ``rotary`` and ``rotary_base``: rotary position embeddings of the queries and keys, with
      angles of base ``rotary_base`` (Llama's ``rope_theta``, default 10000), in the "rotate
      half" convention of Llama, Mistral and Qwen in Hugging Face Transformers. Positions count
      from 0 at the start of the input, and with a key-value cache from each sequence's own
      position in it. Attention then depends on how far apart two positions are, not on where
      they are, so left padding shifts no scores.
    - ``rotary_scaling``: a :class:`~neubau.node_types.layer_modules.RotaryScaling`, or a
      mapping of its fields, that scales the rotary frequencies for contexts longer than a model
      first trained on: ``"linear"``, ``"llama3"`` as in Llama 3.1 and later, ``"dynamic"``
      (dynamic NTK scaling), ``"yarn"`` or ``"longrope"``; it needs ``rotary=True``. With
      ``"dynamic"`` and ``"longrope"`` the frequencies depend on the largest position of a call,
      padding included, so left padding changes the outputs.
    - ``rotary_dim``: the number of features of each head, the first ones, that the rotary
      positions turn (default all ``head_dim``), as Phi-4-mini's ``partial_rotary_factor`` sets
      it; the others pass unturned. It needs ``rotary=True``, and must be even and at most
      ``head_dim``.
    - ``attention_bias``: whether the query, key, value and output projections have biases
      (Llama's have none). ``attention_out_bias``, if given, decides the output projection's
      bias apart: Qwen2 has biases in its query, key and value projections only.
    - ``norm`` and ``norm_eps``: ``"layer"`` (``torch.nn.LayerNorm``, the default) or ``"rms"``
      (:class:`~neubau.node_types.layer_modules.LlamaRMSNorm`, a ``torch.nn.RMSNorm`` that rounds
      as Llama's does) for ``norm1`` and ``norm2``, with epsilon ``norm_eps`` (default 1e-5,
      PyTorch's for LayerNorm).
    - ``gated_ffn`` and ``ffn_bias``: a gated feed-forward layer, ``down(act(gate(x)) * up(x))``,
      which is SwiGLU with ``activation="silu"``, as in Llama, with ``ffn_dropout_p`` on the
      product; ``ffn_bias=False`` leaves out the biases of the feed-forward layers, dense or
      gated. An attached ``ffn_node`` replaces either.
    - ``sliding_window``: attention within a sliding window, for causal layers only, as in
      Mistral 7B v0.1 and the windowed layers of Qwen2 and Qwen3: each position sees itself and
      the ``sliding_window - 1`` positions before it, which is Transformers' ``sliding_window``.
      Positions count as for rotary positions, so the window spans left padding too. A
      key-value cache holds every position unless made with ``rolling_windows=True``, which
      keeps only those the window reaches.

    With ``num_kv_heads``, ``head_dim``, ``qk_norm`` or ``rotary`` set, or an output bias other
    than the other projections', ``self_attn`` is a
    :class:`~neubau.node_types.layer_modules.GroupedQueryAttention`, which
    ``torch.nn.MultiheadAttention`` cannot replace, and with ``gated_ffn=True`` ``ffn`` is a
    :class:`~neubau.node_types.layer_modules.GatedFeedForward`. The layer saves these options
    only where they differ from their defaults, so a layer that uses none of them keeps the
    saved configuration and state ID it had before they existed.

    With ``statistics_enabled`` set, the layer counts statistics of the real tokens it encodes,
    those its pad mask leaves, while it trains (see
    :meth:`~neubau.node_types.base_node.Node.statistics`): ``tokens``, their number;
    ``attention_entropy``, for each query head, the mean entropy in nats of a token's attention
    weights before dropout, from 0 for a token whose weight is all on one key to ``log n`` for
    one that spreads it evenly over ``n`` keys, and 0 for a token that sees no key; and
    ``attention_rms`` and ``feed_forward_rms``, the root mean square of the features of the
    attention and feed-forward sub-layers' outputs, the updates they add to the residual stream
    before dropout; and ``unit_activity``, for each hidden unit of the layer's own feed-forward
    layers, the share of the tokens for which its activation, of the gate in a gated layer, is
    above zero, empty for a layer with an ``ffn_node``, which counts its own statistics, if any.
    The entropy needs the attention weights, which the fused attention kernels never hold, so
    counting computes them once more, without gradients, in chunks of at most 2**24 scores:
    about as much work again as the attention's scores, and memory for one chunk. Calls with a
    key-value cache and the calls of :func:`~neubau.generation.generate` count nothing.

    With a ``shared_layer``, another encoder layer with the same attention and norm options, the
    layer has no attention and norms of its own and computes with that layer's: ``self_attn``,
    ``norm1`` and ``norm2`` are the shared layer's modules, read from it at every use, and the
    shared layer is a child node, as an ``ffn_node`` is. The layer then saves no attention or
    norm weights, only a reference to the shared layer's state, so a layer that differs from a
    saved one in its feed-forward part alone, such as the layer around a mixture from
    :func:`~neubau.transformations.dense_to_moe` with ``share_layer=True``, writes nothing of
    it twice, and a frozen shared layer keeps the state ID it was saved with. What it costs: the
    shared layer stays whole in memory, its own feed-forward weights, which the sharing layer
    never runs, included. The weights are shared, not copied: training them, or folding
    adapters into them, changes them for both layers, and copies of the sharing layer share the
    same layer. Its own options that the modules hold (the sizes and biases of attention, its
    dropout, the norms' kind and epsilon) must be the shared layer's; ``norm_first``, the
    feed-forward options and the residual dropout stay its own. The modules cannot be assigned
    while they are shared; :meth:`unshare_layer` gives the layer copies of its own. A shared
    layer may share another layer's modules in turn, which are then the modules of all three.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {"activation_checkpointing": False}
    STATISTICS: ClassVar[tuple[str, ...]] = LAYER_STATISTICS
    # Whether the layer attends causally, which a sliding window needs
    _causal_attention: ClassVar[bool] = False
    # Whether the layer can take its attention and norms from another layer (``shared_layer``)
    _can_share_layer: ClassVar[bool] = True
    # The modules a sharing layer reads from the layer it shares
    _SHARED_MODULES: ClassVar[tuple[str, ...]] = ("self_attn", "norm1", "norm2")
    #: The layer whose attention and norms this layer computes with, or None for a layer with its own
    shared_layer: EncoderLayer | None = None
    activation_checkpointing = run_setting(
        "activation_checkpointing",
        lambda value: validate_flag("activation_checkpointing", value),
        "Whether the layer recomputes its activations in backward instead of keeping them.",
    )

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention_dropout_p: float = 0.0,
        ffn_dropout_p: float = 0.0,
        activation: ActivationName = "relu",
        ffn_node: Node | None = None,
        norm_first: bool = False,
        residual_dropout_p: float | None = None,
        activation_checkpointing: bool = False,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        qk_norm: bool = False,
        rotary: bool = False,
        rotary_base: float = DEFAULT_ROTARY_BASE,
        rotary_scaling: RotaryScaling | Mapping[str, Any] | None = None,
        attention_bias: bool = True,
        attention_out_bias: bool | None = None,
        norm: NormKind = "layer",
        norm_eps: float = DEFAULT_NORM_EPS,
        gated_ffn: bool = False,
        ffn_bias: bool = True,
        sliding_window: int | None = None,
        rotary_dim: int | None = None,
        shared_layer: EncoderLayer | None = None,
    ) -> None:
        """Create an encoder layer."""

        super().__init__(name=name)
        self.type = "encoder_layer"
        self.shared_layer = None
        # Encoder layers receive a varying number of auxiliary mask inputs
        # (pad mask, causal mask) across networks; tolerate schema reuse.
        self.schema_reuse = "tolerant"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.attention_dropout_p = float(attention_dropout_p)
        self.ffn_dropout_p = float(ffn_dropout_p)
        self.activation = str(activation)
        self.ffn_node = ffn_node
        self.norm_first = validate_flag("norm_first", norm_first)
        self.residual_dropout_p = validate_optional_probability("residual_dropout_p", residual_dropout_p)
        self.activation_checkpointing = activation_checkpointing
        given_kv_heads = validate_optional_count("num_kv_heads", num_kv_heads)
        given_head_dim = validate_optional_count("head_dim", head_dim)
        self.num_kv_heads = self.num_heads if given_kv_heads is None else given_kv_heads
        self.head_dim = self.d_model // self.num_heads if given_head_dim is None else given_head_dim
        self.qk_norm = validate_flag("qk_norm", qk_norm)
        self.rotary = validate_flag("rotary", rotary)
        self.rotary_base = validate_positive_number("rotary_base", rotary_base)
        self.rotary_scaling = RotaryScaling.from_value(rotary_scaling)
        if self.rotary_scaling is not None and not self.rotary:
            raise ValueError(f"{type(self).__name__} {self.name!r}: rotary_scaling needs rotary=True")
        given_rotary_dim = validate_optional_count("rotary_dim", rotary_dim)
        if given_rotary_dim is not None and not self.rotary:
            raise ValueError(f"{type(self).__name__} {self.name!r}: rotary_dim needs rotary=True")
        # All of each head turns unless rotary_dim says otherwise, so a rotary_dim of head_dim is no option
        self.rotary_dim = None if given_rotary_dim == self.head_dim else given_rotary_dim
        self.attention_bias = validate_flag("attention_bias", attention_bias)
        self.attention_out_bias = (
            self.attention_bias
            if attention_out_bias is None
            else validate_flag("attention_out_bias", attention_out_bias)
        )
        self.norm: NormKind = validate_norm(norm)
        self.norm_eps = validate_positive_number("norm_eps", norm_eps)
        self.gated_ffn = validate_flag("gated_ffn", gated_ffn)
        self.ffn_bias = validate_flag("ffn_bias", ffn_bias)
        self.sliding_window = validate_optional_count("sliding_window", sliding_window)
        if self.sliding_window is not None and not self._causal_attention:
            raise ValueError(
                f"{type(self).__name__} {self.name!r}: sliding_window needs causal attention, as in a CausalEncoderLayer"
            )
        self.self_attn: torch.nn.MultiheadAttention | GroupedQueryAttention
        if shared_layer is not None:
            # The attention and the norms are the shared layer's: none are built here
            self._check_shared_layer(shared_layer)
            self.shared_layer = shared_layer
        else:
            if self._uses_multihead_attention():
                self.self_attn = torch.nn.MultiheadAttention(
                    self.d_model,
                    self.num_heads,
                    dropout=self.attention_dropout_p,
                    bias=self.attention_bias,
                    batch_first=True,
                )
            else:
                if given_head_dim is None and self.d_model % self.num_heads:
                    raise ValueError(
                        f"{type(self).__name__} {self.name!r}: d_model={self.d_model} must be divisible by "
                        f"num_heads={self.num_heads} unless head_dim is given"
                    )
                if self.num_heads % self.num_kv_heads:
                    raise ValueError(
                        f"{type(self).__name__} {self.name!r}: num_kv_heads={self.num_kv_heads} must divide "
                        f"num_heads={self.num_heads}"
                    )
                if self.rotary and self.rotary_dim is None and self.head_dim % 2:
                    raise ValueError(
                        f"{type(self).__name__} {self.name!r}: rotary positions need an even head_dim, got {self.head_dim}"
                    )
                if self.rotary_dim is not None and (self.rotary_dim % 2 or self.rotary_dim > self.head_dim):
                    raise ValueError(
                        f"{type(self).__name__} {self.name!r}: rotary_dim must be even and at most "
                        f"head_dim={self.head_dim}, got {self.rotary_dim}"
                    )
                self.self_attn = GroupedQueryAttention(
                    self.d_model,
                    self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    dropout=self.attention_dropout_p,
                    bias=self.attention_bias,
                    qk_norm=self.qk_norm,
                    norm_eps=self.norm_eps,
                    rotary=self.rotary,
                    rotary_base=self.rotary_base,
                    rotary_scaling=self.rotary_scaling,
                    out_bias=self.attention_out_bias,
                    rotary_dim=self.rotary_dim,
                )
            self.norm1 = make_norm(self.norm, self.d_model, eps=self.norm_eps)
            self.norm2 = make_norm(self.norm, self.d_model, eps=self.norm_eps)
        # Residual dropout on both sub-layer outputs
        self.dropout = torch.nn.Dropout(
            self.ffn_dropout_p if self.residual_dropout_p is None else self.residual_dropout_p
        )
        self.ffn: torch.nn.Module
        if self.gated_ffn:
            self.ffn = GatedFeedForward(
                self.d_model,
                self.d_ff,
                activation=validate_activation_name(self.activation),
                dropout_p=self.ffn_dropout_p,
                bias=self.ffn_bias,
            )
        else:
            self.ffn = torch.nn.Sequential(
                torch.nn.Linear(self.d_model, self.d_ff, bias=self.ffn_bias),
                get_activation_module(self.activation),
                torch.nn.Dropout(self.ffn_dropout_p),
                torch.nn.Linear(self.d_ff, self.d_model, bias=self.ffn_bias),
            )
        self._build_model()
        self.trainable = True

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Return the shared layer's attention or norm for a layer that has none of its own."""

            # Reached only for attributes the layer does not hold; a copy in the making holds none yet
            if name in type(self)._SHARED_MODULES:
                shared = self.__dict__.get("shared_layer")
                if shared is not None:
                    return getattr(shared, name)
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute; the attention and norms of a layer that shares them cannot be assigned."""

        if name in type(self)._SHARED_MODULES and self.__dict__.get("shared_layer") is not None:
            raise ValueError(
                f"{type(self).__name__} {self.name!r} shares its {name} with layer "
                f"{self.__dict__['shared_layer'].name!r} and cannot be given another: change the shared layer, "
                "or call unshare_layer() first, which gives this layer copies of its own"
            )
        super().__setattr__(name, value)

    def _shared_module_options(self) -> dict[str, Any]:
        """Return the options that the attention and the norms are built from, which a shared layer must match."""

        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "attention_dropout_p": self.attention_dropout_p,
            "qk_norm": self.qk_norm,
            "rotary": self.rotary,
            "rotary_base": self.rotary_base,
            "rotary_scaling": self.rotary_scaling,
            "rotary_dim": self.rotary_dim,
            "attention_bias": self.attention_bias,
            "attention_out_bias": self.attention_out_bias,
            "norm": self.norm,
            "norm_eps": self.norm_eps,
        }

    def _check_shared_layer(self, shared_layer: Any) -> None:
        """Raise ``ValueError`` unless this layer can compute with the attention and norms of ``shared_layer``."""

        label = f"{type(self).__name__} {self.name!r}"
        if not type(self)._can_share_layer:
            raise ValueError(f"{label} cannot share another layer's attention and norms: its type keeps its own")
        if not isinstance(shared_layer, EncoderLayer):
            raise ValueError(f"{label}: shared_layer must be an encoder layer, got {type(shared_layer).__name__}")
        # A layer may share one that shares another in turn, as long as none of them leads back to it
        behind: EncoderLayer | None = shared_layer
        while behind is not None:
            if behind is self:
                raise ValueError(
                    f"{label} cannot share the attention and norms of {shared_layer.name!r}, which are its own"
                )
            behind = behind.shared_layer
        own, shared = self._shared_module_options(), shared_layer._shared_module_options()
        different = {key: (own[key], shared[key]) for key in own if own[key] != shared[key]}
        if different:
            listed = ", ".join(
                f"{key}={ours!r} (shared layer: {theirs!r})" for key, (ours, theirs) in different.items()
            )
            raise ValueError(
                f"{label} cannot share the attention and norms of {shared_layer.name!r}, built with other "
                f"options: {listed}"
            )

    def share_layer(self, shared_layer: EncoderLayer) -> None:
        """Give up this layer's attention and norms and compute with those of ``shared_layer`` (see the class).

        The layer's own modules are dropped, with their weights. Raises ``ValueError``, and leaves
        the layer as it was, for a layer that is no encoder layer, was built with other attention
        or norm options or computes with this layer's own modules, and for a layer whose own
        modules carry low-rank adapters.
        """

        self._check_shared_layer(shared_layer)
        if self.shared_layer is None:
            self._refuse_adapted_shared_modules(self, "share another layer's")
        for name in type(self)._SHARED_MODULES:
            self.__dict__.pop(name, None)
        self.shared_layer = shared_layer
        self._rebuild_own_model()

    def unshare_layer(self) -> None:
        """Give a layer that shares its attention and norms copies of them as its own; others stay as they are.

        The copies have the shared layer's weights, devices, modes and ``requires_grad``, and
        from then on the layer saves and trains them itself. Raises ``ValueError`` while the
        shared modules carry low-rank adapters, whose factors a copy would hold without a node.
        """

        shared = self.shared_layer
        if shared is None:
            return
        self._refuse_adapted_shared_modules(shared, "take copies of the shared layer's")
        names = type(self)._SHARED_MODULES
        # One copy of all three, so that tensors they share stay shared
        copies = copy.deepcopy([getattr(shared, name) for name in names])
        self.shared_layer = None
        for name, module in zip(names, copies):
            setattr(self, name, module)
        self._rebuild_own_model()

    def _refuse_adapted_shared_modules(self, holder: EncoderLayer, action: str) -> None:
        """Raise ``ValueError`` if the attention or norms of ``holder`` carry low-rank adapters."""

        # Imported here, since the adapters' module imports this one
        from neubau.node_types.lora import _ADAPTERS_ATTRIBUTE

        for name in type(self)._SHARED_MODULES:
            module = cast(torch.nn.Module, getattr(holder, name))
            if any(submodule.__dict__.get(_ADAPTERS_ATTRIBUTE) for submodule in module.modules()):
                raise ValueError(
                    f"{type(self).__name__} {self.name!r} cannot {action} attention and norms while the {name} of "
                    f"{holder.name!r} carries low-rank adapters: fold them in (merge_lora_adapters) or take them "
                    "out (remove_lora_adapters) first"
                )

    def _rebuild_own_model(self) -> None:
        """Assemble the layer's module again, in the training mode it was in."""

        training = self.model.training if self.model is not None else True
        self._build_model()
        cast(torch.nn.Module, self.model).training = training

    @property
    def device(self) -> torch.device | None:
        """Return the device of the layer's first parameter, of a sharing layer the shared layer's."""

        if self.shared_layer is not None:
            return self.shared_layer.device
        return super().device

    def _uses_multihead_attention(self) -> bool:
        """Whether ``torch.nn.MultiheadAttention`` computes the layer's attention options.

        It does without grouped key and value heads, a head size of its own, QK-norm and rotary
        positions, and with biases in all projections or in none.
        """

        return (
            self.num_kv_heads == self.num_heads
            and self.num_heads * self.head_dim == self.d_model
            and not self.qk_norm
            and not self.rotary
            and self.attention_out_bias == self.attention_bias
        )

    @property
    def _grouped_heads(self) -> bool:
        """Whether the layer has fewer key and value heads than query heads."""

        return self.num_kv_heads != self.num_heads

    def _layer_options_config(self) -> dict[str, Any]:
        """Return the options of open models that differ from their defaults, as saved with the layer.

        Only those are saved, so a layer that uses none of them keeps the configuration, and
        the state ID, it had before they existed. Each key is listed in
        :data:`neubau.persistence.requirements.LAYER_OPTIONS`, so that versions that do not know
        it refuse the layer rather than load it without the option.
        """

        options: dict[str, Any] = {}
        if self.num_kv_heads != self.num_heads:
            options["num_kv_heads"] = self.num_kv_heads
        if self.num_heads * self.head_dim != self.d_model:
            options["head_dim"] = self.head_dim
        if self.qk_norm:
            options["qk_norm"] = True
        if self.rotary:
            options["rotary"] = True
            options["rotary_base"] = self.rotary_base
        if self.rotary_scaling is not None:
            options["rotary_scaling"] = self.rotary_scaling.to_config()
        if self.rotary_dim is not None:
            options["rotary_dim"] = self.rotary_dim
        if not self.attention_bias:
            options["attention_bias"] = False
        if self.attention_out_bias != self.attention_bias:
            options["attention_out_bias"] = self.attention_out_bias
        if self.norm != "layer":
            options["norm"] = self.norm
        if self.norm_eps != DEFAULT_NORM_EPS:
            options["norm_eps"] = self.norm_eps
        if self.gated_ffn:
            options["gated_ffn"] = True
        if not self.ffn_bias:
            options["ffn_bias"] = False
        if self.sliding_window is not None:
            options["sliding_window"] = self.sliding_window
        return options

    def _build_model(self) -> None:
        """Assemble the aggregate module registered for parameters/checkpoints.

        When an ``ffn_node`` is attached its parameters replace the internal dense
        ``ffn`` (which is unused at runtime), so the dense weights are neither
        trained nor persisted. The child ``ffn_node`` is persisted separately via
        the child-node storage machinery, so it is excluded here. So are the
        attention and the norms of a ``shared_layer``, which that child node holds,
        trains and saves: a sharing layer's module holds none of their weights.
        """

        modules: dict[str, torch.nn.Module] = {}
        if self.shared_layer is None:
            modules.update(self_attn=self.self_attn, norm1=self.norm1, norm2=self.norm2)
        modules["dropout"] = self.dropout
        if self.ffn_node is None:
            modules["ffn"] = self.ffn
        self.model = torch.nn.ModuleDict(modules)

    def shared_node_attribute_names(self) -> list[str]:
        """Keep the attached FFN child and a shared layer shared (by reference) when cloning."""

        return ["ffn_node", "shared_layer"]

    def child_nodes(self) -> list[Node]:
        """Return the persisted children: the attached FFN node, if any, then the shared layer, if any."""

        children: list[Node] = [] if self.ffn_node is None else [self.ffn_node]
        if self.shared_layer is not None:
            children.append(self.shared_layer)
        return children

    def idle_child_nodes(self) -> list[Node]:
        """Return the shared layer, if any: the layer computes with its attention and norms and does not run it."""

        return [] if self.shared_layer is None else [self.shared_layer]

    def include_own_parameters_with_children(self) -> bool:
        """The encoder owns attention/norm parameters beyond its FFN child."""

        return True

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> EncoderLayer:
        """Rebuild an encoder layer and re-attach its persisted children: an FFN node, a shared layer or both."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        shared_layer: EncoderLayer | None = None
        if payload.get("shares_layer"):
            # The shared layer is the last child (see child_nodes)
            last = children.pop() if children else None
            if not isinstance(last, EncoderLayer):
                raise ValueError(
                    f"{cls.__name__} {name!r} was saved sharing a layer's attention and norms, but its saved "
                    f"children hold no such layer: {[type(child).__name__ for child in child_nodes or []]}"
                )
            shared_layer = last
        ffn_node = children[0] if children else None
        return cls(name=name, ffn_node=ffn_node, shared_layer=shared_layer, **cls._options_from_payload(payload))

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted encoder layer configuration.

        A layer that shares another's attention and norms says so with ``shares_layer``, saved
        only then, so other layers keep their configuration and state ID. The shared layer itself
        is saved as a child node.
        """

        config: dict[str, Any] = {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "attention_dropout_p": self.attention_dropout_p,
            "ffn_dropout_p": self.ffn_dropout_p,
            "activation": self.activation,
            "norm_first": self.norm_first,
            "residual_dropout_p": self.residual_dropout_p,
            **self._layer_options_config(),
        }
        if self.shared_layer is not None:
            config["shares_layer"] = True
        return config

    @classmethod
    def _options_from_payload(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """Return constructor options from a persisted configuration.

        Options added after 0.1.0 take their defaults when missing, so layers saved by
        older versions load with the behaviour they were saved with. Run settings are saved
        with the network; a configuration that holds one still sets it.
        """

        return {
            "d_model": int(payload["d_model"]),
            "num_heads": int(payload["num_heads"]),
            "d_ff": int(payload["d_ff"]),
            "attention_dropout_p": float(payload.get("attention_dropout_p", 0.0)),
            "ffn_dropout_p": float(payload.get("ffn_dropout_p", 0.0)),
            "activation": validate_activation_name(payload.get("activation", "relu")),
            "norm_first": bool(payload.get("norm_first", False)),
            "residual_dropout_p": payload.get("residual_dropout_p"),
            "activation_checkpointing": bool(payload.get("activation_checkpointing", False)),
            "num_kv_heads": payload.get("num_kv_heads"),
            "head_dim": payload.get("head_dim"),
            "qk_norm": payload.get("qk_norm", False),
            "rotary": payload.get("rotary", False),
            "rotary_base": payload.get("rotary_base", DEFAULT_ROTARY_BASE),
            "rotary_scaling": payload.get("rotary_scaling"),
            "attention_bias": payload.get("attention_bias", True),
            "attention_out_bias": payload.get("attention_out_bias"),
            "norm": payload.get("norm", "layer"),
            "norm_eps": payload.get("norm_eps", DEFAULT_NORM_EPS),
            "gated_ffn": payload.get("gated_ffn", False),
            "ffn_bias": payload.get("ffn_bias", True),
            "sliding_window": payload.get("sliding_window"),
            "rotary_dim": payload.get("rotary_dim"),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> EncoderLayer:
        """Create an encoder layer from persisted configuration."""

        return cls(name=name, **cls._options_from_payload(payload))

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from hidden states and an optional padding-mask schema."""

        if len(input_schemas) not in {1, 2}:
            raise ValueError(f"EncoderLayer {self.name!r} expected 1 or 2 input schemas, " f"got {len(input_schemas)}")
        hidden_schema = ensure_int_list(input_schemas[0])
        seq_len = hidden_schema[0] if len(hidden_schema) == 2 else None
        # Optional pad_mask [T] must agree with the sequence length.
        if len(input_schemas) >= 2:
            pad_schema = ensure_int_list(input_schemas[1])
            if len(pad_schema) != 1 or (-1 not in pad_schema and seq_len is not None and pad_schema[0] != seq_len):
                raise ValueError(
                    f"EncoderLayer {self.name!r} expected pad_mask schema [{seq_len}], " f"got {pad_schema}"
                )
        return [self.configure_from_schema(hidden_schema)]

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve hidden-state schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"EncoderLayer {self.name!r} expected [T, {self.d_model}], got {schema}")
        return super().configure_from_schema(schema)

    def _self_attention(
        self,
        x: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None = None,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> Tensor:
        """Apply self-attention; a query row with no visible key gets a zero output.

        ``pad_mask`` is a boolean ``(B, T)`` mask (True marks padding) and ``attn_mask`` a
        boolean ``(T, T)`` mask (True blocks a key). A query whose keys are all masked,
        such as a padded position of a left-padded or fully padded sequence, would take
        a softmax over only ``-inf``; the ``MultiheadAttention`` fast path (eval mode
        without gradients) returns NaN for it.
        Such rows attend to every key instead and their output is replaced by zeros (see
        ``_attend``), so no path produces NaN and rows with a visible key get the same result
        as before.
        An input without positions, an empty batch or a zero-length sequence, gets an empty
        output, which ``MultiheadAttention`` itself cannot produce. A
        :class:`~neubau.node_types.layer_modules.GroupedQueryAttention` treats such rows in the
        same way, with its rotary positions counted from the start of ``x``. Only causal layers
        take a document index, ``documents``, and continuations.
        """

        # Validate inputs
        if documents is not None or continuations is not None:
            raise ValueError(f"{type(self).__name__} {self.name!r} takes no document index; causal layers do")
        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=x.shape[0],
                seq_len=x.shape[1],
            )
        empty = _empty_attention_output(x, x)
        if empty is not None:
            return empty

        if isinstance(self.self_attn, GroupedQueryAttention):
            return cast(Tensor, self.self_attn(x, key_padding_mask=pad_mask, attn_mask=attn_mask))
        return _attend(self.self_attn, x, x, x, key_padding_mask=pad_mask, attn_mask=attn_mask)

    def _feed_forward(self, x: Tensor, pad_mask: Tensor | None) -> Tensor:
        """Apply the attached ``ffn_node`` or, without one, the dense FFN."""

        if self.ffn_node is None:
            return self.ffn(x)
        ffn_value = self.ffn_node(x, pad_mask)
        return ffn_value[0] if isinstance(ffn_value, tuple) else ffn_value

    def _counted_feed_forward(self, x: Tensor, pad_mask: Tensor | None, counting: bool) -> tuple[Tensor, Tensor | None]:
        """Apply the feed-forward sub-layer, and return where the dense FFN's units are active when ``counting``."""

        if counting and self.ffn_node is None:
            return feed_forward_with_activity(self.ffn, x)
        return self._feed_forward(x, pad_mask), None

    def _encode(
        self,
        x: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None = None,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> Tensor:
        """Apply the attention and FFN sub-layers with the configured norm placement."""

        counting = self._counts_statistics()
        if self.norm_first:
            attention_input = self.norm1(x)
            attended = self._self_attention(attention_input, pad_mask, attn_mask, documents, continuations)
            x = x + self.dropout(attended)
            fed, active = self._counted_feed_forward(self.norm2(x), pad_mask, counting)
            output = x + self.dropout(fed)
        else:
            attention_input = x
            attended = self._self_attention(x, pad_mask, attn_mask, documents, continuations)
            x = self.norm1(x + self.dropout(attended))
            fed, active = self._counted_feed_forward(x, pad_mask, counting)
            output = self.norm2(x + self.dropout(fed))
        if counting:
            self._count_layer_statistics(
                attention_input,
                attended,
                fed,
                pad_mask,
                attn_mask,
                active=active,
                documents=documents,
                continuations=continuations,
            )
        return output

    # Statistics
    # ------------------------------------------------------------------

    def _count_layer_statistics(
        self,
        attention_input: Tensor,
        attended: Tensor,
        fed: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None,
        *,
        active: Tensor | None = None,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> None:
        """Add one call's statistics (see the class docstring) to the counters, in place on the device.

        ``attention_input`` is the input of the attention sub-layer, ``attended`` its output and
        ``fed`` the feed-forward sub-layer's output, each ``(B, T, d_model)``, and ``active``,
        ``(B, T, d_ff)``, where the units of the layer's own feed-forward layers are active.
        ``documents`` is the call's document index, if any, and ``continuations`` its continuations.
        """

        batch_size, seq_len = int(attention_input.shape[0]), int(attention_input.shape[1])
        if getattr(self, "kv_cache", None) is not None or batch_size == 0 or seq_len == 0:
            return
        device = attention_input.device
        with torch.no_grad():
            real = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device) if pad_mask is None else ~pad_mask
            weight = real.to(torch.float32)
            sums = torch.cat(
                (
                    self._attention_entropy(attention_input, pad_mask, attn_mask, weight, documents, continuations),
                    mean_square_sums((attended, fed), weight),
                )
            )
            self._statistics_counter("tokens", (), device).add_(real.sum())
            self._statistics_counter("sums", (self.num_heads + 2,), device, torch.float64).add_(sums)
            if active is not None:
                self._statistics_counter("active", (int(active.shape[-1]),), device).add_(active_counts(active, real))

    def _attention_entropy(
        self,
        x: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None,
        weight: Tensor,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> Tensor:
        """Return each query head's summed entropy of the attention weights of the tokens ``weight`` marks with 1.

        ``x`` is the attention's input, ``(B, T, d_model)``, and ``weight`` ``(B, T)``. With a
        document index ``documents``, ``(B, T)``, the weights are those within each document,
        and with ``continuations`` those a token of a continuation sees (see
        :func:`~neubau.utils.document_mask`).
        """

        positions = None if documents is None else document_positions(documents, continuations)
        query, key = attention_queries_and_keys(self.self_attn, x, positions=positions)
        # With continuations a window counts the positions, not the tokens along the row
        mask = self._attention_score_mask(
            int(x.shape[1]), pad_mask, attn_mask, x.device, row_window=continuations is None
        )
        if documents is not None:
            blocked = document_mask(documents, continuations)  # (B, T, T)
            window = getattr(self, "sliding_window", None)
            if positions is not None and continuations is not None and window is not None:
                blocked = blocked | (positions[:, :, None] - positions[:, None, :] >= window)
            other_documents = _additive_mask(blocked, torch.float32).unsqueeze(1)  # (B, 1, T, T)
            mask = other_documents if mask is None else mask + other_documents
        return entropy_sums(query, key, mask, weight)

    def _attention_score_mask(
        self,
        seq_len: int,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None,
        device: torch.device,
        *,
        row_window: bool = True,
    ) -> Tensor | None:
        """Return what self-attention adds to its scores, ``(B or 1, heads or 1, T, T)`` in float32, or None.

        A boolean mask blocks a key with -inf where it is True; a float mask adds its values, as
        ``MultiheadAttention`` does. ``row_window`` is for causal layers with a sliding window.
        """

        _ = device, row_window
        return score_mask(seq_len, seq_len, self.num_heads, pad_mask, attn_mask)

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the counters: the tokens, the sums of their entropies and mean squares, and each unit's active tokens."""

        shapes: dict[str, tuple[int, ...]] = {"tokens": (), "sums": (self.num_heads + 2,)}
        if self.ffn_node is None:
            shapes["active"] = (self.d_ff,)
        return shapes

    def _statistics_counter_dtype(self, name: str) -> torch.dtype:
        """Return the dtype of the counter ``name``: the sums are floating-point."""

        return torch.float64 if name == "sums" else torch.long

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the layer statistics (see the class docstring) from the counters' values."""

        tokens = int(counts.get("tokens", 0))
        sums = counts.get("sums", [0.0] * (self.num_heads + 2))
        return {
            "tokens": tokens,
            "attention_entropy": [describe_mean(total, tokens) for total in sums[:-2]],
            "attention_rms": describe_rms(sums[-2], tokens),
            "feed_forward_rms": describe_rms(sums[-1], tokens),
            "unit_activity": (
                describe_activity(counts.get("active"), tokens, self.d_ff) if self.ffn_node is None else []
            ),
        }

    def _run_sublayers(self, sublayers: Callable[..., Any], *args: Tensor | None) -> Any:
        """Call ``sublayers(*args)``, checkpointed when activation checkpointing applies.

        Checkpointing applies with ``activation_checkpointing`` set, in training mode and with
        gradients enabled; the call is then recomputed in backward with the RNG state of the
        forward pass.
        """

        if self.activation_checkpointing and self.self_attn.training and torch.is_grad_enabled():
            if _is_traced():
                return torch.utils.checkpoint.checkpoint(sublayers, *args, use_reentrant=False)
            # Recompute with the run settings of the forward pass, which backward runs outside
            # of, possibly in another thread
            return torch.utils.checkpoint.checkpoint(
                sublayers, *args, use_reentrant=False, context_fn=functools.partial(_recompute_contexts, self)
            )
        return sublayers(*args)

    def __call__(self, x: Tensor, pad_mask: Tensor | None = None) -> tuple[Tensor, ...]:
        """Apply encoder self-attention and FFN."""

        return (self._run_sublayers(self._encode, x, pad_mask),)


class CausalEncoderLayer(EncoderLayer):
    """Transformer encoder layer with causal self-attention masking.

    Takes the same options as :class:`EncoderLayer`, including ``norm_first``,
    ``residual_dropout_p`` and ``activation_checkpointing``, and adds a required ``(T, T)``
    causal-mask input port.

    ``padding_side`` states where padding may be:

    - ``"any"`` (default): anywhere, for example left padding. The layer merges the pad
      mask into the causal mask, which gives a per-sample ``(batch * heads, T, T)`` mask,
      so PyTorch cannot use its fused flash attention kernel.
    - ``"right"``: every sequence is right-padded, with padding only after its last real
      token, as in language-model training batches. Under the causal mask a real position
      never sees a pad key then, so the layer leaves the pad mask out of attention and calls
      ``scaled_dot_product_attention`` with ``is_causal=True`` and no mask tensor, which
      lets PyTorch pick its flash and memory-efficient kernels. Real positions compute the
      same values as with ``"any"``, up to rounding, in eval mode or in training without
      dropout; in training with dropout they draw other dropout masks (the attention output
      has another memory layout, which the residual dropout draws its mask in, and PyTorch's
      fused CUDA kernels draw their own attention dropout masks). Padded positions get
      other, finite values. An attached
      ``ffn_node`` still receives the pad mask. The layer raises ``ValueError`` for a causal
      mask that blocks more than the future positions, since it attends with
      ``is_causal=True`` instead of that mask; the causal mask is usually the same tensor
      in every step, so this is checked once.

    ``right_padding_check`` says which batches a ``"right"`` layer checks for a real token
    after padding (:func:`~neubau.node_types.base_node.validate_right_padded`), which costs
    a host synchronisation:

    - ``"first"`` (default): the first batches, until the check has seen right padding.
      For each network that runs the layer (the outermost one called), separately in
      training and evaluation mode, the layer checks batches until one with a partly padded
      sequence has passed, and at most ``RIGHT_PADDING_BATCHES_WITHOUT_PADDING`` (8) batches
      without one. The code that builds the batches decides how they are
      padded, not the data, so this is a sanity check of that code at a cost of a few
      synchronisations per run. The record is kept per layer and is not saved; a copy of
      the layer starts afresh.
    - ``"always"``: every batch, for example while changing a data pipeline.
    - ``"off"``: none.

    Both checks are skipped while ``torch.compile`` traces the layer, so a caller that
    compiles the network can run ``validate_right_padded`` on a batch and
    ``validate_causal_mask(..., exact=True)`` on its causal mask before the compiled calls.

    Both padding sides use the same weights, so a checkpoint loads with either.
    ``padding_side`` and ``right_padding_check`` are run settings, like
    ``activation_checkpointing``.

    While a network runs the layer with a :class:`~neubau.generation.KVCache` (the run setting
    ``kv_cache``), the layer computes queries, keys and values for the new tokens of the call
    only, writes the keys and values into the cache at the tokens' positions, and attends from
    each new token to the cached positions up to its own, whatever ``padding_side`` says. Padding
    must then be on the right, and the causal mask must block exactly the future positions, as
    with ``"right"``.

    ``attention_kernel``, a run setting, chooses the kernel of calls of several tokens:
    ``"sdpa"`` (default), scaled dot-product attention, ``"flex"``, flex attention under a
    block mask that skips the blocks of 128 queries and 128 keys that no query of a block sees,
    or ``"varlen"``, a variable-length kernel for rows that pack documents (see below and
    :mod:`neubau.sequence_attention`). Flex attention runs where it can: compiled, on a
    CUDA device, without attention dropout, with heads of a power of two of at least 16
    dimensions, with a boolean ``(T, T)`` causal mask or none, and with a cache that keeps no
    rolling buffers. Elsewhere the layer attends as with ``"sdpa"`` and warns with an
    :class:`~neubau.sequence_attention.FlexAttentionFallbackWarning` that names it and the
    reasons, once per running network and reasons, or per layer and reasons outside a network.
    While ``torch.compile`` traces the layer, the warning comes as it traces, without breaking
    the graph, and in a network that ``torch.compile`` wraps each layer warns once per
    compilation. One-token steps never warn. It takes the place of the dense
    masks of ``padding_side="any"``, which merge the padding into the causal mask, and of sliding
    windows, and in calls with a key-value cache of the mask over the cache's whole buffers, so
    prompts compute the positions they see only; ``padding_side="right"`` without a window
    keeps ``is_causal=True``, whose kernels skip the blocks above the diagonal already. A
    ``"flex"`` layer gives the outputs of ``"sdpa"`` up to rounding, a row with no visible key
    zeros as well. One-token steps of a compiled cache take the cache's ``decode_attention``.

    An optional fourth input port takes a document index, an integer ``(B, T)`` tensor that gives
    the document each token belongs to, for rows that hold several documents one after another,
    as packed training batches do. Each token then sees only the keys of its own document that
    the other masks leave visible, and rotary positions start at 0 at each document's first
    token, so each document computes what it would alone, up to rounding (see
    :func:`~neubau.utils.document_positions`). The masks combine in one mask per row, whichever
    ``padding_side`` says: flex attention's block mask with ``"flex"`` where it runs, which skips
    the blocks between documents, and otherwise a dense boolean mask, with which PyTorch picks
    its memory-efficient kernel rather than flash attention. With ``"varlen"`` the layer takes no
    mask: PyTorch's variable-length flash kernel attends within each document from where the
    documents start among the rows' tokens (:func:`~neubau.utils.document_boundaries`), compiled
    or not. It runs on a CUDA device in float16 or bfloat16, as under bfloat16 autocast, without
    attention dropout, with heads of at most 256 dimensions and with ``padding_side="right"``:
    it leaves no padded key out, and only padding at a row's end lies behind every real token
    that could see it. A real token then gets the outputs of the dense mask, up to rounding, and
    a padded position other, finite values. Sliding windows and fewer key and value heads than
    query heads need PyTorch 2.13 or later. Elsewhere, and where the layer's options do not
    allow it, a call with a document index attends with the dense mask and warns as under
    ``"flex"``, with a :class:`~neubau.sequence_attention.VarlenAttentionFallbackWarning`; calls
    without a document index or with a key-value cache attend as with ``"sdpa"`` and do not
    warn. The port takes None as well, as from
    an optional input left out of a call, which leaves the layer as without the port. With a
    key-value cache made with ``documents=True`` the cache keeps the documents of earlier calls,
    and a call continues each row's last document or starts new ones (see
    :class:`~neubau.generation.KVCache`); other caches refuse a document index.

    An optional fifth input port takes continuations, an integer ``(B, T)`` tensor for rows in
    which several continuations follow tokens they share, as the replies to one prompt do: 0
    marks a shared token and any other number the continuation a token belongs to. A token then
    sees the shared tokens of its document and those of its own continuation, and rotary
    positions and a sliding window count the tokens it sees, so each continuation computes what
    it would in a row that holds the shared tokens and itself, up to rounding (see
    :func:`~neubau.utils.document_positions`). Without a document index each row is one
    document. The dense mask and flex attention's block mask, which skips the blocks between
    continuations, express this; the variable-length kernel does not, so under ``"varlen"`` such
    a call attends with the dense mask and warns. The port takes None as well. A key-value cache
    keeps no continuations and refuses them.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {
        **EncoderLayer.RUN_SETTINGS,
        "padding_side": "any",
        "right_padding_check": "first",
        "attention_kernel": "sdpa",
        "kv_cache": None,
    }
    _causal_attention: ClassVar[bool] = True
    padding_side = run_setting(
        "padding_side", validate_padding_side, 'Where sequences may be padded, ``"any"`` or ``"right"``.'
    )
    right_padding_check = run_setting(
        "right_padding_check",
        validate_right_padding_check,
        'Which batches the layer checks for right padding with ``padding_side="right"``.',
    )
    attention_kernel = run_setting(
        "attention_kernel",
        validate_attention_kernel,
        'The attention kernel of calls of several tokens, ``"sdpa"``, ``"flex"`` or ``"varlen"``; see above.',
    )
    kv_cache = run_setting(
        "kv_cache", validate_kv_cache, "The key-value cache the layer attends with, or None; see above."
    )

    def __init__(
        self,
        *args: Any,
        padding_side: PaddingSide = "any",
        right_padding_check: RightPaddingCheck = "first",
        **kwargs: Any,
    ) -> None:
        """Create a causal encoder layer."""

        validate_padding_side(padding_side)
        validate_right_padding_check(right_padding_check)
        super().__init__(*args, **kwargs)
        self.type = "causal_encoder_layer"
        self.padding_side = padding_side
        self.right_padding_check = right_padding_check
        message = self._run_settings_warning()
        if message is not None:
            warnings.warn(message, UserWarning, stacklevel=2)
        # For right_padding_check="first": checked batches without a partly padded sequence
        # per network and training mode; RIGHT_PADDING_BATCHES_WITHOUT_PADDING once a batch
        # with one has passed. A network's records go when the network does.
        self._right_padding_checks: weakref.WeakKeyDictionary[_RunKey, dict[bool, int]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Return the state to copy or pickle; a copy checks its own first batches again."""

        state = self.__dict__.copy()
        state["_right_padding_checks"] = None
        return state

    def _run_settings_warning(self) -> str | None:
        """Warn when ``right_padding_check`` is set but ``padding_side="any"`` runs no check."""

        if self.padding_side == "any" and self.right_padding_check != "first":
            return (
                f"{type(self).__name__}: right_padding_check={self.right_padding_check!r} has no "
                "effect with padding_side='any', which runs no right-padding check"
            )
        return None

    @classmethod
    def _options_from_payload(cls, payload: dict[str, Any]) -> dict[str, Any]:
        """Return constructor options; layers saved without the options load as ``"any"`` and ``"first"``."""

        return {
            **super()._options_from_payload(payload),
            "padding_side": payload.get("padding_side", "any"),
            "right_padding_check": payload.get("right_padding_check", "first"),
        }

    def _self_attention(
        self,
        x: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None = None,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> Tensor:
        """Apply self-attention as :class:`EncoderLayer` does, or causal-only for ``"right"`` or a cache.

        For ``padding_side="right"`` and with a key-value cache the causal mask has already
        been validated to block exactly the future positions, so ``attn_mask`` is not used.
        With ``sliding_window`` set, the positions outside the window are blocked as well. With
        a document index ``documents`` the layer attends within each document (see the class
        docstring).
        """

        if self.kv_cache is not None:
            return self._cached_self_attention(x, pad_mask, documents)
        if documents is not None:
            return self._document_self_attention(x, pad_mask, attn_mask, documents, continuations)
        if self.padding_side == "any":
            if self._uses_flex_attention(x, attn_mask):
                return self._flex_self_attention(x, pad_mask, attn_mask)
            if self.sliding_window is not None:
                positions = torch.arange(x.shape[1], device=x.device)
                outside = ~_within_window(positions, positions, self.sliding_window)
                attn_mask = outside if attn_mask is None else attn_mask.to(torch.bool) | outside
            return super()._self_attention(x, pad_mask, attn_mask)
        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=x.shape[0],
                seq_len=x.shape[1],
            )
            self._check_right_padding(pad_mask)
        empty = _empty_attention_output(x, x)
        if empty is not None:
            return empty
        return self._causal_self_attention(x)

    def _uses_flex_attention(self, x: Tensor, attn_mask: Tensor | None, *, rolling: bool = False) -> bool:
        """Return whether self-attention over ``x`` runs flex attention (see ``attention_kernel``).

        Only for a boolean ``(T, T)`` causal mask or none, which the block mask reads as it is,
        and not over a cache's rolling buffers (``rolling``). A call of several tokens under
        ``"flex"`` that cannot run it warns (see the class docstring).
        """

        # Without int(), which would fix a length that torch.export takes as any length
        if self.attention_kernel != "flex" or statically_known_true(x.shape[1] < 2):
            return False
        attention = self.self_attn
        dropout_p = float(attention.dropout) if attention.training else 0.0
        reasons = flex_attention_obstacles(int(attention.head_dim), x.device, dropout_p=dropout_p)
        if attn_mask is not None and (attn_mask.dtype != torch.bool or attn_mask.ndim != 2):
            reasons.insert(0, "its causal mask is not a boolean (T, T) mask, which the block mask reads")
        if rolling:
            reasons.insert(0, "its key-value cache keeps rolling buffers, which flex attention does not read")
        if not reasons:
            return True
        _warn_kernel_fallback(self, "flex", "; ".join(reasons))
        return False

    def _uses_varlen_attention(self, query: Tensor, continuations: Tensor | None = None) -> bool:
        """Return whether a call with a document index and the queries ``query`` runs the variable-length kernel.

        ``query`` is ``(B, heads, T, head_dim)``. Only under ``attention_kernel="varlen"`` with
        ``padding_side="right"``, where no real token sees a padded key, without
        ``continuations``, whose tokens see the shared ones before them and not each other, and
        where :func:`~neubau.sequence_attention.varlen_attention_obstacles` finds nothing
        against it. A call under ``"varlen"`` that cannot run it warns (see the class docstring).
        """

        if self.attention_kernel != "varlen":
            return False
        attention = self.self_attn
        reasons = varlen_attention_obstacles(
            int(query.shape[3]),
            query.device,
            query.dtype,
            dropout_p=float(attention.dropout) if attention.training else 0.0,
            window=self.sliding_window,
            grouped=self._grouped_heads,
        )
        if self.padding_side != "right":
            reasons.insert(
                0,
                "its rows may be padded anywhere (padding_side='any'), and the variable-length kernel leaves no "
                "padded key out",
            )
        if continuations is not None:
            reasons.insert(
                0,
                "its rows hold continuations that share tokens, and the variable-length kernel attends within "
                "one run of tokens only",
            )
        if not reasons:
            return True
        _warn_kernel_fallback(self, "varlen", "; ".join(reasons))
        return False

    def _flex_self_attention(self, x: Tensor, pad_mask: Tensor | None, attn_mask: Tensor | None) -> Tensor:
        """Attend as ``padding_side="any"`` does, with flex attention under a block mask of the same masks.

        A query row with no visible key gets a zero output, as in
        :meth:`EncoderLayer._self_attention`.
        """

        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=x.shape[0],
                seq_len=x.shape[1],
            )
        empty = _empty_attention_output(x, x)
        if empty is not None:
            return empty
        batch_size, seq_len = int(x.shape[0]), int(x.shape[1])
        query, key, value = self._project_qkv(x)
        block_mask = sequence_block_mask(
            batch_size, seq_len, x.device, pad_mask=pad_mask, attn_mask=attn_mask, window=self.sliding_window
        )
        output = self._project_output(flex_sequence_attention(query, key, value, block_mask))
        if pad_mask is None and attn_mask is None:
            # Every query sees itself
            return output
        # Rows with no visible key: flex attention gives them zeros, the output projection its bias
        blocked = torch.zeros(1, seq_len, seq_len, dtype=torch.bool, device=x.device)
        if attn_mask is not None:
            blocked = blocked | attn_mask
        if self.sliding_window is not None:
            positions = torch.arange(seq_len, device=x.device)
            blocked = blocked | ~_within_window(positions, positions, self.sliding_window)
        if pad_mask is not None:
            blocked = blocked | pad_mask[:, None, :]
        return output * (~blocked.all(dim=-1)).unsqueeze(-1).to(output.dtype)

    def _document_self_attention(
        self,
        x: Tensor,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None,
        documents: Tensor,
        continuations: Tensor | None = None,
    ) -> Tensor:
        """Attend from each token to the keys of its own document that the masks and the window leave visible.

        ``documents`` is the ``(B, T)`` document index; rotary positions count from each
        document's first token. With ``continuations``, ``(B, T)``, a token sees the shared
        tokens of its document and those of its own continuation, and the positions and a
        sliding window count the tokens it sees (see :func:`~neubau.utils.document_positions`).
        A query row with no visible key gets a zero output, as in
        :meth:`EncoderLayer._self_attention`, except with the variable-length kernel, under
        which every query sees itself (see the class docstring).
        """

        # Validate inputs
        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=x.shape[0],
                seq_len=x.shape[1],
            )
            if self.padding_side == "right":
                self._check_right_padding(pad_mask)
        empty = _empty_attention_output(x, x)
        if empty is not None:
            return empty
        positions = document_positions(documents, continuations)  # (B, T)
        query, key, value = self._project_qkv(x, positions)

        # The variable-length kernel takes the documents' boundaries and no mask: every query
        # sees itself, and padded on the right no real token a padded key
        if self._uses_varlen_attention(query, continuations):
            boundaries, longest = _document_boundaries(documents)
            attended = varlen_document_attention(query, key, value, boundaries, longest, window=self.sliding_window)
            return self._project_output(attended)

        # One mask per row: other documents and continuations, the causal mask, the window and
        # padding block a key
        # Sizes as they are (symbolic when exported for any batch or length), not int()
        batch_size, seq_len = x.shape[0], x.shape[1]
        blocked = document_mask(documents, continuations)  # (B, T, T)
        if attn_mask is not None:
            blocked = blocked | attn_mask
        if self.sliding_window is not None:
            steps = torch.arange(seq_len, device=x.device)
            if continuations is None:
                blocked = blocked | ~_within_window(steps, steps, self.sliding_window)
            else:
                # Between a continuation and the shared tokens lie other continuations: the
                # window counts the positions, and a key after its query stays blocked
                distance = positions[:, :, None] - positions[:, None, :]
                blocked = blocked | (distance >= self.sliding_window) | (steps[:, None] < steps)
        if pad_mask is not None:
            blocked = blocked | pad_mask[:, None, :]
        empty_rows = blocked.all(dim=-1)  # (B, T): queries that see no key

        # Core computation
        if self._uses_flex_attention(x, attn_mask):
            block_mask = sequence_block_mask(
                batch_size,
                seq_len,
                x.device,
                pad_mask=pad_mask,
                attn_mask=attn_mask,
                window=self.sliding_window,
                documents=documents,
                continuations=continuations,
                positions=None if continuations is None or self.sliding_window is None else positions,
            )
            attended = flex_sequence_attention(query, key, value, block_mask)
        else:
            # Rows with no visible key see every key, and the product below zeroes them
            visible = ~(blocked & ~empty_rows.unsqueeze(-1))
            attended = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=visible.unsqueeze(1),
                dropout_p=self.self_attn.dropout if self.self_attn.training else 0.0,
                enable_gqa=self._grouped_heads,
            )
        output = self._project_output(attended)
        return output * (~empty_rows).unsqueeze(-1).to(output.dtype)

    def _check_right_padding(self, pad_mask: Tensor) -> None:
        """Check that ``pad_mask`` is right-padded, for the batches ``right_padding_check`` names."""

        if self.right_padding_check == "off" or _is_traced():
            return
        if self.right_padding_check == "always":
            validate_right_padded(pad_mask)
            return
        if self._right_padding_checks is None:
            self._right_padding_checks = weakref.WeakKeyDictionary()
        running = _RUN_STATE.network
        records = self._right_padding_checks.setdefault(_NO_NETWORK if running is None else running._run_key, {})
        training = bool(self.self_attn.training)
        checked = records.get(training, 0)
        if checked >= RIGHT_PADDING_BATCHES_WITHOUT_PADDING:
            return
        has_padding = validate_right_padded(pad_mask)
        records[training] = RIGHT_PADDING_BATCHES_WITHOUT_PADDING if has_padding else checked + 1

    def _attention_score_mask(
        self,
        seq_len: int,
        pad_mask: Tensor | None,
        attn_mask: Tensor | None,
        device: torch.device,
        *,
        row_window: bool = True,
    ) -> Tensor | None:
        """Return what self-attention adds to its scores, with the causal mask and the window (see EncoderLayer).

        Without ``row_window`` the window is left out: the caller counts it by the positions of
        a call with continuations.
        """

        if self.sliding_window is not None or self.padding_side == "right":
            positions = torch.arange(seq_len, device=device)
            if self.sliding_window is None or not row_window:
                visible = positions[:, None] >= positions
            else:
                visible = _within_window(positions, positions, self.sliding_window)
            # Right-padded, a real token sees no padding under the causal mask, which the
            # layer validated as exact
            if self.padding_side == "right":
                return _additive_mask(~visible, torch.float32).view(1, 1, seq_len, seq_len)
            attn_mask = ~visible if attn_mask is None else attn_mask.to(torch.bool) | ~visible
        return super()._attention_score_mask(seq_len, pad_mask, attn_mask, device)

    def _causal_self_attention(self, x: Tensor) -> Tensor:
        """Attend with ``is_causal=True`` and no mask tensor, using the ``self_attn`` weights.

        Equivalent to ``self_attn`` with the causal mask (projection weights, head split,
        attention dropout in training mode, output projection), but calls
        ``scaled_dot_product_attention`` directly, so no mask reaches the kernel. With
        ``sliding_window`` set, a ``(T, T)`` mask of the window takes the place of
        ``is_causal``.
        """

        query, key, value = self._project_qkv(x)
        dropout_p = self.self_attn.dropout if self.self_attn.training else 0.0
        if self.sliding_window is not None and self._uses_flex_attention(x, None):
            block_mask = sequence_block_mask(int(x.shape[0]), int(x.shape[1]), x.device, window=self.sliding_window)
            attended = flex_sequence_attention(query, key, value, block_mask)
        elif self.sliding_window is None:
            attended = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, dropout_p=dropout_p, is_causal=True, enable_gqa=self._grouped_heads
            )
        else:
            positions = torch.arange(int(x.shape[1]), device=x.device)
            attended = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=_within_window(positions, positions, self.sliding_window),
                dropout_p=dropout_p,
                enable_gqa=self._grouped_heads,
            )
        return self._project_output(attended)

    def _cached_self_attention(self, x: Tensor, pad_mask: Tensor | None, documents: Tensor | None = None) -> Tensor:
        """Attend from the new tokens ``x`` to the cached positions up to each one's own.

        Writes the keys and values of ``x`` into the layer's buffers of the key-value cache
        first (see :class:`~neubau.generation.KVCache`). Rotary positions are the tokens'
        positions in the cache, which continue from each sequence's length. With
        ``sliding_window`` set, each new token sees the cached positions within the window,
        which a cache with ``rolling_windows=True`` keeps alone. A cache with
        ``documents=True`` keeps where documents start, of the call's document index
        ``documents`` or without one: each new token then sees the positions of its own
        document only, and rotary positions count from its start.
        """

        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=x.shape[0],
                seq_len=x.shape[1],
            )
        cache: KVCache = self.kv_cache
        cache.check_documents(documents)
        seq_len = int(x.shape[1])
        # With documents, where each new token's document starts
        starts = cache.document_starts(documents, seq_len) if cache.documents else None
        rotary_positions = None
        if self.rotary:
            rotary_positions = cache.new_positions(seq_len)
            if starts is not None:
                rotary_positions = rotary_positions - starts
        query, key, value = self._project_qkv(x, rotary_positions)
        dropout_p = self.self_attn.dropout if self.self_attn.training else 0.0
        # The decoding kernel's block mask has no document starts
        flex = (
            cache.decode_attention == "flex"
            and not cache.rolls(self)
            and not cache.documents
            and use_flex_decoding(query, dropout_p=dropout_p)
        )
        flex_prompt = not flex and self._uses_flex_attention(x, None, rolling=cache.rolls(self))
        # Flex attention reads the lengths, so the last layer counts the new tokens after it
        keys, values, visible = cache.append(
            self,
            key,
            value,
            pad_mask,
            advance=not (flex or flex_prompt),
            window=self.sliding_window,
            documents=documents,
            starts=starts,
        )
        if flex:
            attended = flex_decode_attention(
                query,
                keys.to(dtype=query.dtype),
                values.to(dtype=query.dtype),
                cache.call_lengths(),
                window=self.sliding_window,
            )
            cache.advance(self, int(x.shape[1]), pad_mask)
        elif flex_prompt:
            block_mask = cached_block_mask(
                cache.call_lengths(), seq_len, int(keys.shape[2]), self.sliding_window, starts
            )
            attended = flex_sequence_attention(
                query, keys.to(dtype=query.dtype), values.to(dtype=query.dtype), block_mask
            )
            cache.advance(self, int(x.shape[1]), pad_mask)
        else:
            attended = torch.nn.functional.scaled_dot_product_attention(
                query,
                keys.to(dtype=query.dtype),
                values.to(dtype=query.dtype),
                attn_mask=visible,
                dropout_p=dropout_p,
                enable_gqa=self._grouped_heads,
            )
        return self._project_output(attended)

    def _project_qkv(self, x: Tensor, positions: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return the query ``(B, heads, T, head_dim)``, key and value ``(B, kv_heads, T, head_dim)`` of ``x``.

        Uses ``self_attn``'s weights, and with rotary positions turns the query and key by
        ``positions``, ``(B, T)``, or by the positions from 0 when it is None.
        """

        attention = self.self_attn
        if isinstance(attention, GroupedQueryAttention):
            return attention.project_qkv(x, positions)
        batch_size, seq_len, _ = x.shape
        head_dim = self.d_model // self.num_heads
        # (B, T, 3 * D) -> query, key and value, each (B, heads, T, head_dim)
        packed = torch.nn.functional.linear(x, attention.in_proj_weight, attention.in_proj_bias)
        query, key, value = (
            packed.view(batch_size, seq_len, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        )
        return query, key, value

    def _project_output(self, attended: Tensor) -> Tensor:
        """Merge the heads of ``attended``, ``(B, heads, T, head_dim)``, and apply ``self_attn``'s output projection."""

        attention = self.self_attn
        if isinstance(attention, GroupedQueryAttention):
            return attention.project_output(attended)
        batch_size, _, seq_len, _ = attended.shape
        merged = attended.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        return torch.nn.functional.linear(merged, attention.out_proj.weight, attention.out_proj.bias)

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from hidden states, padding mask, causal mask, an optional document index and optional continuations."""

        if len(input_schemas) not in {3, 4, 5}:
            raise ValueError(
                f"CausalEncoderLayer {self.name!r} expected 3 to 5 input schemas, " f"got {len(input_schemas)}"
            )
        schemas = [ensure_int_list(schema) for schema in input_schemas]
        hidden_schema = schemas[0]
        seq_len = hidden_schema[0] if len(hidden_schema) == 2 else None
        causal_schema = schemas[2]
        if len(causal_schema) != 2 or (
            -1 not in causal_schema and seq_len is not None and causal_schema != [seq_len, seq_len]
        ):
            raise ValueError(
                f"CausalEncoderLayer {self.name!r} expected causal_mask schema "
                f"[{seq_len}, {seq_len}], got {causal_schema}"
            )
        if len(schemas) >= 4:
            validate_documents_schema(self, schemas[3], seq_len)
        if len(schemas) == 5:
            validate_documents_schema(self, schemas[4], seq_len, "continuations")
        output_schemas = super().configure_from_schemas(schemas[:2])
        self.input_schema = None
        self.input_schemas = schemas
        return output_schemas

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        pad_mask: Tensor,
        causal_mask: Tensor,
        documents: Tensor | None = None,
        continuations: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Apply causal self-attention and FFN, within each document of ``documents`` and continuation of ``continuations`` if given."""

        exact = self.padding_side == "right" or self.kv_cache is not None
        validate_causal_mask(causal_mask, tgt_len=x.shape[1], exact=exact)
        if documents is None and continuations is None:
            return (self._run_sublayers(self._encode, x, pad_mask, causal_mask),)
        documents = _check_documents(self, documents, x, continuations)
        if continuations is None:
            return (self._run_sublayers(self._encode, x, pad_mask, causal_mask, documents),)
        return (self._run_sublayers(self._encode, x, pad_mask, causal_mask, documents, continuations),)


def _check_documents(
    layer: CausalEncoderLayer, documents: Tensor | None, x: Tensor, continuations: Tensor | None = None
) -> Tensor:
    """Return the document index of a call of ``layer`` on ``x`` after checking it and ``continuations``.

    Raises ``ValueError`` unless ``documents`` is a ``(B, T)`` integer index for ``x`` that
    ``layer``'s cache, if any, keeps, and ``continuations`` one that no cache meets. Without
    ``documents``, the rows of a call with continuations hold one document each.
    """

    if continuations is not None:
        validate_documents(continuations, batch_size=x.shape[0], seq_len=x.shape[1], name="continuations")
        if layer.kv_cache is not None:
            raise ValueError(
                f"{type(layer).__name__} {layer.name!r}: a key-value cache keeps no continuations; run rows that "
                "share tokens between continuations without a cache"
            )
        if documents is None:
            return torch.zeros_like(continuations)
    assert documents is not None
    validate_documents(documents, batch_size=x.shape[0], seq_len=x.shape[1])
    if layer.kv_cache is not None and not layer.kv_cache.documents:
        raise ValueError(
            f"{type(layer).__name__} {layer.name!r}: a document index needs a KVCache made with documents=True"
        )
    return documents


# The boundaries of the document indices that layers read in eager mode, with the longest
# document's length, keyed by index tensor and version (see _document_boundaries)
_DOCUMENT_BOUNDARIES: dict[tuple[Any, ...], tuple[weakref.ref[Tensor], Tensor, int]] = {}


def _document_boundaries(documents: Tensor) -> tuple[Tensor, int]:
    """Return where the documents of ``documents`` start among the rows' tokens, and a bound on the longest one's length.

    See :func:`~neubau.utils.document_boundaries`. Their number depends on the index's contents,
    which the host has to read. In eager mode it reads them once per index tensor and version,
    with the longest document's length, so that the layers of a stack, which all get the same
    tensor, synchronise once per call. While the layer is traced the graph computes the
    boundaries, and the rows' length, which no document exceeds, stands in for the longest one's.
    """

    if _is_traced():
        return document_boundaries(documents), documents.shape[1]
    # A tensor made under inference mode cannot be saved for a later call's backward pass
    key = None if torch.is_inference_mode_enabled() else _mask_cache_key(documents)
    entry = None if key is None else _DOCUMENT_BOUNDARIES.get(key)
    if entry is not None and entry[0]() is documents:
        return entry[1], entry[2]
    boundaries = document_boundaries(documents)
    longest = int((boundaries[1:] - boundaries[:-1]).max())
    if key is not None:
        if len(_DOCUMENT_BOUNDARIES) >= _MASK_CACHE_LIMIT:
            _DOCUMENT_BOUNDARIES.clear()
        _DOCUMENT_BOUNDARIES[key] = (weakref.ref(documents), boundaries, longest)
    return boundaries, longest


# The kernels and reasons each network, or each layer run outside one, has warned of with
# FlexAttentionFallbackWarning or VarlenAttentionFallbackWarning
_KERNEL_FALLBACKS_WARNED: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
# The compilation Dynamo traces last, and the layers, kernels and reasons that warned in it: Dynamo
# may trace a frame more than once within one compilation
_KERNEL_FALLBACKS_WARNED_IN_COMPILATION: list[Any] = [None, set()]


def _warn_kernel_fallback(layer: CausalEncoderLayer, kernel: str, reasons: str) -> None:
    """Warn that ``layer`` attends with scaled dot-product attention under ``attention_kernel=kernel``, for ``reasons``.

    While Dynamo traces the layer, the warning comes as it traces, through ``comptime``, which
    runs Python at compile time and adds nothing to the graph: ``warnings.warn`` in traced code
    would break the graph. Elsewhere, in eager mode and in the Python that non-strict
    ``torch.export`` and ``make_fx`` run, it comes at once.
    """

    # The name is put together outside traced code: Dynamo of PyTorch 2.10 drops the quotes of
    # ``!r`` in an f-string that it traces
    kind, node = type(layer).__name__, layer.name
    if torch.compiler.is_dynamo_compiling():
        comptime(
            lambda ctx: _give_kernel_fallback_warning(
                _layer_label(ctx.get_local("kind").as_python_constant(), ctx.get_local("node").as_python_constant()),
                ctx.get_local("kernel").as_python_constant(),
                ctx.get_local("reasons").as_python_constant(),
                None,
            )
        )
    else:
        _give_kernel_fallback_warning(_layer_label(kind, node), kernel, reasons, layer)


def _layer_label(kind: str, node: str) -> str:
    """Return how a warning names the layer of class ``kind`` and node name ``node``."""

    return f"{kind} {node!r}"


def _give_kernel_fallback_warning(name: str, kernel: str, reasons: str, layer: CausalEncoderLayer | None) -> None:
    """Give the warning of :func:`_warn_kernel_fallback` unless it was given for ``kernel`` and ``reasons`` already.

    Once per running network, kernel and reasons, or per ``layer``, kernel and reasons outside a
    network. While Dynamo traces a network that ``torch.compile`` wraps, which is not known yet,
    the layer (None here) warns once per compilation, under its name.
    """

    network = _RUN_STATE.network
    owner = network if network is not None else layer
    if owner is not None:
        warned, key = _KERNEL_FALLBACKS_WARNED.setdefault(owner, set()), f"{kernel}: {reasons}"
    else:
        compilation = torch._guards.CompileContext.current_compile_id()
        if _KERNEL_FALLBACKS_WARNED_IN_COMPILATION[0] != compilation:
            _KERNEL_FALLBACKS_WARNED_IN_COMPILATION[:] = [compilation, set()]
        warned, key = _KERNEL_FALLBACKS_WARNED_IN_COMPILATION[1], f"{name}: {kernel}: {reasons}"
    if key in warned:
        return
    warned.add(key)
    warnings.warn(
        f"{name} attends with scaled dot-product attention, not {KERNEL_NAMES[kernel]} "
        f"(attention_kernel={kernel!r}): {reasons}",
        KERNEL_FALLBACK_WARNINGS[kernel],
        stacklevel=1,
    )


def _within_window(query_positions: Tensor, key_positions: Tensor, window: int) -> Tensor:
    """Return where a key lies at or before its query, and fewer than ``window`` positions before it.

    ``query_positions`` is ``(..., T)`` and ``key_positions`` ``(S,)``; the result is
    ``(..., T, S)``, True where the query sees the key.
    """

    distance = query_positions[..., :, None] - key_positions
    return (distance >= 0) & (distance < window)


class DecoderLayer(Node):
    """Transformer decoder layer with self-attention, cross-attention, and FFN.

    With ``statistics_enabled`` set, the layer counts statistics of the real target tokens it
    decodes, those its target pad mask leaves, while it trains (see
    :meth:`~neubau.node_types.base_node.Node.statistics`), as :class:`EncoderLayer` does:
    ``tokens``; ``attention_entropy`` and ``cross_attention_entropy``, for each head, the mean
    entropy in nats of a token's self-attention weights and of its weights over the memory;
    ``attention_rms``, ``cross_attention_rms`` and ``feed_forward_rms``, the root mean square of
    the three sub-layers' updates; and ``unit_activity``, the share of the tokens for which each
    hidden unit's activation is above zero. Counting computes the attention weights once more,
    without gradients.
    """

    STATISTICS: ClassVar[tuple[str, ...]] = DECODER_STATISTICS

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention_dropout_p: float = 0.0,
        ffn_dropout_p: float = 0.0,
        activation: ActivationName = "relu",
    ) -> None:
        """Create a decoder layer."""

        super().__init__(name=name)
        self.type = "decoder_layer"
        # Decoder layers receive target, masks, and memory inputs; tolerate reuse.
        self.schema_reuse = "tolerant"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.attention_dropout_p = float(attention_dropout_p)
        self.ffn_dropout_p = float(ffn_dropout_p)
        self.activation = str(activation)
        self.self_attn = torch.nn.MultiheadAttention(
            self.d_model,
            self.num_heads,
            dropout=self.attention_dropout_p,
            batch_first=True,
        )
        self.cross_attn = torch.nn.MultiheadAttention(
            self.d_model,
            self.num_heads,
            dropout=self.attention_dropout_p,
            batch_first=True,
        )
        self.norm1 = torch.nn.LayerNorm(self.d_model)
        self.norm2 = torch.nn.LayerNorm(self.d_model)
        self.norm3 = torch.nn.LayerNorm(self.d_model)
        self.dropout = torch.nn.Dropout(self.ffn_dropout_p)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(self.d_model, self.d_ff),
            get_activation_module(self.activation),
            torch.nn.Dropout(self.ffn_dropout_p),
            torch.nn.Linear(self.d_ff, self.d_model),
        )
        self.model = torch.nn.ModuleDict(
            {
                "self_attn": self.self_attn,
                "cross_attn": self.cross_attn,
                "norm1": self.norm1,
                "norm2": self.norm2,
                "norm3": self.norm3,
                "dropout": self.dropout,
                "ffn": self.ffn,
            }
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted decoder layer configuration."""

        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "attention_dropout_p": self.attention_dropout_p,
            "ffn_dropout_p": self.ffn_dropout_p,
            "activation": self.activation,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> DecoderLayer:
        """Create a decoder layer from persisted configuration."""

        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            d_ff=int(payload["d_ff"]),
            attention_dropout_p=float(payload.get("attention_dropout_p", 0.0)),
            ffn_dropout_p=float(payload.get("ffn_dropout_p", 0.0)),
            activation=validate_activation_name(payload.get("activation", "relu")),
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from target, masks, and memory schemas.

        Ports follow :meth:`__call__`: ``(target, tgt_pad_mask, memory,
        memory_pad_mask, causal_mask)``. Nullable masks still require ports.
        """

        if len(input_schemas) != 5:
            raise ValueError(f"DecoderLayer {self.name!r} expected 5 input schemas, " f"got {len(input_schemas)}")
        target_schema = ensure_int_list(input_schemas[0])
        tgt_len = target_schema[0] if len(target_schema) == 2 else None
        # tgt_pad_mask [T]
        if len(input_schemas) >= 2:
            tgt_pad_schema = ensure_int_list(input_schemas[1])
            if len(tgt_pad_schema) != 1 or (
                -1 not in tgt_pad_schema and tgt_len is not None and tgt_pad_schema[0] != tgt_len
            ):
                raise ValueError(
                    f"DecoderLayer {self.name!r} expected tgt_pad_mask schema [{tgt_len}], " f"got {tgt_pad_schema}"
                )
        # memory [S, d_model]
        if len(input_schemas) >= 3:
            memory_schema = ensure_int_list(input_schemas[2])
            if len(memory_schema) != 2 or memory_schema[1] != self.d_model:
                raise ValueError(
                    f"DecoderLayer {self.name!r} expected memory schema [S, {self.d_model}], " f"got {memory_schema}"
                )
            src_len = memory_schema[0]
            # memory_pad_mask [S]
            if len(input_schemas) >= 4:
                mem_pad_schema = ensure_int_list(input_schemas[3])
                if len(mem_pad_schema) != 1 or (-1 not in mem_pad_schema and mem_pad_schema[0] != src_len):
                    raise ValueError(
                        f"DecoderLayer {self.name!r} expected memory_pad_mask schema "
                        f"[{src_len}], got {mem_pad_schema}"
                    )
        # causal_mask [T, T]
        if len(input_schemas) >= 5:
            causal_schema = ensure_int_list(input_schemas[4])
            has_wildcard = -1 in causal_schema
            if len(causal_schema) != 2 or (
                not has_wildcard and tgt_len is not None and causal_schema != [tgt_len, tgt_len]
            ):
                raise ValueError(
                    f"DecoderLayer {self.name!r} expected causal_mask schema "
                    f"[{tgt_len}, {tgt_len}], got {causal_schema}"
                )
        return [self.configure_from_schema(target_schema)]

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve hidden-state schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"DecoderLayer {self.name!r} expected [T, {self.d_model}], got {schema}")
        return super().configure_from_schema(schema)

    def __call__(
        self,
        x: Tensor,
        tgt_pad_mask: Tensor | None,
        memory: Tensor,
        memory_pad_mask: Tensor | None,
        causal_mask: Tensor | None,
    ) -> tuple[Tensor, ...]:
        """Apply decoder attention and FFN.

        Attention without a query or without a key, an empty batch or a zero-length target
        or memory, gives zeros, which ``MultiheadAttention`` itself cannot produce, and so does
        a query whose keys are all masked (see ``_attend``).
        """

        counting = self._counts_statistics()
        target = x
        attn_out = _empty_attention_output(x, x)
        if attn_out is None:
            attn_out = _attend(self.self_attn, x, x, x, key_padding_mask=tgt_pad_mask, attn_mask=causal_mask)
        x = self.norm1(x + self.dropout(attn_out))
        cross_input = x
        cross_out = _empty_attention_output(x, memory)
        if cross_out is None:
            cross_out = _attend(self.cross_attn, x, memory, memory, key_padding_mask=memory_pad_mask)
        x = self.norm2(x + self.dropout(cross_out))
        if not counting:
            return (self.norm3(x + self.dropout(self.ffn(x))),)
        fed, active = feed_forward_with_activity(self.ffn, x)
        output = self.norm3(x + self.dropout(fed))
        self._count_decoder_statistics(
            (target, attn_out, tgt_pad_mask, causal_mask),
            (cross_input, memory, cross_out, memory_pad_mask),
            fed,
            active,
        )
        return (output,)

    # Statistics
    # ------------------------------------------------------------------

    def _count_decoder_statistics(
        self,
        attention: tuple[Tensor, Tensor, Tensor | None, Tensor | None],
        cross_attention: tuple[Tensor, Tensor, Tensor, Tensor | None],
        fed: Tensor,
        active: Tensor,
    ) -> None:
        """Add one call's statistics (see the class docstring) to the counters, in place on the device.

        ``attention`` holds the self-attention's input, output, target pad mask and causal mask,
        ``cross_attention`` the cross-attention's input, memory, output and memory pad mask.
        """

        target, attended, tgt_pad_mask, causal_mask = attention
        cross_input, memory, crossed, memory_pad_mask = cross_attention
        batch_size, seq_len = int(target.shape[0]), int(target.shape[1])
        if batch_size == 0 or seq_len == 0:
            return
        device = target.device
        with torch.no_grad():
            real = (
                torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
                if tgt_pad_mask is None
                else ~tgt_pad_mask
            )
            weight = real.to(torch.float32)
            query, key = attention_queries_and_keys(self.self_attn, target)
            self_mask = score_mask(seq_len, seq_len, self.num_heads, tgt_pad_mask, causal_mask)
            cross_query, cross_key = attention_queries_and_keys(self.cross_attn, cross_input, memory)
            cross_mask = score_mask(seq_len, int(memory.shape[1]), self.num_heads, memory_pad_mask, None)
            sums = torch.cat(
                (
                    entropy_sums(query, key, self_mask, weight),
                    entropy_sums(cross_query, cross_key, cross_mask, weight),
                    mean_square_sums((attended, crossed, fed), weight),
                )
            )
            self._statistics_counter("tokens", (), device).add_(real.sum())
            self._statistics_counter("sums", (2 * self.num_heads + 3,), device, torch.float64).add_(sums)
            self._statistics_counter("active", (self.d_ff,), device).add_(active_counts(active, real))

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the counters: the tokens, the sums of their entropies and mean squares, and each unit's active tokens."""

        return {"tokens": (), "sums": (2 * self.num_heads + 3,), "active": (self.d_ff,)}

    def _statistics_counter_dtype(self, name: str) -> torch.dtype:
        """Return the dtype of the counter ``name``: the sums are floating-point."""

        return torch.float64 if name == "sums" else torch.long

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the layer statistics (see the class docstring) from the counters' values."""

        tokens = int(counts.get("tokens", 0))
        heads = self.num_heads
        sums = counts.get("sums", [0.0] * (2 * heads + 3))
        return {
            "tokens": tokens,
            "attention_entropy": [describe_mean(total, tokens) for total in sums[:heads]],
            "cross_attention_entropy": [describe_mean(total, tokens) for total in sums[heads : 2 * heads]],
            "attention_rms": describe_rms(sums[-3], tokens),
            "cross_attention_rms": describe_rms(sums[-2], tokens),
            "feed_forward_rms": describe_rms(sums[-1], tokens),
            "unit_activity": describe_activity(counts.get("active"), tokens, self.d_ff),
        }


__all__ = [
    "DECODER_STATISTICS",
    "FEED_FORWARD_STATISTICS",
    "LAYER_STATISTICS",
    "CausalEncoderLayer",
    "DecoderLayer",
    "EncoderLayer",
    "FeedForwardBlock",
]
