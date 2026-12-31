from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral, Real
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, ClassVar, Literal, cast, get_args

from neubau.node_types.embeddings import PositionalEncodingKind
from neubau.node_types.layer_modules import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROTARY_BASE,
    NORM_KINDS,
    LayerOptions,
    NormKind,
    RotaryScaling,
)
from neubau.node_types.moe import DISPATCH_NAMES, DispatchName, RouterDType
from neubau.node_types.transformer_blocks import PADDING_SIDES, RIGHT_PADDING_CHECKS, PaddingSide, RightPaddingCheck
from neubau.utils import ACTIVATION_NAMES, ActivationName

# The dropout rates of ModelFactorySpec, which neubau 0.2.0 did not have
_DROPOUT_FIELDS = frozenset({"embedding_dropout_p", "attention_dropout_p", "ffn_dropout_p", "residual_dropout_p"})
# Positions of the token inputs: a table added to the token embeddings ("sinusoidal" or
# "learned"), rotary positions in the attention of the text layers ("rotary"), or none
TextPositions = Literal["sinusoidal", "learned", "rotary", "none"]
TEXT_POSITIONS: tuple[TextPositions, ...] = get_args(TextPositions)


def spec_fingerprint(spec: Any) -> str:
    """Return a deterministic SHA-256 fingerprint for a dataclass spec.

    Fields that a spec class lists in ``FINGERPRINT_ONLY_WHEN_SET`` count only where they
    differ from their defaults, so a spec that leaves them alone keeps the fingerprint it had
    before they were added.
    """

    if not is_dataclass(spec) or isinstance(spec, type):
        raise ValueError(f"Factory spec must be a dataclass instance, got {spec!r}")
    spec_type = type(spec)
    payload = {
        "class": f"{spec_type.__module__}.{spec_type.__qualname__}",
        "fields": _fingerprint_fields(spec),
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _fingerprint_fields(spec: Any) -> dict[str, Any]:
    """Return ``asdict(spec)`` without the fields listed in ``FINGERPRINT_ONLY_WHEN_SET`` that hold their defaults.

    Nested specs, such as the ``base`` of a MoE spec, lose theirs too.
    """

    values = asdict(spec)
    _drop_unset_fields(spec, values)
    return values


def _drop_unset_fields(spec: Any, values: dict[str, Any]) -> None:
    """Remove from ``values``, the ``asdict`` of ``spec``, the late fields that hold their defaults."""

    only_when_set: frozenset[str] = getattr(type(spec), "FINGERPRINT_ONLY_WHEN_SET", frozenset())
    for spec_field in fields(spec):
        value = getattr(spec, spec_field.name)
        if is_dataclass(value) and not isinstance(value, type):
            _drop_unset_fields(value, values[spec_field.name])
        elif spec_field.name in only_when_set and value == spec_field.default:
            del values[spec_field.name]


def _validate_bool(spec_name: str, field_name: str, value: Any) -> None:
    """Validate one boolean factory field."""

    if not isinstance(value, bool):
        raise ValueError(f"{spec_name}.{field_name} must be bool; got {value!r}")


def _validate_positive_number(spec_name: str, field_name: str, value: Any) -> None:
    """Validate one finite number > 0."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{spec_name}.{field_name} must be finite and > 0; got {value!r}")


def _builtin_numbers(value: Any) -> Any:
    """Return ``value`` with other integer and real types, such as NumPy's, as ``int`` and ``float``.

    Tuples and dict values are converted item by item; anything else is returned unchanged.
    """

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    if isinstance(value, tuple):
        return tuple(_builtin_numbers(item) for item in value)
    if isinstance(value, dict):
        return {key: _builtin_numbers(item) for key, item in value.items()}
    return value


def _use_builtin_numbers(spec: Any) -> None:
    """Store the numbers of a frozen spec as Python numbers, so the spec serialises to JSON."""

    for spec_field in fields(spec):
        object.__setattr__(spec, spec_field.name, _builtin_numbers(getattr(spec, spec_field.name)))


def _validate_int_at_least(spec_name: str, field_name: str, value: Any, minimum: int) -> None:
    """Validate one integer factory field against an inclusive minimum."""

    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{spec_name}.{field_name} must be an integer >= {minimum}; got {value!r}")


def _validate_probability(spec_name: str, field_name: str, value: Any) -> None:
    """Validate one finite probability in the inclusive unit interval."""

    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{spec_name}.{field_name} must be finite and in [0.0, 1.0]; got {value!r}")


def _validate_choice(spec_name: str, field_name: str, value: Any, choices: set[Any]) -> None:
    """Validate one factory field against a finite set of choices."""

    try:
        valid = value in choices
    except TypeError:  # unhashable values, such as lists
        valid = False
    if not valid:
        allowed = sorted(repr(choice) for choice in choices)
        raise ValueError(f"{spec_name}.{field_name} must be one of {allowed}; got {value!r}")


def _validate_capacity_factor(spec_name: str, value: Any) -> None:
    """Validate an expert capacity factor: a finite number >= 0, where 0 turns the limit off."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{spec_name}.capacity_factor must be finite and >= 0 (0 for no limit); got {value!r}")


def _validate_layer_overrides(spec_name: str, field_name: str, overrides: Any) -> None:
    """Validate processing-name to positive-layer-count overrides."""

    if not isinstance(overrides, dict):
        raise ValueError(f"{spec_name}.{field_name} must be a dict; got {overrides!r}")
    for processing_name, layer_count in overrides.items():
        if not isinstance(processing_name, str) or not processing_name:
            raise ValueError(f"{spec_name}.{field_name} keys must be non-empty strings; " f"got {processing_name!r}")
        _validate_int_at_least(
            spec_name,
            f"{field_name}[{processing_name!r}]",
            layer_count,
            1,
        )


@dataclass(frozen=True, slots=True)
class ModelFactorySpec:
    """Configuration needed by core network factories.

    ``norm_first`` makes every Transformer encoder layer the factories build pre-norm
    (GPT-2 style) instead of post-norm; each encoder body keeps its trailing layer norm.
    ``activation`` is the FFN activation of the encoder layers of every family; the MoE and
    population specs can set their own instead.
    ``positional_encoding`` (``"sinusoidal"`` or ``"learned"``) and ``embedding_scale``
    (multiply token embeddings by ``sqrt(d_model)``) configure the token inputs of every
    family; vision inputs keep sinusoidal positions. ``positional_encoding="rotary"`` adds no
    positions to the token embeddings and turns the queries and keys of the text layers by
    their positions instead, with base ``rotary_base`` and frequencies scaled by
    ``rotary_scaling`` if given, turning the first ``rotary_dim`` features of each head if given
    and all of them otherwise (see :class:`~neubau.node_types.EncoderLayer`); setting any of
    these three without rotary positions raises ``ValueError``. ``"none"`` gives
    the token inputs no positions at all. ``padding_idx`` names a padding token
    whose embedding starts at zero and is not trained; the default ``None`` trains every
    token, since the pad mask already marks padding.

    Dropout: ``embedding_dropout_p`` acts on the sum of token and position embeddings of the
    token inputs of every family (GPT-2's ``embd_pdrop``; default 0). ``attention_dropout_p``
    (on the attention weights), ``ffn_dropout_p`` (between the two feed-forward layers) and
    ``residual_dropout_p`` (on the attention and feed-forward outputs before they are added to
    the residual stream; ``None`` uses ``ffn_dropout_p``) configure the encoder layers of the
    default family, text and vision (defaults 0.1, 0.1 and ``None``); the MoE and population
    families take these three from their own specs.

    With ``norm_first=True``, ``activation="gelu_tanh"``, ``positional_encoding="learned"``,
    ``embedding_scale=False``, ``d_ff = 4 * d_model``, ``embedding_dropout_p=0.1``,
    ``ffn_dropout_p=0.0`` and ``residual_dropout_p=0.1``, the default language model has GPT-2's
    layout, parameter count and dropout: tied token embedding, learned positions, pre-norm
    layers, a final layer norm, and 0.1 dropout on the embeddings, the attention weights and the
    residual branches but none between the feed-forward layers.
    :func:`~neubau.factories.build_gpt2_lm` builds it from GPT-2's configuration values and
    loads GPT-2's weights into it.

    ``padding_side``, ``right_padding_check`` and ``activation_checkpointing`` are run
    settings, which the factories set on each network they build where nodes of the network take
    them (see :meth:`~neubau.network.Network.set_run_settings`). ``padding_side`` applies to the
    causal encoder layers (text pathways); ``"right"`` requires right-padded batches and lets
    attention use fused kernels; ``right_padding_check`` (``"first"``, ``"always"`` or ``"off"``)
    says which batches those layers check for right padding. It matters only with
    ``padding_side="right"``, and networks without a text pathway record neither.
    ``activation_checkpointing`` applies to every Transformer encoder layer.

    Layer options of open models such as Llama and Qwen, all off by default, apply to every
    Transformer encoder layer of the default and MoE families, text and vision (see
    :class:`~neubau.node_types.EncoderLayer`): ``num_kv_heads`` (grouped-query attention),
    ``head_dim``, ``qk_norm``, ``attention_bias``, ``attention_out_bias`` (None: that of
    ``attention_bias``), ``norm`` (``"layer"`` or ``"rms"``) and
    ``norm_eps``, which the trailing norms of the bodies take too, ``sliding_window``, which
    only the text layers take, all of them or, in the default family, those whose indices
    ``sliding_window_layers`` lists, and ``gated_ffn`` and
    ``ffn_bias``, which the default family's layers take and the MoE family's experts, and the
    population family refuses all of these options. ``activation="silu"`` with
    ``gated_ffn=True`` is SwiGLU. ``tie_embeddings=False`` gives the language model an output
    projection of its own (``lm_head``, a bias-free
    :class:`~neubau.node_types.FullyConnectedNode`) instead of the token embedding; the
    multi-token heads keep projecting with the token embedding. With ``positional_encoding="rotary"``,
    ``norm_first=True``, ``norm="rms"``, ``activation="silu"``, ``gated_ffn=True``,
    ``attention_bias=False``, ``ffn_bias=False``, ``embedding_scale=False`` and no dropout, the
    default language model has Llama's layout; :func:`~neubau.factories.build_llama_lm` builds
    it from Llama's configuration values and loads Llama's weights into it.

    ``documents=True`` gives the language models of every family, multi-token models included,
    the optional ``documents`` input of :func:`~neubau.builders.build_text_input_group`, a
    document index for rows that pack several documents, which the positional encoding and the
    causal layers take (see :class:`~neubau.node_types.CausalEncoderLayer`); a call may leave
    it out, and the network then computes as one built without it. The other families do not
    take it. ``continuations=True``, which needs ``documents=True``, adds the optional
    ``continuations`` input, for rows in which several continuations follow tokens they share,
    as the replies to one prompt do (see :func:`~neubau.utils.document_positions`).

    These options, ``documents``, ``continuations`` and the four dropout fields, which neubau 0.2.0 did not have,
    count in :func:`spec_fingerprint` only where they differ from their defaults, which build the
    networks 0.2.0 built. Specs that leave them alone thus keep the fingerprints they had in 0.2.0, and with
    them the keys under which a :class:`FactoryState` shares nodes; the fingerprints enter no
    saved state.
    """

    # The fields added since neubau 0.2.0, the dropout rates, those for open models and the
    # documents input, which count in the fingerprint only where they are set
    FINGERPRINT_ONLY_WHEN_SET: ClassVar[frozenset[str]] = _DROPOUT_FIELDS | frozenset(
        {
            "rotary_base",
            "rotary_scaling",
            "rotary_dim",
            "num_kv_heads",
            "head_dim",
            "qk_norm",
            "attention_bias",
            "attention_out_bias",
            "norm",
            "norm_eps",
            "gated_ffn",
            "ffn_bias",
            "tie_embeddings",
            "sliding_window",
            "sliding_window_layers",
            "documents",
            "continuations",
        }
    )

    vocab_size: int = 32
    d_model: int = 8
    num_heads: int = 2
    d_ff: int = 16
    num_encoder_layers: int = 1
    max_seq_len: int = 8
    image_size: tuple[int, int] = (8, 8)
    patch_size: int = 4
    in_channels: int = 3
    num_classes: int = 4
    rl_obs_dim: int = 4
    rl_num_actions: int = 2
    mtp_head_offsets: tuple[int, ...] = (1, 2)
    mtp_adapter_type: str = "residual_linear"
    mtp_adapter_hidden_dim: int = 8
    norm_first: bool = False
    activation: ActivationName = "gelu"
    positional_encoding: TextPositions = "sinusoidal"
    embedding_scale: bool = True
    padding_idx: int | None = None
    embedding_dropout_p: float = 0.0
    attention_dropout_p: float = 0.1
    ffn_dropout_p: float = 0.1
    residual_dropout_p: float | None = None
    padding_side: PaddingSide = "any"
    right_padding_check: RightPaddingCheck = "first"
    activation_checkpointing: bool = False
    rotary_base: float = DEFAULT_ROTARY_BASE
    rotary_scaling: RotaryScaling | None = None
    num_kv_heads: int | None = None
    head_dim: int | None = None
    qk_norm: bool = False
    attention_bias: bool = True
    attention_out_bias: bool | None = None
    norm: NormKind = "layer"
    norm_eps: float = DEFAULT_NORM_EPS
    gated_ffn: bool = False
    ffn_bias: bool = True
    tie_embeddings: bool = True
    sliding_window: int | None = None
    sliding_window_layers: tuple[int, ...] | None = None
    rotary_dim: int | None = None
    documents: bool = False
    continuations: bool = False

    def __post_init__(self) -> None:
        """Validate shared model dimensions and task configuration."""

        _use_builtin_numbers(self)
        spec_name = type(self).__name__
        for field_name in (
            "vocab_size",
            "d_model",
            "num_heads",
            "d_ff",
            "num_encoder_layers",
            "in_channels",
            "num_classes",
            "rl_obs_dim",
            "rl_num_actions",
            "mtp_adapter_hidden_dim",
        ):
            _validate_int_at_least(spec_name, field_name, getattr(self, field_name), 1)
        _validate_int_at_least(spec_name, "max_seq_len", self.max_seq_len, 2)
        _validate_int_at_least(spec_name, "patch_size", self.patch_size, 1)

        if self.head_dim is None and self.d_model % self.num_heads != 0:
            raise ValueError(
                f"{spec_name}.d_model must be divisible by num_heads; "
                f"got d_model={self.d_model}, num_heads={self.num_heads}"
            )

        if not isinstance(self.image_size, tuple) or len(self.image_size) != 2:
            raise ValueError(
                f"{spec_name}.image_size must be a 2-tuple of positive integers; " f"got {self.image_size!r}"
            )
        for index, dimension in enumerate(self.image_size):
            _validate_int_at_least(spec_name, f"image_size[{index}]", dimension, 1)
        if any(dimension % self.patch_size != 0 for dimension in self.image_size):
            raise ValueError(
                f"{spec_name}.image_size dimensions must be divisible by patch_size; "
                f"got image_size={self.image_size}, patch_size={self.patch_size}"
            )

        if not isinstance(self.mtp_head_offsets, tuple) or not self.mtp_head_offsets:
            raise ValueError(
                f"{spec_name}.mtp_head_offsets must be a non-empty tuple; " f"got {self.mtp_head_offsets!r}"
            )
        for offset in self.mtp_head_offsets:
            _validate_int_at_least(spec_name, "mtp_head_offsets value", offset, 1)
            if offset >= self.max_seq_len:
                raise ValueError(
                    f"{spec_name}.mtp_head_offsets values must be < max_seq_len; "
                    f"got offset={offset}, max_seq_len={self.max_seq_len}"
                )
        _validate_choice(
            spec_name,
            "mtp_adapter_type",
            self.mtp_adapter_type,
            {"linear", "residual_linear"},
        )
        if not isinstance(self.norm_first, bool):
            raise ValueError(f"{spec_name}.norm_first must be bool; got {self.norm_first!r}")
        _validate_choice(spec_name, "activation", self.activation, set(ACTIVATION_NAMES))
        _validate_choice(spec_name, "positional_encoding", self.positional_encoding, set(TEXT_POSITIONS))
        if not isinstance(self.embedding_scale, bool):
            raise ValueError(f"{spec_name}.embedding_scale must be bool; got {self.embedding_scale!r}")
        if self.padding_idx is not None and (
            isinstance(self.padding_idx, bool)
            or not isinstance(self.padding_idx, Integral)
            or not 0 <= self.padding_idx < self.vocab_size
        ):
            raise ValueError(
                f"{spec_name}.padding_idx must be None or an int in [0, vocab_size={self.vocab_size}); "
                f"got {self.padding_idx!r}"
            )
        for field_name in ("embedding_dropout_p", "attention_dropout_p", "ffn_dropout_p"):
            _validate_probability(spec_name, field_name, getattr(self, field_name))
        if self.residual_dropout_p is not None:
            _validate_probability(spec_name, "residual_dropout_p", self.residual_dropout_p)
        _validate_choice(spec_name, "padding_side", self.padding_side, set(PADDING_SIDES))
        _validate_choice(spec_name, "right_padding_check", self.right_padding_check, set(RIGHT_PADDING_CHECKS))
        if not isinstance(self.activation_checkpointing, bool):
            raise ValueError(
                f"{spec_name}.activation_checkpointing must be bool; got {self.activation_checkpointing!r}"
            )
        self._validate_layer_options(spec_name)

    def _validate_layer_options(self, spec_name: str) -> None:
        """Validate the layer options of open models."""

        _validate_positive_number(spec_name, "rotary_base", self.rotary_base)
        if self.rotary_base != DEFAULT_ROTARY_BASE and self.positional_encoding != "rotary":
            raise ValueError(
                f"{spec_name}.rotary_base needs positional_encoding='rotary'; got rotary_base={self.rotary_base} "
                f"with positional_encoding={self.positional_encoding!r}"
            )
        if self.rotary_scaling is not None:
            if not isinstance(self.rotary_scaling, RotaryScaling):
                raise ValueError(
                    f"{spec_name}.rotary_scaling must be None or a RotaryScaling; got {self.rotary_scaling!r}"
                )
            if self.positional_encoding != "rotary":
                raise ValueError(f"{spec_name}.rotary_scaling needs positional_encoding='rotary'")
        if self.num_kv_heads is not None:
            _validate_int_at_least(spec_name, "num_kv_heads", self.num_kv_heads, 1)
            if self.num_heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"{spec_name}.num_kv_heads must divide num_heads; "
                    f"got num_kv_heads={self.num_kv_heads}, num_heads={self.num_heads}"
                )
        if self.head_dim is not None:
            _validate_int_at_least(spec_name, "head_dim", self.head_dim, 1)
        if self.rotary_dim is not None:
            _validate_int_at_least(spec_name, "rotary_dim", self.rotary_dim, 2)
            if self.positional_encoding != "rotary":
                raise ValueError(f"{spec_name}.rotary_dim needs positional_encoding='rotary'")
            if self.rotary_dim % 2 or self.rotary_dim > self.effective_head_dim():
                raise ValueError(
                    f"{spec_name}.rotary_dim must be even and at most the head size "
                    f"{self.effective_head_dim()}; got {self.rotary_dim}"
                )
        elif self.positional_encoding == "rotary" and self.effective_head_dim() % 2 != 0:
            raise ValueError(
                f"{spec_name}: rotary positions need an even head size; got head_dim={self.effective_head_dim()}"
            )
        if isinstance(self.rotary_scaling, RotaryScaling):
            turning = self.effective_head_dim() if self.rotary_dim is None else self.rotary_dim
            try:
                self.rotary_scaling.check_head_dim(
                    turning, name="head_dim" if self.rotary_dim is None else "rotary_dim"
                )
            except ValueError as error:
                raise ValueError(f"{spec_name}: {error}") from None
        for field_name in (
            "qk_norm",
            "attention_bias",
            "gated_ffn",
            "ffn_bias",
            "tie_embeddings",
            "documents",
            "continuations",
        ):
            _validate_bool(spec_name, field_name, getattr(self, field_name))
        if self.continuations and not self.documents:
            raise ValueError(f"{spec_name}.continuations=True needs documents=True")
        if self.attention_out_bias is not None:
            _validate_bool(spec_name, "attention_out_bias", self.attention_out_bias)
        _validate_choice(spec_name, "norm", self.norm, set(NORM_KINDS))
        _validate_positive_number(spec_name, "norm_eps", self.norm_eps)
        if self.sliding_window is not None:
            _validate_int_at_least(spec_name, "sliding_window", self.sliding_window, 1)
        if self.sliding_window_layers is not None:
            if self.sliding_window is None:
                raise ValueError(f"{spec_name}.sliding_window_layers needs sliding_window")
            layers = self.sliding_window_layers
            if (
                not isinstance(layers, tuple)
                or not all(
                    isinstance(index, Integral) and not isinstance(index, bool) and 0 <= index < self.num_encoder_layers
                    for index in layers
                )
                or len(set(layers)) != len(layers)
            ):
                raise ValueError(
                    f"{spec_name}.sliding_window_layers must be a tuple of distinct layer indices in "
                    f"[0, num_encoder_layers={self.num_encoder_layers}); got {layers!r}"
                )

    def effective_head_dim(self) -> int:
        """Return ``head_dim``, or ``d_model // num_heads`` when it is None."""

        return self.d_model // self.num_heads if self.head_dim is None else int(self.head_dim)

    def token_positional_encoding(self) -> PositionalEncodingKind:
        """Return the encoding of the token inputs' positional-encoding node.

        That is ``positional_encoding``, except ``"none"`` for rotary positions, which enter
        in the attention of the text layers instead.
        """

        return (
            "none" if self.positional_encoding == "rotary" else cast(PositionalEncodingKind, self.positional_encoding)
        )

    def layer_options(self, *, text: bool) -> LayerOptions:
        """Return the layer options of open models for the encoder layers the factories build.

        ``text`` says whether the layers process the token inputs; only those take rotary
        positions, their scaling and the sliding window, which ``sliding_window_layers`` may
        limit to some of them (see :func:`~neubau.builders.build_causal_encoder_nodes`).
        """

        rotary = text and self.positional_encoding == "rotary"
        return LayerOptions(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            qk_norm=self.qk_norm,
            rotary=rotary,
            rotary_base=self.rotary_base,
            rotary_scaling=self.rotary_scaling if rotary else None,
            rotary_dim=self.rotary_dim if rotary else None,
            attention_bias=self.attention_bias,
            attention_out_bias=self.attention_out_bias,
            norm=self.norm,
            norm_eps=self.norm_eps,
            gated_ffn=self.gated_ffn,
            ffn_bias=self.ffn_bias,
            sliding_window=self.sliding_window if text else None,
        )

    def set_layer_options(self) -> list[str]:
        """Return the names of the layer options of open models that the spec sets, rotary positions included.

        ``rotary_base``, ``rotary_scaling`` and ``rotary_dim`` count with rotary positions only,
        which they alone configure.
        """

        defaults = ModelFactorySpec()
        rotary_fields = {"rotary_base", "rotary_scaling", "rotary_dim"}
        names = [
            name
            for name in sorted(
                self.FINGERPRINT_ONLY_WHEN_SET
                - rotary_fields
                - _DROPOUT_FIELDS
                - {"tie_embeddings", "documents", "continuations"}
            )
            if getattr(self, name) != getattr(defaults, name)
        ]
        if self.positional_encoding == "rotary":
            names.insert(0, "positional_encoding='rotary'")
        return names


@dataclass(frozen=True, slots=True)
class MoeFactorySpec:
    """Configuration for the sparse Top-2 MoE network architecture.

    Wraps a :class:`ModelFactorySpec` for the shared transformer/vision/rl knobs and
    adds MoE-specific settings. Each pathway is split into ``input``/``core``/``output``
    encoder sections; ``core`` sections wrap one globally shared MoE FFN pool. Section
    depths default to :attr:`num_input_layers` / :attr:`num_shared_encoder_layers` /
    :attr:`num_output_layers`, with optional per-processing-name overrides.
    ``capacity_factor`` caps how many tokens each expert takes (see
    :class:`~neubau.node_types.SparseTopKMoELayerNode`); 0 turns the limit off.
    ``residual_dropout_p`` is the encoder layers' dropout on attention and FFN outputs
    before the residual addition; None uses ``ffn_dropout_p``. ``activation`` is the FFN
    activation of the encoder layers and experts; None, the default, uses
    ``base.activation`` (see :meth:`effective_activation`). ``dispatch``, a run setting the
    factories set on each network, selects how the MoE layers send tokens to their experts (see
    :class:`~neubau.node_types.SparseTopKMoELayerNode`).
    """

    base: ModelFactorySpec = field(default_factory=ModelFactorySpec)
    num_experts: int = 4
    capacity_factor: float = 1.25
    ffn_dropout_p: float = 0.0
    attention_dropout_p: float = 0.0
    activation: ActivationName | None = None
    router_dtype: RouterDType | None = "fp32"
    use_noisy_gating: bool = False
    input_jitter_eps: float | None = None
    num_input_layers: int = 1
    num_shared_encoder_layers: int = 1
    num_output_layers: int = 1
    input_layers: dict[str, int] = field(default_factory=dict)
    output_layers: dict[str, int] = field(default_factory=dict)
    residual_dropout_p: float | None = None
    dispatch: DispatchName = "grouped"

    def __post_init__(self) -> None:
        """Validate Top-2 MoE factory configuration."""

        _use_builtin_numbers(self)
        spec_name = type(self).__name__
        if not isinstance(self.base, ModelFactorySpec):
            raise ValueError(f"{spec_name}.base must be a ModelFactorySpec; got {type(self.base)!r}")
        _validate_int_at_least(spec_name, "num_experts", self.num_experts, 2)
        for field_name in (
            "num_input_layers",
            "num_shared_encoder_layers",
            "num_output_layers",
        ):
            _validate_int_at_least(spec_name, field_name, getattr(self, field_name), 1)
        for field_name in ("ffn_dropout_p", "attention_dropout_p"):
            _validate_probability(spec_name, field_name, getattr(self, field_name))
        if self.activation is not None:
            _validate_choice(spec_name, "activation", self.activation, set(ACTIVATION_NAMES))
        _validate_choice(spec_name, "router_dtype", self.router_dtype, {None, "fp32", "fp64"})
        _validate_choice(spec_name, "dispatch", self.dispatch, set(DISPATCH_NAMES))
        _validate_capacity_factor(spec_name, self.capacity_factor)
        if not isinstance(self.use_noisy_gating, bool):
            raise ValueError(f"{spec_name}.use_noisy_gating must be bool; got {self.use_noisy_gating!r}")
        _validate_capacity_factor(spec_name, self.capacity_factor)
        if self.input_jitter_eps is not None and (
            isinstance(self.input_jitter_eps, bool)
            or not isinstance(self.input_jitter_eps, Real)
            or not math.isfinite(float(self.input_jitter_eps))
            or self.input_jitter_eps < 0
        ):
            raise ValueError(
                f"{spec_name}.input_jitter_eps must be None or finite and >= 0; " f"got {self.input_jitter_eps!r}"
            )
        _validate_layer_overrides(spec_name, "input_layers", self.input_layers)
        _validate_layer_overrides(spec_name, "output_layers", self.output_layers)
        if self.residual_dropout_p is not None:
            _validate_probability(spec_name, "residual_dropout_p", self.residual_dropout_p)
        if self.base.sliding_window_layers is not None:
            raise ValueError(
                f"{spec_name}: the MoE family gives the sliding window to every text layer, so "
                f"base.sliding_window_layers must be None; got {self.base.sliding_window_layers!r}"
            )

    def effective_activation(self) -> ActivationName:
        """Return ``activation``, or ``base.activation`` when it is None."""

        return self.base.activation if self.activation is None else self.activation

    def input_layers_for(self, processing_name: str) -> int:
        """Return the input-section layer count for a processing name."""

        return int(self.input_layers.get(processing_name, self.num_input_layers))

    def output_layers_for(self, processing_name: str) -> int:
        """Return the output-section layer count for a processing name."""

        return int(self.output_layers.get(processing_name, self.num_output_layers))


@dataclass(frozen=True, slots=True)
class PopulationFactorySpec:
    """Configuration for the sparse Top-K population network architecture.

    Wraps a :class:`ModelFactorySpec` for the shared transformer/vision/rl knobs and
    adds population-specific settings. Each pathway is one fixed-template body whose
    layers route over a shared pool of full encoder-layer experts.
    ``residual_dropout_p`` is the layers' dropout on attention and FFN outputs before
    the residual addition; None uses ``ffn_dropout_p``. ``activation`` is the FFN
    activation of the expert layers; None, the default, uses ``base.activation`` (see
    :meth:`effective_activation`). ``dispatch``, a run setting the factories set on each
    network, selects how the mixture shared by the causal (text) population layers sends tokens to
    its experts, and ``capacity_factor`` caps how many
    tokens each of its experts takes; 0 turns the limit off (see
    :class:`~neubau.node_types.SparseTopKMoELayerNode`). With ``"grouped"`` the layers share one
    bfloat16 copy of the pool's weights for backward in each forward pass, as ``"loop"`` does
    under bfloat16 autocast. The population layers take none of the layer options of open
    models of :class:`ModelFactorySpec` (rotary positions, grouped-query attention, RMSNorm,
    gated feed-forward layers and the others), so ``base`` must leave them at their defaults;
    ``tie_embeddings`` applies.
    """

    base: ModelFactorySpec = field(default_factory=ModelFactorySpec)
    num_experts: int = 4
    top_k: int = 2
    ffn_dropout_p: float = 0.0
    attention_dropout_p: float = 0.0
    activation: ActivationName | None = None
    router_dtype: RouterDType | None = "fp32"
    use_noisy_gating: bool = False
    residual_dropout_p: float | None = None
    dispatch: DispatchName = "grouped"
    capacity_factor: float = 1.25

    def __post_init__(self) -> None:
        """Validate sparse Top-K population factory configuration."""

        _use_builtin_numbers(self)
        spec_name = type(self).__name__
        if not isinstance(self.base, ModelFactorySpec):
            raise ValueError(f"{spec_name}.base must be a ModelFactorySpec; got {type(self.base)!r}")
        _validate_int_at_least(spec_name, "num_experts", self.num_experts, 2)
        _validate_int_at_least(spec_name, "top_k", self.top_k, 1)
        if self.top_k > self.num_experts:
            raise ValueError(
                f"{spec_name}.top_k must be <= num_experts; " f"got top_k={self.top_k}, num_experts={self.num_experts}"
            )
        for field_name in ("ffn_dropout_p", "attention_dropout_p"):
            _validate_probability(spec_name, field_name, getattr(self, field_name))
        if self.activation is not None:
            _validate_choice(spec_name, "activation", self.activation, set(ACTIVATION_NAMES))
        _validate_choice(spec_name, "router_dtype", self.router_dtype, {None, "fp32", "fp64"})
        _validate_choice(spec_name, "dispatch", self.dispatch, set(DISPATCH_NAMES))
        _validate_capacity_factor(spec_name, self.capacity_factor)
        if not isinstance(self.use_noisy_gating, bool):
            raise ValueError(f"{spec_name}.use_noisy_gating must be bool; got {self.use_noisy_gating!r}")
        if self.residual_dropout_p is not None:
            _validate_probability(spec_name, "residual_dropout_p", self.residual_dropout_p)
        layer_options = self.base.set_layer_options()
        if layer_options:
            raise ValueError(
                f"{spec_name}: population layers take none of the layer options of open models, but base sets "
                f"{', '.join(layer_options)}"
            )

    def effective_activation(self) -> ActivationName:
        """Return ``activation``, or ``base.activation`` when it is None."""

        return self.base.activation if self.activation is None else self.activation

    def effective_top_k(self) -> int:
        """Return the validated sequence-level top-k expert count."""

        return min(int(self.top_k), int(self.num_experts))


@dataclass(slots=True)
class FactoryState:
    """Mutable shared state for node-sharing factories.

    A state is bound to the first spec it is used with. Reusing it with a
    differing spec raises, since cached nodes carry spec-specific shapes
    (``d_model``, vocabulary size, layer counts) that would otherwise be
    silently reused with incompatible configurations.
    """

    shared_nodes: dict[str, Any] = field(default_factory=dict)
    bound_spec: Any = None

    def bind_spec(self, spec: Any) -> None:
        """Bind this state to a spec, raising on later mismatches."""

        if self.bound_spec is None:
            self.bound_spec = spec
            return
        if self.bound_spec != spec:
            raise ValueError(
                "FactoryState was already bound to a different spec; reuse across "
                f"differing specs is not supported. Bound: {self.bound_spec!r}, got: {spec!r}"
            )

    def cache_key(self, namespace: str, *qualifiers: str) -> str:
        """Return a spec-scoped cache key for a namespace and role qualifiers."""

        if self.bound_spec is None:
            raise ValueError("FactoryState must be bound to a spec before creating cache keys")
        parts = [namespace, spec_fingerprint(self.bound_spec), *qualifiers]
        return ":".join(parts)
