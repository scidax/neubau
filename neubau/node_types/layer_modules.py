"""PyTorch modules for the layer options of open models in NEUBAU's Transformer layers.

``torch.nn.MultiheadAttention`` has as many key and value heads as query heads, its heads
share ``d_model`` and it has no place for positions inside attention. :class:`GroupedQueryAttention`
holds the weights of self-attention with fewer key and value heads (grouped-query attention),
a head size of its own, RMS normalisation of queries and keys (QK-norm) and rotary positions, as
Llama, Mistral and Qwen use them. :class:`GatedFeedForward` is a feed-forward layer whose
activation gates a second projection, SwiGLU with SiLU. The encoder layers use these modules for
the options of the same names and keep ``MultiheadAttention`` and their dense feed-forward layers
otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import math
from numbers import Integral, Real
from typing import Any, Literal, TypedDict, cast, get_args

import torch
from torch import Tensor

from neubau.utils import ActivationName, get_activation_module

# Normalisations of the encoder layers: LayerNorm, or RMSNorm as in Llama
NormKind = Literal["layer", "rms"]
NORM_KINDS: tuple[NormKind, ...] = get_args(NormKind)
# The base of the rotary angles unless a layer sets one (RoFormer's and Llama 2's theta)
DEFAULT_ROTARY_BASE = 10000.0
# The epsilon of the layers' norms unless a layer sets one (PyTorch's default for LayerNorm)
DEFAULT_NORM_EPS = 1e-5
# How rotary positions are scaled, named as Hugging Face Transformers' rope_type values
RotaryScalingKind = Literal["linear", "llama3", "dynamic", "yarn", "longrope"]
ROTARY_SCALING_KINDS: tuple[RotaryScalingKind, ...] = get_args(RotaryScalingKind)
# The fields besides kind and factor that each kind needs, and those it may take
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "linear": (),
    "llama3": ("low_freq_factor", "high_freq_factor", "original_max_position_embeddings"),
    "dynamic": ("original_max_position_embeddings",),
    "yarn": ("original_max_position_embeddings",),
    "longrope": ("short_factor", "long_factor", "original_max_position_embeddings"),
}
_OPTIONAL_FIELDS: dict[str, tuple[str, ...]] = {
    "yarn": ("beta_fast", "beta_slow", "mscale", "mscale_all_dim", "attention_factor", "truncate"),
    "longrope": ("attention_factor",),
}
_POSITIVE_FIELDS = (
    "low_freq_factor",
    "high_freq_factor",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
    "attention_factor",
)
# YaRN's bounds of the frequencies it keeps and divides, in turns over the original context,
# unless the scaling gives them (Transformers' defaults)
_YARN_BETA_FAST = 32.0
_YARN_BETA_SLOW = 1.0


@dataclass(frozen=True, slots=True)
class RotaryScaling:
    """How a layer stretches its rotary positions over contexts longer than its model first trained on.

    Every kind lowers some rotary frequencies, so that positions further apart turn by angles
    the model has learned; each computes what Hugging Face Transformers computes for the
    ``rope_type`` of the same name, in its operations and order:

    - ``"linear"`` divides every frequency by ``factor`` (position interpolation).
    - ``"llama3"``, the scaling of Llama 3.1 and later, divides by ``factor`` only the low
      frequencies, whose wavelength, ``2 pi / frequency``, is above
      ``original_max_position_embeddings / low_freq_factor``. It keeps the high frequencies,
      whose wavelength is below ``original_max_position_embeddings / high_freq_factor``, and
      moves those in between smoothly from one to the other.
    - ``"dynamic"`` (dynamic NTK scaling) leaves the frequencies alone while a call's positions
      stay within ``original_max_position_embeddings``. Beyond it, it raises the base to
      ``base * (factor * n / original - (factor - 1)) ** (head_dim / (head_dim - 2))``, where
      ``n`` is one more than the call's largest position. The frequencies depend on the current
      call alone: Transformers' model keeps those of its longest call until a call stays below
      the original context again, so after a longer call it computes other values.
    - ``"yarn"`` divides by ``factor`` the frequencies that turn fewer than ``beta_slow`` times
      (default 1) over ``original_max_position_embeddings`` positions, keeps those that turn more
      than ``beta_fast`` times (default 32), and moves those in between along a linear ramp,
      whose ends are rounded outwards to whole frequencies unless ``truncate`` is False. The
      queries and keys are multiplied by ``attention_factor``, by default
      ``0.1 * log(factor) + 1``, or with ``mscale`` and ``mscale_all_dim`` the ratio of that
      expression with ``mscale`` and with ``mscale_all_dim`` in front of the logarithm; either
      is 1 for a ``factor`` of 1 or less.
    - ``"longrope"`` divides each frequency by its own factor: those of ``short_factor`` while a
      call's positions stay within ``original_max_position_embeddings``, those of
      ``long_factor`` beyond it, one per pair of features. The queries and keys are multiplied by
      ``attention_factor``, by default ``sqrt(1 + log(factor) / log(original))``, or 1 for a
      ``factor`` of 1 or less.

    ``"dynamic"`` and ``"longrope"`` thus choose their frequencies by the largest position of a
    call, padding included, as Transformers does: a sequence's outputs can depend on the other
    sequences of its batch and on its left padding, and the keys of a key-value cache keep the
    frequencies of the call that computed them.

    Each kind needs ``factor`` and the fields above that it names without a default; it takes no
    field of another kind. Raises ``ValueError`` for other kinds, missing or foreign fields and
    invalid values.
    """

    kind: RotaryScalingKind
    factor: float
    low_freq_factor: float | None = None
    high_freq_factor: float | None = None
    original_max_position_embeddings: int | None = None
    beta_fast: float | None = None
    beta_slow: float | None = None
    mscale: float | None = None
    mscale_all_dim: float | None = None
    attention_factor: float | None = None
    truncate: bool | None = None
    short_factor: tuple[float, ...] | None = None
    long_factor: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the kind and its fields, and normalise the numbers."""

        if not isinstance(self.kind, str) or self.kind not in ROTARY_SCALING_KINDS:
            raise ValueError(f"rotary_scaling kind must be one of {list(ROTARY_SCALING_KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "factor", validate_positive_number("rotary_scaling factor", self.factor))
        required = _REQUIRED_FIELDS[self.kind]
        allowed = (*required, *_OPTIONAL_FIELDS.get(self.kind, ()))
        given = [name for name in _EXTRA_FIELDS if getattr(self, name) is not None]
        foreign = [name for name in given if name not in allowed]
        if foreign:
            raise ValueError(f"{self.kind} rotary_scaling takes no {', '.join(foreign)}")
        missing = [name for name in required if name not in given]
        if missing:
            raise ValueError(f"{self.kind} rotary_scaling needs {', '.join(missing)}")
        for name in _POSITIVE_FIELDS:
            if getattr(self, name) is not None:
                object.__setattr__(self, name, validate_positive_number(f"rotary_scaling {name}", getattr(self, name)))
        object.__setattr__(
            self,
            "original_max_position_embeddings",
            validate_optional_count(
                "rotary_scaling original_max_position_embeddings", self.original_max_position_embeddings
            ),
        )
        if self.truncate is not None and not isinstance(self.truncate, bool):
            raise ValueError(f"rotary_scaling truncate must be True or False, got {self.truncate!r}")
        if self.kind == "llama3":
            low, high = cast(float, self.low_freq_factor), cast(float, self.high_freq_factor)
            if high <= low:
                raise ValueError(
                    f"rotary_scaling high_freq_factor must be greater than low_freq_factor, got {high} and {low}"
                )
        if self.kind == "longrope":
            short = _positive_numbers("rotary_scaling short_factor", self.short_factor)
            long = _positive_numbers("rotary_scaling long_factor", self.long_factor)
            if len(short) != len(long):
                raise ValueError(
                    "rotary_scaling short_factor and long_factor must be equally long, "
                    f"got {len(short)} and {len(long)}"
                )
            object.__setattr__(self, "short_factor", short)
            object.__setattr__(self, "long_factor", long)
            if self.attention_factor is None and self.factor > 1 and self.original_max_position_embeddings == 1:
                raise ValueError(
                    "longrope rotary_scaling needs original_max_position_embeddings > 1 for its default "
                    "attention_factor"
                )

    @classmethod
    def from_value(cls, value: RotaryScaling | Mapping[str, Any] | None) -> RotaryScaling | None:
        """Return ``value`` as a :class:`RotaryScaling`, or None; a mapping holds its fields, as :meth:`to_config` gives them."""

        if value is None or isinstance(value, RotaryScaling):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"rotary_scaling must be None, a RotaryScaling or a mapping of its fields, got {value!r}")
        unknown = sorted(set(value) - {spec_field.name for spec_field in fields(cls)})
        if unknown:
            raise ValueError(f"rotary_scaling has no field {', '.join(map(repr, unknown))}")
        if "kind" not in value or "factor" not in value:
            raise ValueError(f"rotary_scaling needs a kind and a factor, got {dict(value)!r}")
        return cls(**value)

    def to_config(self) -> dict[str, Any]:
        """Return the fields that are set, as a layer saves them; the factors of ``"longrope"`` as lists."""

        config: dict[str, Any] = {"kind": self.kind, "factor": self.factor}
        for name in _EXTRA_FIELDS:
            value = getattr(self, name)
            if value is not None:
                config[name] = list(value) if isinstance(value, tuple) else value
        return config

    def check_head_dim(self, head_dim: int, *, name: str = "head_dim") -> None:
        """Raise ``ValueError`` unless the scaling fits heads that turn ``head_dim`` features.

        ``name`` names the number in the message: ``"rotary_dim"`` where only part of each head
        turns.
        """

        if self.short_factor is not None and len(self.short_factor) != head_dim // 2:
            raise ValueError(
                f"longrope rotary_scaling needs one short_factor and long_factor per pair of turning features, "
                f"{name} // 2 = {head_dim // 2}; got {len(self.short_factor)}"
            )
        if self.kind == "dynamic" and head_dim <= 2:
            raise ValueError(f"dynamic rotary_scaling needs {name} > 2, got {head_dim}")

    @property
    def attention_scaling(self) -> float:
        """The factor of the rotary angles' cosine and sine, and so of the queries and keys: 1 except for YaRN and LongRoPE."""

        if self.attention_factor is not None:
            return self.attention_factor
        if self.kind == "yarn":
            if self.mscale and self.mscale_all_dim:
                return _yarn_mscale(self.factor, self.mscale) / _yarn_mscale(self.factor, self.mscale_all_dim)
            return _yarn_mscale(self.factor)
        if self.kind == "longrope" and self.factor > 1.0:
            original = cast(int, self.original_max_position_embeddings)
            return math.sqrt(1 + math.log(self.factor) / math.log(original))
        return 1.0

    def inverse_frequencies(self, exponents: Tensor, *, base: float, positions: Tensor) -> Tensor:
        """Return the scaled frequencies of a call at ``positions``, in the operations and order of Transformers.

        ``exponents`` holds ``2 i / head_dim`` for each pair ``i`` of a head's features, as
        float32; the frequencies before scaling are ``base ** -exponents``.
        """

        head_dim = 2 * int(exponents.shape[0])
        original = self.original_max_position_embeddings
        # One more than the call's largest position, as Transformers' torch.max(position_ids) + 1
        if self.kind in ("dynamic", "longrope"):
            seq_len = positions.max() + 1 if positions.numel() else torch.zeros((), dtype=torch.long)
            seq_len = seq_len.to(exponents.device)
        if self.kind == "longrope":
            short = torch.tensor(self.short_factor, dtype=torch.float32, device=exponents.device)
            long = torch.tensor(self.long_factor, dtype=torch.float32, device=exponents.device)
            return 1.0 / (torch.where(seq_len > cast(int, original), long, short) * base**exponents)
        if self.kind == "yarn":
            return self._yarn_frequencies(exponents, base=base, head_dim=head_dim)
        inverse_frequencies = 1.0 / (base**exponents)
        if self.kind == "dynamic":
            original = cast(int, original)
            # In float32 under any default dtype, which the integer length would otherwise take
            longest = seq_len.clamp(min=original).to(torch.float32)
            ratio = (self.factor * longest / original) - (self.factor - 1)
            scaled_base = base * ratio ** (head_dim / (head_dim - 2))
            return torch.where(seq_len > original, 1.0 / (scaled_base**exponents), inverse_frequencies)
        if self.kind == "linear":
            return inverse_frequencies / self.factor
        low_freq_factor = cast(float, self.low_freq_factor)
        high_freq_factor = cast(float, self.high_freq_factor)
        original = cast(int, original)
        low_freq_wavelength = original / low_freq_factor
        high_freq_wavelength = original / high_freq_factor
        wavelengths = 2 * math.pi / inverse_frequencies
        scaled = torch.where(wavelengths > low_freq_wavelength, inverse_frequencies / self.factor, inverse_frequencies)
        smooth = (original / wavelengths - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1 - smooth) * scaled / self.factor + smooth * scaled
        medium = ~(wavelengths < high_freq_wavelength) & ~(wavelengths > low_freq_wavelength)
        return torch.where(medium, smoothed, scaled)

    def _yarn_frequencies(self, exponents: Tensor, *, base: float, head_dim: int) -> Tensor:
        """Return YaRN's frequencies: divided below the correction range, kept above it, ramped within it."""

        original = cast(int, self.original_max_position_embeddings)

        def correction_dim(rotations: float) -> float:
            # The pair of features that turns ``rotations`` times over the original context
            return (head_dim * math.log(original / (rotations * 2 * math.pi))) / (2 * math.log(base))

        low = correction_dim(self.beta_fast or _YARN_BETA_FAST)
        high = correction_dim(self.beta_slow or _YARN_BETA_SLOW)
        if self.truncate is not False:
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, head_dim - 1)
        if low == high:
            high += 0.001  # as Transformers does, against a division by zero
        powers = base**exponents
        extrapolation = 1.0 / powers
        interpolation = 1.0 / (self.factor * powers)
        ramp = torch.arange(head_dim // 2, dtype=torch.float32, device=exponents.device)
        kept = 1 - torch.clamp((ramp - low) / (high - low), 0, 1)
        return interpolation * (1 - kept) + extrapolation * kept


# The fields of RotaryScaling besides kind and factor
_EXTRA_FIELDS = tuple(spec_field.name for spec_field in fields(RotaryScaling))[2:]


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    """YaRN's factor of the attention logits' square root for a context ``scale`` times longer."""

    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _positive_numbers(name: str, value: Any) -> tuple[float, ...]:
    """Return ``value`` as a tuple of floats if it is a non-empty list or tuple of finite numbers > 0."""

    if not isinstance(value, list | tuple) or not value:
        raise ValueError(f"{name} must be a non-empty list of finite numbers > 0, got {value!r}")
    return tuple(validate_positive_number(name, number) for number in value)


class LayerOptions(TypedDict, total=False):
    """The options of open models that encoder layers take, as the builders pass them on.

    See :class:`~neubau.node_types.transformer_blocks.EncoderLayer`; a builder that takes
    them gives every layer it builds the same options, and with ``norm`` and ``norm_eps`` its
    trailing norm too.
    """

    num_kv_heads: int | None
    head_dim: int | None
    qk_norm: bool
    rotary: bool
    rotary_base: float
    rotary_scaling: RotaryScaling | None
    rotary_dim: int | None
    attention_bias: bool
    attention_out_bias: bool | None
    norm: NormKind
    norm_eps: float
    gated_ffn: bool
    ffn_bias: bool
    sliding_window: int | None


def validate_norm(value: Any) -> NormKind:
    """Return ``value`` if it is a valid ``norm``: ``"layer"`` or ``"rms"``."""

    if not isinstance(value, str) or value not in NORM_KINDS:
        raise ValueError(f"norm must be one of {list(NORM_KINDS)}, got {value!r}")
    return cast(NormKind, value)


def validate_positive_number(name: str, value: Any) -> float:
    """Return ``value`` as a float if it is a finite number > 0; a bool is refused."""

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


def validate_optional_count(name: str, value: Any) -> int | None:
    """Return ``value`` as an int if it is None or an integer >= 1; a bool is refused."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be None or an integer >= 1, got {value!r}")
    return int(value)


class LlamaRMSNorm(torch.nn.RMSNorm):
    """``torch.nn.RMSNorm`` that rounds as Llama's ``LlamaRMSNorm`` in Hugging Face Transformers does.

    It normalises in float32 for lower-precision inputs, casts the result back to the input's
    dtype and only then multiplies by ``weight``. ``torch.nn.RMSNorm`` multiplies in float32 and
    casts once, which gives the same values in float32 but in bfloat16 and float16 differs by a
    rounding step per norm. The parameters keep their names, so state dicts are unchanged.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Return ``x`` divided by the root mean square of its last ``normalized_shape`` features, times ``weight``."""

        normalised = torch.nn.functional.rms_norm(x, self.normalized_shape, None, self.eps)
        return normalised if self.weight is None else normalised * self.weight


def make_norm(norm: NormKind, size: int, *, eps: float) -> torch.nn.Module:
    """Return ``torch.nn.LayerNorm`` or, for ``"rms"``, :class:`LlamaRMSNorm` over the last dimension of ``size``."""

    if norm == "rms":
        return LlamaRMSNorm(size, eps=eps)
    return torch.nn.LayerNorm(size, eps=eps)


def rotary_angles(
    positions: Tensor, *, head_dim: int, base: float, dtype: torch.dtype, scaling: RotaryScaling | None = None
) -> tuple[Tensor, Tensor]:
    """Return the cosine and sine of the rotary angles at ``positions``, each ``(*positions.shape, head_dim)``.

    Position ``p`` turns the pair of features ``i`` and ``i + head_dim / 2`` by the angle
    ``p * base ** (-2 i / head_dim)``, the convention ("rotate half") of Llama, Mistral and Qwen
    in Hugging Face Transformers, with the frequencies ``base ** (-2 i / head_dim)`` scaled by
    ``scaling`` if given, and the cosine and sine multiplied by its ``attention_scaling``. The
    angles are computed in float32 from the positions on every call, as Transformers computes
    them, and then cast to ``dtype``; they live in no buffer, so casting a network to another
    dtype cannot round the frequencies.
    """

    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim
    if scaling is None:
        inverse_frequencies = 1.0 / (base**exponents)
    else:
        inverse_frequencies = scaling.inverse_frequencies(exponents, base=base, positions=positions)
    angles = positions[..., None].float() * inverse_frequencies
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    attention_scaling = 1.0 if scaling is None else scaling.attention_scaling
    if attention_scaling != 1.0:
        cos, sin = cos * attention_scaling, sin * attention_scaling
    return cos.to(dtype), sin.to(dtype)


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Turn the feature pairs of ``x``, ``(..., head_dim)``, by the angles whose cosine and sine are given."""

    half = x.shape[-1] // 2
    rotated_half = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos) + (rotated_half * sin)


class GroupedQueryAttention(torch.nn.Module):
    """The weights of self-attention with grouped key and value heads, QK-norm and rotary positions.

    ``num_heads`` query heads of ``head_dim`` features each (default ``d_model // num_heads``)
    attend to ``num_kv_heads`` key and value heads (default ``num_heads``), which each serve
    ``num_heads // num_kv_heads`` consecutive query heads. One fused projection,
    ``in_proj_weight`` and ``in_proj_bias``, computes the queries, then the keys, then the
    values; ``out_proj`` maps the merged heads back to ``d_model``. ``bias=False`` leaves out
    the biases of both, as Llama does; ``out_bias``, if given, decides the output projection's
    bias apart, as in Qwen2, whose query, key and value projections alone have biases.

    With ``qk_norm=True``, ``q_norm`` and ``k_norm`` normalise each query and key head with
    :class:`LlamaRMSNorm` over its ``head_dim`` features (epsilon ``norm_eps``, learned scales), as
    Qwen3 does.
    With ``rotary=True`` the queries and keys then turn by their positions (see
    :func:`rotary_angles`, base ``rotary_base``, frequencies scaled by ``rotary_scaling`` if
    given), so attention depends on how far apart two positions are rather than on where they
    are. ``rotary_dim``, if given, turns only the first ``rotary_dim`` features of each head, as
    Phi-4-mini's ``partial_rotary_factor`` does, and leaves the others as they are.

    The attribute names follow ``torch.nn.MultiheadAttention``, so an encoder layer reads the
    projection weights, ``dropout`` (on the attention weights in training mode) and
    ``num_heads`` of either module in the same way. Calling the module attends with boolean
    masks, True blocking a key; a query whose keys are all masked gets zeros, as on NEUBAU's
    other attention paths.

    ``in_proj`` is None unless quantisation (:func:`~neubau.quantization.quantize`) has replaced
    ``in_proj_weight`` and ``in_proj_bias`` with a quantised module, which then computes the fused
    projection.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        qk_norm: bool = False,
        norm_eps: float = DEFAULT_NORM_EPS,
        rotary: bool = False,
        rotary_base: float = DEFAULT_ROTARY_BASE,
        rotary_scaling: RotaryScaling | None = None,
        out_bias: bool | None = None,
        rotary_dim: int | None = None,
    ) -> None:
        """Create the projections and, with ``qk_norm``, the norms; raise ``ValueError`` for options that do not fit."""

        super().__init__()
        self.embed_dim = int(d_model)
        self.num_heads = int(num_heads)
        self.num_kv_heads = self.num_heads if num_kv_heads is None else int(num_kv_heads)
        if head_dim is None and self.embed_dim % self.num_heads:
            raise ValueError(
                f"d_model={self.embed_dim} must be divisible by num_heads={self.num_heads} unless head_dim is given"
            )
        self.head_dim = self.embed_dim // self.num_heads if head_dim is None else int(head_dim)
        if self.num_heads % self.num_kv_heads:
            raise ValueError(f"num_kv_heads={self.num_kv_heads} must divide num_heads={self.num_heads}")
        if rotary_dim is not None and not rotary:
            raise ValueError("rotary_dim needs rotary=True")
        self.rotary_dim = self.head_dim if rotary_dim is None else int(rotary_dim)
        if rotary_dim is not None and not 2 <= self.rotary_dim <= self.head_dim:
            raise ValueError(f"rotary_dim must be from 2 to head_dim={self.head_dim}, got {self.rotary_dim}")
        if rotary and self.rotary_dim % 2:
            dimension = "head_dim" if rotary_dim is None else "rotary_dim"
            raise ValueError(f"rotary positions need an even {dimension}, got {self.rotary_dim}")
        if rotary_scaling is not None and not rotary:
            raise ValueError("rotary_scaling needs rotary=True")
        if rotary_scaling is not None:
            rotary_scaling.check_head_dim(self.rotary_dim, name="head_dim" if rotary_dim is None else "rotary_dim")
        self.dropout = float(dropout)
        self.rotary = bool(rotary)
        self.rotary_base = float(rotary_base)
        self.rotary_scaling = rotary_scaling
        query_size, key_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.in_proj_weight = torch.nn.Parameter(torch.empty(query_size + 2 * key_size, self.embed_dim))
        self.in_proj_bias = torch.nn.Parameter(torch.zeros(query_size + 2 * key_size)) if bias else None
        self.out_proj = torch.nn.Linear(query_size, self.embed_dim, bias=bias if out_bias is None else out_bias)
        self.q_norm = LlamaRMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.k_norm = LlamaRMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        # The fused projection as a module, which quantisation sets in place of the parameters
        self.in_proj: torch.nn.Module | None = None
        # The initialisation of MultiheadAttention: Xavier for the fused projection, zero biases
        torch.nn.init.xavier_uniform_(self.in_proj_weight)
        if self.out_proj.bias is not None:
            torch.nn.init.zeros_(self.out_proj.bias)

    @property
    def grouped(self) -> bool:
        """Whether there are fewer key and value heads than query heads."""

        return self.num_kv_heads != self.num_heads

    def project_qkv(self, x: Tensor, positions: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Return the queries ``(B, num_heads, T, head_dim)``, keys and values ``(B, num_kv_heads, T, head_dim)`` of ``x``.

        ``positions`` gives the positions of the ``T`` tokens for rotary positions, ``(T,)`` or
        ``(B, T)``; None counts them from 0.
        """

        batch_size, seq_len, _ = x.shape
        query_size, key_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        if self.in_proj is None:
            packed = torch.nn.functional.linear(x, self.in_proj_weight, self.in_proj_bias)
        else:
            packed = self.in_proj(x)
        query, key, value = packed.split((query_size, key_size, key_size), dim=-1)
        query = query.view(batch_size, seq_len, self.num_heads, self.head_dim)
        key = key.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None:
            query, key = self.q_norm(query), self.k_norm(key)
        query, key = query.transpose(1, 2), key.transpose(1, 2)
        value = value.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.rotary:
            if positions is None:
                positions = torch.arange(seq_len, device=x.device)
            cos, sin = rotary_angles(
                positions,
                head_dim=self.rotary_dim,
                base=self.rotary_base,
                dtype=query.dtype,
                scaling=self.rotary_scaling,
            )
            # (T, rotary_dim) broadcasts over batch and heads, (B, T, rotary_dim) over heads
            if cos.dim() == 3:
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            if self.rotary_dim == self.head_dim:
                query, key = apply_rotary(query, cos, sin), apply_rotary(key, cos, sin)
            else:
                # Only the first rotary_dim features of each head turn
                query = torch.cat(
                    (apply_rotary(query[..., : self.rotary_dim], cos, sin), query[..., self.rotary_dim :]), -1
                )
                key = torch.cat((apply_rotary(key[..., : self.rotary_dim], cos, sin), key[..., self.rotary_dim :]), -1)
        return query, key, value

    def project_output(self, attended: Tensor) -> Tensor:
        """Merge the heads of ``attended``, ``(B, num_heads, T, head_dim)``, and apply ``out_proj``."""

        batch_size, heads, seq_len, head_dim = attended.shape
        merged = attended.transpose(1, 2).reshape(batch_size, seq_len, heads * head_dim)
        return self.out_proj(merged)

    def forward(
        self,
        x: Tensor,
        *,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
        positions: Tensor | None = None,
    ) -> Tensor:
        """Attend from every position of ``x``, ``(B, T, d_model)``, to the positions the masks leave visible.

        ``key_padding_mask`` is a boolean ``(B, T)`` mask and ``attn_mask`` a boolean ``(T, T)``
        mask, True blocking a key. A query whose keys are all masked attends to every key
        instead, and its output is replaced by zeros, as ``_attend`` does for
        ``MultiheadAttention``.
        """

        query, key, value = self.project_qkv(x, positions)
        blocked: Tensor | None = None
        if attn_mask is not None:
            blocked = attn_mask.unsqueeze(0)  # (1, T, S)
        if key_padding_mask is not None:
            padding = key_padding_mask.unsqueeze(1)  # (B, 1, S)
            blocked = padding if blocked is None else blocked | padding
        visible: Tensor | None = None
        empty_rows: Tensor | None = None
        if blocked is not None:
            empty_rows = blocked.all(dim=-1)  # (B or 1, T or 1)
            visible = ~(blocked & ~empty_rows.unsqueeze(-1))
            visible = visible.unsqueeze(1)  # broadcast over heads
        attended = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=visible,
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=self.grouped,
        )
        output = self.project_output(attended)
        if empty_rows is None:
            return output
        return output * (~empty_rows).unsqueeze(-1).to(output.dtype)

    def extra_repr(self) -> str:
        """Return the sizes and options that ``repr`` shows; ``rotary_dim`` and ``rotary_scaling`` only where set."""

        return (
            f"d_model={self.embed_dim}, num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, qk_norm={self.q_norm is not None}, rotary={self.rotary}, "
            f"rotary_base={self.rotary_base}"
            + ("" if self.rotary_dim == self.head_dim else f", rotary_dim={self.rotary_dim}")
            + ("" if self.rotary_scaling is None else f", rotary_scaling={self.rotary_scaling}")
        )


class SplitProjectionAttention(torch.nn.Module):
    """Batch-first multi-head attention as ``torch.nn.MultiheadAttention`` computes it, with a module per projection.

    ``MultiheadAttention`` reads its projection weights itself, so no other module can take the
    place of a projection. This module holds them as modules, ``q_proj``, ``k_proj``, ``v_proj``
    and ``out_proj``, each a ``torch.nn.Linear`` of ``embed_dim`` features in and out unless
    quantisation (:func:`~neubau.quantization.quantize`) has replaced it, and computes what a
    ``MultiheadAttention`` with the same weights computes, up to rounding: the queries of
    ``query``, ``(B, T, embed_dim)``, attend to the keys and values of ``key`` and ``value``,
    ``(B, S, embed_dim)``; ``key_padding_mask``, ``(B, S)``, and ``attn_mask``, ``(T, S)`` or
    ``(B * num_heads, T, S)``, block a key where they are True, or add to its score if they hold
    floating-point values; and ``dropout`` applies to the attention weights in training mode. It
    returns the output and None, with no attention weights. New weights start as those of a new
    ``MultiheadAttention``; :meth:`from_multihead_attention` makes one that holds the weights of
    another.
    """

    def __init__(self, embed_dim: int, num_heads: int, *, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        if self.num_heads < 1 or self.embed_dim % self.num_heads:
            raise ValueError(f"embed_dim={self.embed_dim} must be divisible by num_heads={self.num_heads}")
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = float(dropout)
        self.q_proj = torch.nn.Linear(self.embed_dim, self.embed_dim, bias=bias)
        self.k_proj = torch.nn.Linear(self.embed_dim, self.embed_dim, bias=bias)
        self.v_proj = torch.nn.Linear(self.embed_dim, self.embed_dim, bias=bias)
        self.out_proj = torch.nn.Linear(self.embed_dim, self.embed_dim, bias=bias)
        # The initialisation of MultiheadAttention: Xavier for the fused input projection, whose
        # bound the three parts share, and zero biases
        bound = math.sqrt(6.0 / (4 * self.embed_dim))
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            if projection is not self.out_proj:
                torch.nn.init.uniform_(projection.weight, -bound, bound)
            if projection.bias is not None:
                torch.nn.init.zeros_(projection.bias)

    @classmethod
    def from_multihead_attention(cls, attention: torch.nn.MultiheadAttention) -> SplitProjectionAttention:
        """Return a module that holds the weights of ``attention`` and computes what it computes.

        The query, key and value projections hold views of the fused weight and bias of
        ``attention``, and ``out_proj`` is its output projection itself. Only batch-first
        attention with one fused input projection and no added key or value has such a module.
        """

        problem = _multihead_attention_problem(attention)
        if problem is not None:
            raise ValueError(f"SplitProjectionAttention cannot hold this attention: {problem}")
        weight, bias = attention.in_proj_weight, attention.in_proj_bias
        with torch.device("meta"):
            split = cls(attention.embed_dim, attention.num_heads, dropout=attention.dropout, bias=bias is not None)
        projections = (split.q_proj, split.k_proj, split.v_proj)
        for projection, part in zip(projections, weight.detach().chunk(3), strict=True):
            projection.weight = torch.nn.Parameter(part, requires_grad=weight.requires_grad)
        if bias is not None:
            for projection, part in zip(projections, bias.detach().chunk(3), strict=True):
                projection.bias = torch.nn.Parameter(part, requires_grad=bias.requires_grad)
        split.out_proj = attention.out_proj
        return split.train(attention.training)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, None]:
        """Return the attended values of ``query``, ``(B, T, embed_dim)``, and None, as ``MultiheadAttention`` does.

        ``need_weights`` must be False: the module computes no attention weights.
        """

        if need_weights:
            raise ValueError("SplitProjectionAttention returns no attention weights; call it with need_weights=False")
        batch_size, query_len, _ = query.shape
        key_len = key.shape[1]
        queries = self.q_proj(query).view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.k_proj(key).view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.v_proj(value).view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)

        # One additive mask for the scores, (B or 1, num_heads or 1, T or 1, S), as MultiheadAttention merges them
        scores_mask: Tensor | None = None
        if attn_mask is not None:
            shape = (
                (1, 1, query_len, key_len) if attn_mask.dim() == 2 else (batch_size, self.num_heads, query_len, key_len)
            )
            scores_mask = _additive_mask(attn_mask, queries.dtype).view(shape)
        if key_padding_mask is not None:
            padding = _additive_mask(key_padding_mask, queries.dtype).view(batch_size, 1, 1, key_len)
            scores_mask = padding if scores_mask is None else scores_mask + padding

        attended = torch.nn.functional.scaled_dot_product_attention(
            queries, keys, values, attn_mask=scores_mask, dropout_p=self.dropout if self.training else 0.0
        )
        merged = attended.transpose(1, 2).reshape(batch_size, query_len, self.embed_dim)
        return self.out_proj(merged), None

    def extra_repr(self) -> str:
        """Return the sizes and the dropout that ``repr`` shows."""

        return f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, dropout={self.dropout}"


def _multihead_attention_problem(attention: torch.nn.MultiheadAttention) -> str | None:
    """Return why ``attention`` has no :class:`SplitProjectionAttention`, or None if it has one."""

    if not attention._qkv_same_embed_dim or attention.bias_k is not None or attention.add_zero_attn:
        return "only attention with one fused input projection and no added key or value can be split"
    if not attention.batch_first:
        return "only batch-first attention can be split"
    return None


def _additive_mask(mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Return ``mask`` as values to add to attention scores: -inf where a boolean mask is True."""

    if mask.dtype == torch.bool:
        return torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(mask, float("-inf"))
    return mask.to(dtype)


class GatedFeedForward(torch.nn.Module):
    """A feed-forward layer whose activation gates a second projection: ``down(act(gate(x)) * up(x))``.

    With ``activation="silu"`` this is SwiGLU, the feed-forward layer of Llama, Mistral and Qwen,
    with ``"gelu"`` GeGLU. ``gate_up_proj`` computes the gate, then the up projection, in one
    matrix multiplication; ``down_proj`` maps the product back to ``d_model``. Dropout with
    ``dropout_p`` acts on the product, where the dense feed-forward layer drops its hidden
    activation. ``bias=False`` leaves out the biases, as Llama does.
    """

    def __init__(
        self, d_model: int, d_ff: int, *, activation: ActivationName, dropout_p: float = 0.0, bias: bool = True
    ) -> None:
        """Create the fused gate and up projection, ``(2 * d_ff, d_model)``, and the down projection."""

        super().__init__()
        self.d_ff = int(d_ff)
        self.gate_up_proj = torch.nn.Linear(int(d_model), 2 * self.d_ff, bias=bias)
        self.activation = get_activation_module(activation)
        self.dropout = torch.nn.Dropout(dropout_p)
        self.down_proj = torch.nn.Linear(self.d_ff, int(d_model), bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return ``down(dropout(act(gate(x)) * up(x)))`` for ``x`` of ``d_model`` features in its last dimension."""

        gate, up = self.gate_up_proj(x).split(self.d_ff, dim=-1)
        return self.down_proj(self.dropout(self.activation(gate) * up))


__all__ = [
    "DEFAULT_NORM_EPS",
    "DEFAULT_ROTARY_BASE",
    "GatedFeedForward",
    "GroupedQueryAttention",
    "LayerOptions",
    "LlamaRMSNorm",
    "NORM_KINDS",
    "NormKind",
    "ROTARY_SCALING_KINDS",
    "RotaryScaling",
    "RotaryScalingKind",
    "SplitProjectionAttention",
    "apply_rotary",
    "make_norm",
    "rotary_angles",
    "validate_norm",
]
