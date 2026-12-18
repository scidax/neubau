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
RotaryScalingKind = Literal["linear", "llama3"]
ROTARY_SCALING_KINDS: tuple[RotaryScalingKind, ...] = get_args(RotaryScalingKind)
# The fields that only "llama3" scaling takes
_LLAMA3_FIELDS = ("low_freq_factor", "high_freq_factor", "original_max_position_embeddings")


@dataclass(frozen=True, slots=True)
class RotaryScaling:
    """How a layer stretches its rotary positions over contexts longer than its model first trained on.

    Both kinds lower the rotary frequencies, so that positions further apart turn by angles the
    model has learned; they compute what Hugging Face Transformers computes for the ``rope_type``
    of the same name:

    - ``"linear"`` divides every frequency by ``factor`` (position interpolation).
    - ``"llama3"``, the scaling of Llama 3.1 and later, divides by ``factor`` only the low
      frequencies, whose wavelength, ``2 pi / frequency``, is above
      ``original_max_position_embeddings / low_freq_factor``. It keeps the high frequencies,
      whose wavelength is below ``original_max_position_embeddings / high_freq_factor``, and
      moves those in between smoothly from one to the other.

    ``low_freq_factor``, ``high_freq_factor`` and ``original_max_position_embeddings`` belong to
    ``"llama3"``, which needs all three; ``"linear"`` takes none of them. Raises ``ValueError``
    for other kinds and invalid values.
    """

    kind: RotaryScalingKind
    factor: float
    low_freq_factor: float | None = None
    high_freq_factor: float | None = None
    original_max_position_embeddings: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in ROTARY_SCALING_KINDS:
            raise ValueError(f"rotary_scaling kind must be one of {list(ROTARY_SCALING_KINDS)}, got {self.kind!r}")
        object.__setattr__(self, "factor", validate_positive_number("rotary_scaling factor", self.factor))
        given = [name for name in _LLAMA3_FIELDS if getattr(self, name) is not None]
        if self.kind == "linear":
            if given:
                raise ValueError(f"linear rotary_scaling takes no {', '.join(given)}")
            return
        if len(given) != len(_LLAMA3_FIELDS):
            missing = [name for name in _LLAMA3_FIELDS if name not in given]
            raise ValueError(f"llama3 rotary_scaling needs {', '.join(missing)}")
        low = validate_positive_number("rotary_scaling low_freq_factor", self.low_freq_factor)
        high = validate_positive_number("rotary_scaling high_freq_factor", self.high_freq_factor)
        if high <= low:
            raise ValueError(
                f"rotary_scaling high_freq_factor must be greater than low_freq_factor, got {high} and {low}"
            )
        original = validate_optional_count(
            "rotary_scaling original_max_position_embeddings", self.original_max_position_embeddings
        )
        object.__setattr__(self, "low_freq_factor", low)
        object.__setattr__(self, "high_freq_factor", high)
        object.__setattr__(self, "original_max_position_embeddings", original)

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
        """Return the fields that are set, as a layer saves them."""

        config = {"kind": self.kind, "factor": self.factor}
        config.update({name: getattr(self, name) for name in _LLAMA3_FIELDS if getattr(self, name) is not None})
        return config

    def scale(self, inverse_frequencies: Tensor) -> Tensor:
        """Return the scaled rotary frequencies, in the operations and order of Transformers."""

        if self.kind == "linear":
            return inverse_frequencies / self.factor
        low_freq_factor = cast(float, self.low_freq_factor)
        high_freq_factor = cast(float, self.high_freq_factor)
        original = cast(int, self.original_max_position_embeddings)
        low_freq_wavelength = original / low_freq_factor
        high_freq_wavelength = original / high_freq_factor
        wavelengths = 2 * math.pi / inverse_frequencies
        scaled = torch.where(wavelengths > low_freq_wavelength, inverse_frequencies / self.factor, inverse_frequencies)
        smooth = (original / wavelengths - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1 - smooth) * scaled / self.factor + smooth * scaled
        medium = ~(wavelengths < high_freq_wavelength) & ~(wavelengths > low_freq_wavelength)
        return torch.where(medium, smoothed, scaled)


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


def make_norm(norm: NormKind, size: int, *, eps: float) -> torch.nn.Module:
    """Return ``torch.nn.LayerNorm`` or ``torch.nn.RMSNorm`` over the last dimension of ``size``.

    ``torch.nn.RMSNorm`` computes in float32 for lower-precision inputs, casts back and then
    multiplies by its weight, as Llama's ``LlamaRMSNorm`` does.
    """

    if norm == "rms":
        return torch.nn.RMSNorm(size, eps=eps)
    return torch.nn.LayerNorm(size, eps=eps)


def rotary_angles(
    positions: Tensor, *, head_dim: int, base: float, dtype: torch.dtype, scaling: RotaryScaling | None = None
) -> tuple[Tensor, Tensor]:
    """Return the cosine and sine of the rotary angles at ``positions``, each ``(*positions.shape, head_dim)``.

    Position ``p`` turns the pair of features ``i`` and ``i + head_dim / 2`` by the angle
    ``p * base ** (-2 i / head_dim)``, the convention ("rotate half") of Llama, Mistral and Qwen
    in Hugging Face Transformers, with the frequencies ``base ** (-2 i / head_dim)`` scaled by
    ``scaling`` if given. The angles are computed in float32 from the positions on every call,
    as Transformers computes them, and then cast to ``dtype``; they live in no buffer, so casting
    a network to another dtype cannot round the frequencies.
    """

    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim
    inverse_frequencies = 1.0 / (base**exponents)
    if scaling is not None:
        inverse_frequencies = scaling.scale(inverse_frequencies)
    angles = positions[..., None].float() * inverse_frequencies
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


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
    RMSNorm over its ``head_dim`` features (epsilon ``norm_eps``, learned scales), as Qwen3 does.
    With ``rotary=True`` the queries and keys then turn by their positions (see
    :func:`rotary_angles`, base ``rotary_base``, frequencies scaled by ``rotary_scaling`` if
    given), so attention depends on how far apart two positions are rather than on where they
    are.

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
    ) -> None:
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
        if rotary and self.head_dim % 2:
            raise ValueError(f"rotary positions need an even head_dim, got {self.head_dim}")
        if rotary_scaling is not None and not rotary:
            raise ValueError("rotary_scaling needs rotary=True")
        self.dropout = float(dropout)
        self.rotary = bool(rotary)
        self.rotary_base = float(rotary_base)
        self.rotary_scaling = rotary_scaling
        query_size, key_size = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
        self.in_proj_weight = torch.nn.Parameter(torch.empty(query_size + 2 * key_size, self.embed_dim))
        self.in_proj_bias = torch.nn.Parameter(torch.zeros(query_size + 2 * key_size)) if bias else None
        self.out_proj = torch.nn.Linear(query_size, self.embed_dim, bias=bias if out_bias is None else out_bias)
        self.q_norm = torch.nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.k_norm = torch.nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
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
                positions, head_dim=self.head_dim, base=self.rotary_base, dtype=query.dtype, scaling=self.rotary_scaling
            )
            # (T, head_dim) broadcasts over batch and heads, (B, T, head_dim) over heads
            if cos.dim() == 3:
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            query, key = apply_rotary(query, cos, sin), apply_rotary(key, cos, sin)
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
        return (
            f"d_model={self.embed_dim}, num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, qk_norm={self.q_norm is not None}, rotary={self.rotary}, "
            f"rotary_base={self.rotary_base}"
            + ("" if self.rotary_scaling is None else f", rotary_scaling={self.rotary_scaling}")
        )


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
        super().__init__()
        self.d_ff = int(d_ff)
        self.gate_up_proj = torch.nn.Linear(int(d_model), 2 * self.d_ff, bias=bias)
        self.activation = get_activation_module(activation)
        self.dropout = torch.nn.Dropout(dropout_p)
        self.down_proj = torch.nn.Linear(self.d_ff, int(d_model), bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(x).split(self.d_ff, dim=-1)
        return self.down_proj(self.dropout(self.activation(gate) * up))


__all__ = [
    "DEFAULT_NORM_EPS",
    "DEFAULT_ROTARY_BASE",
    "GatedFeedForward",
    "GroupedQueryAttention",
    "LayerOptions",
    "NORM_KINDS",
    "NormKind",
    "ROTARY_SCALING_KINDS",
    "RotaryScaling",
    "RotaryScalingKind",
    "apply_rotary",
    "make_norm",
    "rotary_angles",
    "validate_norm",
]
