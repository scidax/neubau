"""Weight-only quantisation of trained networks for inference: linear weights in 8 or 4 bits.

Generating text is limited by memory bandwidth, since every step reads every weight.
:func:`quantize` stores the linear weights of a network's layers as 8-bit or 4-bit integers with
floating-point scales, in :class:`QuantizedLinear` modules that dequantise them inside the matrix
multiplication, so that a step reads two to four times fewer bytes of them. Activations,
embeddings, norms and biases keep their dtype.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from numbers import Integral
from typing import Any, ClassVar, Literal, cast

import torch
import torch._inductor.config as inductor_config
from torch import Tensor

from neubau.distributed import _is_sharded
from neubau.lora import _refuse_adapted
from neubau.network import Network
from neubau.node_types.attention import CrossAttentionNode, MultiHeadAttentionNode, SelfAttentionNode
from neubau.node_types.base_node import Node
from neubau.node_types.composite import CompositeNode
from neubau.node_types.embeddings import TiedTokenProjectionNode
from neubau.node_types.layer_modules import (
    GroupedQueryAttention,
    SplitProjectionAttention,
    _multihead_attention_problem,
)
from neubau.node_types.moe import SoftmaxGatingNode
from neubau.node_types.transformer_blocks import DecoderLayer, EncoderLayer
from neubau.node_types.transformer_heads import AdapterWithTiedHead, MultiTokenPredictionHeadNode
from neubau.utils import _is_traced, deepcopy_network, keeping_training_modes, validate_flag, walk_child_nodes

QuantizationBits = Literal[8, 4]
QUANTIZATION_BITS: tuple[QuantizationBits, ...] = (8, 4)
# The input features that share a scale and a zero point of a 4-bit weight unless quantize is given a size
DEFAULT_GROUP_SIZE = 128
# The group sizes that PyTorch's int4 matrix multiplication on CUDA devices takes
_INT4_KERNEL_GROUP_SIZES = (32, 64, 128, 256)
# The module paths of an encoder layer's attention projections in the layer's model
# The fractions of each scale's range that fit_scales tries, from the whole range down
FIT_CLIP_RATIOS = tuple(round(1.0 - 0.05 * step, 2) for step in range(11))
# The input rows of each layer that fit_scales keeps from the calibration inputs
_FIT_ROWS = 512
# The products fit_clip computes at a time, about 256 MB of float32
_FIT_CHUNK = 2**26
_ATTENTION_PATHS = ("self_attn.in_proj", "self_attn.out_proj")
# The projections of a SplitProjectionAttention, which quantisation gives a decoder layer's
# attention and an attention node's model
_SPLIT_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
_ATTENTION_NODE_TYPES = (MultiHeadAttentionNode, SelfAttentionNode, CrossAttentionNode)
# The containers of a torch.nn.Module that quantising it changes in place
_MODULE_CONTAINERS = ("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set")


def _validate_bits(value: Any) -> QuantizationBits:
    """Return ``value`` if it is 8 or 4; a bool is refused."""

    if isinstance(value, bool) or value not in QUANTIZATION_BITS:
        raise ValueError(f"bits must be one of {list(QUANTIZATION_BITS)}, got {value!r}")
    return cast(QuantizationBits, int(value))


def _validate_group_size(bits: QuantizationBits, value: Any) -> int | None:
    """Return the group size of a ``bits``-bit weight: None for 8 bits, an integer >= 1 for 4 bits."""

    if bits == 8:
        if value is not None:
            raise ValueError(f"group_size applies to bits=4 only; 8-bit weights have one scale per row, got {value!r}")
        return None
    if value is None:
        return DEFAULT_GROUP_SIZE
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"group_size must be None or an integer >= 1, got {value!r}")
    return int(value)


def _validate_outliers(value: Any, name: str = "outlier_features") -> int:
    """Return ``value`` if it is an integer >= 0; a bool is refused."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return int(value)


def _size_problem(in_features: int, bits: QuantizationBits, group_size: int | None) -> str | None:
    """Return why a weight of ``in_features`` input features cannot be quantised so, or None if it can."""

    if bits == 4 and group_size is not None and in_features % group_size:
        return f"in_features={in_features} is not a multiple of group_size={group_size}"
    if bits == 4 and in_features % 2:
        return f"in_features={in_features} is odd, and 4-bit weights hold two input features per byte"
    return None


def _validate_outlier_indices(outlier_indices: Tensor, in_features: int, device: torch.device) -> Tensor:
    """Return ``outlier_indices`` as a flat ``torch.long`` tensor on ``device``.

    Raises ``ValueError`` unless they name between 1 and ``in_features - 1`` distinct input
    features of ``in_features``.
    """

    indices = outlier_indices.detach().to(device=device, dtype=torch.long).flatten()
    count = int(indices.numel())
    if (
        count == 0
        or count >= in_features
        or int(indices.min()) < 0
        or int(indices.max()) >= in_features
        or int(indices.unique().numel()) != count
    ):
        raise ValueError(
            f"outlier_indices must name between 1 and {in_features - 1} distinct input features "
            f"of {in_features}, got {indices.tolist()}"
        )
    return indices


class QuantizedLinear(torch.nn.Module):
    """A linear layer whose weight is stored in 8 or 4 bits and dequantised in the forward pass.

    With ``bits=8`` ``weight`` holds ``torch.int8`` values, ``(out_features, in_features)``, and
    ``scales`` one scale per output feature, ``(out_features,)``: the weight is
    ``weight * scales[:, None]``, symmetric, with the largest magnitude of each row at 127. For one
    row at a time, such as a step of one sequence, the forward pass computes
    ``linear(x, weight.to(x.dtype)) * scales``, as gpt-fast's ``WeightOnlyInt8Linear`` does, which
    ``torch.compile`` with Inductor's coordinate-descent tuning
    (``torch._inductor.config.coordinate_descent_tuning = True``, as gpt-fast sets) fuses into one
    kernel that reads the 8-bit weight. Compiled without the tuning, and for more than one row,
    Inductor turns that form into PyTorch's int8 matrix multiplication, which is several times
    slower than a floating-point one; there the scales multiply the weight first, and the product
    goes to an ordinary matrix multiplication. The scales also multiply the weight first in
    float16 and under autocast, since sums of products with integer weights up to 127 can exceed
    float16's range. The two forms round differently, so in bfloat16 a row's output can differ
    slightly between a batch of one and a larger batch, and with and without the tuning.

    With ``bits=4`` each run of ``group_size`` input features of an output feature has a scale and
    a zero point, ``scales`` and ``zeros``, ``(out_features, in_features // group_size)``, and its
    values ``q`` from 0 to 15 give the weight ``(q - 8) * scale + zero``: asymmetric, with the
    smallest and largest value of the group at 0 and 15. (A group far from zero, whose zero point
    its dtype rounds by more than half a scale, as bfloat16 can, gets a larger scale instead, so
    that the 16 values still reach both ends.) ``weight`` holds two values per byte,
    ``torch.uint8``, ``(out_features, in_features // 2)``, that of the even input feature in the
    high four bits. This is the layout of PyTorch's int4 matrix multiplication
    (``torch.ops.aten._weight_int4pack_mm``, tinygemm). The forward pass dequantises the weight
    and multiplies with it; on a CUDA device in bfloat16 it calls that kernel instead, where the
    kernel takes the layer's sizes (a group size of 32, 64, 128 or 256 and ``in_features`` a
    multiple of 32). The kernel needs the weight in a layout of its own, which the module packs
    whenever it moves or loads a state (``int4_packed``, never saved); setting
    ``QuantizedLinear.int4_kernel = False`` before a move leaves both out.

    ``bias`` is a floating-point parameter, as in ``torch.nn.Linear``. The scales and zero points
    have the dtype of the weight they were made from and change dtype with the module, while the
    integer weights keep theirs. The module computes in the input's dtype and has no weight to
    train: it is for inference.

    With ``outliers`` set, the weights of that many input features stay as they were:
    ``outlier_indices`` names the features, ``(outliers,)``, and ``outlier_weight``,
    ``(out_features, outliers)`` in the dtype of the scales, holds what the original weights of
    their columns differ from the dequantised ones by, so the layer multiplies with the original
    columns. The quantised weight has zeros in their place, which leave the other features'
    scales alone, except in a 4-bit group whose other weights all share a sign, whose range they
    stretch to zero. A few input features of models such as GPT-2 reach values a hundred times the
    others', which magnify the rounding of their columns; :func:`quantize` finds them with
    ``outlier_features`` from calibration inputs.

    A clipped range, ``clip`` in :meth:`from_weight`, gives a scale a fraction of the range of its
    weights: the weights beyond it take the largest integer, and the others round more finely.
    :func:`quantize` fits the fractions to calibration inputs with ``fit_scales``.
    """

    # Whether 4-bit layers on CUDA devices multiply in bfloat16 with PyTorch's int4 kernel
    int4_kernel: ClassVar[bool] = True

    in_features: int
    out_features: int
    bits: QuantizationBits
    group_size: int | None
    weight: Tensor
    scales: Tensor
    zeros: Tensor | None
    bias: torch.nn.Parameter | None
    int4_packed: Tensor | None
    int4_scales_and_zeros: Tensor | None
    outlier_indices: Tensor | None
    outlier_weight: Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: QuantizationBits = 8,
        group_size: int | None = None,
        bias: bool = True,
        outliers: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Create a layer with uninitialised weights; :meth:`from_weight` quantises a weight."""

        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        bias_parameter = torch.nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype))
        self.register_parameter("bias", bias_parameter if bias else None)
        self._set_storage(bits, group_size, outliers=outliers, device=device, dtype=dtype)

    @classmethod
    def from_weight(
        cls,
        weight: Tensor,
        bias: torch.nn.Parameter | None = None,
        *,
        bits: QuantizationBits = 8,
        group_size: int | None = None,
        outlier_indices: Tensor | None = None,
        clip: Tensor | None = None,
    ) -> QuantizedLinear:
        """Return a layer with ``weight``, ``(out_features, in_features)``, quantised, and ``bias`` itself.

        The columns of the input features ``outlier_indices`` names stay as they are. ``clip``
        gives each scale a fraction, above 0 and at most 1, of its weights' range: of the largest
        magnitude of a row for 8 bits, ``(out_features,)``, and for 4 bits of the largest
        magnitude of a group, ``(out_features, in_features // group_size)``, whose weights are
        clamped to plus and minus that before their smallest and largest set the scale and zero
        point, as AWQ (Lin et al., 2023) clips them. Weights beyond the clipped range take the
        largest integer. None, the default, keeps every range whole.
        """

        out_features, in_features = (int(size) for size in weight.shape)
        layer = cls(
            in_features,
            out_features,
            bits=bits,
            group_size=group_size,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        layer.register_parameter("bias", bias)
        layer._quantize_from(weight, outlier_indices, clip=clip)
        return layer

    @property
    def outliers(self) -> int:
        """The number of input features whose weights stay unquantised (see the class docstring)."""

        return 0 if self.outlier_indices is None else int(self.outlier_indices.numel())

    def _set_storage(
        self,
        bits: QuantizationBits,
        group_size: int | None,
        *,
        outliers: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register empty buffers for a ``bits``-bit weight, with scales in ``dtype``, and ``outliers`` unquantised features."""

        bits = _validate_bits(bits)
        group_size = _validate_group_size(bits, group_size)
        outliers = _validate_outliers(outliers, "outliers")
        problem = _size_problem(self.in_features, bits, group_size)
        if problem is None and outliers >= self.in_features:
            problem = f"{outliers} outlier features leave none of its {self.in_features} to quantise"
        if problem is not None:
            raise ValueError(f"QuantizedLinear cannot hold a {bits}-bit weight: {problem}")
        self.bits = bits
        self.group_size = group_size
        scale_dtype = torch.get_default_dtype() if dtype is None else dtype
        if group_size is None:
            self.register_buffer(
                "weight", torch.empty(self.out_features, self.in_features, dtype=torch.int8, device=device)
            )
            self.register_buffer("scales", torch.empty(self.out_features, dtype=scale_dtype, device=device))
            self.register_buffer("zeros", None)
        else:
            groups = self.in_features // group_size
            packed_shape = (self.out_features, self.in_features // 2)
            self.register_buffer("weight", torch.empty(packed_shape, dtype=torch.uint8, device=device))
            self.register_buffer("scales", torch.empty(self.out_features, groups, dtype=scale_dtype, device=device))
            self.register_buffer("zeros", torch.empty(self.out_features, groups, dtype=scale_dtype, device=device))
        self.register_buffer("int4_packed", None, persistent=False)
        self.register_buffer("int4_scales_and_zeros", None, persistent=False)
        if outliers:
            self.register_buffer("outlier_indices", torch.empty(outliers, dtype=torch.long, device=device))
            self.register_buffer(
                "outlier_weight", torch.empty(self.out_features, outliers, dtype=scale_dtype, device=device)
            )
        else:
            self.register_buffer("outlier_indices", None)
            self.register_buffer("outlier_weight", None)

    @torch.no_grad()
    def _quantize_from(
        self, weight: Tensor, outlier_indices: Tensor | None = None, *, clip: Tensor | None = None
    ) -> None:
        """Set the buffers to ``weight``, ``(out_features, in_features)``, quantised, with scales in its dtype.

        Each scale and zero point is rounded to its dtype before the values are rounded to
        integers, so dequantising gives the nearest value the stored scale allows. The columns of
        the input features ``outlier_indices`` names, if given, stay as they are (see the class
        docstring), and ``clip`` clips the ranges (see :meth:`from_weight`); ``weight`` itself is
        never changed.
        """

        # Validate inputs
        if tuple(weight.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"QuantizedLinear expected a weight of shape {(self.out_features, self.in_features)}, "
                f"got {tuple(weight.shape)}"
            )
        if outlier_indices is not None:
            outlier_indices = _validate_outlier_indices(outlier_indices, self.in_features, weight.device)
        if clip is not None:
            clip_shape = self.scales.shape
            if tuple(clip.shape) != tuple(clip_shape) or not bool(((clip > 0) & (clip <= 1)).all()):
                raise ValueError(
                    f"clip must hold one fraction above 0 and at most 1 per scale, of shape {tuple(clip_shape)}, "
                    f"got shape {tuple(clip.shape)}"
                )
        values, scale_dtype = _weight_values(weight, outlier_indices)
        compute_dtype = values.dtype
        self.outlier_indices = None
        self.outlier_weight = None

        # Core computation
        integers, scales, zeros = _round_weight(values, self.group_size, scale_dtype, clip)
        if self.group_size is None:
            self.weight = integers.to(torch.int8)
            self.scales = scales
        else:
            packed = integers.to(torch.uint8)
            self.weight = (packed[:, 0::2] << 4) | packed[:, 1::2]
            self.scales = scales
            self.zeros = zeros
        if outlier_indices is not None:
            # What the original columns differ from the dequantised ones by
            original = weight.detach().to(compute_dtype)[:, outlier_indices]
            self.outlier_weight = (original - self.dequantized_weight(compute_dtype)[:, outlier_indices]).to(
                scale_dtype
            )
            self.outlier_indices = outlier_indices
        self._prepare_int4_kernel()

    def dequantized_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        """Return the weight the layer multiplies with, ``(out_features, in_features)``, in ``dtype``.

        The default dtype is that of the scales.
        """

        dtype = self.scales.dtype if dtype is None else dtype
        scales = self.scales.to(dtype)
        if self.group_size is None:
            return self._with_outliers(self.weight.to(dtype) * scales[:, None])
        # The high four bits hold the even input features, the low four the odd ones
        values = torch.stack((self.weight >> 4, self.weight & 15), dim=-1)
        groups = values.reshape(self.out_features, -1, self.group_size).to(dtype)
        weight = (groups - 8) * scales[..., None] + cast(Tensor, self.zeros).to(dtype)[..., None]
        return self._with_outliers(weight.reshape(self.out_features, self.in_features))

    def _with_outliers(self, weight: Tensor) -> Tensor:
        """Return the dequantised ``weight`` with the original columns of the outlier features, if any."""

        if self.outlier_indices is None or self.outlier_weight is None:
            return weight
        return weight.index_add(1, self.outlier_indices, self.outlier_weight.to(weight.dtype))

    def _add_outliers(self, x: Tensor, output: Tensor) -> Tensor:
        """Return ``output`` of a product with the quantised weight alone, plus what the outlier columns add."""

        if self.outlier_indices is None or self.outlier_weight is None:
            return output
        outliers = x.index_select(-1, self.outlier_indices)
        return output + torch.nn.functional.linear(outliers, self.outlier_weight.to(x.dtype))

    def forward(self, x: Tensor) -> Tensor:
        """Return ``x @ weight.T + bias`` for ``x`` of shape ``(..., in_features)``, with the dequantised weight."""

        if self.group_size is None:
            weight = self.weight.to(x.dtype)
            if not self._scales_output(x):
                scaled = self._with_outliers(weight * self.scales.to(x.dtype)[:, None])
                return torch.nn.functional.linear(x, scaled, self.bias)
            output = self._add_outliers(x, torch.nn.functional.linear(x, weight) * self.scales.to(x.dtype))
            return output if self.bias is None else output + self.bias
        if self.int4_packed is not None and x.dtype == torch.bfloat16 and x.device.type == "cuda":
            return self._add_outliers(x, self._int4_kernel_forward(x))
        return torch.nn.functional.linear(x, self.dequantized_weight(x.dtype), self.bias)

    def _scales_output(self, x: Tensor) -> bool:
        """Return whether an 8-bit layer scales the output of the 8-bit product rather than the weight.

        Only for one row, in float32 or bfloat16 without autocast, and uncompiled or compiled with
        Inductor's coordinate-descent tuning, which fuses the cast, the product and the scaling
        into one kernel; compiled without it, that form becomes PyTorch's slow int8 kernel.
        """

        if x.dtype == torch.float16 or torch.is_autocast_enabled(x.device.type):
            return False
        if x.numel() // self.in_features != 1:
            return False
        return not _is_traced() or bool(inductor_config.coordinate_descent_tuning)

    def _int4_kernel_forward(self, x: Tensor) -> Tensor:
        """Multiply with PyTorch's int4 kernel, on the weight that :meth:`_prepare_int4_kernel` packed."""

        rows = x.reshape(-1, self.in_features).contiguous()
        output = torch.ops.aten._weight_int4pack_mm(rows, self.int4_packed, self.group_size, self.int4_scales_and_zeros)
        output = output[:, : self.out_features].reshape(*x.shape[:-1], self.out_features)
        return output if self.bias is None else output + self.bias

    def _prepare_int4_kernel(self) -> None:
        """Pack the 4-bit weight for PyTorch's int4 kernel if the layer runs with it; drop the packing otherwise.

        The kernel takes a bfloat16 input on a CUDA device of compute capability 8.0 or newer, so
        the scales must be bfloat16 and the weight on such a device. It works on blocks of output
        features, so the packed weight gains rows of zero weights up to a multiple of 16, and the
        output loses them again.
        """

        self.int4_packed = None
        self.int4_scales_and_zeros = None
        inner_k_tiles = next((tiles for tiles in (8, 4, 2) if self.in_features % (16 * tiles) == 0), None)
        if (
            not type(self).int4_kernel
            or self.zeros is None
            or self.weight.device.type != "cuda"
            or self.scales.dtype != torch.bfloat16
            or self.group_size not in _INT4_KERNEL_GROUP_SIZES
            or inner_k_tiles is None
            or not hasattr(torch.ops.aten, "_convert_weight_to_int4pack")
            or torch.version.hip is not None
            or torch.cuda.get_device_capability(self.weight.device) < (8, 0)
        ):
            return
        packed, scales_and_zeros = self._int4_kernel_operands()
        self.int4_packed = torch.ops.aten._convert_weight_to_int4pack(packed, inner_k_tiles)
        self.int4_scales_and_zeros = scales_and_zeros

    def _int4_kernel_operands(self) -> tuple[Tensor, Tensor]:
        """Return the 4-bit weight and its scales and zero points as the int4 kernel takes them.

        The weight gains rows of zero weights up to a multiple of 16 output features; the scales
        and zero points come in one tensor, ``(groups, output features, 2)``.
        """

        packed, scales, zeros = self.weight, self.scales, cast(Tensor, self.zeros)
        padding = -self.out_features % 16
        if padding:
            # 0x88 holds two values of 8, which with a scale of 1 and a zero point of 0 are zero weights
            packed = torch.nn.functional.pad(packed, (0, 0, 0, padding), value=0x88)
            scales = torch.nn.functional.pad(scales, (0, 0, 0, padding), value=1.0)
            zeros = torch.nn.functional.pad(zeros, (0, 0, 0, padding))
        return packed.contiguous(), torch.stack((scales, zeros), dim=-1).transpose(0, 1).contiguous()

    def _apply(self, fn: Any, recurse: bool = True) -> QuantizedLinear:
        """Apply ``fn`` to the buffers and the bias, as ``to``, ``cuda`` and the like do, then pack anew."""

        # Dropped first, so that a move does not convert a packing made for another device
        self.int4_packed = None
        self.int4_scales_and_zeros = None
        super()._apply(fn, recurse)
        self._prepare_int4_kernel()
        return self

    def _load_from_state_dict(self, state_dict: Any, prefix: str, *args: Any, **kwargs: Any) -> None:
        """Load the buffers and the bias, then pack the loaded weight for the int4 kernel where it applies."""

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._prepare_int4_kernel()

    def extra_repr(self) -> str:
        """Return the sizes, whether there is a bias, and the scheme, which the module's ``repr`` shows."""

        group = "" if self.group_size is None else f", group_size={self.group_size}"
        outliers = f", outliers={self.outliers}" if self.outliers else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
            f"bits={self.bits}{group}{outliers}"
        )


def _weight_values(weight: Tensor, outlier_indices: Tensor | None) -> tuple[Tensor, torch.dtype]:
    """Return a copy of ``weight`` to quantise, in float32 at least, with the outlier columns zero, and the scales' dtype."""

    scale_dtype = weight.dtype if weight.is_floating_point() else torch.get_default_dtype()
    compute_dtype = torch.promote_types(scale_dtype, torch.float32)
    # A copy, since the outlier columns become zeros and the dtype may be the weight's
    values = weight.detach().to(compute_dtype, copy=True)
    if outlier_indices is not None:
        values[:, outlier_indices] = 0
    return values, scale_dtype


def _round_weight(
    values: Tensor, group_size: int | None, scale_dtype: torch.dtype, clip: Tensor | None
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return the integers, scales and zero points (None for 8 bits) of ``values``, ``(out, in)``, rounded to nearest.

    8 bits without ``group_size``, 4 bits with it; ``clip`` clips the ranges (see
    :meth:`QuantizedLinear.from_weight`). The integers are in the dtype of ``values``. A 4-bit
    group's zero point is rounded to ``scale_dtype`` before its integers; where that leaves an end
    of the group more than half a scale beyond the 16 values, as a bfloat16 zero point of a group
    far from zero can, the group's scale grows until the values reach both ends.
    """

    compute_dtype = values.dtype
    # The smallest scale. Float16 scales may be subnormal, from 128 of its smallest steps up:
    # rounding moves them by at most 1/256, so a row's largest weights still round to within half
    # a scale, and they are normal numbers in float32. Other dtypes keep their smallest normal
    # number, below which a scale would be subnormal in the computation too.
    info = torch.finfo(scale_dtype)
    smallest = max(128 * info.tiny * info.eps, torch.finfo(compute_dtype).tiny)
    if group_size is None:
        largest = values.abs().amax(dim=1)
        if clip is not None:
            largest = largest * clip.to(compute_dtype)
        scales = (largest / 127).to(scale_dtype).clamp(min=smallest)
        integers = torch.round(values / scales.to(compute_dtype)[:, None]).clamp(-127, 127)
        return integers, scales, None
    groups = values.reshape(int(values.shape[0]), -1, group_size)
    if clip is not None:
        bound = groups.abs().amax(dim=-1, keepdim=True) * clip.to(compute_dtype)[..., None]
        groups = torch.maximum(torch.minimum(groups, bound), -bound)
    low, high = groups.amin(dim=-1), groups.amax(dim=-1)
    scales = ((high - low) / 15).to(scale_dtype).clamp(min=smallest)
    zeros = (low + 8 * scales.to(compute_dtype)).to(scale_dtype)
    # The 16 values of a group reach from 8 scales below its zero point to 7 above. Where the
    # rounded zero point leaves an end of the group more than half a scale beyond them, the scale
    # grows until they reach both ends.
    scale, zero = scales.to(compute_dtype), zeros.to(compute_dtype)
    short = (low < zero - 8.5 * scale) | (high > zero + 7.5 * scale)
    reaching = torch.maximum(torch.maximum((zero - low) / 8, (high - zero) / 7), scale)
    scales = torch.where(short, reaching.to(scale_dtype), scales)
    shifted = (groups - zeros.to(compute_dtype)[..., None]) / scales.to(compute_dtype)[..., None]
    integers = torch.round(shifted + 8).clamp(0, 15).reshape(int(values.shape[0]), -1)
    return integers, scales, zeros


def _rounding_error(values: Tensor, group_size: int | None, scale_dtype: torch.dtype, clip: Tensor | None) -> Tensor:
    """Return what ``values`` rounded with :func:`_round_weight` and dequantised differ from ``values`` by."""

    integers, scales, zeros = _round_weight(values, group_size, scale_dtype, clip)
    compute_dtype = values.dtype
    if zeros is None:
        return integers * scales.to(compute_dtype)[:, None] - values
    groups = integers.reshape(int(values.shape[0]), -1, cast(int, group_size))
    dequantized = (groups - 8) * scales.to(compute_dtype)[..., None] + zeros.to(compute_dtype)[..., None]
    return dequantized.reshape(values.shape) - values


@torch.no_grad()
def fit_clip(
    weight: Tensor,
    inputs: Tensor,
    *,
    bits: QuantizationBits = 8,
    group_size: int | None = None,
    outlier_indices: Tensor | None = None,
) -> Tensor:
    """Return the fraction of its range, from ``FIT_CLIP_RATIOS``, that each scale of ``weight`` keeps best for ``inputs``.

    ``weight`` is ``(out_features, in_features)`` and ``inputs`` ``(rows, in_features)``, inputs
    of the layer. Each fraction of :data:`FIT_CLIP_RATIOS` clips the ranges (see
    :meth:`QuantizedLinear.from_weight`); a scale, of a row for 8 bits and of a group of a row for
    4, keeps the fraction under which its weights' rounding errors, multiplied with their input
    features of ``inputs`` and summed per row of them, have the least sum of squares: its share of
    the error of the layer's outputs. The shares add up to the outputs' error for 8 bits; for 4
    bits the groups of a row add their errors up and may cancel, which the search leaves out, as
    AWQ's does. Ties keep the larger fraction, so 1, the whole range, stays unless a smaller one
    does better. The input features ``outlier_indices`` names keep their weights unquantised and
    take no part. Returns ``(out_features,)`` for 8 bits and ``(out_features, in_features //
    group_size)`` for 4, in float32, for ``clip``. Raises ``ValueError`` for a weight that
    :class:`QuantizedLinear` cannot hold so, inputs of another width, and ``outlier_indices``
    that do not name distinct input features and leave some.
    """

    # Validate inputs
    bits = _validate_bits(bits)
    group_size = _validate_group_size(bits, group_size)
    if weight.ndim != 2:
        raise ValueError(f"fit_clip needs a weight of shape (out_features, in_features), got {tuple(weight.shape)}")
    out_features, in_features = (int(size) for size in weight.shape)
    problem = _size_problem(in_features, bits, group_size)
    if problem is not None:
        raise ValueError(f"fit_clip cannot fit the scales of a {bits}-bit weight: {problem}")
    if inputs.ndim != 2 or int(inputs.shape[1]) != in_features:
        raise ValueError(f"fit_clip needs inputs of shape (rows, {in_features}), got {tuple(inputs.shape)}")
    if outlier_indices is not None:
        outlier_indices = _validate_outlier_indices(outlier_indices, in_features, weight.device)

    # Core computation
    values, scale_dtype = _weight_values(weight, outlier_indices)
    features = inputs.detach().to(device=values.device, dtype=values.dtype, copy=True)
    if outlier_indices is not None:
        features[:, outlier_indices] = 0
    width = in_features if group_size is None else group_size
    shape = (out_features, in_features // width)
    feature_groups = features.reshape(int(features.shape[0]), -1, width)
    best = torch.ones(shape, dtype=torch.float32, device=values.device)
    least = torch.full(shape, float("inf"), dtype=values.dtype, device=values.device)
    # Rows of the weight at a time, so that the products of a large layer fit into memory
    chunk = max(1, _FIT_CHUNK // max(1, shape[1] * int(features.shape[0])))
    for ratio in FIT_CLIP_RATIOS:
        # In float32 under any default dtype, so that the fractions are those of FIT_CLIP_RATIOS
        clip = torch.full(
            shape if group_size is not None else shape[:1], ratio, dtype=torch.float32, device=values.device
        )
        error = _rounding_error(values, group_size, scale_dtype, clip).reshape(out_features, -1, width)
        shares = torch.cat(
            [
                torch.einsum("ogk,ngk->ogn", error[start : start + chunk], feature_groups).square().sum(dim=-1)
                for start in range(0, out_features, chunk)
            ]
        )
        better = shares < least
        best = torch.where(better, torch.tensor(ratio, dtype=torch.float32, device=values.device), best)
        least = torch.where(better, shares, least)
    return best if group_size is not None else best[:, 0]


def _quantize_in_place(
    linear: torch.nn.Linear,
    bits: QuantizationBits,
    group_size: int | None,
    *,
    quantize_weight: bool,
    outliers: int = 0,
    originals: dict[QuantizedLinear, Tensor] | None = None,
) -> QuantizedLinear:
    """Turn ``linear`` into a :class:`QuantizedLinear` in place, with its weight quantised or empty buffers.

    The module object stays the same, as ``torch.nn.utils.parametrize`` changes the class of a
    module in place, so the modules, nodes and networks that hold it, such as a network's
    registered modules or the aggregate module of a mixture or composite node, hold the quantised
    layer. Its bias stays as it is. Without ``quantize_weight`` the buffers are empty, for a saved
    state to fill, with room for ``outliers`` unquantised input features. ``originals``, if given,
    keeps the original weight of the quantised layer.
    """

    weight = linear.weight.detach()
    delattr(linear, "weight")
    setattr(linear, "__class__", QuantizedLinear)
    quantized = cast(QuantizedLinear, linear)
    quantized._set_storage(bits, group_size, outliers=outliers, device=weight.device, dtype=weight.dtype)
    if quantize_weight:
        quantized._quantize_from(weight)
        if originals is not None:
            originals[quantized] = weight
    return quantized


def _grouped_query_attention(attention: torch.nn.MultiheadAttention) -> GroupedQueryAttention:
    """Return a :class:`GroupedQueryAttention` that holds the parameters of ``attention`` and computes what it computes.

    It holds the fused projection's parameters and the ``out_proj`` module of ``attention``
    themselves, with as many key and value heads as query heads.
    """

    problem = _multihead_attention_problem(attention)
    if problem is not None:
        raise ValueError(f"Cannot quantise this MultiheadAttention: {problem}")
    with torch.device("meta"):
        grouped = GroupedQueryAttention(
            attention.embed_dim,
            attention.num_heads,
            dropout=attention.dropout,
            bias=attention.in_proj_bias is not None,
        )
    # Without a bias GroupedQueryAttention holds None as a plain attribute, which setattr keeps
    setattr(grouped, "in_proj_weight", attention.in_proj_weight)
    setattr(grouped, "in_proj_bias", attention.in_proj_bias)
    grouped.out_proj = attention.out_proj
    return grouped.train(attention.training)


def _encoder_attention(layer: EncoderLayer) -> GroupedQueryAttention:
    """Return the attention of ``layer``, after replacing a ``torch.nn.MultiheadAttention`` with its equivalent.

    ``MultiheadAttention`` reads its projection weights itself, so a quantised layer attends
    through :class:`GroupedQueryAttention`, which calls its projections as modules.
    """

    attention = layer.self_attn
    if isinstance(attention, torch.nn.MultiheadAttention):
        attention = _grouped_query_attention(attention)
        layer.self_attn = attention
        cast(torch.nn.ModuleDict, layer.model)["self_attn"] = attention
    return attention


def _split_attention_prefixes(node: Node) -> tuple[str, ...]:
    """Return the paths in ``node.model`` of the attention that quantisation splits by projection.

    They are the self- and cross-attention of a decoder layer and the model of an attention node,
    ``""``, which attend with ``torch.nn.MultiheadAttention`` until quantisation replaces it with
    a :class:`~neubau.node_types.layer_modules.SplitProjectionAttention`.
    """

    if isinstance(node, DecoderLayer):
        return ("self_attn", "cross_attn")
    if isinstance(node, _ATTENTION_NODE_TYPES) and node.model is not None:
        return ("",)
    return ()


def _attention_at(node: Node, prefix: str) -> torch.nn.Module:
    """Return the module at ``prefix`` in ``node.model`` (see :func:`_split_attention_prefixes`)."""

    model = cast(torch.nn.Module, node.model)
    return model if prefix == "" else cast(torch.nn.ModuleDict, model)[prefix]


def _split_attention(node: Node, prefix: str) -> SplitProjectionAttention:
    """Return the attention at ``prefix`` in ``node.model``, after replacing a ``MultiheadAttention`` with its split form.

    ``MultiheadAttention`` reads its projection weights itself, so a quantised decoder layer or
    attention node attends through a module that calls its projections as modules.
    """

    attention = _attention_at(node, prefix)
    if isinstance(attention, torch.nn.MultiheadAttention):
        attention = SplitProjectionAttention.from_multihead_attention(attention)
        if prefix == "":
            node.model = attention
        else:
            setattr(node, prefix, attention)
            cast(torch.nn.ModuleDict, node.model)[prefix] = attention
    if not isinstance(attention, SplitProjectionAttention):
        raise ValueError(
            f"Node {node.name!r} attends with a {type(attention).__name__} at {prefix!r}, which cannot be quantised"
        )
    return attention


def _replaced_attention(node: Node) -> dict[str, torch.nn.MultiheadAttention]:
    """Return the ``MultiheadAttention`` modules that quantising ``node`` replaces, by their paths in ``node.model``."""

    modules = {prefix or "model": _attention_at(node, prefix) for prefix in _split_attention_prefixes(node)}
    # A layer that shares another layer's attention holds none: quantising replaces it in that layer
    if isinstance(node, EncoderLayer) and node.shared_layer is None and getattr(node, "self_attn", None) is not None:
        modules["self_attn"] = node.self_attn
    return {path: module for path, module in modules.items() if isinstance(module, torch.nn.MultiheadAttention)}


def _attention_problems(nodes: list[Node], network: Network) -> list[str]:
    """Return why the ``MultiheadAttention`` modules that quantising ``nodes`` replaces cannot be replaced.

    Each place that holds one gets a module of its own, so one that several places share, in one
    node or in several, cannot be, also where the others are nodes of ``network`` left out of
    ``nodes``, which would keep a module whose weights quantising changes.
    """

    problems = []
    replaced: set[int] = set()
    for node in nodes:
        for path, module in _replaced_attention(node).items():
            replaced.add(id(module))
            if (problem := _multihead_attention_problem(module)) is not None:
                problems.append(f"{node.name!r} module {path!r}: {problem}")
    places: dict[int, list[str]] = {}
    for visit in walk_child_nodes(network.nodes.values()):
        for path, module in _replaced_attention(visit.node).items():
            if id(module) in replaced:
                places.setdefault(id(module), []).append(f"{visit.node.name!r} module {path!r}")
    problems.extend(
        f"{' and '.join(shared)} share one MultiheadAttention, which quantising would replace in each with a "
        "module of its own"
        for shared in places.values()
        if len(shared) > 1
    )
    return problems


def _target_key(node: Node, path: str) -> tuple[int, str]:
    """Return a key of what quantising the module at ``path`` of ``node`` changes, the same for nodes that share it.

    A linear module, which quantising changes in place, is its own key, and the fused projection
    of an encoder layer's attention is keyed by the attention. A projection that quantising
    splits from a ``MultiheadAttention`` and a tied head, which get modules of their own, are
    keyed by the node (see :func:`_quantizable_paths` for the paths).
    """

    if isinstance(node, EncoderLayer) and path == "self_attn.in_proj":
        return id(node.self_attn), "in_proj"
    module = None
    if node.model is not None:
        try:
            module = node.model.get_submodule(path)
        except AttributeError:
            pass
    if isinstance(module, torch.nn.Linear):
        return id(module), ""
    return id(node), path


def _own_linear_paths(node: Node) -> dict[str, int]:
    """Return the paths of the ``torch.nn.Linear`` modules in ``node.model`` that are not its child nodes', with their input sizes.

    Subclasses of ``torch.nn.Linear``, such as ``MultiheadAttention``'s output projection, which
    their owners read the weight of, do not count.
    """

    model = node.model
    if model is None:
        return {}
    child_modules = {
        id(module)
        for visit in walk_child_nodes(node.child_nodes())
        if visit.node.model is not None
        for module in visit.node.model.modules()
    }
    return {
        path: module.in_features
        for path, module in model.named_modules()
        if type(module) is torch.nn.Linear and id(module) not in child_modules
    }


def _quantizable_paths(node: Node, *, tied_heads: bool) -> dict[str, int]:
    """Return the module paths in ``node.model`` that quantisation replaces, with their input sizes.

    Routers keep their weights. An encoder layer's attention projections count as
    ``"self_attn.in_proj"`` and ``"self_attn.out_proj"``, those of a decoder layer's attention as
    ``"self_attn.q_proj"`` to ``"cross_attn.out_proj"`` (see :data:`_SPLIT_PROJECTIONS`), those of
    an attention node as ``"q_proj"`` to ``"out_proj"``, and a tied projection as ``""`` with
    ``tied_heads``. Modules that are already quantised do not count.
    """

    if isinstance(node, SoftmaxGatingNode):
        return {}
    if isinstance(node, TiedTokenProjectionNode):
        embedding = node.embedding_node
        if not tied_heads or node.model is not None or embedding is None or embedding.model is None:
            return {}
        return {"": int(cast(torch.nn.Embedding, embedding.model).embedding_dim)}
    paths = _own_linear_paths(node)
    if (
        isinstance(node, MultiTokenPredictionHeadNode)
        and tied_heads
        and not isinstance(node.model, AdapterWithTiedHead)
    ):
        embedding = node.embedding_node
        if node.model is not None and embedding is not None and embedding.model is not None:
            paths["head"] = int(cast(torch.nn.Embedding, embedding.model).embedding_dim)
    # A population layer is an encoder layer without attention of its own, as is a layer that shares
    # another layer's, a child node that is quantised itself
    own_attention = isinstance(node, EncoderLayer) and node.shared_layer is None
    attention = getattr(node, "self_attn", None) if own_attention else None
    if isinstance(attention, (torch.nn.MultiheadAttention, GroupedQueryAttention)):
        if isinstance(attention, torch.nn.MultiheadAttention) or attention.in_proj is None:
            paths["self_attn.in_proj"] = int(attention.embed_dim)
        if isinstance(attention.out_proj, torch.nn.Linear):
            paths["self_attn.out_proj"] = int(attention.out_proj.in_features)
    for prefix in _split_attention_prefixes(node):
        attention = _attention_at(node, prefix)
        for name in _SPLIT_PROJECTIONS:
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(attention, torch.nn.MultiheadAttention):
                paths[path] = int(attention.embed_dim)
            elif isinstance(projection := getattr(attention, name, None), torch.nn.Linear):
                paths[path] = int(projection.in_features)
    return paths


@torch.no_grad()
def _quantize_module(
    node: Node,
    path: str,
    bits: QuantizationBits,
    group_size: int | None,
    *,
    quantize_weight: bool,
    outliers: int = 0,
    originals: dict[QuantizedLinear, Tensor] | None = None,
) -> None:
    """Replace the module at ``path`` in ``node.model`` with a quantised one (see :func:`_quantizable_paths`).

    With ``quantize_weight`` the module's weight is quantised, and ``originals``, if given, keeps
    its original weight; otherwise its buffers are empty, for a saved state to fill, with room for
    ``outliers`` unquantised input features.
    """

    # A tied projection gets a quantised copy of the token embedding as its model, a multi-token
    # head as the head beside its adapter
    tied_projection = isinstance(node, TiedTokenProjectionNode) and path == ""
    if tied_projection or (isinstance(node, MultiTokenPredictionHeadNode) and path == "head"):
        embedding = cast(TiedTokenProjectionNode | MultiTokenPredictionHeadNode, node).embedding_node
        adapter = node.model
        if embedding is None or embedding.model is None or (adapter is not None) == tied_projection:
            raise ValueError(f"{type(node).__name__} {node.name!r} has no embedding to quantise a copy of")
        table = cast(torch.nn.Embedding, embedding.model).weight
        head = QuantizedLinear(
            table.shape[1],
            table.shape[0],
            bits=bits,
            group_size=group_size,
            bias=False,
            outliers=outliers,
            device=table.device,
            dtype=table.dtype,
        )
        if quantize_weight:
            head._quantize_from(table)
            if originals is not None:
                originals[head] = table.detach()
        if adapter is None:
            # In the mode of the embedding it copies, as the node had no module of its own
            node.model = head.train(embedding.model.training)
        else:
            with_head = AdapterWithTiedHead(OrderedDict(adapter.named_children()))
            with_head.add_module("head", head)
            node.model = with_head.train(adapter.training)
        return

    # An encoder layer's attention: the fused projection becomes a module of its own
    if isinstance(node, EncoderLayer) and path in _ATTENTION_PATHS:
        attention = _encoder_attention(node)
        if path == "self_attn.out_proj":
            _quantize_in_place(
                attention.out_proj,
                bits,
                group_size,
                quantize_weight=quantize_weight,
                outliers=outliers,
                originals=originals,
            )
            return
        weight = attention.in_proj_weight
        in_proj = QuantizedLinear(
            weight.shape[1],
            weight.shape[0],
            bits=bits,
            group_size=group_size,
            bias=False,
            outliers=outliers,
            device=weight.device,
            dtype=weight.dtype,
        )
        in_proj.register_parameter("bias", attention.in_proj_bias)
        if quantize_weight:
            in_proj._quantize_from(weight)
            if originals is not None:
                originals[in_proj] = weight.detach()
        attention.in_proj = in_proj.train(attention.training)
        setattr(attention, "in_proj_weight", None)
        setattr(attention, "in_proj_bias", None)
        return

    # The attention of a decoder layer or an attention node: a module per projection
    prefix, _, name = path.rpartition(".")
    if name in _SPLIT_PROJECTIONS and prefix in _split_attention_prefixes(node):
        projection = getattr(_split_attention(node, prefix), name)
        if not isinstance(projection, torch.nn.Linear):
            raise ValueError(
                f"Module {path!r} of node {node.name!r} is a {type(projection).__name__}, not a linear layer"
            )
        _quantize_in_place(
            projection, bits, group_size, quantize_weight=quantize_weight, outliers=outliers, originals=originals
        )
        return

    # Any other linear module of the node
    if node.model is None:
        raise ValueError(f"Node {node.name!r} has no model with a module {path!r} to quantise")
    try:
        module = node.model.get_submodule(path)
    except AttributeError:
        raise ValueError(f"Node {node.name!r} has no module {path!r} to quantise") from None
    if not isinstance(module, torch.nn.Linear):
        raise ValueError(f"Module {path!r} of node {node.name!r} is a {type(module).__name__}, not a linear layer")
    _quantize_in_place(
        module, bits, group_size, quantize_weight=quantize_weight, outliers=outliers, originals=originals
    )


def _snapshot_modules(nodes: list[Node]) -> Callable[[], None]:
    """Return a function that gives ``nodes`` and their modules back the modules and tensors they hold now.

    Quantising changes modules in place, their class, parameters, buffers, submodules and other
    attributes, and gives nodes new modules, such as split attention; the function undoes both.
    The internal network of a composite node is left out: its nodes are child nodes of the
    composite. The function holds the modules' original weights for as long as it exists.
    """

    held = [
        (
            node,
            {
                name: value
                for name, value in vars(node).items()
                if name == "model" or (isinstance(value, torch.nn.Module) and not isinstance(value, Network))
            },
        )
        for node in nodes
    ]
    modules = {
        id(module): module
        for _, attributes in held
        for value in attributes.values()
        if value is not None
        for module in value.modules()
    }
    states = [
        (module, type(module), dict(vars(module)), {name: vars(module)[name].copy() for name in _MODULE_CONTAINERS})
        for module in modules.values()
    ]

    def restore() -> None:
        """Give the nodes and modules back what they held when the snapshot was taken."""

        for node, attributes in held:
            for name, value in attributes.items():
                setattr(node, name, value)
        for module, module_class, attributes, containers in states:
            setattr(module, "__class__", module_class)
            current = vars(module)
            current.clear()
            current.update(attributes)
            # The containers are the same objects as before, with other contents
            for name, contents in containers.items():
                current[name].clear()
                current[name].update(contents)

    return restore


def _hold_current_modules(network: Network) -> None:
    """Make ``network`` and the composite nodes in it hold the current models of their nodes.

    Quantising gives attention and tied heads new modules, and undoing it gives the old ones
    back. The composites refresh innermost first. Other networks that hold these nodes keep
    registering the modules they held until they refresh theirs (see :func:`quantize`).
    """

    composites = [
        visit.node for visit in walk_child_nodes(network.nodes.values()) if isinstance(visit.node, CompositeNode)
    ]
    for composite in reversed(composites):
        composite.refresh_model()
    network._refresh_modules()


def quantize(
    network: Network,
    *,
    bits: QuantizationBits = 8,
    group_size: int | None = None,
    nodes: str | Iterable[str] | None = None,
    tied_heads: bool = False,
    copy: bool = False,
    outlier_features: int = 0,
    fit_scales: bool = False,
    calibration: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> Network:
    """Store the linear weights of a trained network in ``bits`` bits, for inference, and return the network.

    Quantised are the query, key, value and output projections of every attention module, in
    encoder layers (causal and population layers included), in decoder layers (self- and
    cross-attention) and in attention nodes, and every ``torch.nn.Linear`` module of the network's
    nodes, child nodes included: feed-forward layers, dense or gated, experts of mixtures, fully
    connected nodes such as an untied output head, and adapters. Routers, embeddings, norms,
    convolutions and biases keep their weights. Each becomes a :class:`QuantizedLinear`:

    - ``bits=8``: symmetric, one scale per output feature;
    - ``bits=4``: asymmetric, one scale and zero point per ``group_size`` input features of an
      output feature (default 128); every quantised layer's input size must be a multiple of it.

    A tied output head (:class:`~neubau.node_types.TiedTokenProjectionNode`) projects with the
    token embedding, which stays as it is for looking up tokens. With ``tied_heads=True`` it gets
    a quantised copy of the embedding weight to project with, so the network holds both: for
    GPT-2 small in bfloat16, 77 MB of embedding and 39 MB (8 bits) or 21 MB (4 bits) of head,
    in place of the 77 MB that every step would otherwise read for the head. A multi-token head
    (:class:`~neubau.node_types.MultiTokenPredictionHeadNode`) gets its copy beside its adapter,
    in an :class:`~neubau.node_types.transformer_heads.AdapterWithTiedHead`. A head multiplies
    the final hidden states, whose few outlier features in models such as GPT-2 magnify the
    rounding of its weights, so it loses more accuracy than the layers do: GPT-2's head in 4 bits
    changes most of its predictions. Quantising the head in 8 bits and the layers in 4 bits takes
    two calls, the first with ``nodes`` naming the head.

    ``torch.nn.MultiheadAttention`` reads its weights itself, so quantised attention runs in an
    equivalent module that computes the same up to rounding: an encoder layer's in a
    :class:`~neubau.node_types.layer_modules.GroupedQueryAttention`, with one quantised module for
    the query, key and value projections, and that of a decoder layer or an attention node in a
    :class:`~neubau.node_types.layer_modules.SplitProjectionAttention`, with one for each, since
    cross-attention projects the queries and the keys of different inputs. Mixtures run quantised experts
    with their own modules, block by block, rather than with the grouped or batched matrix
    multiplications over stacked weights.

    ``outlier_features`` keeps the weights of that many input features of every quantised layer
    unquantised (see :class:`QuantizedLinear`): those with the largest magnitudes in the layer's
    inputs when the network runs on ``calibration``, a mapping of input names to tensors, as the
    network takes them, or a sequence of such batches. After quantising, ``quantize`` runs the
    network on them in evaluation mode without gradients, through the quantised layers, records
    each layer's largest input magnitude per feature, and quantises the layers again from their
    original weights, which it holds until then. A layer that no calibration batch reaches, such
    as an expert that gets no token, keeps all its features quantised. Under the fixed dispatch
    every expert runs on a block that filler rows complete, so every expert is reached and its
    inputs include the filler; calibrate mixtures under the grouped or loop dispatch. The modes of
    the network's modules are restored afterwards.

    ``fit_scales=True`` fits the scales to ``calibration`` too, rather than to the weights alone:
    each scale keeps the fraction of its weights' range, from 1 down to 0.5 in steps of 0.05,
    under which its share of the error of the layer's outputs on the calibration inputs is least
    (see :func:`fit_clip`), and the weights beyond the clipped range take the largest integer.
    Rounding a few large weights coarsely then rounds the many others more finely. The inputs are
    those the layer gets in the same calibration run as the outlier features, through the layers
    quantised to nearest, at most 512 rows of each layer, spread over the batches and the rows of
    each. Fitted scales save and load as any others, and a layer that no batch reaches keeps its
    whole ranges.

    ``nodes``, one or more keys of ``network.nodes``, limits quantisation to those nodes and
    their child nodes. The modules change in place unless ``copy=True``, which quantises and
    returns a copy of the network (with new object IDs) and leaves ``network`` as it is. Already
    quantised modules stay as they are, so calls with different ``nodes`` can quantise parts of
    a network differently. ``outlier_features`` and ``fit_scales`` apply to the modules that a
    call quantises, so a call with either that finds none left to quantise raises a
    ``ValueError``. The call checks every module before it changes any, and when calibration
    fails, such as on inputs the network refuses, it gives the nodes back their modules as they
    were before it raises, so that the network stays as it was.

    A linear module that several nodes share is quantised once, in place, so they all hold the
    quantised module. Attention and tied heads get new modules, so a ``MultiheadAttention`` that
    several nodes share cannot be quantised (the call raises a ``ValueError``), also where
    ``nodes`` leaves some of them out. ``network`` and the composite nodes in it hold the new
    modules afterwards; another network that shares such a node keeps registering the old module,
    and so misses the new one in ``parameters()``, ``state_dict()`` and ``to()``, until
    ``quantize`` is called on it too, without ``outlier_features`` and ``fit_scales``, which finds
    the node quantised and registers its modules.

    Quantised nodes save and load with the network. Their configuration records each quantised
    module and its scheme, so it enters their state IDs together with the integer weights; the
    nodes that stay as they are keep their state IDs. Quantise after loading weights from other
    formats, such as with :func:`~neubau.factories.build_gpt2_lm`, and after moving the network
    to its dtype: the scales take the weights' dtype (``to(dtype)`` changes them later, too).
    Quantise before sharding, too: a sharded network (see
    :func:`~neubau.distributed.shard_network`) is refused, since FSDP holds its weights. Nodes
    with low-rank adapters attached (:func:`~neubau.lora.add_lora_adapters`) are refused as
    well: fold the adapters in and take them out first, since a quantised layer keeps no weight
    that they could add to.
    """

    # Validate inputs
    if not isinstance(network, Network):
        raise ValueError(f"network must be a Network, got {type(network).__name__}")
    if _is_sharded(network):
        raise ValueError(
            f"Network '{network.name}' is sharded, and the modules of a sharded network must not change: "
            "quantise it before sharding it (shard_network)"
        )
    bits = _validate_bits(bits)
    group_size = _validate_group_size(bits, group_size)
    tied_heads = validate_flag("tied_heads", tied_heads)
    copy = validate_flag("copy", copy)
    outlier_features = _validate_outliers(outlier_features)
    fit_scales = validate_flag("fit_scales", fit_scales)
    batches = _calibration_batches(calibration, outlier_features, fit_scales)
    node_keys = list(network.nodes) if nodes is None else [nodes] if isinstance(nodes, str) else list(nodes)
    missing = sorted(str(key) for key in node_keys if key not in network.nodes)
    if missing:
        raise ValueError(f"Network '{network.name}' has no nodes {missing}")
    # A quantised module keeps no weight that low-rank adapters could add to
    _refuse_adapted((network.nodes[key] for key in node_keys), "quantize")
    if copy:
        network = deepcopy_network(network)

    # Find and check every module before changing any
    selected = [visit.node for visit in walk_child_nodes(network.nodes[key] for key in node_keys)]
    unsplittable = _attention_problems(selected, network)
    if unsplittable:
        raise ValueError(f"Cannot quantise network '{network.name}': {'; '.join(unsplittable)}")
    # Each module once, by identity: one that several nodes share changes in place for all of them
    plan: list[tuple[Node, dict[str, int]]] = []
    planned: set[tuple[int, str]] = set()
    for node in selected:
        paths: dict[str, int] = {}
        for path, in_features in _quantizable_paths(node, tied_heads=tied_heads).items():
            key = _target_key(node, path)
            if key not in planned:
                planned.add(key)
                paths[path] = in_features
        plan.append((node, paths))
    problems = [
        f"{node.name!r} module {path!r}: {problem}"
        for node, paths in plan
        for path, in_features in paths.items()
        if (problem := _size_problem(in_features, bits, group_size)) is not None
        or (
            outlier_features >= in_features
            and (problem := f"{outlier_features} outlier features leave none of its {in_features} to quantise")
        )
    ]
    if problems:
        listed = "; ".join(problems[:4]) + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
        raise ValueError(
            f"Cannot quantise network '{network.name}' to {bits} bits with group_size={group_size}: {listed}. "
            "Choose a group size that divides these sizes, or leave the nodes out with nodes"
        )
    if (outlier_features or fit_scales) and not any(paths for _, paths in plan):
        asked = " and ".join(
            option
            for option, given in (
                (f"outlier_features={outlier_features}", outlier_features),
                ("fit_scales=True", fit_scales),
            )
            if given
        )
        where = "" if nodes is None else f" in nodes {node_keys}"
        raise ValueError(
            f"Network '{network.name}' has no unquantised modules{where}, so {asked} would change none: "
            "quantised modules stay as they are, and calibration applies to the call that quantises them"
        )

    # Core computation. With calibration, which the checks above cannot cover, a failure gives
    # the nodes back the modules they hold now, so that the network stays as it was
    calibrating = bool(outlier_features or fit_scales)
    restore_modules = _snapshot_modules(selected) if calibrating else None
    originals: dict[QuantizedLinear, Tensor] | None = {} if calibrating else None
    try:
        for node, paths in plan:
            for path in paths:
                _quantize_module(node, path, bits, group_size, quantize_weight=True, originals=originals)
        _hold_current_modules(network)

        # Quantise again, with the outlier features of each layer the calibration reaches
        # unquantised and the scales fitted to its inputs
        if originals:
            magnitudes, samples = _calibration_inputs(
                network, list(originals), batches, rows=_FIT_ROWS if fit_scales else 0
            )
            for module, magnitude in magnitudes.items():
                outliers = torch.topk(magnitude, outlier_features).indices.sort().values if outlier_features else None
                clip = None
                if fit_scales:
                    clip = fit_clip(
                        originals[module],
                        samples[module],
                        bits=module.bits,
                        group_size=module.group_size,
                        outlier_indices=outliers,
                    )
                module._quantize_from(originals[module], outliers, clip=clip)
    except BaseException:
        if restore_modules is not None:
            restore_modules()
            _hold_current_modules(network)
        raise
    return network


def _calibration_batches(calibration: Any, outlier_features: int, fit_scales: bool) -> list[Mapping[str, Any]]:
    """Return the batches of ``calibration`` (see :func:`quantize`), none without outlier features or fitted scales."""

    if not outlier_features and not fit_scales:
        if calibration is not None:
            raise ValueError("calibration applies to outlier_features > 0 and fit_scales=True only")
        return []
    if calibration is None:
        if outlier_features:
            raise ValueError(
                "outlier_features needs calibration: inputs of the network to find the outlier features in"
            )
        raise ValueError("fit_scales needs calibration: inputs of the network to fit the scales to")
    batches = [calibration] if isinstance(calibration, Mapping) else calibration
    if (
        not isinstance(batches, Sequence)
        or isinstance(batches, str)
        or not batches
        or not all(isinstance(batch, Mapping) for batch in batches)
    ):
        raise ValueError(
            "calibration must be a mapping of the network's input names to tensors, or a non-empty sequence of them, "
            f"got {type(calibration).__name__}"
        )
    return list(batches)


def _calibration_inputs(
    network: Network, modules: list[QuantizedLinear], batches: list[Mapping[str, Any]], *, rows: int
) -> tuple[dict[QuantizedLinear, Tensor], dict[QuantizedLinear, Tensor]]:
    """Return the largest magnitude of each input feature of ``modules`` while ``network`` runs on ``batches``, and their inputs.

    The inputs are at most ``rows`` rows of each module's, ``(rows, in_features)``: from each of
    its calls up to ``rows / len(batches)``, rounded up, spread evenly over the call's rows, then
    ``rows`` of those, spread evenly too. The network runs in evaluation mode without gradients;
    the modules' modes are restored after. Modules that no batch reaches are left out.
    """

    magnitudes: dict[QuantizedLinear, Tensor] = {}
    samples: dict[QuantizedLinear, list[Tensor]] = {}
    per_call = -(-rows // max(1, len(batches)))

    def record(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        """Note the largest magnitude of each input feature of the call, and keep some of its rows."""

        inputs = args[0]
        if inputs.numel() == 0:
            return
        flat = inputs.detach().reshape(-1, inputs.shape[-1])
        largest = flat.abs().amax(dim=0).float()
        layer = cast(QuantizedLinear, module)
        magnitudes[layer] = largest if layer not in magnitudes else torch.maximum(magnitudes[layer], largest)
        if rows:
            samples.setdefault(layer, []).append(flat[_spread(int(flat.shape[0]), per_call, flat.device)].clone())

    handles = [module.register_forward_pre_hook(record) for module in modules]
    try:
        with keeping_training_modes(network), torch.no_grad():
            network.eval()
            for batch in batches:
                network(**batch)
    finally:
        for handle in handles:
            handle.remove()
    kept = {}
    for layer, parts in samples.items():
        joined = torch.cat(parts)
        kept[layer] = joined[_spread(int(joined.shape[0]), rows, joined.device)]
    return magnitudes, kept


def _spread(available: int, wanted: int, device: torch.device) -> Tensor:
    """Return the indices of at most ``wanted`` of ``available`` rows, spread evenly over them."""

    if available <= wanted:
        return torch.arange(available, device=device)
    # In float32 under any default dtype, whose rounding could reach past the last row
    spread = torch.linspace(0, available - 1, wanted, dtype=torch.float32, device=device)
    return spread.round().long().clamp(max=available - 1)


def saved_quantization(node: Node) -> dict[str, dict[str, int]] | None:
    """Return the quantised modules of ``node.model`` that are not its child nodes', by path, with their schemes.

    Each scheme is ``{"bits": 8}`` or ``{"bits": 4, "group_size": ...}``, with ``"outliers"`` for
    a module with unquantised input features; None if there are none.
    Persistence saves this with the node's configuration, under ``"quantization"``, and rebuilds
    the modules with :func:`restore_quantization` before it loads the node's weights.
    """

    model = node.model
    if model is None or not any(isinstance(module, QuantizedLinear) for module in model.modules()):
        return None
    child_modules = {
        id(module)
        for visit in walk_child_nodes(node.child_nodes())
        if visit.node.model is not None
        for module in visit.node.model.modules()
    }
    saved: dict[str, dict[str, int]] = {}
    for path, module in model.named_modules():
        if isinstance(module, QuantizedLinear) and id(module) not in child_modules:
            scheme = {"bits": int(module.bits)}
            if module.group_size is not None:
                scheme["group_size"] = int(module.group_size)
            if module.outliers:
                scheme["outliers"] = module.outliers
            saved[path] = scheme
    return saved or None


def restore_quantization(node: Node, saved: Any) -> None:
    """Replace the modules of a node built from its saved configuration with empty quantised ones, as ``saved`` lists them.

    ``saved`` comes from :func:`saved_quantization`; loading the node's weights then fills the
    modules. Raises ``ValueError`` for an entry that does not describe a module of the node.
    """

    if not isinstance(saved, dict):
        raise ValueError(f"Node {node.name!r}: saved quantization must be an object, got {type(saved).__name__}")
    for path, scheme in saved.items():
        if (
            not isinstance(path, str)
            or not isinstance(scheme, dict)
            or set(scheme) - {"bits", "group_size", "outliers"}
        ):
            raise ValueError(f"Node {node.name!r}: invalid saved quantization entry {path!r}: {scheme!r}")
        bits = _validate_bits(scheme.get("bits"))
        group_size = _validate_group_size(bits, scheme.get("group_size"))
        if bits == 4 and scheme.get("group_size") is None:
            raise ValueError(f"Node {node.name!r}: saved 4-bit module {path!r} has no group_size")
        outliers = _validate_outliers(scheme.get("outliers", 0), "outliers")
        if "outliers" in scheme and not outliers:
            raise ValueError(f"Node {node.name!r}: saved module {path!r} has outliers=0, which is saved as none")
        _quantize_module(node, path, bits, group_size, quantize_weight=False, outliers=outliers)


__all__ = [
    "DEFAULT_GROUP_SIZE",
    "FIT_CLIP_RATIOS",
    "QUANTIZATION_BITS",
    "QuantizationBits",
    "QuantizedLinear",
    "fit_clip",
    "quantize",
]
