"""Weight-only quantisation of trained networks for inference: linear weights in 8 or 4 bits.

Generating text is limited by memory bandwidth, since every step reads every weight.
:func:`quantize` stores the linear weights of a network's layers as 8-bit or 4-bit integers with
floating-point scales, in :class:`QuantizedLinear` modules that dequantise them inside the matrix
multiplication, so that a step reads two to four times fewer bytes of them. Activations,
embeddings, norms and biases keep their dtype.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from numbers import Integral
from typing import Any, ClassVar, Literal, cast

import torch
import torch._inductor.config as inductor_config
from torch import Tensor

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
from neubau.utils import deepcopy_network, validate_flag, walk_child_nodes

QuantizationBits = Literal[8, 4]
QUANTIZATION_BITS: tuple[QuantizationBits, ...] = (8, 4)
# The input features that share a scale and a zero point of a 4-bit weight unless quantize is given a size
DEFAULT_GROUP_SIZE = 128
# The group sizes that PyTorch's int4 matrix multiplication on CUDA devices takes
_INT4_KERNEL_GROUP_SIZES = (32, 64, 128, 256)
# The module paths of an encoder layer's attention projections in the layer's model
_ATTENTION_PATHS = ("self_attn.in_proj", "self_attn.out_proj")
# The projections of a SplitProjectionAttention, which quantisation gives a decoder layer's
# attention and an attention node's model
_SPLIT_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
_ATTENTION_NODE_TYPES = (MultiHeadAttentionNode, SelfAttentionNode, CrossAttentionNode)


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


def _size_problem(in_features: int, bits: QuantizationBits, group_size: int | None) -> str | None:
    """Return why a weight of ``in_features`` input features cannot be quantised so, or None if it can."""

    if bits == 4 and group_size is not None and in_features % group_size:
        return f"in_features={in_features} is not a multiple of group_size={group_size}"
    if bits == 4 and in_features % 2:
        return f"in_features={in_features} is odd, and 4-bit weights hold two input features per byte"
    return None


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
    smallest and largest value of the group at 0 and 15. ``weight`` holds two values per byte,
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

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bits: QuantizationBits = 8,
        group_size: int | None = None,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Create a layer with uninitialised weights; :meth:`from_weight` quantises a weight."""

        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        bias_parameter = torch.nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype))
        self.register_parameter("bias", bias_parameter if bias else None)
        self._set_storage(bits, group_size, device=device, dtype=dtype)

    @classmethod
    def from_weight(
        cls,
        weight: Tensor,
        bias: torch.nn.Parameter | None = None,
        *,
        bits: QuantizationBits = 8,
        group_size: int | None = None,
    ) -> QuantizedLinear:
        """Return a layer with ``weight``, ``(out_features, in_features)``, quantised, and ``bias`` itself."""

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
        layer._quantize_from(weight)
        return layer

    def _set_storage(
        self,
        bits: QuantizationBits,
        group_size: int | None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Register empty buffers for a ``bits``-bit weight, with scales in ``dtype``."""

        bits = _validate_bits(bits)
        group_size = _validate_group_size(bits, group_size)
        problem = _size_problem(self.in_features, bits, group_size)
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

    @torch.no_grad()
    def _quantize_from(self, weight: Tensor) -> None:
        """Set the buffers to ``weight``, ``(out_features, in_features)``, quantised, with scales in its dtype.

        Each scale and zero point is rounded to its dtype before the values are rounded to
        integers, so dequantising gives the nearest value the stored scale allows.
        """

        # Validate inputs
        if tuple(weight.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"QuantizedLinear expected a weight of shape {(self.out_features, self.in_features)}, "
                f"got {tuple(weight.shape)}"
            )
        scale_dtype = weight.dtype if weight.is_floating_point() else torch.get_default_dtype()
        compute_dtype = torch.promote_types(scale_dtype, torch.float32)
        values = weight.detach().to(compute_dtype)
        smallest = torch.finfo(scale_dtype).tiny

        # Core computation
        if self.group_size is None:
            scales = (values.abs().amax(dim=1) / 127).to(scale_dtype).clamp(min=smallest)
            integers = torch.round(values / scales.to(compute_dtype)[:, None]).clamp(-127, 127)
            self.weight = integers.to(torch.int8)
            self.scales = scales
        else:
            groups = values.reshape(self.out_features, -1, self.group_size)
            low, high = groups.amin(dim=-1), groups.amax(dim=-1)
            scales = ((high - low) / 15).to(scale_dtype).clamp(min=smallest)
            zeros = (low + 8 * scales.to(compute_dtype)).to(scale_dtype)
            shifted = (groups - zeros.to(compute_dtype)[..., None]) / scales.to(compute_dtype)[..., None]
            integers = torch.round(shifted + 8).clamp(0, 15).to(torch.uint8).reshape(self.out_features, -1)
            self.weight = (integers[:, 0::2] << 4) | integers[:, 1::2]
            self.scales = scales
            self.zeros = zeros
        self._prepare_int4_kernel()

    def dequantized_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        """Return the weight the layer multiplies with, ``(out_features, in_features)``, in ``dtype``.

        The default dtype is that of the scales.
        """

        dtype = self.scales.dtype if dtype is None else dtype
        scales = self.scales.to(dtype)
        if self.group_size is None:
            return self.weight.to(dtype) * scales[:, None]
        # The high four bits hold the even input features, the low four the odd ones
        values = torch.stack((self.weight >> 4, self.weight & 15), dim=-1)
        groups = values.reshape(self.out_features, -1, self.group_size).to(dtype)
        weight = (groups - 8) * scales[..., None] + cast(Tensor, self.zeros).to(dtype)[..., None]
        return weight.reshape(self.out_features, self.in_features)

    def forward(self, x: Tensor) -> Tensor:
        """Return ``x @ weight.T + bias`` for ``x`` of shape ``(..., in_features)``, with the dequantised weight."""

        if self.group_size is None:
            weight = self.weight.to(x.dtype)
            if not self._scales_output(x):
                return torch.nn.functional.linear(x, weight * self.scales.to(x.dtype)[:, None], self.bias)
            output = torch.nn.functional.linear(x, weight) * self.scales.to(x.dtype)
            return output if self.bias is None else output + self.bias
        if self.int4_packed is not None and x.dtype == torch.bfloat16 and x.device.type == "cuda":
            return self._int4_kernel_forward(x)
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
        return not torch.compiler.is_compiling() or bool(inductor_config.coordinate_descent_tuning)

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
        group = "" if self.group_size is None else f", group_size={self.group_size}"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, "
            f"bits={self.bits}{group}"
        )


def _quantize_in_place(
    linear: torch.nn.Linear, bits: QuantizationBits, group_size: int | None, *, quantize_weight: bool
) -> QuantizedLinear:
    """Turn ``linear`` into a :class:`QuantizedLinear` in place, with its weight quantised or empty buffers.

    The module object stays the same, as ``torch.nn.utils.parametrize`` changes the class of a
    module in place, so the modules, nodes and networks that hold it, such as a network's
    registered modules or the aggregate module of a mixture or composite node, hold the quantised
    layer. Its bias stays as it is. Without ``quantize_weight`` the buffers are empty, for a saved
    state to fill.
    """

    weight = linear.weight.detach()
    delattr(linear, "weight")
    setattr(linear, "__class__", QuantizedLinear)
    quantized = cast(QuantizedLinear, linear)
    quantized._set_storage(bits, group_size, device=weight.device, dtype=weight.dtype)
    if quantize_weight:
        quantized._quantize_from(weight)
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


def _attention_problems(node: Node) -> list[str]:
    """Return why the ``MultiheadAttention`` modules that quantising ``node`` replaces cannot be replaced."""

    modules = {prefix or "model": _attention_at(node, prefix) for prefix in _split_attention_prefixes(node)}
    if isinstance(node, EncoderLayer) and getattr(node, "self_attn", None) is not None:
        modules["self_attn"] = node.self_attn
    return [
        f"{node.name!r} module {path!r}: {problem}"
        for path, module in modules.items()
        if isinstance(module, torch.nn.MultiheadAttention)
        and (problem := _multihead_attention_problem(module)) is not None
    ]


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
    # A population layer is an encoder layer without attention of its own
    attention = getattr(node, "self_attn", None) if isinstance(node, EncoderLayer) else None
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
    node: Node, path: str, bits: QuantizationBits, group_size: int | None, *, quantize_weight: bool
) -> None:
    """Replace the module at ``path`` in ``node.model`` with a quantised one (see :func:`_quantizable_paths`).

    With ``quantize_weight`` the module's weight is quantised; otherwise its buffers are empty,
    for a saved state to fill.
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
            device=table.device,
            dtype=table.dtype,
        )
        if quantize_weight:
            head._quantize_from(table)
        if adapter is None:
            node.model = head
        else:
            with_head = AdapterWithTiedHead(OrderedDict(adapter.named_children()))
            with_head.add_module("head", head)
            node.model = with_head.train(adapter.training)
        return

    # An encoder layer's attention: the fused projection becomes a module of its own
    if isinstance(node, EncoderLayer) and path in _ATTENTION_PATHS:
        attention = _encoder_attention(node)
        if path == "self_attn.out_proj":
            _quantize_in_place(attention.out_proj, bits, group_size, quantize_weight=quantize_weight)
            return
        weight = attention.in_proj_weight
        in_proj = QuantizedLinear(
            weight.shape[1],
            weight.shape[0],
            bits=bits,
            group_size=group_size,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        in_proj.register_parameter("bias", attention.in_proj_bias)
        if quantize_weight:
            in_proj._quantize_from(weight)
        attention.in_proj = in_proj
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
        _quantize_in_place(projection, bits, group_size, quantize_weight=quantize_weight)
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
    _quantize_in_place(module, bits, group_size, quantize_weight=quantize_weight)


def quantize(
    network: Network,
    *,
    bits: QuantizationBits = 8,
    group_size: int | None = None,
    nodes: str | Iterable[str] | None = None,
    tied_heads: bool = False,
    copy: bool = False,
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

    ``nodes``, one or more keys of ``network.nodes``, limits quantisation to those nodes and
    their child nodes. The modules change in place unless ``copy=True``, which quantises and
    returns a copy of the network (with new object IDs) and leaves ``network`` as it is. Already
    quantised modules stay as they are, so calls with different ``nodes`` can quantise parts of
    a network differently. The call checks every module before it changes any.

    Quantised nodes save and load with the network. Their configuration records each quantised
    module and its scheme, so it enters their state IDs together with the integer weights; the
    nodes that stay as they are keep their state IDs. Quantise after loading weights from other
    formats, such as with :func:`~neubau.factories.build_gpt2_lm`, and after moving the network
    to its dtype: the scales take the weights' dtype (``to(dtype)`` changes them later, too).
    """

    # Validate inputs
    if not isinstance(network, Network):
        raise TypeError(f"quantize needs a Network, got {type(network).__name__}")
    bits = _validate_bits(bits)
    group_size = _validate_group_size(bits, group_size)
    tied_heads = validate_flag("tied_heads", tied_heads)
    copy = validate_flag("copy", copy)
    node_keys = list(network.nodes) if nodes is None else [nodes] if isinstance(nodes, str) else list(nodes)
    missing = sorted(str(key) for key in node_keys if key not in network.nodes)
    if missing:
        raise ValueError(f"Network '{network.name}' has no nodes {missing}")
    if copy:
        network = deepcopy_network(network)

    # Find and check every module before changing any
    selected = [visit.node for visit in walk_child_nodes(network.nodes[key] for key in node_keys)]
    unsplittable = [problem for node in selected for problem in _attention_problems(node)]
    if unsplittable:
        raise ValueError(f"Cannot quantise network '{network.name}': {'; '.join(unsplittable)}")
    plan = [(node, _quantizable_paths(node, tied_heads=tied_heads)) for node in selected]
    problems = [
        f"{node.name!r} module {path!r}: {problem}"
        for node, paths in plan
        for path, in_features in paths.items()
        if (problem := _size_problem(in_features, bits, group_size)) is not None
    ]
    if problems:
        listed = "; ".join(problems[:4]) + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
        raise ValueError(
            f"Cannot quantise network '{network.name}' to {bits} bits with group_size={group_size}: {listed}. "
            "Choose a group size that divides these sizes, or leave the nodes out with nodes"
        )

    # Core computation
    for node, paths in plan:
        for path in paths:
            _quantize_module(node, path, bits, group_size, quantize_weight=True)

    # A tied head's new model joins the modules of every network that holds it
    network._refresh_modules()
    for visit in walk_child_nodes(network.nodes.values()):
        if isinstance(visit.node, CompositeNode):
            visit.node.network._refresh_modules()
    return network


def saved_quantization(node: Node) -> dict[str, dict[str, int]] | None:
    """Return the quantised modules of ``node.model`` that are not its child nodes', by path, with their schemes.

    Each scheme is ``{"bits": 8}`` or ``{"bits": 4, "group_size": ...}``; None if there are none.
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
        if not isinstance(path, str) or not isinstance(scheme, dict) or set(scheme) - {"bits", "group_size"}:
            raise ValueError(f"Node {node.name!r}: invalid saved quantization entry {path!r}: {scheme!r}")
        bits = _validate_bits(scheme.get("bits"))
        group_size = _validate_group_size(bits, scheme.get("group_size"))
        if bits == 4 and scheme.get("group_size") is None:
            raise ValueError(f"Node {node.name!r}: saved 4-bit module {path!r} has no group_size")
        _quantize_module(node, path, bits, group_size, quantize_weight=False)


__all__ = ["DEFAULT_GROUP_SIZE", "QUANTIZATION_BITS", "QuantizationBits", "QuantizedLinear", "quantize"]
