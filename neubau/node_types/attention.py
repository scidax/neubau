from __future__ import annotations

from typing import Any, ClassVar, cast

import torch
from torch import Tensor

from neubau.node_types.base_node import (
    Node,
    Schemas,
    _attend,
    _empty_attention_output,
    validate_batch_sequence_hidden,
    validate_batch_sequence_mask,
)
from neubau.node_types.layer_statistics import (
    AttentionModule,
    attention_queries_and_keys,
    describe_mean,
    describe_rms,
    entropy_sums,
    mean_square_sums,
    score_mask,
)
from neubau.utils import ensure_int_list

# The statistics an attention node counts (see _AttentionStatisticsNode)
ATTENTION_STATISTICS: tuple[str, ...] = ("tokens", "attention_entropy", "output_rms")


class _AttentionStatisticsNode(Node):
    """An attention node that counts statistics of its queries while it trains.

    With ``statistics_enabled`` set (see :meth:`~neubau.node_types.base_node.Node.statistics`),
    the node counts ``tokens``, the queries it attends for, those a pad mask leaves where it
    takes one for its queries; ``attention_entropy``, for each head, their mean entropy in nats
    of the attention weights before dropout, 0 for a query that sees no key; and ``output_rms``,
    the root mean square of the features of its output. Counting computes the attention weights
    once more, without gradients.
    """

    STATISTICS: ClassVar[tuple[str, ...]] = ATTENTION_STATISTICS
    num_heads: int

    def _count_attention_statistics(
        self,
        query: Tensor,
        key: Tensor,
        attended: Tensor,
        *,
        query_pad_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> None:
        """Add one call's statistics to the counters, in place on the device."""

        batch_size, query_len, key_len = int(query.shape[0]), int(query.shape[1]), int(key.shape[1])
        device = query.device
        with torch.no_grad():
            real = (
                torch.ones((batch_size, query_len), dtype=torch.bool, device=device)
                if query_pad_mask is None
                else ~query_pad_mask
            )
            weight = real.to(torch.float32)
            queries, keys = attention_queries_and_keys(cast(AttentionModule, self.model), query, key)
            mask = score_mask(query_len, key_len, self.num_heads, key_padding_mask, attn_mask)
            sums = torch.cat((entropy_sums(queries, keys, mask, weight), mean_square_sums((attended,), weight)))
            self._statistics_counter("tokens", (), device).add_(real.sum())
            self._statistics_counter("sums", (self.num_heads + 1,), device, torch.float64).add_(sums)

    def _statistics_counter_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return the counters: the queries counted, and the sums of their entropies and mean squares."""

        return {"tokens": (), "sums": (self.num_heads + 1,)}

    def _statistics_counter_dtype(self, name: str) -> torch.dtype:
        """Return the dtype of the counter ``name``: the sums are floating-point."""

        return torch.float64 if name == "sums" else torch.long

    def _describe_statistics(self, counts: dict[str, Any]) -> dict[str, Any]:
        """Return the attention statistics (see the class docstring) from the counters' values."""

        tokens = int(counts.get("tokens", 0))
        sums = counts.get("sums", [0.0] * (self.num_heads + 1))
        return {
            "tokens": tokens,
            "attention_entropy": [describe_mean(total, tokens) for total in sums[:-1]],
            "output_rms": describe_rms(sums[-1], tokens),
        }


class MultiHeadAttentionNode(_AttentionStatisticsNode):
    """Multi-head attention node with explicit Q/K/V inputs.

    Expects `(B, S, D)` tensors for `query`, `key`, and `value`, plus a boolean
    `key_padding_mask` shaped `(B, S)` where True indicates padding, and a
    boolean `attn_mask` shaped `(tgt_len, src_len)`.

    With ``statistics_enabled`` set, the node counts ``tokens``, ``attention_entropy`` and
    ``output_rms`` of every query while it trains, as the attention nodes do: the mean entropy
    in nats of each head's attention weights, and the root mean square of the output's features.
    """

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        dropout_p: float = 0.0,
        bias: bool = True,
    ) -> None:
        """Create a multi-head attention node."""

        super().__init__(name=name)
        self.type = "multi_head_attention"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout_p)
        self.bias = bool(bias)
        self.model = torch.nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=self.dropout_p,
            bias=self.bias,
            batch_first=True,
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted attention configuration."""

        return {
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "dropout_p": float(self.dropout_p),
            "bias": bool(self.bias),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> MultiHeadAttentionNode:
        """Create attention from persisted configuration."""

        for key in ("d_model", "num_heads", "dropout_p", "bias"):
            if key not in payload:
                raise ValueError(f"MultiHeadAttentionNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            dropout_p=float(payload["dropout_p"]),
            bias=bool(payload["bias"]),
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from query, key, value, key_padding_mask, attn_mask schemas."""

        schemas = [ensure_int_list(s) for s in input_schemas]
        if len(schemas) != 5:
            raise ValueError(
                f"MultiHeadAttentionNode '{self.name}' expects 5 inputs: query, key, "
                f"value, key_padding_mask, attn_mask. Got {len(schemas)}"
            )

        query_schema, key_schema, value_schema, kpm_schema, attn_mask_schema = schemas
        for tensor_schema, tensor_name in (
            (query_schema, "query"),
            (key_schema, "key"),
            (value_schema, "value"),
        ):
            if len(tensor_schema) != 2:
                raise ValueError(
                    f"MultiHeadAttentionNode '{self.name}' expects {tensor_name} schema "
                    f"[seq_len, d_model], got {tensor_schema}"
                )
            if int(tensor_schema[1]) != int(self.d_model):
                raise ValueError(
                    f"MultiHeadAttentionNode '{self.name}' expected d_model={self.d_model} "
                    f"for {tensor_name} but got {tensor_schema[1]}"
                )

        if key_schema != value_schema:
            raise ValueError(
                f"MultiHeadAttentionNode '{self.name}' expects key/value to share schema, "
                f"got {key_schema} vs {value_schema}"
            )

        if kpm_schema != [int(key_schema[0])]:
            raise ValueError(
                f"MultiHeadAttentionNode '{self.name}' expects key_padding_mask schema "
                f"{[int(key_schema[0])]} but got {kpm_schema}"
            )

        if attn_mask_schema != [int(query_schema[0]), int(key_schema[0])]:
            raise ValueError(
                f"MultiHeadAttentionNode '{self.name}' expects attn_mask schema "
                f"{[int(query_schema[0]), int(key_schema[0])]} but got {attn_mask_schema}"
            )

        self.input_schemas = [
            query_schema,
            key_schema,
            value_schema,
            kpm_schema,
            attn_mask_schema,
        ]
        self.output_schemas = [list(query_schema)]
        self.input_schema = None
        self.output_schema = None
        self.initialized_in_network = True
        return [list(query_schema)]

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask: Tensor,
        attn_mask: Tensor,
    ) -> tuple[Tensor, ...]:
        """Run multi-head attention and return only attended values.

        A query whose keys are all masked gets zeros, as on every attention path.
        """

        if self.model is None:
            raise ValueError("MultiHeadAttentionNode has no model")

        batch_size, query_len, _hidden = validate_batch_sequence_hidden(query, name="query", d_model=self.d_model)
        key_batch, key_len, _key_hidden = validate_batch_sequence_hidden(key, name="key", d_model=self.d_model)
        value_batch, value_len, _value_hidden = validate_batch_sequence_hidden(
            value, name="value", d_model=self.d_model
        )
        if key_batch != batch_size or value_batch != batch_size:
            raise ValueError(
                "key/value batch size must match query batch size. "
                f"Got query={batch_size}, key={key_batch}, value={value_batch}"
            )
        if value_len != key_len:
            raise ValueError(f"value seq_len must match key seq_len. Got {value_len} vs {key_len}")

        validate_batch_sequence_mask(
            key_padding_mask,
            name="key_padding_mask",
            batch_size=batch_size,
            seq_len=key_len,
        )

        if not isinstance(attn_mask, torch.Tensor):
            raise ValueError(f"attn_mask must be a torch.Tensor, got {type(attn_mask)!r}")
        if attn_mask.ndim != 2:
            raise ValueError(f"attn_mask must have shape (tgt_len, src_len), got {tuple(attn_mask.shape)}")
        if attn_mask.dtype != torch.bool:
            raise ValueError(f"attn_mask must be dtype=bool, got {attn_mask.dtype}")
        if int(attn_mask.shape[0]) != int(query_len) or int(attn_mask.shape[1]) != int(key_len):
            raise ValueError(f"attn_mask must have shape ({query_len}, {key_len}), got {tuple(attn_mask.shape)}")

        empty = _empty_attention_output(query, key)
        if empty is not None:
            return (empty,)
        attended = _attend(
            cast(torch.nn.MultiheadAttention, self.model),
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
        )
        if self._counts_statistics():
            self._count_attention_statistics(
                query, key, attended, key_padding_mask=key_padding_mask, attn_mask=attn_mask
            )
        return (attended,)


class SelfAttentionNode(_AttentionStatisticsNode):
    """Self-attention over one sequence with a required pad mask.

    With ``statistics_enabled`` set, the node counts ``tokens``, ``attention_entropy`` and
    ``output_rms`` of the real tokens, those the pad mask leaves, while it trains: the mean
    entropy in nats of each head's attention weights, and the root mean square of the output's
    features.
    """

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        dropout_p: float = 0.0,
        bias: bool = True,
    ) -> None:
        """Create a self-attention node."""

        super().__init__(name=name)
        self.type = "self_attention"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout_p)
        self.bias = bool(bias)
        self.model = torch.nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=self.dropout_p,
            bias=self.bias,
            batch_first=True,
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted attention configuration."""

        return {
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "dropout_p": float(self.dropout_p),
            "bias": bool(self.bias),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> SelfAttentionNode:
        """Create self-attention from persisted configuration."""

        for key in ("d_model", "num_heads", "dropout_p", "bias"):
            if key not in payload:
                raise ValueError(f"SelfAttentionNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            dropout_p=float(payload["dropout_p"]),
            bias=bool(payload["bias"]),
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from hidden states plus pad mask."""

        schemas = [ensure_int_list(s) for s in input_schemas]
        if len(schemas) != 2:
            raise ValueError(f"SelfAttentionNode '{self.name}' expects 2 inputs: x, pad_mask. " f"Got {len(schemas)}")

        x_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(f"SelfAttentionNode '{self.name}' expects x schema [seq_len, d_model], " f"got {x_schema}")
        if int(x_schema[1]) != int(self.d_model):
            raise ValueError(
                f"SelfAttentionNode '{self.name}' expected d_model={self.d_model} " f"but got {x_schema[1]}"
            )
        if mask_schema != [int(x_schema[0])]:
            raise ValueError(
                f"SelfAttentionNode '{self.name}' expects pad_mask schema "
                f"{[int(x_schema[0])]} but got {mask_schema}"
            )

        self.input_schemas = [x_schema, mask_schema]
        self.output_schemas = [list(x_schema)]
        self.input_schema = None
        self.output_schema = None
        self.initialized_in_network = True
        return [list(x_schema)]

    def __call__(self, x: Tensor, pad_mask: Tensor) -> tuple[Tensor, ...]:
        """Apply self-attention."""

        batch_size, seq_len, _hidden = validate_batch_sequence_hidden(x, name="x", d_model=self.d_model)
        validate_batch_sequence_mask(
            pad_mask,
            name="pad_mask",
            batch_size=batch_size,
            seq_len=seq_len,
        )

        if self.model is None:
            raise ValueError(f"SelfAttentionNode '{self.name}' has no model")

        empty = _empty_attention_output(x, x)
        if empty is not None:
            return (empty,)
        attended = _attend(cast(torch.nn.MultiheadAttention, self.model), x, x, x, key_padding_mask=pad_mask)
        if self._counts_statistics():
            self._count_attention_statistics(x, x, attended, query_pad_mask=pad_mask, key_padding_mask=pad_mask)
        return (attended,)


class CrossAttentionNode(_AttentionStatisticsNode):
    """Cross-attention from a query sequence into a memory sequence.

    With ``statistics_enabled`` set, the node counts ``tokens``, ``attention_entropy`` and
    ``output_rms`` of every query while it trains: the mean entropy in nats of each head's
    attention weights over the memory, 0 for a query whose memory is all padding, and the root
    mean square of the output's features.
    """

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        dropout_p: float = 0.0,
        bias: bool = True,
    ) -> None:
        """Create a cross-attention node."""

        super().__init__(name=name)
        self.type = "cross_attention"
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout_p)
        self.bias = bool(bias)
        self.model = torch.nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=self.dropout_p,
            bias=self.bias,
            batch_first=True,
        )
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted attention configuration."""

        return {
            "d_model": int(self.d_model),
            "num_heads": int(self.num_heads),
            "dropout_p": float(self.dropout_p),
            "bias": bool(self.bias),
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> CrossAttentionNode:
        """Create cross-attention from persisted configuration."""

        for key in ("d_model", "num_heads", "dropout_p", "bias"):
            if key not in payload:
                raise ValueError(f"CrossAttentionNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            dropout_p=float(payload["dropout_p"]),
            bias=bool(payload["bias"]),
        )

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from query, memory, and memory_pad_mask schemas."""

        schemas = [ensure_int_list(s) for s in input_schemas]
        if len(schemas) != 3:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects 3 inputs: x, memory, " f"memory_pad_mask. Got {len(schemas)}"
            )

        x_schema, memory_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects x schema [tgt_len, d_model], " f"got {x_schema}"
            )
        if int(x_schema[1]) != int(self.d_model):
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expected d_model={self.d_model} " f"but got {x_schema[1]}"
            )
        if len(memory_schema) != 2:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects memory schema [src_len, d_model], " f"got {memory_schema}"
            )
        if int(memory_schema[1]) != int(self.d_model):
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expected d_model={self.d_model} " f"but got {memory_schema[1]}"
            )
        if mask_schema != [int(memory_schema[0])]:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects memory_pad_mask schema "
                f"{[int(memory_schema[0])]} but got {mask_schema}"
            )

        self.input_schemas = [x_schema, memory_schema, mask_schema]
        self.output_schemas = [list(x_schema)]
        self.input_schema = None
        self.output_schema = None
        self.initialized_in_network = True
        return [list(x_schema)]

    def __call__(self, x: Tensor, memory: Tensor, memory_pad_mask: Tensor) -> tuple[Tensor, ...]:
        """Apply cross-attention."""

        batch_size, _tgt_len, _hidden = validate_batch_sequence_hidden(x, name="x", d_model=self.d_model)
        mem_batch, src_len, _mem_hidden = validate_batch_sequence_hidden(memory, name="memory", d_model=self.d_model)
        if mem_batch != batch_size:
            raise ValueError(f"memory batch size must match x batch size. Got {mem_batch} vs {batch_size}")

        validate_batch_sequence_mask(
            memory_pad_mask,
            name="memory_pad_mask",
            batch_size=batch_size,
            seq_len=src_len,
        )

        if self.model is None:
            raise ValueError(f"CrossAttentionNode '{self.name}' has no model")

        empty = _empty_attention_output(x, memory)
        if empty is not None:
            return (empty,)
        attended = _attend(
            cast(torch.nn.MultiheadAttention, self.model), x, memory, memory, key_padding_mask=memory_pad_mask
        )
        if self._counts_statistics():
            self._count_attention_statistics(x, memory, attended, key_padding_mask=memory_pad_mask)
        return (attended,)


__all__ = ["ATTENTION_STATISTICS", "CrossAttentionNode", "MultiHeadAttentionNode", "SelfAttentionNode"]
