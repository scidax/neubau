from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from baukasten_core.node_types.base_node import (
    Node,
    Schemas,
    validate_batch_sequence_hidden,
    validate_batch_sequence_mask,
)
from baukasten_core.utils import ensure_int_list


class MultiHeadAttentionNode(Node):
    """Multi-head attention node with explicit Q/K/V inputs.

    Expects `(B, S, D)` tensors for `query`, `key`, and `value`, plus a boolean
    `key_padding_mask` shaped `(B, S)` where True indicates padding, and a
    boolean `attn_mask` shaped `(tgt_len, src_len)`.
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
    def from_persisted_config(
        cls, *, name: str, payload: dict[str, Any]
    ) -> MultiHeadAttentionNode:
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
        """Run multi-head attention and return only attended values."""

        if self.model is None:
            raise ValueError("MultiHeadAttentionNode has no model")

        batch_size, query_len, _hidden = validate_batch_sequence_hidden(
            query, name="query", d_model=self.d_model
        )
        key_batch, key_len, _key_hidden = validate_batch_sequence_hidden(
            key, name="key", d_model=self.d_model
        )
        value_batch, value_len, _value_hidden = validate_batch_sequence_hidden(
            value, name="value", d_model=self.d_model
        )
        if key_batch != batch_size or value_batch != batch_size:
            raise ValueError(
                "key/value batch size must match query batch size. "
                f"Got query={batch_size}, key={key_batch}, value={value_batch}"
            )
        if value_len != key_len:
            raise ValueError(
                f"value seq_len must match key seq_len. Got {value_len} vs {key_len}"
            )

        validate_batch_sequence_mask(
            key_padding_mask,
            name="key_padding_mask",
            batch_size=batch_size,
            seq_len=key_len,
        )

        if not isinstance(attn_mask, torch.Tensor):
            raise ValueError(f"attn_mask must be a torch.Tensor, got {type(attn_mask)!r}")
        if attn_mask.ndim != 2:
            raise ValueError(
                f"attn_mask must have shape (tgt_len, src_len), got {tuple(attn_mask.shape)}"
            )
        if attn_mask.dtype != torch.bool:
            raise ValueError(f"attn_mask must be dtype=bool, got {attn_mask.dtype}")
        if int(attn_mask.shape[0]) != int(query_len) or int(attn_mask.shape[1]) != int(key_len):
            raise ValueError(
                f"attn_mask must have shape ({query_len}, {key_len}), got {tuple(attn_mask.shape)}"
            )

        out, _weights = self.model(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        return (out,)


class SelfAttentionNode(Node):
    """Self-attention over one sequence with a required pad mask."""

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
            raise ValueError(
                f"SelfAttentionNode '{self.name}' expects 2 inputs: x, pad_mask. "
                f"Got {len(schemas)}"
            )

        x_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"SelfAttentionNode '{self.name}' expects x schema [seq_len, d_model], "
                f"got {x_schema}"
            )
        if int(x_schema[1]) != int(self.d_model):
            raise ValueError(
                f"SelfAttentionNode '{self.name}' expected d_model={self.d_model} "
                f"but got {x_schema[1]}"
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

        batch_size, seq_len, _hidden = validate_batch_sequence_hidden(
            x, name="x", d_model=self.d_model
        )
        validate_batch_sequence_mask(
            pad_mask,
            name="pad_mask",
            batch_size=batch_size,
            seq_len=seq_len,
        )

        if self.model is None:
            raise ValueError(f"SelfAttentionNode '{self.name}' has no model")

        out, _weights = self.model(
            query=x,
            key=x,
            value=x,
            key_padding_mask=pad_mask,
            need_weights=False,
        )
        return (out,)


class CrossAttentionNode(Node):
    """Cross-attention from a query sequence into a memory sequence."""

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
                f"CrossAttentionNode '{self.name}' expects 3 inputs: x, memory, "
                f"memory_pad_mask. Got {len(schemas)}"
            )

        x_schema, memory_schema, mask_schema = schemas
        if len(x_schema) != 2:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects x schema [tgt_len, d_model], "
                f"got {x_schema}"
            )
        if int(x_schema[1]) != int(self.d_model):
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expected d_model={self.d_model} "
                f"but got {x_schema[1]}"
            )
        if len(memory_schema) != 2:
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expects memory schema [src_len, d_model], "
                f"got {memory_schema}"
            )
        if int(memory_schema[1]) != int(self.d_model):
            raise ValueError(
                f"CrossAttentionNode '{self.name}' expected d_model={self.d_model} "
                f"but got {memory_schema[1]}"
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

    def __call__(
        self, x: Tensor, memory: Tensor, memory_pad_mask: Tensor
    ) -> tuple[Tensor, ...]:
        """Apply cross-attention."""

        batch_size, _tgt_len, _hidden = validate_batch_sequence_hidden(
            x, name="x", d_model=self.d_model
        )
        mem_batch, src_len, _mem_hidden = validate_batch_sequence_hidden(
            memory, name="memory", d_model=self.d_model
        )
        if mem_batch != batch_size:
            raise ValueError(
                f"memory batch size must match x batch size. Got {mem_batch} vs {batch_size}"
            )

        validate_batch_sequence_mask(
            memory_pad_mask,
            name="memory_pad_mask",
            batch_size=batch_size,
            seq_len=src_len,
        )

        if self.model is None:
            raise ValueError(f"CrossAttentionNode '{self.name}' has no model")

        out, _weights = self.model(
            query=x,
            key=memory,
            value=memory,
            key_padding_mask=memory_pad_mask,
            need_weights=False,
        )
        return (out,)


__all__ = ["CrossAttentionNode", "MultiHeadAttentionNode", "SelfAttentionNode"]
