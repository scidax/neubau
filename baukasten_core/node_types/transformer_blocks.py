from __future__ import annotations

from typing import Any, Literal
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema, Schemas
from baukasten_core.node_types.moe import SparseTop2MoELayerNode
from baukasten_core.utils import ensure_int_list, get_activation_module, validate_activation_name


class FeedForwardBlock(Node):
    """Transformer feed-forward block preserving sequence length."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        d_ff: int,
        dropout_p: float = 0.0,
        activation: Literal["relu", "gelu"] = "relu",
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
        return (self.model(x),)


class EncoderLayer(Node):
    """Transformer encoder layer with residual attention and FFN blocks."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention_dropout_p: float = 0.0,
        ffn_dropout_p: float = 0.0,
        activation: Literal["relu", "gelu"] = "relu",
        ffn_node: Node | None = None,
    ) -> None:
        """Create an encoder layer."""

        super().__init__(name=name)
        self.type = "encoder_layer"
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
        self.self_attn = torch.nn.MultiheadAttention(
            self.d_model,
            self.num_heads,
            dropout=self.attention_dropout_p,
            batch_first=True,
        )
        self.norm1 = torch.nn.LayerNorm(self.d_model)
        self.norm2 = torch.nn.LayerNorm(self.d_model)
        self.dropout = torch.nn.Dropout(self.ffn_dropout_p)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(self.d_model, self.d_ff),
            get_activation_module(self.activation),
            torch.nn.Dropout(self.ffn_dropout_p),
            torch.nn.Linear(self.d_ff, self.d_model),
        )
        self._build_model()
        self.trainable = True

    def _build_model(self) -> None:
        """Assemble the aggregate module registered for parameters/checkpoints.

        When an ``ffn_node`` is attached its parameters replace the internal dense
        ``ffn`` (which is unused at runtime), so the dense weights are neither
        trained nor persisted. The child ``ffn_node`` is persisted separately via
        the child-node storage machinery, so it is excluded here.
        """

        modules: dict[str, torch.nn.Module] = {
            "self_attn": self.self_attn,
            "norm1": self.norm1,
            "norm2": self.norm2,
            "dropout": self.dropout,
        }
        if self.ffn_node is None:
            modules["ffn"] = self.ffn
        self.model = torch.nn.ModuleDict(modules)

    def clone_shared_attrs(self) -> list[str]:
        """Keep the attached FFN child shared (by reference) when cloning."""

        return ["ffn_node"]

    def child_nodes(self) -> list[Node]:
        """Return the attached MoE FFN node as a persisted child, if any."""

        return [self.ffn_node] if self.ffn_node is not None else []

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
        """Rebuild an encoder layer and re-attach its persisted FFN child."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        ffn_node = children[0] if children else None
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            num_heads=int(payload["num_heads"]),
            d_ff=int(payload["d_ff"]),
            attention_dropout_p=float(payload.get("attention_dropout_p", 0.0)),
            ffn_dropout_p=float(payload.get("ffn_dropout_p", 0.0)),
            activation=validate_activation_name(payload.get("activation", "relu")),
            ffn_node=ffn_node,
        )

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted encoder layer configuration."""

        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "attention_dropout_p": self.attention_dropout_p,
            "ffn_dropout_p": self.ffn_dropout_p,
            "activation": self.activation,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> EncoderLayer:
        """Create an encoder layer from persisted configuration."""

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
        """Configure from hidden states and an optional padding-mask schema."""

        if len(input_schemas) not in {1, 2}:
            raise ValueError(
                f"EncoderLayer {self.name!r} expected 1 or 2 input schemas, "
                f"got {len(input_schemas)}"
            )
        hidden_schema = ensure_int_list(input_schemas[0])
        seq_len = hidden_schema[0] if len(hidden_schema) == 2 else None
        # Optional pad_mask [T] must agree with the sequence length.
        if len(input_schemas) >= 2:
            pad_schema = ensure_int_list(input_schemas[1])
            if len(pad_schema) != 1 or (
                -1 not in pad_schema and seq_len is not None and pad_schema[0] != seq_len
            ):
                raise ValueError(
                    f"EncoderLayer {self.name!r} expected pad_mask schema [{seq_len}], "
                    f"got {pad_schema}"
                )
        return [self.configure_from_schema(hidden_schema)]

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve hidden-state schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(f"EncoderLayer {self.name!r} expected [T, {self.d_model}], got {schema}")
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor, pad_mask: Tensor | None = None) -> tuple[Tensor, ...]:
        """Apply encoder self-attention and FFN."""

        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=pad_mask, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        if self.ffn_node is None:
            ffn_out = self.ffn(x)
        else:
            if isinstance(self.ffn_node, SparseTop2MoELayerNode):
                ffn_value = self.ffn_node(x, pad_mask)
            else:
                ffn_value = self.ffn_node(x)
            ffn_out = ffn_value[0] if isinstance(ffn_value, tuple) else ffn_value
        return (self.norm2(x + self.dropout(ffn_out)),)


class CausalEncoderLayer(EncoderLayer):
    """Transformer encoder layer with causal self-attention masking."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create a causal encoder layer."""

        super().__init__(*args, **kwargs)
        self.type = "causal_encoder_layer"

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from hidden states and optional padding and causal masks."""

        if len(input_schemas) not in {1, 2, 3}:
            raise ValueError(
                f"CausalEncoderLayer {self.name!r} expected 1 to 3 input schemas, "
                f"got {len(input_schemas)}"
            )
        if len(input_schemas) == 3:
            hidden_schema = ensure_int_list(input_schemas[0])
            seq_len = hidden_schema[0] if len(hidden_schema) == 2 else None
            causal_schema = ensure_int_list(input_schemas[2])
            if len(causal_schema) != 2 or (
                -1 not in causal_schema
                and seq_len is not None
                and causal_schema != [seq_len, seq_len]
            ):
                raise ValueError(
                    f"CausalEncoderLayer {self.name!r} expected causal_mask schema "
                    f"[{seq_len}, {seq_len}], got {causal_schema}"
                )
        return super().configure_from_schemas(input_schemas[:2])

    def __call__(
        self,
        x: Tensor,
        pad_mask: Tensor | None = None,
        causal_mask: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Apply causal self-attention and FFN."""

        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=pad_mask,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        if self.ffn_node is None:
            ffn_out = self.ffn(x)
        else:
            if isinstance(self.ffn_node, SparseTop2MoELayerNode):
                ffn_value = self.ffn_node(x, pad_mask)
            else:
                ffn_value = self.ffn_node(x)
            ffn_out = ffn_value[0] if isinstance(ffn_value, tuple) else ffn_value
        return (self.norm2(x + self.dropout(ffn_out)),)


class DecoderLayer(Node):
    """Transformer decoder layer with self-attention, cross-attention, and FFN."""

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attention_dropout_p: float = 0.0,
        ffn_dropout_p: float = 0.0,
        activation: Literal["relu", "gelu"] = "relu",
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
            raise ValueError(
                f"DecoderLayer {self.name!r} expected 5 input schemas, "
                f"got {len(input_schemas)}"
            )
        target_schema = ensure_int_list(input_schemas[0])
        tgt_len = target_schema[0] if len(target_schema) == 2 else None
        # tgt_pad_mask [T]
        if len(input_schemas) >= 2:
            tgt_pad_schema = ensure_int_list(input_schemas[1])
            if len(tgt_pad_schema) != 1 or (
                -1 not in tgt_pad_schema and tgt_len is not None and tgt_pad_schema[0] != tgt_len
            ):
                raise ValueError(
                    f"DecoderLayer {self.name!r} expected tgt_pad_mask schema [{tgt_len}], "
                    f"got {tgt_pad_schema}"
                )
        # memory [S, d_model]
        if len(input_schemas) >= 3:
            memory_schema = ensure_int_list(input_schemas[2])
            if len(memory_schema) != 2 or memory_schema[1] != self.d_model:
                raise ValueError(
                    f"DecoderLayer {self.name!r} expected memory schema [S, {self.d_model}], "
                    f"got {memory_schema}"
                )
            src_len = memory_schema[0]
            # memory_pad_mask [S]
            if len(input_schemas) >= 4:
                mem_pad_schema = ensure_int_list(input_schemas[3])
                if len(mem_pad_schema) != 1 or (
                    -1 not in mem_pad_schema and mem_pad_schema[0] != src_len
                ):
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
        """Apply decoder attention and FFN."""

        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=tgt_pad_mask,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        cross_out, _ = self.cross_attn(
            x,
            memory,
            memory,
            key_padding_mask=memory_pad_mask,
            need_weights=False,
        )
        x = self.norm2(x + self.dropout(cross_out))
        return (self.norm3(x + self.dropout(self.ffn(x))),)


__all__ = ["CausalEncoderLayer", "DecoderLayer", "EncoderLayer", "FeedForwardBlock"]
