from __future__ import annotations

from typing import Any, Literal
import torch
from torch import Tensor

from neubau.node_types.base_node import (
    Node,
    Schema,
    Schemas,
    validate_batch_sequence_mask,
    validate_causal_mask,
)
from neubau.utils import ensure_int_list, get_activation_module, validate_activation_name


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
    """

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
        norm_first: bool = False,
        residual_dropout_p: float | None = None,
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
        self.norm_first = bool(norm_first)
        self.residual_dropout_p = None if residual_dropout_p is None else float(residual_dropout_p)
        self.self_attn = torch.nn.MultiheadAttention(
            self.d_model,
            self.num_heads,
            dropout=self.attention_dropout_p,
            batch_first=True,
        )
        self.norm1 = torch.nn.LayerNorm(self.d_model)
        self.norm2 = torch.nn.LayerNorm(self.d_model)
        # Residual dropout on both sub-layer outputs
        self.dropout = torch.nn.Dropout(
            self.ffn_dropout_p if self.residual_dropout_p is None else self.residual_dropout_p
        )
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

    def shared_node_attribute_names(self) -> list[str]:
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
            norm_first=bool(payload.get("norm_first", False)),
            residual_dropout_p=payload.get("residual_dropout_p"),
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
            "norm_first": self.norm_first,
            "residual_dropout_p": self.residual_dropout_p,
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
            norm_first=bool(payload.get("norm_first", False)),
            residual_dropout_p=payload.get("residual_dropout_p"),
        )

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

    def _self_attention(self, x: Tensor, pad_mask: Tensor | None, attn_mask: Tensor | None = None) -> Tensor:
        """Apply self-attention; a query row with no visible key gets a zero output.

        ``pad_mask`` is a boolean ``(B, T)`` mask (True marks padding) and ``attn_mask`` a
        boolean ``(T, T)`` mask (True blocks a key). A query whose keys are all masked,
        such as a padded position of a left-padded or fully padded sequence, would take
        a softmax over only ``-inf``; the ``MultiheadAttention`` fast path (eval mode
        without gradients) returns NaN for it.
        Such rows attend to every key instead and their output is replaced by zeros, so
        no path produces NaN and rows with a visible key get the same result as before.
        """

        # Validate inputs
        if pad_mask is not None:
            validate_batch_sequence_mask(
                pad_mask,
                name="pad_mask",
                batch_size=int(x.shape[0]),
                seq_len=int(x.shape[1]),
            )

        # Unmask every key for query rows that would otherwise see none
        key_padding_mask: Tensor | None = None
        merged_mask: Tensor | None = None
        if attn_mask is None:
            if pad_mask is None:
                attn_out, _ = self.self_attn(x, x, x, need_weights=False)
                return attn_out
            empty_rows = pad_mask.all(dim=-1, keepdim=True)  # (B, 1): fully padded sequences
            key_padding_mask = pad_mask & ~empty_rows
        else:
            blocked = attn_mask.unsqueeze(0)
            if pad_mask is not None:
                blocked = blocked | pad_mask.unsqueeze(1)  # (B, T, T)
            empty_rows = blocked.all(dim=-1)  # (B, T), or (1, T) without a pad mask
            blocked = blocked & ~empty_rows.unsqueeze(-1)
            # MultiheadAttention takes a per-sample mask as (B * num_heads, T, T); it builds a
            # mask of that size itself when it merges a pad mask with an attention mask.
            merged_mask = blocked[0] if pad_mask is None else blocked.repeat_interleave(self.num_heads, dim=0)

        # Core computation
        attn_out, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            attn_mask=merged_mask,
            need_weights=False,
        )
        return attn_out.masked_fill(empty_rows.unsqueeze(-1), 0.0)

    def _feed_forward(self, x: Tensor, pad_mask: Tensor | None) -> Tensor:
        """Apply the attached ``ffn_node`` or, without one, the dense FFN."""

        if self.ffn_node is None:
            return self.ffn(x)
        ffn_value = self.ffn_node(x, pad_mask)
        return ffn_value[0] if isinstance(ffn_value, tuple) else ffn_value

    def _encode(self, x: Tensor, pad_mask: Tensor | None, attn_mask: Tensor | None = None) -> Tensor:
        """Apply the attention and FFN sub-layers with the configured norm placement."""

        if self.norm_first:
            x = x + self.dropout(self._self_attention(self.norm1(x), pad_mask, attn_mask))
            return x + self.dropout(self._feed_forward(self.norm2(x), pad_mask))
        x = self.norm1(x + self.dropout(self._self_attention(x, pad_mask, attn_mask)))
        return self.norm2(x + self.dropout(self._feed_forward(x, pad_mask)))

    def __call__(self, x: Tensor, pad_mask: Tensor | None = None) -> tuple[Tensor, ...]:
        """Apply encoder self-attention and FFN."""

        return (self._encode(x, pad_mask),)


class CausalEncoderLayer(EncoderLayer):
    """Transformer encoder layer with causal self-attention masking.

    Takes the same options as :class:`EncoderLayer`, including ``norm_first`` and
    ``residual_dropout_p``, and adds a required ``(T, T)`` causal-mask input port.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create a causal encoder layer."""

        super().__init__(*args, **kwargs)
        self.type = "causal_encoder_layer"

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from hidden states, padding mask, and causal mask."""

        if len(input_schemas) != 3:
            raise ValueError(f"CausalEncoderLayer {self.name!r} expected 3 input schemas, " f"got {len(input_schemas)}")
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
        output_schemas = super().configure_from_schemas(schemas[:2])
        self.input_schema = None
        self.input_schemas = schemas
        return output_schemas

    def __call__(  # type: ignore[override]
        self,
        x: Tensor,
        pad_mask: Tensor,
        causal_mask: Tensor,
    ) -> tuple[Tensor, ...]:
        """Apply causal self-attention and FFN."""

        validate_causal_mask(causal_mask, tgt_len=int(x.shape[1]))
        return (self._encode(x, pad_mask, causal_mask),)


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
