from __future__ import annotations

from typing import Any, cast
import math
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list


class EmbeddingNode(Node):
    """Embed token ids shaped `(batch, seq_len)` into dense vectors."""

    def __init__(
        self,
        name: str,
        *,
        vocab_size: int,
        d_model: int,
        padding_idx: int = 0,
        scale: bool = True,
    ) -> None:
        """Create a token embedding node."""

        super().__init__(name=name)
        self.type = "embedding"
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.padding_idx = int(padding_idx)
        self.scale = bool(scale)
        self.model = torch.nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.padding_idx)
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted embedding configuration."""

        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "padding_idx": self.padding_idx,
            "scale": self.scale,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> EmbeddingNode:
        """Create an embedding node from persisted configuration."""

        for key in ("vocab_size", "d_model", "padding_idx", "scale"):
            if key not in payload:
                raise ValueError(f"EmbeddingNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            vocab_size=int(payload["vocab_size"]),
            d_model=int(payload["d_model"]),
            padding_idx=int(payload["padding_idx"]),
            scale=bool(payload["scale"]),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer `(seq_len, d_model)` output schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 1:
            raise ValueError(f"EmbeddingNode {self.name!r} expected [seq_len], got {schema}")
        output_schema = [schema[0], self.d_model]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, token_ids: Tensor) -> tuple[Tensor, ...]:
        """Embed token ids."""

        if self.model is None:
            raise ValueError(f"EmbeddingNode {self.name!r} has no model")
        if token_ids.dtype != torch.long:
            raise ValueError(f"EmbeddingNode {self.name!r} expected long ids, got {token_ids.dtype}")
        output = self.model(token_ids)
        if self.scale:
            output = output * math.sqrt(float(self.d_model))
        return (output,)


class PositionalEncodingNode(Node):
    """Add sinusoidal positional encodings to token embeddings."""

    def __init__(self, name: str, *, d_model: int, max_len: int = 5000, dropout_p: float = 0.0) -> None:
        """Create a positional encoding node."""

        super().__init__(name=name)
        self.type = "positional_encoding"
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.dropout_p = float(dropout_p)
        position = torch.arange(self.max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / self.d_model)
        )
        encoding = torch.zeros(self.max_len, self.d_model)
        encoding[:, 0::2] = torch.sin(position * div_term)
        if self.d_model > 1:
            encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
        self.model = torch.nn.Dropout(p=self.dropout_p)
        self.model.register_buffer("pe", encoding.unsqueeze(0), persistent=False)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted positional encoding configuration."""

        return {"d_model": self.d_model, "max_len": self.max_len, "dropout_p": self.dropout_p}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> PositionalEncodingNode:
        """Create positional encoding from persisted configuration."""

        for key in ("d_model", "max_len", "dropout_p"):
            if key not in payload:
                raise ValueError(f"PositionalEncodingNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            max_len=int(payload["max_len"]),
            dropout_p=float(payload["dropout_p"]),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve `(seq_len, d_model)` schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} expected [seq_len, {self.d_model}], "
                f"got {schema}"
            )
        if schema[0] > self.max_len:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} max_len {self.max_len} < {schema[0]}"
            )
        return super().configure_from_schema(schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Add positional encodings."""

        if self.model is None:
            raise ValueError(f"PositionalEncodingNode {self.name!r} has no model")
        pe = getattr(self.model, "pe")
        return (self.model(x + pe[:, : x.shape[1], :].to(device=x.device, dtype=x.dtype)),)


class TiedTokenProjectionNode(Node):
    """Project hidden states to vocabulary logits using embedding weights."""

    def __init__(
        self,
        name: str,
        *,
        embedding_node: EmbeddingNode | None = None,
        d_model: int | None = None,
    ) -> None:
        """Create a tied token projection."""

        super().__init__(name=name)
        self.type = "tied_token_projection"
        self.embedding_node = embedding_node
        self.d_model = int(d_model) if d_model is not None else None

    def child_nodes(self) -> list[Node]:
        """Return the tied embedding as a child so it persists and moves together."""

        return [self.embedding_node] if self.embedding_node is not None else []

    def include_own_parameters_with_children(self) -> bool:
        """The projection reuses the embedding weight and owns no parameters."""

        return False

    def clone_shared_attrs(self) -> list[str]:
        """Keep the tied embedding node shared (by reference) when cloning."""

        return ["embedding_node"]

    def rebind_shared_nodes(self, nodes_by_object_id: dict[str, Node]) -> None:
        """Adopt the network's canonical embedding instance if present."""

        if self.embedding_node is None:
            return
        canonical = nodes_by_object_id.get(self.embedding_node.object_id)
        if canonical is not None:
            self.embedding_node = cast(EmbeddingNode, canonical)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted tied projection configuration."""

        if self.embedding_node is None or self.d_model is None:
            raise ValueError(f"TiedTokenProjectionNode {self.name!r} is missing embedding metadata")
        return {"d_model": self.d_model}

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any = None,
        node_cache: dict[str, Node] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> TiedTokenProjectionNode:
        """Rebuild a tied projection from its reconstructed embedding child."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("TiedTokenProjectionNode persisted payload missing embedding child")
        embedding_node = children[0]
        if not isinstance(embedding_node, EmbeddingNode):
            raise ValueError("TiedTokenProjectionNode child must be an EmbeddingNode")
        return cls(
            name=name,
            embedding_node=embedding_node,
            d_model=int(payload.get("d_model", embedding_node.d_model)),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer `(seq_len, vocab_size)` logits schema."""

        if self.embedding_node is None:
            raise ValueError(f"TiedTokenProjectionNode {self.name!r} has no embedding_node")
        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.embedding_node.d_model:
            raise ValueError(
                f"TiedTokenProjectionNode {self.name!r} expected [seq_len, d_model], got {schema}"
            )
        output_schema = [schema[0], self.embedding_node.vocab_size]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply tied vocabulary projection."""

        if self.embedding_node is None or self.embedding_node.model is None:
            raise ValueError(f"TiedTokenProjectionNode {self.name!r} has no embedding model")
        embedding = cast(torch.nn.Embedding, self.embedding_node.model)
        return (torch.nn.functional.linear(x, embedding.weight),)


__all__ = ["EmbeddingNode", "PositionalEncodingNode", "TiedTokenProjectionNode"]
