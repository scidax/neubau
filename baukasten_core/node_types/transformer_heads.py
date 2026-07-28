from __future__ import annotations

from typing import Any, Literal, cast
import torch
from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.node_types.embeddings import EmbeddingNode
from baukasten_core.utils import ensure_int_list


AdapterType = Literal["linear", "residual_linear"]


class MultiTokenPredictionHeadNode(Node):
    """Adapt hidden states before tied vocabulary projection.

    A multi-token prediction head predicts the token ``offset`` positions ahead:
    position ``t`` of the returned logits corresponds to predicting the target
    token at ``t + offset``. The hidden states are rolled left by ``offset - 1``
    relative to the standard next-token head (``offset == 1``) so every head's
    output positions align to the same base label sequence, shifted per head.
    Positions that would read past the sequence end are zeroed and should be
    masked out by the loss.
    """

    def __init__(
        self,
        name: str,
        *,
        embedding_node: EmbeddingNode | None = None,
        d_model: int,
        adapter_hidden_dim: int,
        adapter_type: AdapterType = "residual_linear",
        offset: int = 1,
    ) -> None:
        """Create a multi-token prediction head predicting ``offset`` tokens ahead."""

        super().__init__(name=name)
        self.type = "multi_token_prediction_head"
        self.embedding_node = embedding_node
        self.d_model = int(d_model)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        self.adapter_type = str(adapter_type)
        self.offset = int(offset)
        if self.offset < 1:
            raise ValueError(f"offset must be >= 1, got {self.offset}")
        if self.adapter_type not in {"linear", "residual_linear"}:
            raise ValueError(
                f"adapter_type must be 'linear' or 'residual_linear', got {adapter_type!r}"
            )
        self.model = torch.nn.Sequential(
            torch.nn.Linear(self.d_model, self.adapter_hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(self.adapter_hidden_dim, self.d_model),
        )
        self.trainable = True

    def child_nodes(self) -> list[Node]:
        """Return the tied embedding as a child so it persists and moves together."""

        return [self.embedding_node] if self.embedding_node is not None else []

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
        """Return persisted MTP head configuration."""

        if self.embedding_node is None:
            raise ValueError(f"MultiTokenPredictionHeadNode {self.name!r} has no embedding_node")
        return {
            "d_model": self.d_model,
            "adapter_hidden_dim": self.adapter_hidden_dim,
            "adapter_type": self.adapter_type,
            "offset": self.offset,
        }

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any = None,
        node_cache: dict[str, Any] | None = None,
        child_nodes: list[Node] | None = None,
    ) -> MultiTokenPredictionHeadNode:
        """Rebuild an MTP head from its reconstructed embedding child."""

        _ = parts_dir, node_cache
        children = list(child_nodes or [])
        if not children:
            raise ValueError("MultiTokenPredictionHeadNode persisted payload missing embedding child")
        embedding_node = children[0]
        if not isinstance(embedding_node, EmbeddingNode):
            raise ValueError("MultiTokenPredictionHeadNode child must be an EmbeddingNode")
        return cls(
            name=name,
            embedding_node=embedding_node,
            d_model=int(payload["d_model"]),
            adapter_hidden_dim=int(payload["adapter_hidden_dim"]),
            adapter_type=cast(AdapterType, str(payload["adapter_type"])),
            offset=int(payload.get("offset", 1)),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Infer logits schema from hidden-state schema."""

        if self.embedding_node is None:
            raise ValueError(f"MultiTokenPredictionHeadNode {self.name!r} has no embedding_node")
        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(
                f"MultiTokenPredictionHeadNode {self.name!r} expected [T, {self.d_model}], "
                f"got {schema}"
            )
        output_schema = [schema[0], self.embedding_node.vocab_size]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Adapt hidden states and project to vocabulary logits ``offset`` ahead."""

        if self.embedding_node is None or self.embedding_node.model is None:
            raise ValueError(f"MultiTokenPredictionHeadNode {self.name!r} has no embedding model")
        if self.model is None:
            raise ValueError(f"MultiTokenPredictionHeadNode {self.name!r} has no adapter")
        # Roll hidden states so position t predicts token t + offset. The extra
        # shift beyond the standard next-token head is (offset - 1); trailing
        # positions with no valid target are zeroed for the loss to mask.
        extra_shift = self.offset - 1
        if extra_shift > 0:
            seq_len = x.shape[1]
            if extra_shift >= seq_len:
                x = torch.zeros_like(x)
            else:
                shifted = torch.zeros_like(x)
                shifted[:, : seq_len - extra_shift] = x[:, extra_shift:]
                x = shifted
        adapted = self.model(x)
        if self.adapter_type == "residual_linear":
            adapted = adapted + x
        embedding = cast(torch.nn.Embedding, self.embedding_node.model)
        logits = torch.nn.functional.linear(adapted, embedding.weight)
        return (logits,)


__all__ = ["MultiTokenPredictionHeadNode"]
