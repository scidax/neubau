from __future__ import annotations

from baukasten_core.node_types import EmbeddingNode, Node, PositionalEncodingNode


def build_text_input_nodes(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    dropout_p: float = 0.0,
    padding_idx: int = 0,
    prefix: str = "text_",
) -> dict[str, Node]:
    """Build embedding and positional-encoding nodes for token inputs."""

    return {
        f"{prefix}embed": EmbeddingNode(
            name=f"{prefix}embed",
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
        ),
        f"{prefix}pos": PositionalEncodingNode(
            name=f"{prefix}pos",
            d_model=d_model,
            max_len=max_seq_len,
            dropout_p=dropout_p,
        ),
    }
