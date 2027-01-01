from __future__ import annotations

from neubau.node_types import EmbeddingNode, InputNode, Node, PositionalEncodingNode
from neubau.node_types.embeddings import PositionalEncodingKind


def build_text_input_nodes(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    dropout_p: float = 0.0,
    padding_idx: int | None = None,
    prefix: str = "text_",
    positional_encoding: PositionalEncodingKind = "sinusoidal",
    embedding_scale: bool = True,
) -> dict[str, Node]:
    """Build embedding and positional-encoding nodes for token inputs.

    ``positional_encoding`` selects sinusoidal or learned positions; ``embedding_scale``
    multiplies token embeddings by ``sqrt(d_model)`` (GPT-2 does not); ``padding_idx`` names
    a padding token whose embedding starts at zero and is not trained (default: none).
    ``dropout_p`` is the dropout on the sum of token and position embeddings, which the
    positional-encoding node applies (GPT-2's ``embd_pdrop``).
    """

    return {
        f"{prefix}embed": EmbeddingNode(
            name=f"{prefix}embed",
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
            scale=embedding_scale,
        ),
        f"{prefix}pos": PositionalEncodingNode(
            name=f"{prefix}pos",
            d_model=d_model,
            max_len=max_seq_len,
            dropout_p=dropout_p,
            encoding=positional_encoding,
        ),
    }


def build_text_input_group(
    *,
    vocab_size: int,
    d_model: int,
    max_seq_len: int,
    seq_len: int | None = None,
    dropout_p: float = 0.0,
    padding_idx: int | None = None,
    prefix: str = "text_",
    positional_encoding: PositionalEncodingKind = "sinusoidal",
    embedding_scale: bool = True,
    documents: bool = False,
    continuations: bool = False,
) -> dict[str, Node]:
    """Build the raw token input nodes plus embedding/positional-encoding nodes.

    Returns ``input_ids``, ``pad_mask``, ``causal_mask`` inputs sized to ``seq_len``
    (defaulting to ``max_seq_len``) together with the ``{prefix}embed`` and
    ``{prefix}pos`` nodes produced by :func:`build_text_input_nodes`. With ``documents``,
    an optional ``documents`` input as well: an integer document index for rows that pack
    several documents, which :func:`~neubau.builders.build_lm_network` links to the positional
    encoding and the causal layers. A call may leave it out. With ``continuations``, which
    needs ``documents``, an optional ``continuations`` input too, for rows in which several
    continuations follow tokens they share, as the replies to one prompt do: 0 marks a shared
    token and any other number the continuation a token belongs to (see
    :func:`~neubau.utils.document_positions`). A call may leave either out.
    """

    if continuations and not documents:
        raise ValueError(
            "continuations=True needs documents=True: the layers take the continuations on the port after the "
            "document index's"
        )
    effective_len = int(seq_len if seq_len is not None else max_seq_len)
    nodes: dict[str, Node] = {
        "input_ids": InputNode(name="input_ids", schema=[effective_len]),
        "pad_mask": InputNode(name="pad_mask", schema=[effective_len]),
        "causal_mask": InputNode(name="causal_mask", schema=[effective_len, effective_len]),
    }
    if documents:
        nodes["documents"] = InputNode(name="documents", schema=[effective_len], optional=True)
    if continuations:
        nodes["continuations"] = InputNode(name="continuations", schema=[effective_len], optional=True)
    nodes.update(
        build_text_input_nodes(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout_p=dropout_p,
            padding_idx=padding_idx,
            prefix=prefix,
            positional_encoding=positional_encoding,
            embedding_scale=embedding_scale,
        )
    )
    return nodes
