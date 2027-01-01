from __future__ import annotations

from typing import Any, ClassVar, Literal, cast, get_args
import math
from numbers import Integral
import torch
from torch import Tensor

from neubau.node_types.base_node import (
    Node,
    Schema,
    Schemas,
    run_setting,
    validate_documents,
    validate_documents_schema,
    validate_kv_cache,
)
from neubau.utils import document_positions, ensure_int_list

PositionalEncodingKind = Literal["sinusoidal", "learned", "none"]
POSITIONAL_ENCODING_KINDS: tuple[PositionalEncodingKind, ...] = get_args(PositionalEncodingKind)


class EmbeddingNode(Node):
    """Embed token ids shaped `(batch, seq_len)` into dense vectors.

    ``padding_idx`` names a padding token: its vector starts at zero and the lookup gives it
    no gradient, as with ``torch.nn.Embedding(padding_idx=...)``. The default ``None`` treats
    every token id as an ordinary token, as GPT-2 does. neubau marks padding with a pad mask,
    which attention and expert routing use, so a model needs no padding row; in many
    vocabularies token 0 is a real token. A negative ``padding_idx`` counts from the end, as
    in PyTorch. ``scale`` multiplies the vectors by ``sqrt(d_model)``.

    The weights start from a normal distribution with std ``d_model ** -0.5``, so a token's
    vector has length about 1, and about unit size per feature once ``scale`` multiplies it.
    An output head tied to the embedding then starts with scores of moderate size; with the
    standard normal of ``torch.nn.Embedding`` they would grow with ``d_model``.
    """

    def __init__(
        self,
        name: str,
        *,
        vocab_size: int,
        d_model: int,
        padding_idx: int | None = None,
        scale: bool = True,
    ) -> None:
        """Create a token embedding node."""

        super().__init__(name=name)
        self.type = "embedding"
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        if padding_idx is not None and (
            isinstance(padding_idx, bool)
            or not isinstance(padding_idx, Integral)
            or not -self.vocab_size <= padding_idx < self.vocab_size
        ):
            raise ValueError(
                f"EmbeddingNode {self.name!r} padding_idx must be None or an int in "
                f"[-{self.vocab_size}, {self.vocab_size}), got {padding_idx!r}"
            )
        self.padding_idx = None if padding_idx is None else int(padding_idx)
        self.scale = bool(scale)
        self.model = torch.nn.Embedding(self.vocab_size, self.d_model, padding_idx=self.padding_idx)
        # Scale PyTorch's standard normal draw instead of drawing again: the padding row stays
        # zero, and the modules built after this one start from the same random numbers.
        with torch.no_grad():
            self.model.weight.div_(math.sqrt(self.d_model))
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
        """Create an embedding node from persisted configuration.

        Every saved embedding records its ``padding_idx``, so nodes saved by 0.1.0, whose
        default was 0, load with 0.
        """

        for key in ("vocab_size", "d_model", "padding_idx", "scale"):
            if key not in payload:
                raise ValueError(f"EmbeddingNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            vocab_size=int(payload["vocab_size"]),
            d_model=int(payload["d_model"]),
            padding_idx=None if payload["padding_idx"] is None else int(payload["padding_idx"]),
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
    """Add positional encodings to token embeddings shaped `(batch, seq_len, d_model)`.

    ``encoding="sinusoidal"`` (the default) adds the fixed sine/cosine table of the original
    Transformer. It has no parameters, and its table is a non-persistent buffer, so the node
    saves no weights. ``encoding="learned"`` adds a trainable ``(max_len, d_model)`` table,
    looked up by position like GPT-2's ``wpe`` and initialised as GPT-2 does, from a normal
    distribution with std 0.02; its weights are saved with the node. ``encoding="none"`` adds
    nothing, for models whose positions enter elsewhere, such as the rotary positions of their
    attention layers (Llama), or nowhere. In every case dropout with ``dropout_p`` follows the
    addition (GPT-2's ``embd_pdrop``).

    An input longer than ``max_len`` raises a ``ValueError``. Under
    ``torch.compile(..., fullgraph=True)`` PyTorch raises ``torch._dynamo.exc.Unsupported``
    with that error inside instead.

    While a network runs the node with a :class:`~neubau.generation.KVCache` (the run setting
    ``kv_cache``), the positions of each sequence continue from the number of positions the
    cache holds for it, instead of starting at 0.

    An optional second input port takes a document index, an integer ``(batch, seq_len)``
    tensor that gives the document each token belongs to, for rows that hold several documents
    one after another. Positions then start at 0 at each document's first token, so each
    document gets the positions it would get alone (see
    :func:`~neubau.utils.document_positions`). The port takes None as well, as from an
    optional input left out of a call, which counts positions from the start of the row. With a
    key-value cache made with ``documents=True``, positions count from the start of each token's
    document across calls, the cache's last document of each row continuing unless the index
    starts a new one (see :class:`~neubau.generation.KVCache`); other caches refuse a document
    index.

    An optional third input port takes continuations, an integer ``(batch, seq_len)`` tensor for
    rows in which several continuations follow tokens they share, such as the replies to one
    prompt: 0 marks a shared token and any other number the continuation a token belongs to.
    Each continuation's positions then count on from the shared tokens before it, as in a row of
    its own (see :func:`~neubau.utils.document_positions`). Without a document index each row
    is one document. A key-value cache keeps no continuations and refuses them.
    """

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {"kv_cache": None}
    kv_cache = run_setting(
        "kv_cache", validate_kv_cache, "The key-value cache whose lengths the positions continue from, or None."
    )

    def __init__(
        self,
        name: str,
        *,
        d_model: int,
        max_len: int = 5000,
        dropout_p: float = 0.0,
        encoding: PositionalEncodingKind = "sinusoidal",
    ) -> None:
        """Create a positional encoding node."""

        super().__init__(name=name)
        self.type = "positional_encoding"
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.dropout_p = float(dropout_p)
        if encoding not in POSITIONAL_ENCODING_KINDS:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} encoding must be one of "
                f"{list(POSITIONAL_ENCODING_KINDS)}, got {encoding!r}"
            )
        self.encoding: PositionalEncodingKind = encoding

        if self.encoding == "none":
            self.model = torch.nn.Dropout(p=self.dropout_p)
            return
        if self.encoding == "learned":
            position_embedding = torch.nn.Embedding(self.max_len, self.d_model)
            torch.nn.init.normal_(position_embedding.weight, mean=0.0, std=0.02)
            self.model = torch.nn.ModuleDict(
                {"position_embedding": position_embedding, "dropout": torch.nn.Dropout(p=self.dropout_p)}
            )
            self.trainable = True
            return

        position = torch.arange(self.max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d_model)
        )
        encoding_table = torch.zeros(self.max_len, self.d_model)
        encoding_table[:, 0::2] = torch.sin(position * div_term)
        if self.d_model > 1:
            encoding_table[:, 1::2] = torch.cos(position * div_term[: encoding_table[:, 1::2].shape[1]])
        self.model = torch.nn.Dropout(p=self.dropout_p)
        self.model.register_buffer("pe", encoding_table.unsqueeze(0), persistent=False)

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted positional encoding configuration."""

        return {
            "d_model": self.d_model,
            "max_len": self.max_len,
            "dropout_p": self.dropout_p,
            "encoding": self.encoding,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> PositionalEncodingNode:
        """Create positional encoding from persisted configuration.

        Payloads saved by neubau 0.1.0 have no ``encoding`` and load as sinusoidal.
        """

        for key in ("d_model", "max_len", "dropout_p"):
            if key not in payload:
                raise ValueError(f"PositionalEncodingNode payload missing {key!r}: {payload}")
        return cls(
            name=name,
            d_model=int(payload["d_model"]),
            max_len=int(payload["max_len"]),
            dropout_p=float(payload["dropout_p"]),
            encoding=payload.get("encoding", "sinusoidal"),
        )

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Validate and preserve `(seq_len, d_model)` schema."""

        schema = ensure_int_list(input_schema)
        if len(schema) != 2 or schema[1] != self.d_model:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} expected [seq_len, {self.d_model}], " f"got {schema}"
            )
        self._validate_length(schema[0])
        return super().configure_from_schema(schema)

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Configure from the embeddings' schema and, on the optional second and third ports, the ``[seq_len]`` of the document index and of the continuations."""

        if len(input_schemas) not in {1, 2, 3}:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} expected 1 to 3 input schemas, got {len(input_schemas)}"
            )
        schemas = [ensure_int_list(schema) for schema in input_schemas]
        output_schema = self.configure_from_schema(schemas[0])
        if len(schemas) >= 2:
            validate_documents_schema(self, schemas[1], schemas[0][0])
            self.input_schemas = schemas
        if len(schemas) == 3:
            validate_documents_schema(self, schemas[2], schemas[0][0], "continuations")
        return [output_schema]

    def _validate_length(self, seq_len: int) -> None:
        """Raise if an input has more positions than the encoding holds (``max_len``)."""

        if seq_len > self.max_len:
            raise ValueError(
                f"PositionalEncodingNode {self.name!r} encodes at most max_len={self.max_len} positions, "
                f"got an input of length {seq_len}"
            )

    def __call__(
        self, x: Tensor, documents: Tensor | None = None, continuations: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        """Add positional encodings to `x` shaped `(batch, seq_len, d_model)`, counted per document with ``documents`` and per continuation with ``continuations``."""

        if self.model is None:
            raise ValueError(f"PositionalEncodingNode {self.name!r} has no model")
        # A plain comparison, so torch.compile guards on the length instead of specialising it
        self._validate_length(x.shape[1])
        if continuations is not None:
            validate_documents(continuations, batch_size=x.shape[0], seq_len=x.shape[1], name="continuations")
            if self.kv_cache is not None:
                raise ValueError(
                    f"PositionalEncodingNode {self.name!r}: a key-value cache keeps no continuations; run rows "
                    "that share tokens between continuations without a cache"
                )
            if documents is None:
                # One document per row
                documents = torch.zeros_like(continuations)
        if documents is not None:
            validate_documents(documents, batch_size=x.shape[0], seq_len=x.shape[1])
            if self.kv_cache is not None and not self.kv_cache.documents:
                raise ValueError(
                    f"PositionalEncodingNode {self.name!r}: a document index needs a KVCache made with documents=True"
                )
        if self.encoding == "none":
            return (self.model(x),)
        # Positions (batch, seq_len): after those each sequence holds in a key-value cache, or per document
        positions = None
        if self.kv_cache is not None:
            positions = self.kv_cache.positions(x, documents)
        elif documents is not None:
            positions = document_positions(documents, continuations)
        if self.encoding == "learned":
            # Look up one learned vector per position, as GPT-2 does with wpe(arange(seq_len))
            layers = cast(torch.nn.ModuleDict, self.model)
            if positions is None:
                positions = torch.arange(x.shape[1], device=x.device)
            position_embeddings = layers["position_embedding"](positions).to(dtype=x.dtype)
            return (layers["dropout"](x + position_embeddings),)
        pe = getattr(self.model, "pe")
        table = pe[:, : x.shape[1], :] if positions is None else pe[0][positions]
        return (self.model(x + table.to(device=x.device, dtype=x.dtype)),)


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
        """The projection reuses the embedding weight and owns no parameters, unless it is quantised.

        :func:`~neubau.quantization.quantize` with ``tied_heads=True`` gives it a quantised copy of
        the embedding weight as its ``model``.
        """

        return self.model is not None

    def shared_node_attribute_names(self) -> list[str]:
        """Keep the tied embedding node shared (by reference) when cloning."""

        return ["embedding_node"]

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
            raise ValueError(f"TiedTokenProjectionNode {self.name!r} expected [seq_len, d_model], got {schema}")
        output_schema = [schema[0], self.embedding_node.vocab_size]
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = output_schema
        self.output_schemas = [list(output_schema)]
        self.initialized_in_network = True
        return list(output_schema)

    def per_position_inputs(self) -> tuple[int, ...]:
        """The hidden states: each position's logits come from its own hidden state."""

        return (0,)

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        """Apply tied vocabulary projection, or the quantised copy of the embedding weight that quantisation gave it."""

        if self.model is not None:
            return (self.model(x),)
        if self.embedding_node is None or self.embedding_node.model is None:
            raise ValueError(f"TiedTokenProjectionNode {self.name!r} has no embedding model")
        embedding = cast(torch.nn.Embedding, self.embedding_node.model)
        return (torch.nn.functional.linear(x, embedding.weight),)


__all__ = [
    "POSITIONAL_ENCODING_KINDS",
    "EmbeddingNode",
    "PositionalEncodingKind",
    "PositionalEncodingNode",
    "TiedTokenProjectionNode",
]
