from __future__ import annotations

from dataclasses import dataclass

from neubau.constants import WILDCARD_DIM
from neubau.builders.transformer_parts import (
    build_transformer_body_nodes,
    ensure_required_seq2seq_body_nodes,
)
from neubau.network import Network
from neubau.node_types import (
    EmbeddingNode,
    FullyConnectedNode,
    InputNode,
    Node,
    OutputNode,
)


@dataclass(frozen=True, slots=True)
class MultitaskTrainingTask:
    """Per-task configuration for shared-body seq2seq builders.

    Each task declares its own source and target vocabulary sizes and a task
    name used to namespace task-local nodes.
    """

    task_name: str
    src_vocab_size: int
    tgt_vocab_size: int


@dataclass(frozen=True, slots=True)
class Seq2SeqTransformerNodeNames:
    """Semantic node names for a seq2seq Transformer network.

    This lets callers restore or customise a network using descriptive node
    names instead of the default builder-generated names.
    """

    src_ids: str
    tgt_in_ids: str
    src_pad_mask: str
    tgt_pad_mask: str
    causal_mask: str
    src_emb: str
    tgt_emb: str
    src_pos: str
    tgt_pos: str
    encoder_layers: tuple[str, ...]
    decoder_layers: tuple[str, ...]
    proj: str
    logits: str


def _task_node_name(*, base_name: str, task_name: str | None) -> str:
    """Return a task-local node name with an optional task suffix."""

    if task_name is None:
        return base_name
    return f"{base_name}_{task_name}"


def _ordered_layer_names(body_nodes: dict[str, Node], *, prefix: str) -> tuple[str, ...]:
    """Return matching body node names in mapping insertion order."""

    return tuple(node.name for node in body_nodes.values() if node.name.startswith(prefix))


def _resolve_seq2seq_node_names(
    *,
    task_name: str | None,
    body_nodes: dict[str, Node] | None = None,
    node_names: Seq2SeqTransformerNodeNames | None = None,
) -> Seq2SeqTransformerNodeNames:
    """Resolve the semantic node names used to build or wire a seq2seq graph."""

    if node_names is not None:
        return node_names

    resolved_body_nodes = body_nodes or {}
    return Seq2SeqTransformerNodeNames(
        src_ids=_task_node_name(base_name="src_ids", task_name=task_name),
        tgt_in_ids=_task_node_name(base_name="tgt_in_ids", task_name=task_name),
        src_pad_mask=_task_node_name(base_name="src_pad_mask", task_name=task_name),
        tgt_pad_mask=_task_node_name(base_name="tgt_pad_mask", task_name=task_name),
        causal_mask=_task_node_name(base_name="causal_mask", task_name=task_name),
        src_emb=_task_node_name(base_name="src_emb", task_name=task_name),
        tgt_emb=_task_node_name(base_name="tgt_emb", task_name=task_name),
        src_pos="src_pos",
        tgt_pos="tgt_pos",
        encoder_layers=_ordered_layer_names(resolved_body_nodes, prefix="enc_"),
        decoder_layers=_ordered_layer_names(resolved_body_nodes, prefix="dec_"),
        proj=_task_node_name(base_name="proj", task_name=task_name),
        logits=_task_node_name(base_name="logits", task_name=task_name),
    )


def _validate_layer_names_present(layer_names: tuple[str, ...], *, label: str) -> None:
    """Validate that at least one layer name is available for wiring."""

    if not layer_names:
        raise ValueError(f"body_nodes must include at least one {label} layer")


def _build_seq2seq_task_nodes(
    *,
    src_vocab_size: int,
    tgt_vocab_size: int,
    d_model: int,
    node_names: Seq2SeqTransformerNodeNames,
    task_nodes: dict[str, Node] | None = None,
    padding_idx: int | None = None,
) -> dict[str, Node]:
    """Build task-local inputs, embeddings, projection, and output nodes."""

    nodes = {} if task_nodes is None else {node.name: node for node in task_nodes.values()}

    # Ensure required task-local I/O nodes exist. Token id and pad-mask inputs
    # carry a batch axis with a dynamic sequence length (WILDCARD_DIM).
    for input_name in (
        node_names.src_ids,
        node_names.tgt_in_ids,
        node_names.src_pad_mask,
        node_names.tgt_pad_mask,
    ):
        nodes.setdefault(input_name, InputNode(name=input_name, schema=[WILDCARD_DIM]))
    nodes.setdefault(
        node_names.causal_mask,
        InputNode(
            name=node_names.causal_mask,
            schema=[WILDCARD_DIM, WILDCARD_DIM],
        ),
    )

    node_specs: tuple[tuple[str, Node], ...] = (
        (
            node_names.src_emb,
            EmbeddingNode(
                name=node_names.src_emb,
                vocab_size=int(src_vocab_size),
                d_model=int(d_model),
                padding_idx=padding_idx,
            ),
        ),
        (
            node_names.tgt_emb,
            EmbeddingNode(
                name=node_names.tgt_emb,
                vocab_size=int(tgt_vocab_size),
                d_model=int(d_model),
                padding_idx=padding_idx,
            ),
        ),
        (
            node_names.proj,
            FullyConnectedNode(
                name=node_names.proj,
                in_features=int(d_model),
                out_features=int(tgt_vocab_size),
                bias=True,
            ),
        ),
        (
            node_names.logits,
            OutputNode(name=node_names.logits, schema=None),
        ),
    )
    for node_name, node in node_specs:
        nodes.setdefault(node_name, node)

    return nodes


def _link_seq2seq_network(
    *,
    network: Network,
    node_names: Seq2SeqTransformerNodeNames,
) -> None:
    """Wire task-local nodes through a shared or partially shared body."""

    _validate_layer_names_present(node_names.encoder_layers, label="encoder")
    _validate_layer_names_present(node_names.decoder_layers, label="decoder")

    # Wire encoder stack
    network.link(node_names.src_ids, node_names.src_emb)
    network.link(node_names.src_emb, node_names.src_pos)

    previous_name = node_names.src_pos
    for encoder_name in node_names.encoder_layers:
        network.link(previous_name, encoder_name, input_index=0)
        network.link(node_names.src_pad_mask, encoder_name, input_index=1)
        previous_name = encoder_name
    memory_name = previous_name

    # Wire decoder stack
    network.link(node_names.tgt_in_ids, node_names.tgt_emb)
    network.link(node_names.tgt_emb, node_names.tgt_pos)

    previous_name = node_names.tgt_pos
    for decoder_name in node_names.decoder_layers:
        network.link(previous_name, decoder_name, input_index=0)
        network.link(node_names.tgt_pad_mask, decoder_name, input_index=1)
        network.link(memory_name, decoder_name, input_index=2)
        network.link(node_names.src_pad_mask, decoder_name, input_index=3)
        network.link(node_names.causal_mask, decoder_name, input_index=4)
        previous_name = decoder_name

    # Wire projection and output
    network.link(previous_name, node_names.proj)
    network.link(node_names.proj, node_names.logits)


def build_seq2seq_transformer_network_from_body(
    *,
    name: str,
    src_vocab_size: int,
    tgt_vocab_size: int,
    body_nodes: dict[str, Node],
    task_nodes: dict[str, Node] | None = None,
    node_names: Seq2SeqTransformerNodeNames | None = None,
    d_model: int = 32,
    max_len: int = 32,
    padding_idx: int | None = None,
) -> Network:
    """Build a seq2seq Transformer network from a supplied body.

    Missing required non-trainable body nodes are recreated automatically;
    trainable encoder and decoder layers must already be present. ``padding_idx`` is
    passed to the source and target embeddings this function creates (default: no padding
    token); embeddings given in ``task_nodes`` keep their own.
    """

    resolved_node_names = _resolve_seq2seq_node_names(
        task_name=None,
        body_nodes=body_nodes,
        node_names=node_names,
    )
    completed_body = ensure_required_seq2seq_body_nodes(
        body_nodes=body_nodes,
        d_model=int(d_model),
        max_len=int(max_len),
        src_pos_name=resolved_node_names.src_pos,
        tgt_pos_name=resolved_node_names.tgt_pos,
        encoder_layer_names=resolved_node_names.encoder_layers,
        decoder_layer_names=resolved_node_names.decoder_layers,
    )
    resolved_task_nodes = _build_seq2seq_task_nodes(
        src_vocab_size=int(src_vocab_size),
        tgt_vocab_size=int(tgt_vocab_size),
        d_model=int(d_model),
        node_names=resolved_node_names,
        task_nodes=task_nodes,
        padding_idx=padding_idx,
    )

    nodes = {**completed_body, **resolved_task_nodes}
    network = Network(name=name, nodes=nodes)
    _link_seq2seq_network(network=network, node_names=resolved_node_names)
    return network


def build_seq2seq_transformer_network(
    *,
    name: str,
    src_vocab_size: int,
    tgt_vocab_size: int,
    d_model: int = 32,
    num_heads: int = 4,
    d_ff: int = 64,
    dropout_p: float = 0.0,
    num_encoder_layers: int = 1,
    num_decoder_layers: int = 1,
    max_len: int = 32,
    padding_idx: int | None = None,
) -> Network:
    """Build an encoder-decoder Transformer network for seq2seq tasks.

    The returned network expects ``src_ids``, ``tgt_in_ids``, pad masks, and a
    causal mask, and returns ``logits`` shaped ``(B, T, tgt_vocab_size)``. ``padding_idx``
    is passed to the source and target embeddings (default: no padding token).
    """

    body_nodes = build_transformer_body_nodes(
        d_model=int(d_model),
        num_heads=int(num_heads),
        d_ff=int(d_ff),
        attention_dropout_p=float(dropout_p),
        ffn_dropout_p=float(dropout_p),
        num_encoder_layers=int(num_encoder_layers),
        num_decoder_layers=int(num_decoder_layers),
        max_len=int(max_len),
    )
    return build_seq2seq_transformer_network_from_body(
        name=name,
        src_vocab_size=int(src_vocab_size),
        tgt_vocab_size=int(tgt_vocab_size),
        body_nodes=body_nodes,
        d_model=int(d_model),
        max_len=int(max_len),
        padding_idx=padding_idx,
    )


def build_multitask_seq2seq_transformer_networks(
    *,
    tasks: list[MultitaskTrainingTask],
    d_model: int = 32,
    num_heads: int = 4,
    d_ff: int = 64,
    dropout_p: float = 0.0,
    num_encoder_layers: int = 1,
    num_decoder_layers: int = 1,
    max_len: int = 32,
    padding_idx: int | None = None,
) -> dict[str, Network]:
    """Build multiple seq2seq Transformer networks sharing one common body.

    All tasks share positional encodings plus encoder and decoder layers while
    keeping task-local inputs, embeddings, projection, and output nodes. Shared
    body node objects are reused by identity across the returned networks. ``padding_idx``
    is passed to every task's embeddings (default: no padding token).
    """

    if not tasks:
        raise ValueError("tasks must not be empty")

    body_nodes = build_transformer_body_nodes(
        d_model=int(d_model),
        num_heads=int(num_heads),
        d_ff=int(d_ff),
        attention_dropout_p=float(dropout_p),
        ffn_dropout_p=float(dropout_p),
        num_encoder_layers=int(num_encoder_layers),
        num_decoder_layers=int(num_decoder_layers),
        max_len=int(max_len),
    )

    networks: dict[str, Network] = {}
    for task in tasks:
        resolved_node_names = _resolve_seq2seq_node_names(
            task_name=task.task_name,
            body_nodes=body_nodes,
        )
        task_nodes = _build_seq2seq_task_nodes(
            src_vocab_size=int(task.src_vocab_size),
            tgt_vocab_size=int(task.tgt_vocab_size),
            d_model=int(d_model),
            node_names=resolved_node_names,
            padding_idx=padding_idx,
        )

        nodes = {
            **{node.name: node for node in body_nodes.values()},
            **task_nodes,
        }
        network = Network(name=task.task_name, nodes=nodes)
        _link_seq2seq_network(network=network, node_names=resolved_node_names)
        networks[task.task_name] = network

    return networks


__all__ = [
    "MultitaskTrainingTask",
    "Seq2SeqTransformerNodeNames",
    "build_multitask_seq2seq_transformer_networks",
    "build_seq2seq_transformer_network",
    "build_seq2seq_transformer_network_from_body",
]
