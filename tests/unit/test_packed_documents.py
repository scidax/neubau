"""Rows that pack several documents: a document index restarts positions and keeps attention within each document."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from torch import Tensor

import neubau.node_types.transformer_blocks as transformer_blocks
import neubau.sequence_attention as sequence_attention
from neubau import KVCache, Network, generate, load_network, save_network
from neubau.builders import (
    build_causal_body,
    build_lm_network,
    build_multi_token_lm_network,
    build_sparse_topk_causal_encoder_population_nodes,
    build_text_input_group,
)
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_default_multi_token_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.factories.specs import spec_fingerprint
from neubau.node_types import (
    CausalEncoderLayer,
    InputNode,
    LayerNormNode,
    MultiTokenPredictionHeadNode,
    OutputNode,
    PositionalEncodingNode,
    TiedTokenProjectionNode,
)
from neubau.sequence_attention import flex_sequence_attention, sequence_block_mask
from neubau.utils import document_mask, document_positions, make_causal_mask

VOCAB, D_MODEL, MAX_LEN = 50, 32, 16
# Three documents of 5, 7 and 3 tokens, then a padded position
LENGTHS = (5, 7, 3)
LAYOUTS: dict[str, dict[str, Any]] = {
    "learned": {"positional_encoding": "learned"},
    "sinusoidal": {"positional_encoding": "sinusoidal"},
    "rotary_grouped": {"positional_encoding": "none", "rotary": True, "num_kv_heads": 1},
    "right_padded": {"positional_encoding": "learned", "padding_side": "right"},
    "right_padded_rotary": {"positional_encoding": "none", "rotary": True, "padding_side": "right"},
    "window": {"positional_encoding": "learned", "sliding_window": 4},
    "pre_norm_window_right": {
        "positional_encoding": "none",
        "rotary": True,
        "norm_first": True,
        "sliding_window": 3,
        "padding_side": "right",
    },
}


def _lm(
    layout: str = "learned", *, documents: bool = True, population: bool = False, seed: int = 0, **options: Any
) -> Network:
    """Return a small causal language model; ``documents`` gives it the optional document input."""

    layer_options = {**LAYOUTS[layout], **options}
    encoding = layer_options.pop("positional_encoding")
    torch.manual_seed(seed)
    inputs = build_text_input_group(
        vocab_size=VOCAB,
        d_model=D_MODEL,
        max_seq_len=MAX_LEN,
        seq_len=-1,
        dropout_p=0.0,
        positional_encoding=encoding,
        documents=documents,
    )
    body: list[Any]
    if population:
        layers, _ = build_sparse_topk_causal_encoder_population_nodes(
            prefix="text_",
            num_layers=2,
            d_model=D_MODEL,
            num_heads=2,
            d_ff=32,
            num_experts=3,
            capacity_factor=0.0,
            **layer_options,
        )
        body = [*layers, LayerNormNode(name="text_encoder_ln", normalized_shape=D_MODEL)]
    else:
        body = build_causal_body(
            d_model=D_MODEL,
            num_heads=2,
            d_ff=32,
            num_encoder_layers=2,
            attention_dropout_p=0.0,
            ffn_dropout_p=0.0,
            **layer_options,
        )
    head = {
        "lm_head": TiedTokenProjectionNode(name="lm_head", embedding_node=inputs["text_embed"], d_model=D_MODEL),
        "logits": OutputNode(name="logits"),
    }
    lm = build_lm_network(input_nodes=inputs, body_nodes=body, output_head_nodes=head)
    # New attention layers have zero biases, which would hide what a row that sees no key gets
    with torch.no_grad():
        for name, parameter in lm.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.1)
    return lm


def _documents_and_row(seed: int = 1) -> tuple[list[Tensor], dict[str, Tensor]]:
    """Return three documents and the inputs of one row that packs them, with a padded position at its end."""

    generator = torch.Generator().manual_seed(seed)
    documents = [torch.randint(0, VOCAB, (length,), generator=generator) for length in LENGTHS]
    padding = MAX_LEN - sum(LENGTHS)
    row = torch.cat([*documents, torch.zeros(padding, dtype=torch.long)]).unsqueeze(0)
    index = torch.cat([torch.full((length,), number) for number, length in enumerate((*LENGTHS, padding))])
    pad_mask = torch.zeros(1, MAX_LEN, dtype=torch.bool)
    pad_mask[0, sum(LENGTHS) :] = True
    inputs = {
        "input_ids": row,
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(MAX_LEN),
        "documents": index.unsqueeze(0),
    }
    return documents, inputs


def _alone(lm: Network, document: Tensor) -> Tensor:
    length = int(document.shape[0])
    return lm(
        input_ids=document.unsqueeze(0),
        pad_mask=torch.zeros(1, length, dtype=torch.bool),
        causal_mask=make_causal_mask(length),
    )["logits"][0]


def _split(packed: Tensor) -> list[Tensor]:
    """Return the parts of ``packed``, ``(T, ...)``, that belong to the documents of ``LENGTHS``."""

    return list(packed[: sum(LENGTHS)].split(LENGTHS))


def test_document_positions_restart_at_each_document_and_the_mask_blocks_other_documents() -> None:
    documents = torch.tensor([[0, 0, 0, 1, 1, 2], [4, 4, 4, 4, 4, 4]])

    assert document_positions(documents).tolist() == [[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 4, 5]]
    blocked = document_mask(documents)
    assert blocked.shape == (2, 6, 6)
    assert blocked[0, 4].tolist() == [True, True, True, False, False, True]
    assert not blocked[1].any()


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("training", [False, True])
def test_a_packed_row_gives_each_document_the_logits_it_gets_alone(layout: str, training: bool) -> None:
    # Without dropout, training mode computes what eval mode does
    lm = _lm(layout).train(training)
    documents, inputs = _documents_and_row()

    packed = lm(**inputs)["logits"][0]

    for part, document in zip(_split(packed), documents, strict=True):
        torch.testing.assert_close(part, _alone(lm, document), rtol=1e-5, atol=1e-5)
    assert torch.isfinite(packed).all()


@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_population_layers_attend_within_each_document(padding_side: str) -> None:
    lm = _lm(population=True, padding_side=padding_side).eval()
    documents, inputs = _documents_and_row()

    packed = lm(**inputs)["logits"][0]

    for part, document in zip(_split(packed), documents, strict=True):
        torch.testing.assert_close(part, _alone(lm, document), rtol=1e-5, atol=1e-5)


def test_multi_token_networks_link_the_document_index_too() -> None:
    torch.manual_seed(0)
    inputs = build_text_input_group(
        vocab_size=VOCAB, d_model=D_MODEL, max_seq_len=MAX_LEN, seq_len=-1, dropout_p=0.0, documents=True
    )
    body = build_causal_body(
        d_model=D_MODEL, num_heads=2, d_ff=32, num_encoder_layers=2, attention_dropout_p=0.0, ffn_dropout_p=0.0
    )
    heads: dict[str, Any] = {}
    for offset in (1, 2):
        heads[f"mtp_head_{offset}"] = MultiTokenPredictionHeadNode(
            name=f"mtp_head_{offset}",
            embedding_node=inputs["text_embed"],
            d_model=D_MODEL,
            adapter_hidden_dim=16,
            offset=offset,
        )
        heads[f"multi_token_logits_{offset}"] = OutputNode(name=f"multi_token_logits_{offset}")
    lm = build_multi_token_lm_network(input_nodes=inputs, body_nodes=body, output_head_nodes=heads).eval()
    documents, packed_inputs = _documents_and_row()

    packed = lm(**packed_inputs)

    for index, document in enumerate(documents):
        alone = lm(
            input_ids=document.unsqueeze(0),
            pad_mask=torch.zeros(1, len(document), dtype=torch.bool),
            causal_mask=make_causal_mask(len(document)),
        )
        for key in ("multi_token_logits_1", "multi_token_logits_2"):
            part = _split(packed[key][0])[index]
            torch.testing.assert_close(part, alone[key][0], rtol=1e-5, atol=1e-5)


def test_without_a_document_index_a_network_computes_as_one_built_without_the_input() -> None:
    with_input, without_input = _lm(), _lm(documents=False)
    _, inputs = _documents_and_row()
    inputs.pop("documents")

    expected = without_input(**inputs)["logits"]

    assert with_input.nodes["documents"].optional
    torch.testing.assert_close(with_input(**inputs)["logits"], expected, rtol=0, atol=0)
    torch.testing.assert_close(with_input(**inputs, documents=None)["logits"], expected, rtol=0, atol=0)


def test_left_padding_inside_a_document_gives_zeros_where_a_query_sees_no_key() -> None:
    lm = _lm("rotary_grouped").eval()
    documents, inputs = _documents_and_row()
    # The second document's first two tokens are padding: they see no key of their own document
    inputs["pad_mask"][0, 5:7] = True

    packed = lm(**inputs)["logits"][0]
    alone = lm(
        input_ids=documents[1].unsqueeze(0),
        pad_mask=torch.tensor([[True, True, False, False, False, False, False]]),
        causal_mask=make_causal_mask(7),
    )["logits"][0]

    assert torch.isfinite(packed).all()
    # The padded queries get zeros from attention in both, so all seven positions agree
    torch.testing.assert_close(packed[5:12], alone, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_packed_training_under_torch_compile_gives_the_gradients_of_the_documents_alone(checkpointing: bool) -> None:
    lm = _lm("right_padded_rotary", activation_checkpointing=checkpointing).train()
    documents, inputs = _documents_and_row()
    real = ~inputs["pad_mask"][0]

    torch._dynamo.reset()
    packed = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"][0]
    packed[real].square().sum().backward()
    packed_gradients = {
        name: parameter.grad.clone() for name, parameter in lm.named_parameters() if parameter.grad is not None
    }
    lm.zero_grad()
    sum(_alone(lm, document).square().sum() for document in documents).backward()  # type: ignore[union-attr]
    torch._dynamo.reset()

    assert packed_gradients
    for name, parameter in lm.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(packed_gradients[name], parameter.grad, rtol=1e-4, atol=1e-5)


@pytest.fixture
def flex_on_cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Let flex attention run on the CPU too, and count the layers' calls of it while torch.compile traces them."""

    calls: list[int] = []
    original = transformer_blocks.flex_sequence_attention

    def counted(*args: Any) -> Tensor:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(sequence_attention, "FLEX_ATTENTION_DEVICE_TYPES", ("cuda", "cpu"))
    monkeypatch.setattr(transformer_blocks, "flex_sequence_attention", counted)
    torch._dynamo.reset()
    yield calls
    torch._dynamo.reset()


@pytest.mark.parametrize("layout", ["learned", "right_padded_rotary", "window"])
def test_compiled_flex_attention_gives_the_packed_outputs_of_scaled_dot_product_attention(
    layout: str, flex_on_cpu: list[int]
) -> None:
    # Heads of 16 dimensions, the smallest that flex attention's kernels take
    lm = _lm(layout).eval()
    _, inputs = _documents_and_row()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
        lm.set_run_settings(attention_kernel="flex")
        logits = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"]

    assert len(flex_on_cpu) == 2
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


# The mask is checked with flex attention's eager form, which computes every score
@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
def test_a_sequence_block_mask_of_documents_skips_the_blocks_between_them() -> None:
    torch.manual_seed(0)
    batch, seq_len = 2, 384
    query, key, value = (torch.randn(batch, 2, seq_len, 16) for _ in range(3))
    # The first row packs documents of 128, 200 and 56 tokens, the second holds one
    documents = torch.zeros(batch, seq_len, dtype=torch.long)
    documents[0, 128:328] = 1
    documents[0, 328:] = 2
    causal = make_causal_mask(seq_len)
    visible = ~causal & ~document_mask(documents)

    block_mask = sequence_block_mask(batch, seq_len, query.device, attn_mask=causal, documents=documents)

    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=visible[:, None])
    torch.testing.assert_close(flex_sequence_attention(query, key, value, block_mask), expected)
    # Per block of 128 queries, the key blocks read: the first row's third block sees no key of the first document
    read = (block_mask.kv_num_blocks + block_mask.full_kv_num_blocks)[:, 0]  # type: ignore[operator]
    assert read.tolist() == [[1, 1, 2], [1, 2, 3]]


def test_statistics_count_the_attention_within_each_document() -> None:
    packed_lm, alone_lm = _lm("rotary_grouped"), _lm("rotary_grouped")
    documents, inputs = _documents_and_row()
    inputs["pad_mask"][0, sum(LENGTHS) :] = True
    for lm in (packed_lm, alone_lm):
        lm.train().enable_statistics(types=CausalEncoderLayer)

    with torch.no_grad():
        packed_lm(**inputs)
        for document in documents:
            _alone(alone_lm, document)

    packed, alone = packed_lm.statistics(), alone_lm.statistics()
    assert packed.keys() == alone.keys() and packed
    for key in packed:
        assert packed[key]["tokens"] == alone[key]["tokens"] == sum(LENGTHS)
        torch.testing.assert_close(
            torch.tensor(packed[key]["attention_entropy"]),
            torch.tensor(alone[key]["attention_entropy"]),
            rtol=1e-5,
            atol=1e-5,
        )


def test_generation_leaves_the_document_input_out() -> None:
    with_input, without_input = _lm("rotary_grouped").eval(), _lm("rotary_grouped", documents=False).eval()
    prompts = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(2))
    pad_mask = torch.zeros_like(prompts, dtype=torch.bool)

    tokens, _ = generate(with_input, prompts, pad_mask=pad_mask, max_new_tokens=4)
    expected, _ = generate(without_input, prompts, pad_mask=pad_mask, max_new_tokens=4)

    assert torch.equal(tokens, expected)


def test_a_document_index_needs_a_cache_that_keeps_documents() -> None:
    lm = _lm("rotary_grouped").eval()
    cache = KVCache(lm, batch_size=1, max_len=MAX_LEN)
    _, inputs = _documents_and_row()

    with pytest.raises(ValueError, match="needs a KVCache made with documents=True"), torch.no_grad():
        cache.network(**inputs)
    with pytest.raises(ValueError, match="KVCache documents must be True or False"):
        KVCache(lm, batch_size=1, max_len=MAX_LEN, documents=1)  # type: ignore[arg-type]
    assert "documents=True" in repr(KVCache(lm, batch_size=1, max_len=MAX_LEN, documents=True))


# Two rows of 16 positions: documents of 5, 7 and 3 tokens and one padded position, and of 4, 3
# and 6 tokens and three; the calls split them at these positions, so that documents start both
# within calls and at their first tokens
PACKED_DOCUMENTS = ((5, 7, 3), (4, 3, 6))
CALLS = ((0, 6), (6, 7), (7, 12), (12, 13), (13, 14), (14, 16))
CACHES: dict[str, dict[str, Any]] = {
    "unpaged": {},
    "paged": {"block_size": 4, "num_blocks": 8},
    "rolling": {"rolling_windows": True},
}


def _packed_rows(seed: int = 3) -> dict[str, Tensor]:
    """Return the inputs of two right-padded rows that pack the documents of ``PACKED_DOCUMENTS``."""

    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB, (2, MAX_LEN), generator=generator)
    documents = torch.zeros(2, MAX_LEN, dtype=torch.long)
    pad_mask = torch.ones(2, MAX_LEN, dtype=torch.bool)
    first = 0
    for row, lengths in enumerate(PACKED_DOCUMENTS):
        start = 0
        for length in lengths:
            documents[row, start : start + length] = first
            first, start = first + 1, start + length
        # Padding takes the last document's index
        documents[row, start:] = first - 1
        pad_mask[row, :start] = False
    return {
        "input_ids": input_ids,
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(MAX_LEN),
        "documents": documents,
    }


def _cached_calls(
    cache: KVCache, inputs: dict[str, Tensor], calls: Any = CALLS, *, with_index: int | None = None
) -> list[Tensor]:
    """Run the calls of ``calls`` through ``cache``; the calls from ``with_index`` on pass no document index."""

    logits = []
    with torch.no_grad():
        for number, (start, end) in enumerate(calls):
            call = {
                "input_ids": inputs["input_ids"][:, start:end],
                "pad_mask": inputs["pad_mask"][:, start:end],
                "causal_mask": make_causal_mask(end - start),
            }
            if with_index is None or number < with_index:
                call["documents"] = inputs["documents"][:, start:end]
            logits.append(cache.network(**call)["logits"])
    return logits


def _assert_real_logits_close(logits: list[Tensor], expected: Tensor, inputs: dict[str, Tensor], calls: Any) -> None:
    """Compare the logits of each call's real tokens with those of one pass over the whole rows."""

    for call_logits, (start, end) in zip(logits, calls, strict=True):
        real = ~inputs["pad_mask"][:, start:end]
        torch.testing.assert_close(call_logits[real], expected[:, start:end][real], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cache_kind", sorted(CACHES))
@pytest.mark.parametrize("layout", ["learned", "sinusoidal", "rotary_grouped", "window", "pre_norm_window_right"])
def test_a_cache_with_documents_gives_the_logits_of_the_whole_packed_rows(layout: str, cache_kind: str) -> None:
    lm = _lm(layout).eval()
    inputs = _packed_rows()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    cache = KVCache(lm, batch_size=2, max_len=MAX_LEN, documents=True, **CACHES[cache_kind])

    # The last two calls continue each row's last document without an index
    logits = _cached_calls(cache, inputs, with_index=4)

    _assert_real_logits_close(logits, expected, inputs, CALLS)


def test_population_layers_with_a_cache_attend_within_each_document() -> None:
    lm = _lm("learned", population=True).eval()
    inputs = _packed_rows()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    cache = KVCache(lm, batch_size=2, max_len=MAX_LEN, documents=True)

    _assert_real_logits_close(_cached_calls(cache, inputs), expected, inputs, CALLS)


def test_a_cache_keeps_the_documents_of_the_positions_truncate_and_reset_leave() -> None:
    lm = _lm("rotary_grouped").eval()
    inputs = _packed_rows()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    cache = KVCache(lm, batch_size=2, max_len=MAX_LEN, documents=True)
    _cached_calls(cache, inputs, CALLS[:3])
    held = cache.lengths.clone()
    # Tokens that are taken back, in documents that continue the rows' last ones
    wrong = {
        "input_ids": torch.randint(0, VOCAB, (2, 2)),
        "pad_mask": torch.zeros(2, 2, dtype=torch.bool),
        "causal_mask": make_causal_mask(2),
        "documents": inputs["documents"][:, 11:12].expand(2, 2),
    }
    with torch.no_grad():
        cache.network(**wrong)
    cache.truncate(held)

    logits = _cached_calls(cache, inputs, CALLS[3:])

    _assert_real_logits_close(logits, expected, inputs, CALLS[3:])
    # Row 1's sequence in row 0, after emptying it, as continuous batching runs a new prompt
    cache.reset([0])
    row = {name: value[1:] if value.ndim == 2 and name != "causal_mask" else value for name, value in inputs.items()}
    with cache.for_rows([0]):
        logits = _cached_calls(cache, row, ((0, 9), (9, 16)))
    _assert_real_logits_close(logits, expected[1:], row, ((0, 9), (9, 16)))


@pytest.mark.parametrize("layout", ["learned", "window"])
def test_cached_prompts_with_documents_attend_with_flex_attention(layout: str, flex_on_cpu: list[int]) -> None:
    lm = _lm(layout).eval()
    inputs = _packed_rows()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    lm.set_run_settings(attention_kernel="flex")
    cache = KVCache(lm, batch_size=2, max_len=MAX_LEN, documents=True)
    cache.compile(backend="aot_eager", prompts=True)

    logits = _cached_calls(cache, inputs)

    # The calls of several tokens per sequence attend with flex attention in each layer
    assert len(flex_on_cpu) >= 2
    _assert_real_logits_close(logits, expected, inputs, CALLS)


def test_generation_with_a_cache_that_keeps_documents_gives_the_same_tokens() -> None:
    lm = _lm("rotary_grouped").eval()
    prompts = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(2))

    tokens, _ = generate(lm, prompts, max_new_tokens=5, cache=KVCache(lm, batch_size=2, max_len=9, documents=True))

    assert torch.equal(tokens, generate(lm, prompts, max_new_tokens=5)[0])


FACTORY_SPEC = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=D_MODEL,
    num_heads=2,
    d_ff=32,
    num_encoder_layers=2,
    max_seq_len=MAX_LEN,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
    positional_encoding="learned",
    documents=True,
)
FACTORIES: dict[str, Any] = {
    "default": lambda: build_default_lm(FACTORY_SPEC),
    "default_multi_token": lambda: build_default_multi_token_lm(FACTORY_SPEC),
    "moe": lambda: build_moe_lm(MoeFactorySpec(base=FACTORY_SPEC, num_experts=2, capacity_factor=0.0)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=FACTORY_SPEC, capacity_factor=0.0)),
}


@pytest.mark.parametrize("family", sorted(FACTORIES))
def test_factory_language_models_take_a_document_index_with_documents_true(family: str) -> None:
    torch.manual_seed(0)
    lm = FACTORIES[family]().eval()
    documents, inputs = _documents_and_row()
    output = "multi_token_logits_0" if "multi_token" in family else "logits"

    assert cast(InputNode, lm.nodes["documents"]).optional
    with torch.no_grad():
        packed = lm(**inputs)[output][0]
        for part, document in zip(_split(packed), documents, strict=True):
            # Factory networks take rows of max_seq_len positions: the document, then padding
            length = int(document.shape[0])
            pad_mask = torch.arange(MAX_LEN).unsqueeze(0) >= length
            alone = lm(
                input_ids=torch.cat((document, torch.zeros(MAX_LEN - length, dtype=torch.long))).unsqueeze(0),
                pad_mask=pad_mask,
                causal_mask=make_causal_mask(MAX_LEN),
            )[output][0, :length]
            torch.testing.assert_close(part, alone, rtol=1e-5, atol=1e-5)


def test_the_documents_option_counts_in_a_spec_fingerprint_only_where_set() -> None:
    plain = dataclasses.replace(FACTORY_SPEC, documents=False)

    assert spec_fingerprint(plain) != spec_fingerprint(FACTORY_SPEC)
    # The fingerprint the default spec had in NEUBAU 0.2.0
    assert spec_fingerprint(ModelFactorySpec()) == "21308788cebffb30ee84b83a4c33a48c2b65c56af5a118d4dccc385bcbed7088"
    assert "documents" not in build_default_lm(plain).nodes
    with pytest.raises(ValueError, match="ModelFactorySpec.documents must be bool"):
        ModelFactorySpec(documents=1)  # type: ignore[arg-type]


def test_documents_must_be_an_integer_index_of_the_rows_shape() -> None:
    lm = _lm().eval()
    _, inputs = _documents_and_row()

    with pytest.raises(ValueError, match="documents must have an integer dtype"):
        lm(**{**inputs, "documents": inputs["documents"].float()})
    with pytest.raises(ValueError, match=r"documents must have shape \(1, 16\)"):
        lm(**{**inputs, "documents": inputs["documents"][:, :8]})


def test_a_document_port_takes_the_rows_length() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[6, D_MODEL]),
        "documents": InputNode(name="documents", schema=[5], optional=True),
        "pos": PositionalEncodingNode(name="pos", d_model=D_MODEL),
        "out": OutputNode(name="out"),
    }
    network = Network(name="positions", nodes=nodes)
    network.link("x", "pos")
    network.link("pos", "out")
    network.link("documents", "pos", input_index=1)

    with pytest.raises(ValueError, match=r"expected documents schema \[6\], got \[5\]"):
        network(x=torch.randn(1, 6, D_MODEL), documents=torch.zeros(1, 5, dtype=torch.long))


def test_a_network_with_an_optional_input_saves_and_loads_it(tmp_path: Any) -> None:
    lm = _lm().eval()
    _, inputs = _documents_and_row()
    expected = lm(**inputs)["logits"]

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    assert loaded.nodes["documents"].optional
    torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0, atol=0)
    # An input that is not optional saves as before, so its state ID stays the same
    assert InputNode(name="ids", schema=[4]).to_persisted_config() == {"schema": [4]}
