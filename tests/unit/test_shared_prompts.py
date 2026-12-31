"""Tests for rows in which several continuations follow tokens they share, as the replies to one prompt do."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from torch import Tensor

import neubau.node_types.transformer_blocks as transformer_blocks
import neubau.sequence_attention as sequence_attention
from neubau import KVCache, Network, VarlenAttentionFallbackWarning, generate, load_network, save_network
from neubau.builders import (
    build_causal_body,
    build_lm_network,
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
    OutputNode,
    PositionalEncodingNode,
    TiedTokenProjectionNode,
)
from neubau.sequence_attention import flex_sequence_attention, sequence_block_mask
from neubau.utils import document_mask, document_positions, make_causal_mask
from helpers import run_varlen_stand_in

VOCAB, D_MODEL, MAX_LEN = 50, 32, 16
# One row of 16 positions: a prompt of 4 tokens with replies of 3 and 2, a second document with a
# prompt of 3 tokens and one reply of 2, then two padded positions
PROMPTS: tuple[tuple[int, tuple[int, ...]], ...] = ((4, (3, 2)), (3, (2,)))
REAL = sum(prompt + sum(replies) for prompt, replies in PROMPTS)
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
    layout: str = "learned",
    *,
    continuations: bool = True,
    population: bool = False,
    seed: int = 0,
    max_seq_len: int = MAX_LEN,
    **options: Any,
) -> Network:
    layer_options = {**LAYOUTS[layout], **options}
    encoding = layer_options.pop("positional_encoding")
    torch.manual_seed(seed)
    inputs = build_text_input_group(
        vocab_size=VOCAB,
        d_model=D_MODEL,
        max_seq_len=max_seq_len,
        seq_len=-1,
        dropout_p=0.0,
        positional_encoding=encoding,
        documents=True,
        continuations=continuations,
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


def _row(seed: int = 1) -> tuple[list[tuple[Tensor, list[Tensor]]], dict[str, Tensor]]:
    """Return each prompt with its replies, and the inputs of the one row that holds each prompt once."""

    generator = torch.Generator().manual_seed(seed)
    prompts = [
        (
            torch.randint(0, VOCAB, (prompt,), generator=generator),
            [torch.randint(0, VOCAB, (reply,), generator=generator) for reply in replies],
        )
        for prompt, replies in PROMPTS
    ]
    padding = MAX_LEN - REAL
    tokens, documents, continuations = [], [], []
    for number, (prompt, replies) in enumerate(prompts):
        for continuation, part in enumerate((prompt, *replies)):
            tokens.append(part)
            documents.append(torch.full_like(part, number))
            continuations.append(torch.full_like(part, continuation))
    pad_mask = torch.zeros(1, MAX_LEN, dtype=torch.bool)
    pad_mask[0, REAL:] = True
    inputs = {
        "input_ids": torch.cat([*tokens, torch.zeros(padding, dtype=torch.long)]).unsqueeze(0),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(MAX_LEN),
        "documents": torch.cat([*documents, torch.full((padding,), len(prompts))]).unsqueeze(0),
        "continuations": torch.cat([*continuations, torch.zeros(padding, dtype=torch.long)]).unsqueeze(0),
    }
    return prompts, inputs


def _alone(lm: Network, tokens: Tensor, output: str = "logits", length: int | None = None) -> Tensor:
    """Return what ``lm`` gives for a row of ``tokens`` alone, padded on the right to ``length`` if given."""

    real = int(tokens.shape[0])
    length = real if length is None else length
    return lm(
        input_ids=torch.cat((tokens, torch.zeros(length - real, dtype=torch.long))).unsqueeze(0),
        pad_mask=torch.arange(length).unsqueeze(0) >= real,
        causal_mask=make_causal_mask(length),
    )[output][0, :real]


def _separate(
    lm: Network, prompts: list[tuple[Tensor, list[Tensor]]], output: str = "logits", length: int | None = None
) -> Tensor:
    """Return what the shared row's real tokens get in rows of their own, one row ``[prompt + reply]`` per reply."""

    parts = []
    for prompt, replies in prompts:
        for number, reply in enumerate(replies):
            row = _alone(lm, torch.cat((prompt, reply)), output, length)
            # The prompt's part is the same in each of its rows; the first gives it
            parts.append(row if number == 0 else row[len(prompt) :])
    return torch.cat(parts)


def test_positions_count_on_from_the_shared_tokens_and_the_mask_blocks_other_continuations() -> None:
    documents = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]])
    continuations = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 0, 0, 5, 3, 3, 0, 0, 0]])

    positions = document_positions(documents, continuations)
    visible = ~(document_mask(documents, continuations) | make_causal_mask(16))

    assert positions.tolist() == [[0, 1, 2, 3, 4, 3, 4, 5, 0, 1, 2, 2, 3, 0, 1, 2]]
    # Each token's position is the number of tokens before it that it sees
    assert torch.equal(visible.sum(-1) - 1, positions)
    # The second continuation sees the three shared tokens and itself, not the first continuation
    assert visible[0, 7].nonzero().squeeze(-1).tolist() == [0, 1, 2, 5, 6, 7]
    # Without continuations, as before
    assert document_positions(documents).tolist() == [[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 0, 1, 2]]
    assert torch.equal(document_mask(documents), documents[:, :, None] != documents[:, None, :])


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("training", [False, True])
def test_a_shared_prompt_gives_each_reply_the_logits_of_a_row_of_its_own(layout: str, training: bool) -> None:
    # Without dropout, training mode computes what eval mode does
    lm = _lm(layout).train(training)
    prompts, inputs = _row()

    shared = lm(**inputs)["logits"][0]

    torch.testing.assert_close(shared[:REAL], _separate(lm, prompts), rtol=1e-5, atol=1e-5)
    assert torch.isfinite(shared).all()


@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_population_layers_attend_within_each_continuation(padding_side: str) -> None:
    lm = _lm(population=True, padding_side=padding_side).eval()
    prompts, inputs = _row()

    shared = lm(**inputs)["logits"][0]

    torch.testing.assert_close(shared[:REAL], _separate(lm, prompts), rtol=1e-5, atol=1e-5)


def test_without_a_document_index_each_row_is_one_document() -> None:
    lm = _lm("rotary_grouped").eval()
    prompts, inputs = _row()
    # The row's first prompt and its replies, with the rest as padding
    length = PROMPTS[0][0] + sum(PROMPTS[0][1])
    inputs["pad_mask"][0, length:] = True
    inputs["continuations"][0, length:] = 0
    with_index = lm(**inputs)["logits"][0, :length]
    del inputs["documents"]

    without_index = lm(**inputs)["logits"][0, :length]

    torch.testing.assert_close(without_index, with_index, rtol=0, atol=0)
    torch.testing.assert_close(without_index, _separate(lm, prompts[:1]), rtol=1e-5, atol=1e-5)


def test_without_continuations_a_network_computes_as_one_built_without_the_input() -> None:
    with_input, without_input = _lm(), _lm(continuations=False)
    _, inputs = _row()
    inputs.pop("continuations")

    expected = without_input(**inputs)["logits"]

    assert cast(InputNode, with_input.nodes["continuations"]).optional
    torch.testing.assert_close(with_input(**inputs)["logits"], expected, rtol=0, atol=0)
    torch.testing.assert_close(with_input(**inputs, continuations=None)["logits"], expected, rtol=0, atol=0)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_training_on_shared_prompts_under_torch_compile_gives_the_gradients_of_separate_rows(
    checkpointing: bool,
) -> None:
    lm = _lm("right_padded_rotary", activation_checkpointing=checkpointing).train()
    prompts, inputs = _row()

    torch._dynamo.reset()
    shared = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"][0]
    shared[:REAL].square().sum().backward()
    shared_gradients = {
        name: parameter.grad.clone() for name, parameter in lm.named_parameters() if parameter.grad is not None
    }
    lm.zero_grad()
    _separate(lm, prompts).square().sum().backward()
    torch._dynamo.reset()

    assert shared_gradients
    for name, parameter in lm.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(shared_gradients[name], parameter.grad, rtol=1e-4, atol=1e-5)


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


@pytest.mark.parametrize("layout", ["learned", "right_padded_rotary", "window", "pre_norm_window_right"])
def test_compiled_flex_attention_gives_the_shared_prompts_outputs_of_scaled_dot_product_attention(
    layout: str, flex_on_cpu: list[int]
) -> None:
    # Heads of 16 dimensions, the smallest that flex attention's kernels take
    lm = _lm(layout).eval()
    _, inputs = _row()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
        lm.set_run_settings(attention_kernel="flex")
        logits = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"]

    assert len(flex_on_cpu) == 2
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


# The mask is checked with flex attention's eager form, which computes every score
@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile")
@pytest.mark.parametrize("window", [None, 96])
def test_a_sequence_block_mask_of_continuations_skips_the_blocks_between_them(window: int | None) -> None:
    torch.manual_seed(0)
    batch, seq_len = 2, 512
    query, key, value = (torch.randn(batch, 2, seq_len, 16) for _ in range(3))
    # The first row holds a prompt of 128 tokens and replies of 128, 128 and 128 tokens, the
    # second a document without continuations
    documents = torch.zeros(batch, seq_len, dtype=torch.long)
    continuations = torch.zeros(batch, seq_len, dtype=torch.long)
    for number in (1, 2, 3):
        continuations[0, 128 * number : 128 * (number + 1)] = number
    causal = make_causal_mask(seq_len)
    positions = document_positions(documents, continuations)
    visible = ~causal & ~document_mask(documents, continuations)
    if window is not None:
        visible = visible & (positions[:, :, None] - positions[:, None, :] < window)

    block_mask = sequence_block_mask(
        batch,
        seq_len,
        query.device,
        attn_mask=None if window is not None else causal,
        window=window,
        documents=documents,
        continuations=continuations,
        positions=None if window is None else positions,
    )

    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=visible[:, None])
    torch.testing.assert_close(flex_sequence_attention(query, key, value, block_mask), expected)
    # Per block of 128 queries, the key blocks read: a reply reads the prompt's block and its own
    read = (block_mask.kv_num_blocks + block_mask.full_kv_num_blocks)[:, 0]  # type: ignore[operator]
    if window is None:
        assert read.tolist() == [[1, 2, 2, 2], [1, 2, 3, 4]]
    else:
        # A reply's first tokens still see the prompt's last ones through the window
        assert read.tolist() == [[1, 2, 2, 2], [1, 2, 2, 2]]


def test_the_variable_length_kernel_leaves_shared_prompts_to_the_dense_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    run_varlen_stand_in(monkeypatch)
    lm = _lm("right_padded_rotary").eval()
    prompts, inputs = _row()
    lm.set_run_settings(attention_kernel="varlen")

    with pytest.warns(VarlenAttentionFallbackWarning, match="continuations that share tokens"), torch.no_grad():
        shared = lm(**inputs)["logits"][0]
    # Rows of documents alone still run the kernel
    del inputs["continuations"]
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("error", VarlenAttentionFallbackWarning)
        lm(**inputs)

    lm.set_run_settings(attention_kernel="sdpa")
    with torch.no_grad():
        torch.testing.assert_close(shared[:REAL], _separate(lm, prompts), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("layout", ["rotary_grouped", "window"])
def test_statistics_count_the_attention_each_continuation_sees(layout: str) -> None:
    shared_lm, separate_lm = _lm(layout), _lm(layout)
    prompts, inputs = _row()
    # One reply per prompt, so that each token is counted once in the separate rows too
    single = [(prompt, replies[:1]) for prompt, replies in prompts]
    keep = torch.ones(MAX_LEN, dtype=torch.bool)
    keep[PROMPTS[0][0] + PROMPTS[0][1][0] : PROMPTS[0][0] + sum(PROMPTS[0][1])] = False
    tokens = int(keep[:REAL].sum())
    for lm in (shared_lm, separate_lm):
        lm.train().enable_statistics(types=CausalEncoderLayer)

    with torch.no_grad():
        # The second reply of the first prompt stays in the row as padding that nothing sees
        inputs["pad_mask"][0, ~keep] = True
        shared_lm(**inputs)
        for prompt, replies in single:
            _alone(separate_lm, torch.cat((prompt, replies[0])))

    shared, separate = shared_lm.statistics(), separate_lm.statistics()
    assert shared.keys() == separate.keys() and shared
    for key in shared:
        assert shared[key]["tokens"] == separate[key]["tokens"] == tokens
        torch.testing.assert_close(
            torch.tensor(shared[key]["attention_entropy"]),
            torch.tensor(separate[key]["attention_entropy"]),
            rtol=1e-5,
            atol=1e-5,
        )


def test_generation_leaves_the_continuations_out() -> None:
    with_input, without_input = _lm("rotary_grouped").eval(), _lm("rotary_grouped", continuations=False).eval()
    prompts = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(2))
    pad_mask = torch.zeros_like(prompts, dtype=torch.bool)

    tokens, _ = generate(with_input, prompts, pad_mask=pad_mask, max_new_tokens=4)
    expected, _ = generate(without_input, prompts, pad_mask=pad_mask, max_new_tokens=4)

    assert torch.equal(tokens, expected)


@pytest.mark.parametrize("population", [False, True])
def test_a_key_value_cache_refuses_continuations(population: bool) -> None:
    lm = _lm("learned", population=population).eval()
    _, inputs = _row()

    with pytest.raises(ValueError, match="'text_pos': a key-value cache keeps no continuations"), torch.no_grad():
        KVCache(lm, batch_size=1, max_len=MAX_LEN, documents=True).network(**inputs)
    # The layers refuse them too, as in a network whose positions take none
    lm.unlink("continuations", "text_pos", input_index=2)
    with pytest.raises(ValueError, match="_0': a key-value cache keeps no continuations"):
        with torch.no_grad():
            KVCache(lm, batch_size=1, max_len=MAX_LEN, documents=True).network(**inputs)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
CUDA_LEN = 512
# Three rows of 512 positions, each a list of prompts with their replies: the replies start and end
# within blocks of 128 positions, the third row holds a document without replies, and every row
# ends in padding
CUDA_ROWS: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] = (
    ((140, (100, 130, 90)),),
    ((60, (50, 70)), (150, (120, 40))),
    ((300, ()),),
)


def _cuda_rows() -> dict[str, Tensor]:
    """Return the inputs of ``CUDA_ROWS`` on the GPU."""

    generator = torch.Generator().manual_seed(1)
    shape = (len(CUDA_ROWS), CUDA_LEN)
    pad_mask = torch.ones(shape, dtype=torch.bool)
    documents = torch.zeros(shape, dtype=torch.long)
    continuations = torch.zeros(shape, dtype=torch.long)
    for row, prompts in enumerate(CUDA_ROWS):
        start = 0
        for number, (prompt, replies) in enumerate(prompts):
            for continuation, length in enumerate((prompt, *replies)):
                documents[row, start : start + length] = number
                continuations[row, start : start + length] = continuation
                start += length
        pad_mask[row, :start] = False
        documents[row, start:] = len(prompts)
    inputs = {
        "input_ids": torch.randint(0, VOCAB, shape, generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(CUDA_LEN),
        "documents": documents,
        "continuations": continuations,
    }
    return {name: value.cuda() for name, value in inputs.items()}


@requires_cuda
@pytest.mark.parametrize("layout", ["learned", "right_padded_rotary", "window", "pre_norm_window_right"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_flex_attention_on_cuda_trains_on_shared_prompts_as_the_dense_mask_does(
    layout: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = {"sliding_window": 100} if "window" in layout else {}
    lm = _lm(layout, max_seq_len=CUDA_LEN, **options).cuda().to(dtype).train()
    inputs = _cuda_rows()
    # The positions training scores, with a random weight for each logit
    weights = torch.randn(len(CUDA_ROWS), CUDA_LEN, VOCAB, generator=torch.Generator().manual_seed(2)).cuda()
    weights[inputs["pad_mask"]] = 0

    def step(network: Any) -> tuple[Tensor, dict[str, Tensor]]:
        lm.zero_grad(set_to_none=True)
        logits = network(**inputs)["logits"]
        (logits.float() * weights).sum().backward()
        gradients = {
            name: parameter.grad.float() for name, parameter in lm.named_parameters() if parameter.grad is not None
        }
        return logits.detach().float(), gradients

    expected, expected_gradients = step(lm)
    calls: list[int] = []
    original = transformer_blocks.flex_sequence_attention

    def counted(*args: Any) -> Tensor:
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(transformer_blocks, "flex_sequence_attention", counted)
    lm.set_run_settings(attention_kernel="flex")
    torch._dynamo.reset()
    logits, gradients = step(torch.compile(lm, fullgraph=True))
    torch._dynamo.reset()

    assert len(calls) == 2
    real = ~inputs["pad_mask"]
    if dtype == torch.bfloat16:
        # Logits near 4 are a bfloat16 step of 0.03 apart, so a few always round the other way: compare norms
        error = float((logits[real] - expected[real]).norm() / expected[real].norm())
        assert error < 1e-2, f"logits: relative error {error:.2e}"
    else:
        torch.testing.assert_close(logits[real], expected[real], rtol=1e-4, atol=1e-4)
    assert gradients.keys() == expected_gradients.keys()
    for name, gradient in gradients.items():
        error = float((gradient - expected_gradients[name]).norm() / expected_gradients[name].norm().clamp_min(1e-12))
        assert error < (5e-2 if dtype == torch.bfloat16 else 1e-3), f"{name}: relative error {error:.2e}"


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
    continuations=True,
)
FACTORIES: dict[str, Any] = {
    "default": lambda: build_default_lm(FACTORY_SPEC),
    "default_multi_token": lambda: build_default_multi_token_lm(FACTORY_SPEC),
    "moe": lambda: build_moe_lm(MoeFactorySpec(base=FACTORY_SPEC, num_experts=2, capacity_factor=0.0)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=FACTORY_SPEC, capacity_factor=0.0)),
}


@pytest.mark.parametrize("family", sorted(FACTORIES))
def test_factory_language_models_take_continuations_with_continuations_true(family: str) -> None:
    torch.manual_seed(0)
    lm = FACTORIES[family]().eval()
    prompts, inputs = _row()
    output = "multi_token_logits_0" if "multi_token" in family else "logits"

    assert cast(InputNode, lm.nodes["continuations"]).optional
    with torch.no_grad():
        shared = lm(**inputs)[output][0]
        # Factory networks take rows of max_seq_len positions: the tokens, then padding
        torch.testing.assert_close(shared[:REAL], _separate(lm, prompts, output, MAX_LEN), rtol=1e-5, atol=1e-5)


def test_the_continuations_option_needs_documents_and_counts_in_a_fingerprint_only_where_set() -> None:
    packed = dataclasses.replace(FACTORY_SPEC, continuations=False)

    assert spec_fingerprint(packed) != spec_fingerprint(FACTORY_SPEC)
    # The fingerprint the default spec had in neubau 0.2.0
    assert spec_fingerprint(ModelFactorySpec()) == "21308788cebffb30ee84b83a4c33a48c2b65c56af5a118d4dccc385bcbed7088"
    assert "continuations" not in build_default_lm(packed).nodes
    with pytest.raises(ValueError, match="ModelFactorySpec.continuations must be bool"):
        ModelFactorySpec(documents=True, continuations=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ModelFactorySpec.continuations=True needs documents=True"):
        ModelFactorySpec(continuations=True)
    with pytest.raises(ValueError, match="continuations=True needs documents=True"):
        build_text_input_group(vocab_size=VOCAB, d_model=D_MODEL, max_seq_len=MAX_LEN, continuations=True)


def test_continuations_must_be_an_integer_index_of_the_rows_shape() -> None:
    lm = _lm().eval()
    _, inputs = _row()

    with pytest.raises(ValueError, match="continuations must have an integer dtype"):
        lm(**{**inputs, "continuations": inputs["continuations"].bool()})
    with pytest.raises(ValueError, match=r"continuations must have shape \(1, 16\)"):
        lm(**{**inputs, "continuations": inputs["continuations"][:, :8]})


def test_a_continuations_port_takes_the_rows_length() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[6, D_MODEL]),
        "documents": InputNode(name="documents", schema=[6], optional=True),
        "continuations": InputNode(name="continuations", schema=[5], optional=True),
        "pos": PositionalEncodingNode(name="pos", d_model=D_MODEL),
        "out": OutputNode(name="out"),
    }
    network = Network(name="positions", nodes=nodes)
    network.link("x", "pos")
    network.link("pos", "out")
    network.link("documents", "pos", input_index=1)
    network.link("continuations", "pos", input_index=2)

    with pytest.raises(ValueError, match=r"expected continuations schema \[6\], got \[5\]"):
        network(x=torch.randn(1, 6, D_MODEL), continuations=torch.zeros(1, 5, dtype=torch.long))


def test_a_network_with_continuations_saves_and_loads_the_input(tmp_path: Any) -> None:
    lm = _lm().eval()
    _, inputs = _row()
    expected = lm(**inputs)["logits"]

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    assert cast(InputNode, loaded.nodes["continuations"]).optional
    torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0, atol=0)
