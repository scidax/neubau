"""The variable-length kernel for rows that pack documents: boundaries instead of a mask, and where it runs."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch._dynamo.testing
from torch import Tensor

import neubau.node_types.transformer_blocks as transformer_blocks
import neubau.sequence_attention as sequence_attention
from neubau import VarlenAttentionFallbackWarning, KVCache, Network, generate, load_network, save_network
from neubau.builders import build_causal_body, build_lm_network, build_text_input_group
from neubau.factories import ModelFactorySpec, PopulationFactorySpec, build_default_lm, build_population_lm
from neubau.node_types import CausalEncoderLayer, OutputNode, TiedTokenProjectionNode
from neubau.sequence_attention import varlen_attention_obstacles, varlen_document_attention
from neubau.utils import document_boundaries, document_mask, make_causal_mask, walk_child_nodes

from helpers import OLD_VARLEN_ARGUMENTS, VARLEN_CALLS, reference_varlen_attn, run_varlen_stand_in

VOCAB, MAX_LEN = 50, 16
SPEC = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=32,
    num_heads=2,
    d_ff=32,
    num_encoder_layers=2,
    max_seq_len=MAX_LEN,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
    positional_encoding="learned",
    padding_side="right",
    documents=True,
)
LAYOUTS: dict[str, dict[str, Any]] = {
    "learned": {},
    "rotary_grouped": {"positional_encoding": "rotary", "num_kv_heads": 1},
    "window": {"sliding_window": 3},
    "pre_norm_rotary_window": {"positional_encoding": "rotary", "norm_first": True, "sliding_window": 4},
}
# Two rows of 16 positions: documents of 5, 7 and 3 tokens and one padded position, and of 4, 3
# and 6 tokens and three
PACKED_DOCUMENTS = ((5, 7, 3), (4, 3, 6))


@pytest.fixture
def varlen_on_cpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, int]]]:
    """Let the layers run a stand-in for the variable-length kernel on the CPU in float32, and list its calls."""

    run_varlen_stand_in(monkeypatch)
    VARLEN_CALLS.clear()
    torch._dynamo.reset()
    yield VARLEN_CALLS
    torch._dynamo.reset()
    VARLEN_CALLS.clear()


def _lm(layout: str = "learned", *, population: bool = False, **options: Any) -> Network:
    """Return a small causal language model that takes a document index, with ``attention_kernel="varlen"``."""

    torch.manual_seed(0)
    spec = dataclasses.replace(SPEC, **{**LAYOUTS[layout], **options})
    lm = (
        build_population_lm(PopulationFactorySpec(base=spec, capacity_factor=0.0))
        if population
        else build_default_lm(spec)
    )
    # New attention layers have zero biases, which would hide what a padded position gets
    with torch.no_grad():
        for name, parameter in lm.named_parameters():
            if name.endswith("bias"):
                parameter.normal_(std=0.1)
    lm.set_run_settings(attention_kernel="varlen")
    return lm


def _lm_for_any_length(**options: Any) -> Network:
    """Return a language model with rotary positions and grouped heads that takes rows of any length."""

    torch.manual_seed(0)
    inputs = build_text_input_group(
        vocab_size=VOCAB,
        d_model=32,
        max_seq_len=64,
        seq_len=-1,
        dropout_p=0.0,
        positional_encoding="none",
        documents=True,
    )
    body = build_causal_body(
        d_model=32,
        num_heads=2,
        d_ff=32,
        num_encoder_layers=2,
        attention_dropout_p=0.0,
        ffn_dropout_p=0.0,
        rotary=True,
        num_kv_heads=1,
        padding_side="right",
        **options,
    )
    head = {
        "lm_head": TiedTokenProjectionNode(name="lm_head", embedding_node=inputs["text_embed"], d_model=32),
        "logits": OutputNode(name="logits"),
    }
    lm = build_lm_network(input_nodes=inputs, body_nodes=body, output_head_nodes=head)
    lm.set_run_settings(attention_kernel="varlen")
    return lm


def _packed_rows(lengths: Any = PACKED_DOCUMENTS, seq_len: int = MAX_LEN, seed: int = 3) -> dict[str, Tensor]:
    """Return the inputs of right-padded rows that pack documents of ``lengths``, one tuple per row."""

    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB, (len(lengths), seq_len), generator=generator)
    documents = torch.zeros(len(lengths), seq_len, dtype=torch.long)
    pad_mask = torch.ones(len(lengths), seq_len, dtype=torch.bool)
    first = 0
    for row, row_lengths in enumerate(lengths):
        start = 0
        for length in row_lengths:
            documents[row, start : start + length] = first
            first, start = first + 1, start + length
        # Padding takes the last document's index
        documents[row, start:] = first - 1
        pad_mask[row, :start] = False
    return {
        "input_ids": input_ids,
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(seq_len),
        "documents": documents,
    }


def _alone(lm: Network, inputs: dict[str, Tensor], lengths: Any = PACKED_DOCUMENTS) -> list[Tensor]:
    """Return the logits of each document of ``inputs`` in a row of its own, padded to the rows' length."""

    seq_len = int(inputs["input_ids"].shape[1])
    logits = []
    for row, row_lengths in enumerate(lengths):
        start = 0
        for length in row_lengths:
            input_ids = torch.zeros(1, seq_len, dtype=torch.long)
            input_ids[0, :length] = inputs["input_ids"][row, start : start + length]
            alone = lm(
                input_ids=input_ids,
                pad_mask=torch.arange(seq_len).unsqueeze(0) >= length,
                causal_mask=inputs["causal_mask"],
            )["logits"]
            logits.append(alone[0, :length])
            start += length
    return logits


def _real(logits: Tensor, lengths: Any = PACKED_DOCUMENTS) -> list[Tensor]:
    """Return the parts of the packed ``logits``, ``(rows, T, vocab)``, that belong to the documents of ``lengths``."""

    return [
        part for row, row_lengths in enumerate(lengths) for part in logits[row, : sum(row_lengths)].split(row_lengths)
    ]


def _gradients(lm: Network) -> dict[str, Tensor]:
    gradients = {
        name: parameter.grad.clone() for name, parameter in lm.named_parameters() if parameter.grad is not None
    }
    lm.zero_grad()
    return gradients


def _fallbacks(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(warning.message) for warning in caught if warning.category is VarlenAttentionFallbackWarning]


def test_document_boundaries_count_the_documents_of_all_rows_one_after_another() -> None:
    documents = torch.tensor([[0, 0, 0, 1, 1, 2], [2, 2, 2, 2, 2, 2], [7, 3, 3, 3, 9, 9]])

    boundaries = document_boundaries(documents)

    # A document starts at each row's first token, also where the row before ends with the same index
    assert boundaries.dtype == torch.int32
    assert boundaries.tolist() == [0, 3, 5, 6, 12, 13, 16, 18]


@pytest.mark.parametrize("window", [None, 1, 3])
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_varlen_document_attention_gives_the_dense_masks_attention(
    window: int | None, kv_heads: int, varlen_on_cpu: list[dict[str, int]]
) -> None:
    torch.manual_seed(0)
    documents = _packed_rows()["documents"]
    query = torch.randn(2, 2, MAX_LEN, 8)
    # Views that are not contiguous, as the layers' projections give them
    key, value = (torch.randn(2, MAX_LEN, kv_heads, 8).transpose(1, 2) for _ in range(2))
    positions = torch.arange(MAX_LEN)
    visible = ~make_causal_mask(MAX_LEN) & ~document_mask(documents)
    if window is not None:
        visible = visible & (positions[:, None] - positions < window)

    attended = varlen_document_attention(query, key, value, document_boundaries(documents), MAX_LEN, window=window)

    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=visible[:, None], enable_gqa=kv_heads == 1
    )
    torch.testing.assert_close(attended, expected, rtol=1e-5, atol=1e-6)
    # A window of w tokens is the token itself and w - 1 before it
    assert varlen_on_cpu == [{"documents": 6, "longest": MAX_LEN, "window": -1 if window is None else window - 1}]


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("training", [False, True])
def test_a_packed_row_under_the_variable_length_kernel_gives_each_document_the_logits_it_gets_alone(
    layout: str, training: bool, varlen_on_cpu: list[dict[str, int]]
) -> None:
    # Without dropout, training mode computes what eval mode does
    lm = _lm(layout).train(training)
    inputs = _packed_rows()

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("error", VarlenAttentionFallbackWarning)
        packed = lm(**inputs)["logits"]
        # Each layer attended with the kernel, over six documents: the longest is the second row's
        # last, of 6 tokens and the row's 3 padded positions
        window = LAYOUTS[layout].get("sliding_window")
        assert varlen_on_cpu == [{"documents": 6, "longest": 9, "window": -1 if window is None else window - 1}] * 2
        alone = _alone(lm, inputs)

    for part, expected in zip(_real(packed), alone, strict=True):
        torch.testing.assert_close(part, expected, rtol=1e-5, atol=1e-5)
    # Padded positions get other, finite values
    assert torch.isfinite(packed).all()


def test_real_tokens_get_the_outputs_and_gradients_of_the_dense_mask(varlen_on_cpu: list[dict[str, int]]) -> None:
    lm = _lm("rotary_grouped").train()
    inputs = _packed_rows()
    real = ~inputs["pad_mask"]
    weights = torch.randn(2, MAX_LEN, VOCAB, generator=torch.Generator().manual_seed(2))

    logits = lm(**inputs)["logits"]
    (logits[real] * weights[real]).sum().backward()
    gradients = _gradients(lm)
    assert len(varlen_on_cpu) == 2
    lm.set_run_settings(attention_kernel="sdpa")
    expected = lm(**inputs)["logits"]
    (expected[real] * weights[real]).sum().backward()

    assert len(varlen_on_cpu) == 2
    torch.testing.assert_close(logits[real], expected[real], rtol=1e-5, atol=1e-5)
    expected_gradients = _gradients(lm)
    assert gradients.keys() == expected_gradients.keys() and gradients
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, expected_gradients[name], rtol=1e-4, atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("checkpointing", [False, True])
def test_a_compiled_network_computes_the_boundaries_in_one_graph_for_any_number_of_documents(
    checkpointing: bool, varlen_on_cpu: list[dict[str, int]]
) -> None:
    lm = _lm_for_any_length(activation_checkpointing=checkpointing).train()
    counter = torch._dynamo.testing.CompileCounter()

    def counting_backend(graph: Any, example_inputs: Any) -> Any:
        """Count the graphs, and compile each as the ``aot_eager`` backend does."""

        counter(graph, example_inputs)
        return torch._dynamo.lookup_backend("aot_eager")(graph, example_inputs)

    compiled = torch.compile(lm, backend=counting_backend, fullgraph=True)
    # Rows of three lengths, with other numbers of documents in each batch
    batches = [
        (PACKED_DOCUMENTS, 16),
        (((2, 2, 2, 2, 2, 2, 2), (11, 3)), 16),
        (((9, 4, 5, 1), (3, 3, 3, 3, 3)), 20),
        (((1,), (12,)), 12),
        (((6, 6, 6, 6), (5, 5, 5, 5, 3)), 24),
    ]

    for lengths, seq_len in batches:
        inputs = _packed_rows(lengths, seq_len)
        real = ~inputs["pad_mask"]
        varlen_on_cpu.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error", VarlenAttentionFallbackWarning)
            logits = compiled(**inputs)["logits"]
        # Traced, the rows' length bounds the longest document's
        documents = sum(len(row_lengths) for row_lengths in lengths)
        assert varlen_on_cpu == [{"documents": documents, "longest": seq_len, "window": -1}] * 2
        logits[real].square().sum().backward()
        gradients = _gradients(lm)
        # A checkpointed layer attends again in the backward pass
        assert len(varlen_on_cpu) == (4 if checkpointing else 2)

        torch.cat(_alone(lm, inputs, lengths)).square().sum().backward()
        expected = _gradients(lm)
        assert gradients.keys() == expected.keys() and gradients
        # Sums of squared logits give gradients of the order of 1, in float32
        for name, gradient in gradients.items():
            torch.testing.assert_close(gradient, expected[name], rtol=1e-3, atol=1e-4)
    # One graph for the first rows, and one for rows of any length; none per number of documents
    assert counter.frame_count <= 2


def test_the_layers_of_a_stack_read_the_boundaries_of_a_document_index_once(
    varlen_on_cpu: list[dict[str, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    lm = _lm().eval()
    inputs = _packed_rows()
    reads: list[int] = []
    original = transformer_blocks.document_boundaries

    def counted(documents: Tensor) -> Tensor:
        reads.append(1)
        return original(documents)

    monkeypatch.setattr(transformer_blocks, "document_boundaries", counted)
    with torch.no_grad():
        lm(**inputs)
        lm(**inputs)
        assert len(reads) == 1 and len(varlen_on_cpu) == 4
        # Changed in place, the index is read again: its first row is one document now
        inputs["documents"][0] = 0
        lm(**inputs)
        assert len(reads) == 2 and varlen_on_cpu[-1] == {"documents": 4, "longest": 16, "window": -1}
        # An equal index in another tensor is read too
        lm(**{**inputs, "documents": inputs["documents"].clone()})
        assert len(reads) == 3
    # Under inference mode nothing is kept, and each of the two layers reads: its tensors cannot
    # be saved for a later backward pass
    with torch.inference_mode():
        lm(**inputs)
        lm(**inputs)
    assert len(reads) == 3 + 4


def test_population_layers_attend_with_the_variable_length_kernel(varlen_on_cpu: list[dict[str, int]]) -> None:
    lm = _lm(population=True).eval()
    inputs = _packed_rows()

    with torch.no_grad():
        packed = lm(**inputs)["logits"]
        assert len(varlen_on_cpu) == 2
        alone = _alone(lm, inputs)

    for part, expected in zip(_real(packed), alone, strict=True):
        torch.testing.assert_close(part, expected, rtol=1e-5, atol=1e-5)


def test_the_variable_length_kernel_runs_only_where_it_can(varlen_on_cpu: list[dict[str, int]]) -> None:
    inputs = _packed_rows()
    cases = {
        # Padding anywhere could lie before a real token of its document
        "padding_side": (
            _lm(padding_side="any"),
            "its rows may be padded anywhere (padding_side='any'), and the variable-length kernel leaves no padded "
            "key out",
        ),
        "attention_dropout": (
            _lm(attention_dropout_p=0.1).train(),
            "it trains with attention dropout 0.1, which the variable-length kernel does not apply",
        ),
    }
    for name, (lm, reason) in cases.items():
        lm.set_run_settings(attention_kernel="sdpa")
        with torch.no_grad():
            torch.manual_seed(1)
            expected = lm(**inputs)["logits"]
            lm.set_run_settings(attention_kernel="varlen")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                torch.manual_seed(1)
                logits = lm(**inputs)["logits"]
        assert not varlen_on_cpu, name
        # The layer attends as with "sdpa", and the network says so once, for its first layer
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        assert _fallbacks(caught) == [
            "CausalEncoderLayer 'text_encoder_0' attends with scaled dot-product attention, not the "
            f"variable-length kernel (attention_kernel='varlen'): {reason}"
        ], name
    # Attention dropout is no obstacle in evaluation mode
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("error", VarlenAttentionFallbackWarning)
        cases["attention_dropout"][0].eval()(**inputs)
    assert len(varlen_on_cpu) == 2


def test_on_a_cpu_and_in_float32_the_layers_keep_the_dense_mask() -> None:
    # Without the stand-in: PyTorch builds the kernel for CUDA devices and half precision only
    lm = _lm().eval()
    inputs = _packed_rows()
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logits = lm(**inputs)["logits"]
        compiled = torch.compile(lm, backend="aot_eager", fullgraph=True)(**inputs)["logits"]
        lm.set_run_settings(attention_kernel="sdpa")
        torch.testing.assert_close(logits, lm(**inputs)["logits"], rtol=0, atol=0)
    torch._dynamo.reset()

    torch.testing.assert_close(compiled, logits, rtol=1e-5, atol=1e-5)
    reasons = (
        "it runs on a cpu device, and the variable-length kernel runs on cuda devices only; "
        "it computes in float32, and the variable-length kernel takes float16 and bfloat16 only"
    )
    # Once for the network in eager mode, and once per layer as torch.compile traces its wrapper
    assert _fallbacks(caught) == [
        f"CausalEncoderLayer 'text_encoder_{index}' attends with scaled dot-product attention, not the "
        f"variable-length kernel (attention_kernel='varlen'): {reasons}"
        for index in (0, 0, 1)
    ]
    assert varlen_attention_obstacles(64, torch.device("cuda"), torch.bfloat16, dropout_p=0.0) == []
    assert varlen_attention_obstacles(512, torch.device("cuda"), torch.float16, dropout_p=0.0) == [
        "its heads have 512 dimensions, and the variable-length kernel takes at most 256"
    ]


def test_calls_without_a_document_index_and_calls_with_a_cache_never_warn(varlen_on_cpu: list[dict[str, int]]) -> None:
    lm = _lm().eval()
    inputs = _packed_rows()
    inputs.pop("documents")
    prompts = torch.randint(0, VOCAB, (2, 4), generator=torch.Generator().manual_seed(2))

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("error", VarlenAttentionFallbackWarning)
        logits = lm(**inputs)["logits"]
        tokens, _ = generate(lm, prompts, max_new_tokens=4, cache=KVCache(lm, batch_size=2, max_len=8, documents=True))
        lm.set_run_settings(attention_kernel="sdpa")
        torch.testing.assert_close(logits, lm(**inputs)["logits"], rtol=0, atol=0)
        assert torch.equal(tokens, generate(lm, prompts, max_new_tokens=4)[0])
    assert not varlen_on_cpu


def test_pytorch_2_10_takes_the_causal_order_but_no_window_and_no_grouped_heads(
    varlen_on_cpu: list[dict[str, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sequence_attention, "VARLEN_ATTENTION_ARGUMENTS", OLD_VARLEN_ARGUMENTS)
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    inputs = _packed_rows()
    options: list[dict[str, Any]] = []

    def old_varlen_attn(*args: Any, **kwargs: Any) -> Tensor:
        options.append(kwargs)
        return reference_varlen_attn(*args, **kwargs)

    monkeypatch.setattr(sequence_attention, "varlen_attn", old_varlen_attn)
    with torch.no_grad():
        lm = _lm().eval()
        packed = lm(**inputs)["logits"]
        assert options == [{"is_causal": True}] * 2
        for part, expected in zip(_real(packed), _alone(lm, inputs), strict=True):
            torch.testing.assert_close(part, expected, rtol=1e-5, atol=1e-5)

        varlen_on_cpu.clear()
        cases = {
            "window": "it has a sliding window, which varlen_attn of PyTorch 2.10.0 does not take",
            "rotary_grouped": (
                "it has fewer key and value heads than query heads, which varlen_attn of PyTorch 2.10.0 does not take"
            ),
        }
        for layout, reason in cases.items():
            with pytest.warns(VarlenAttentionFallbackWarning, match=reason):
                _lm(layout).eval()(**inputs)
    assert not varlen_on_cpu
    query, key = torch.randn(1, 2, 4, 8), torch.randn(1, 1, 4, 8)
    boundaries = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="varlen_attn of PyTorch 2.10.0 takes no sliding window, got window=2"):
        varlen_document_attention(query, query, query, boundaries, 4, window=2)
    with pytest.raises(ValueError, match="needs as many key and value heads as query heads, got 1 and 2"):
        varlen_document_attention(query, key, key, boundaries, 4)


def test_varlen_is_an_attention_kernel_that_networks_save(tmp_path: Any) -> None:
    lm = _lm()
    with pytest.raises(ValueError, match="attention_kernel must be 'sdpa', 'flex' or 'varlen', got 'flash'"):
        lm.set_run_settings(attention_kernel="flash")

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    layers = [
        visit.node for visit in walk_child_nodes(loaded.nodes.values()) if isinstance(visit.node, CausalEncoderLayer)
    ]
    assert len(layers) == 2 and all(layer.attention_kernel == "varlen" for layer in layers)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
CUDA_DOCUMENTS = ((150, 9, 141), (1, 64, 200, 20), (300,))
CUDA_LEN = 300
# How the network is put into bfloat16, the type the kernel takes: its weights, or autocast around float32 weights
PRECISIONS = ("bfloat16_weights", "bfloat16_autocast")


def _cuda_step(lm: Network, model: Any, inputs: dict[str, Tensor], weights: Tensor, precision: str) -> Any:
    """Return the logits and the gradients of one backward pass over the real tokens, in float32."""

    lm.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bfloat16_autocast"):
        logits = model(**inputs)["logits"]
    (logits.float() * weights).sum().backward()
    gradients = {
        name: parameter.grad.float() for name, parameter in lm.named_parameters() if parameter.grad is not None
    }
    return logits.detach().float(), gradients


@requires_cuda
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("compiled", [False, True])
def test_the_variable_length_kernel_on_cuda_trains_as_the_dense_mask_does(
    layout: str, precision: str, compiled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    lm = _lm(layout, max_seq_len=CUDA_LEN, **({"sliding_window": 100} if "window" in layout else {})).cuda().train()
    if precision == "bfloat16_weights":
        lm.to(torch.bfloat16)
    inputs = {name: value.cuda() for name, value in _packed_rows(CUDA_DOCUMENTS, CUDA_LEN).items()}
    real = ~inputs["pad_mask"]
    # The positions training scores, with a random weight for each logit
    weights = torch.randn(3, CUDA_LEN, VOCAB, generator=torch.Generator().manual_seed(2)).cuda()
    weights[~real] = 0
    calls: list[int] = []
    original = sequence_attention.varlen_attn

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(sequence_attention, "varlen_attn", counted)
    lm.set_run_settings(attention_kernel="sdpa")
    expected, expected_gradients = _cuda_step(lm, lm, inputs, weights, precision)
    assert not calls

    lm.set_run_settings(attention_kernel="varlen")
    torch._dynamo.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("error", VarlenAttentionFallbackWarning)
        model = torch.compile(lm, fullgraph=True) if compiled else lm
        logits, gradients = _cuda_step(lm, model, inputs, weights, precision)
    torch._dynamo.reset()

    assert len(calls) == SPEC.num_encoder_layers
    # Logits near 4 are a bfloat16 step of 0.03 apart, so a few always round the other way: compare norms
    error = float((logits[real] - expected[real]).norm() / expected[real].norm())
    assert error < 1e-2, f"logits: relative error {error:.2e}"
    assert gradients.keys() == expected_gradients.keys()
    for name, gradient in gradients.items():
        error = float((gradient - expected_gradients[name]).norm() / expected_gradients[name].norm().clamp_min(1e-12))
        assert error < 5e-2, f"{name}: relative error {error:.2e}"


@requires_cuda
def test_the_kernel_on_cuda_takes_what_the_obstacles_say() -> None:
    # What varlen_attention_obstacles assumes of PyTorch's kernel: half precision only, and a
    # window that counts the keys before a query
    torch.manual_seed(0)
    boundaries = torch.tensor([0, 5, 12], dtype=torch.int32, device="cuda")
    query, key, value = (torch.randn(1, 2, 12, 16, device="cuda") for _ in range(3))
    documents = torch.tensor([[0] * 5 + [1] * 7], device="cuda")
    positions = torch.arange(12, device="cuda")
    visible = ~make_causal_mask(12, device=torch.device("cuda")) & ~document_mask(documents)

    with pytest.raises(RuntimeError):
        varlen_document_attention(query, key, value, boundaries, 7)
    for window in (None, 1, 3):
        seen = visible if window is None else visible & (positions[:, None] - positions < window)
        if window is not None and "window_size" not in sequence_attention.VARLEN_ATTENTION_ARGUMENTS:
            continue
        half = [states.to(torch.bfloat16) for states in (query, key, value)]
        attended = varlen_document_attention(*half, boundaries, 7, window=window)
        expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=seen[:, None])
        error = float((attended.float() - expected).norm() / expected.norm())
        assert error < 2e-2, f"window {window}: relative error {error:.2e}"
