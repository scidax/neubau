"""Flex attention and the variable-length kernel against scaled dot-product attention with dense masks.

Run it from the repository root, on a CUDA device for the measurements and on a CPU to check that
the script runs:

    python -m benchmarks.attention run
    python -m benchmarks.attention run --cases padding,windows
    python -m benchmarks.attention run --cases documents
    python -m benchmarks.attention run --cases continuations
    python -m benchmarks.attention run --device cpu --size tiny

``run`` builds causal language models of GPT-2 small's shape (``--size gpt2``, the default) with
``build_default_lm``, in GPT-2's layout (pre-norm layers, learned positions, an output head tied
to the token embedding) without dropout, each with a positional table as long as its rows, and
runs them in bfloat16 autocast (``--dtype``). Its cases are those in which
``attention_kernel="flex"`` attends under a block mask (see :mod:`neubau.sequence_attention`), at
each sequence length of ``--seq-lens``:

- ``padding``: a batch padded on the left, with ``padding_side="any"``. The first quarter of
  every row is padding.
- ``windows``: full rows that attend within a sliding window, with ``padding_side="right"``, for
  each window of ``--windows``.
- ``documents``: rows that pack several documents, with a document index (the ``documents``
  input) and ``padding_side="right"``. The documents' lengths come from a seeded generator,
  uniform between the two values of ``--document-lengths``, and the last document of a row is cut
  to the positions left, so that every position holds a real token.
- ``continuations``: rows that hold prompts once, each followed by its replies, with a document
  index, the ``continuations`` input and ``padding_side="right"``, for each number of replies
  of ``--continuations``: 2 as a preference pair has them and 8 as a sampled group. A reply sees
  its prompt and itself. The prompts' and the replies' lengths are uniform between the two
  values of ``--prompt-lengths`` and of ``--reply-lengths``; a prompt whose replies no longer
  fit starts the next row, and the positions left are padding. The loss counts the replies'
  tokens, which are also the ``tokens`` of the case's runs.

A batch holds ``--batch-size`` rows, by default as many as give the preset's number of positions,
so that a batch of longer rows has fewer of them: 4, 2 and 1 rows of 1,024, 2,048 and 4,096
positions. The dense mask that ``sdpa`` takes for the padded batch is a float32 tensor per row
and head, 0.75 GiB for one row of 4,096 positions and 12 heads, and every layer makes its own.

Each case runs in several ways, its ``runs``:

- ``sdpa``: scaled dot-product attention with a dense mask, uncompiled, as a network runs unless
  it is told otherwise.
- ``sdpa_compiled``: the same network wrapped with ``torch.compile``.
- ``flex``: a copy of the network with ``attention_kernel="flex"``, wrapped with ``torch.compile``,
  without which neubau does not run flex attention. A run in which a layer falls back to scaled
  dot-product attention (``AttentionKernelFallbackWarning``) records the warning as its error.
- ``varlen`` and ``varlen_compiled``, in the ``documents`` case: a copy of the network with
  ``attention_kernel="varlen"``, uncompiled and wrapped with ``torch.compile``. Its layers attend
  with PyTorch's variable-length kernel, which takes the documents' boundaries and no mask. The
  kernel runs on CUDA devices in half precision only: on a CPU and with ``--dtype float32`` the
  layers fall back, and both runs record the warning as their error. The uncompiled run reads
  the boundaries of its one batch once, where a training loop reads those of every batch.
- ``padded_sdpa`` and ``padded_sdpa_compiled``, in the ``documents`` case: the same documents one
  per row, padded on the right to the longest, which packing replaces. Without a mask to pass,
  scaled dot-product attention runs with ``is_causal=True``. A batch holds as many rows as give
  the packed batch's positions, a step runs as many batches as hold every document, and the last
  batch is filled with the first documents again.
- ``separate_sdpa`` and ``separate_sdpa_compiled``, in the ``continuations`` case: one row per
  reply, the prompt and then the reply, padded on the right to the longest, which sharing the
  prompt replaces. The rows run with ``is_causal=True`` and are batched as the padded ones of
  the ``documents`` case. The variable-length kernel cannot express a shared prompt, so the case
  has no ``varlen`` runs.

For each run the record holds the real tokens (``tokens``) and the positions of a step, the
median time of a forward pass in evaluation mode without gradients (``forward_ms``) and of a
training step, forward pass, cross-entropy loss over the real tokens, backward pass and AdamW
step (``train_step_ms``), with the runs' calls alternating, each also as real tokens per second
(``forward_tokens_per_s``, ``train_step_tokens_per_s``), so that packed and padded rows compare;
the most memory a training step holds at once beyond what is allocated before it
(``train_step_cuda_peak_mb``, the CUDA allocator's peak; on a CPU ``train_step_peak_mb``, the
tensors' peak, of the uncompiled runs only); and for a compiled run the seconds of its first
calls, which compile it (``compile_s``). ``sdpa_compiled``, ``flex`` and the ``varlen`` runs also
record how far their logits of the real tokens lie from those of ``sdpa``, with the same weights
and batch (``logits_relative_difference``, the norm of the difference over the norm of
``sdpa``'s).

For each case the record holds the share of the blocks of 128 queries and 128 keys that the block
mask computes (``blocks_computed``) and, under ``gradients``, how far the gradients of one
training step of ``sdpa_compiled``, ``flex`` and the ``varlen`` runs lie from those of ``sdpa``,
again with the same weights and batch: the largest relative difference over the parameters
(``max_relative_difference``, the norm of a parameter's difference over the norm of its ``sdpa``
gradient) with the parameter's name, the relative difference of all gradients taken together and
that of the loss. ``sdpa_compiled`` gives the difference that compiling alone makes.

A run that fails, as one that runs out of memory, records its ``error`` and the others go on. The
record is written after every case, to a JSON file under ``benchmarks/results/`` named as the
speed test names its files (see ``benchmarks/speed.py``), with ``attention-`` before the name and,
where a run measures some of the cases only, those cases after it.

PyTorch computes no gradients of flex attention on a CPU, and neubau runs it on CUDA devices
only. On a CPU ``run`` lets the forward pass of ``flex`` run all the same, compiles with the
``aot_eager`` backend (``--backend``), under which flex attention computes every score, runs in
float32, and records the training step and the gradients of ``flex`` as not measured, with the
reason (``not_measured``): its numbers there say that the script runs, not how fast flex
attention is.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
import argparse
import contextlib
import copy
import functools
import gc
import json
import sys
import time
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor

import neubau.sequence_attention as sequence_attention
from neubau import AttentionKernelFallbackWarning, Network
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

from benchmarks import speed
from benchmarks.speed import _check_checkout, _peak_memory, _synchronize, _time_alternating, describe_run

FORMAT = "neubau-attention/1"
CASES = ("padding", "windows", "documents", "continuations")
# The runs whose logits and gradients are compared with those of ``sdpa``, where a case has them
COMPARED_RUNS = ("sdpa_compiled", "flex", "varlen", "varlen_compiled")
# The target of a padded position, which the cross-entropy loss leaves out
IGNORED_TARGET = -100
# A network's inputs and the targets of its logits, ``(batch, seq_len)``
Batch = tuple[dict[str, Tensor], Tensor]


@dataclass(frozen=True)
class Size:
    """Model shape and default cases of a preset."""

    vocab_size: int
    d_model: int
    num_heads: int
    d_ff: int
    num_layers: int
    seq_lens: tuple[int, ...]
    windows: tuple[int, ...]
    # Positions of a batch: a batch holds this many over the sequence length rows, at least one
    batch_positions: int
    # The shortest and the longest document of the packed rows
    document_lengths: tuple[int, int]
    # The shortest and the longest prompt and reply of the rows that share prompts, and the replies of a prompt
    prompt_lengths: tuple[int, int]
    reply_lengths: tuple[int, int]
    continuations: tuple[int, ...]


SIZES = {
    # For the test that runs this script: seconds on a CPU
    "tiny": Size(64, 32, 2, 64, 1, (256,), (64,), 512, (8, 96), (8, 32), (4, 24), (2,)),
    # GPT-2 small, whose own positional table ends at 1,024 positions
    "gpt2": Size(
        50257, 768, 12, 3072, 12, (1024, 2048, 4096), (256, 128, 64), 4096, (16, 512), (32, 256), (16, 96), (2, 8)
    ),
}


@dataclass(frozen=True)
class Case:
    """One measurement: a kind of mask at a sequence length and batch size, with the window or the replies of a prompt if it has them."""

    kind: str
    seq_len: int
    batch_size: int
    window: int | None = None
    continuations: int | None = None

    @property
    def name(self) -> str:
        """Return the case's key in a record, such as ``windows-1024-256`` or ``continuations-1024-8``."""

        variant = self.window if self.continuations is None else self.continuations
        return f"{self.kind}-{self.seq_len}" + ("" if variant is None else f"-{variant}")


@dataclass
class Run:
    """One way a case runs: a network, the batches of one step, and the callable that runs them.

    ``model`` is the network itself or the wrapper ``torch.compile`` made of it (``compiled``),
    and ``trains`` is None or why the run measures no training step.
    """

    network: Network
    batches: list[Batch]
    model: Callable[..., Any]
    optimiser: torch.optim.Optimizer
    compiled: bool = False
    trains: str | None = None

    @property
    def tokens(self) -> int:
        """Return the real tokens of one step, those whose targets the loss counts."""

        return sum(int((targets != IGNORED_TARGET).sum()) for _, targets in self.batches)

    @property
    def positions(self) -> int:
        """Return the positions of one step, padding included."""

        return sum(targets.numel() for _, targets in self.batches)


# ---------------------------------------------------------------------------
# Models and batches
# ---------------------------------------------------------------------------


def build_network(
    size: Size,
    seq_len: int,
    *,
    padding_side: Literal["any", "right"],
    sliding_window: int | None = None,
    documents: bool = False,
    continuations: bool = False,
) -> Network:
    """Build a language model of ``size`` in GPT-2's layout for rows of ``seq_len`` positions, without dropout."""

    spec = ModelFactorySpec(
        vocab_size=size.vocab_size,
        d_model=size.d_model,
        num_heads=size.num_heads,
        d_ff=size.d_ff,
        num_encoder_layers=size.num_layers,
        max_seq_len=seq_len,
        norm_first=True,
        activation="gelu_tanh",
        positional_encoding="learned",
        embedding_scale=False,
        attention_dropout_p=0.0,
        ffn_dropout_p=0.0,
        residual_dropout_p=0.0,
        padding_side=padding_side,
        sliding_window=sliding_window,
        documents=documents,
        continuations=continuations,
    )
    return build_default_lm(spec)


def _batch(
    input_ids: Tensor,
    pad_mask: Tensor,
    vocab_size: int,
    generator: torch.Generator,
    documents: Tensor | None = None,
    continuations: Tensor | None = None,
    targets: Tensor | None = None,
) -> Batch:
    """Return the inputs of rows ``input_ids`` with padding ``pad_mask``, and the targets of the real tokens.

    The targets are random unless ``targets`` gives them.
    """

    seq_len = int(input_ids.shape[1])
    if targets is None:
        targets = torch.randint(0, vocab_size, input_ids.shape, generator=generator)
        targets[pad_mask] = IGNORED_TARGET
    inputs = {"input_ids": input_ids, "pad_mask": pad_mask, "causal_mask": make_causal_mask(seq_len)}
    if documents is not None:
        inputs["documents"] = documents
    if continuations is not None:
        inputs["continuations"] = continuations
    return inputs, targets


def left_padded_batch(case: Case, vocab_size: int, generator: torch.Generator) -> Batch:
    """Return a batch padded on the left: the first quarter of every row is padding."""

    input_ids = torch.randint(0, vocab_size, (case.batch_size, case.seq_len), generator=generator)
    pad_mask = torch.zeros(case.batch_size, case.seq_len, dtype=torch.bool)
    pad_mask[:, : case.seq_len // 4] = True
    return _batch(input_ids, pad_mask, vocab_size, generator)


def full_batch(case: Case, vocab_size: int, generator: torch.Generator) -> Batch:
    """Return a batch of rows without padding."""

    input_ids = torch.randint(0, vocab_size, (case.batch_size, case.seq_len), generator=generator)
    return _batch(input_ids, torch.zeros_like(input_ids, dtype=torch.bool), vocab_size, generator)


def packed_and_padded_batches(
    case: Case, vocab_size: int, document_lengths: tuple[int, int], generator: torch.Generator
) -> tuple[Batch, list[Batch]]:
    """Return a batch of rows that pack documents, and the same documents one per row in padded batches.

    The documents' lengths are uniform between the two ``document_lengths``, and the last
    document of a row is cut to the positions left. The padded rows end at the longest
    document; their batches hold as many rows as give the packed batch's positions, at least
    one, and the last batch is filled with the first documents again.
    """

    # The packed rows: tokens, and the number of the document each belongs to
    shortest, longest = document_lengths
    input_ids = torch.randint(0, vocab_size, (case.batch_size, case.seq_len), generator=generator)
    index = torch.zeros(case.batch_size, case.seq_len, dtype=torch.long)
    documents: list[Tensor] = []
    for row in range(case.batch_size):
        start = 0
        while start < case.seq_len:
            drawn = int(torch.randint(shortest, longest + 1, (1,), generator=generator))
            end = min(start + drawn, case.seq_len)
            index[row, start:end] = len(documents)
            documents.append(input_ids[row, start:end])
            start = end
    packed = _batch(input_ids, torch.zeros_like(input_ids, dtype=torch.bool), vocab_size, generator, documents=index)

    # The same documents, one per row
    padded_len = max(2, max(int(document.shape[0]) for document in documents))
    rows = max(1, case.batch_size * case.seq_len // padded_len)
    padded: list[Batch] = []
    for first in range(0, len(documents), rows):
        batch_ids = torch.zeros(rows, padded_len, dtype=torch.long)
        pad_mask = torch.ones(rows, padded_len, dtype=torch.bool)
        for row in range(rows):
            document = documents[(first + row) % len(documents)]
            batch_ids[row, : document.shape[0]] = document
            pad_mask[row, : document.shape[0]] = False
        padded.append(_batch(batch_ids, pad_mask, vocab_size, generator))
    return packed, padded


def shared_and_separate_batches(
    case: Case,
    vocab_size: int,
    prompt_lengths: tuple[int, int],
    reply_lengths: tuple[int, int],
    generator: torch.Generator,
) -> tuple[Batch, list[Batch]]:
    """Return a batch of rows that hold each prompt once before its replies, and the same replies in rows of their own.

    Each prompt has ``case.continuations`` replies; the prompts' and replies' lengths are uniform
    between the two ``prompt_lengths`` and ``reply_lengths``. A prompt whose replies no longer fit
    into its row starts the next one, the positions left are padding, and every row holds a
    prompt at least. The targets are random for the replies' tokens and ignored elsewhere. A
    separate row holds a prompt and one of its replies, with the reply's targets, and ends at the
    longest; the separate batches hold as many rows as give the shared batch's positions, at
    least one, and the last batch is filled with the first rows again.
    """

    # Validate inputs
    replies = case.continuations
    if replies is None or replies < 1:
        raise ValueError(f"a continuations case needs the replies of a prompt, at least 1, got {replies}")
    longest = prompt_lengths[1] + replies * reply_lengths[1]
    if longest > case.seq_len:
        raise ValueError(
            f"a prompt of up to {prompt_lengths[1]} tokens with {replies} replies of up to {reply_lengths[1]} "
            f"needs rows of {longest} positions, got {case.seq_len}"
        )

    def drawn(lengths: tuple[int, int]) -> int:
        """Return a length drawn uniformly between the two ``lengths``."""

        return int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=generator))

    # The shared rows: tokens, the number of the prompt each belongs to and that of its reply, 0 for the prompt
    shape = (case.batch_size, case.seq_len)
    input_ids = torch.randint(0, vocab_size, shape, generator=generator)
    reply_targets = torch.randint(0, vocab_size, shape, generator=generator)
    pad_mask = torch.ones(shape, dtype=torch.bool)
    documents = torch.zeros(shape, dtype=torch.long)
    continuations = torch.zeros(shape, dtype=torch.long)
    targets = torch.full(shape, IGNORED_TARGET)
    rows: list[tuple[Tensor, Tensor]] = []  # the tokens and the targets of each separate row
    prompts = 0
    for row in range(case.batch_size):
        start = 0
        while True:
            lengths = [drawn(prompt_lengths), *(drawn(reply_lengths) for _ in range(replies))]
            if start + sum(lengths) > case.seq_len:
                break
            prompt = input_ids[row, start : start + lengths[0]]
            documents[row, start : start + sum(lengths)] = prompts
            first = start + lengths[0]
            for number, length in enumerate(lengths[1:], start=1):
                reply = slice(first, first + length)
                continuations[row, reply] = number
                targets[row, reply] = reply_targets[row, reply]
                unscored = torch.full((lengths[0],), IGNORED_TARGET)
                rows.append((torch.cat((prompt, input_ids[row, reply])), torch.cat((unscored, targets[row, reply]))))
                first += length
            pad_mask[row, start:first] = False
            prompts += 1
            start = first
        # The padding after a row's last prompt is a document of its own
        documents[row, start:] = prompts
    shared = _batch(
        input_ids, pad_mask, vocab_size, generator, documents=documents, continuations=continuations, targets=targets
    )

    # The same replies, each after its prompt in a row of its own
    separate_len = max(int(tokens.shape[0]) for tokens, _ in rows)
    batch_rows = max(1, case.batch_size * case.seq_len // separate_len)
    separate: list[Batch] = []
    for first in range(0, len(rows), batch_rows):
        batch_ids = torch.zeros(batch_rows, separate_len, dtype=torch.long)
        batch_pad_mask = torch.ones(batch_rows, separate_len, dtype=torch.bool)
        batch_targets = torch.full((batch_rows, separate_len), IGNORED_TARGET)
        for row in range(batch_rows):
            tokens, row_targets = rows[(first + row) % len(rows)]
            batch_ids[row, : tokens.shape[0]] = tokens
            batch_pad_mask[row, : tokens.shape[0]] = False
            batch_targets[row, : tokens.shape[0]] = row_targets
        separate.append(_batch(batch_ids, batch_pad_mask, vocab_size, generator, targets=batch_targets))
    return shared, separate


def _to_device(batch: Batch, device: torch.device) -> Batch:
    """Return ``batch`` with its tensors on ``device``."""

    inputs, targets = batch
    return {name: value.to(device) for name, value in inputs.items()}, targets.to(device)


def blocks_computed(case: Case, inputs: dict[str, Tensor]) -> float:
    """Return the share of the blocks of queries and keys that the case's block mask computes.

    The mask is the one the causal layers give flex attention for ``inputs`` (see
    :class:`~neubau.node_types.CausalEncoderLayer`): of the window alone for full rows, and
    otherwise of the padding, the causal mask, the documents and the continuations.
    """

    device = inputs["input_ids"].device
    if case.kind == "windows":
        block_mask = sequence_attention.sequence_block_mask(case.batch_size, case.seq_len, device, window=case.window)
    else:
        block_mask = sequence_attention.sequence_block_mask(
            case.batch_size,
            case.seq_len,
            device,
            pad_mask=inputs["pad_mask"],
            attn_mask=inputs["causal_mask"],
            documents=inputs.get("documents"),
            continuations=inputs.get("continuations"),
        )
    return round(1 - block_mask.sparsity() / 100, 4)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def flex_attention_on(device: torch.device) -> Iterator[None]:
    """Let neubau run flex attention on ``device`` while the context lasts, as by itself it does on CUDA devices."""

    allowed = sequence_attention.FLEX_ATTENTION_DEVICE_TYPES
    sequence_attention.FLEX_ATTENTION_DEVICE_TYPES = tuple(dict.fromkeys((*allowed, device.type)))
    try:
        yield
    finally:
        sequence_attention.FLEX_ATTENTION_DEVICE_TYPES = allowed


def _autocast(device: torch.device, dtype: str) -> torch.autocast:
    """Return the autocast context of a forward pass: bfloat16 or, for float32, none."""

    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=dtype == "bfloat16")


def _loss(run: Run, batch: Batch, device: torch.device, dtype: str) -> Tensor:
    """Return the cross-entropy loss of ``run`` over the real tokens of ``batch``."""

    inputs, targets = batch
    with _autocast(device, dtype):
        logits = run.model(**inputs)["logits"]
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORED_TARGET)


def _forward_step(run: Run, device: torch.device, dtype: str) -> Callable[[], Tensor]:
    """Return a step that runs the forward pass of each of ``run``'s batches without gradients, and returns the first's logits."""

    def step() -> Tensor:
        """Run the forward passes and return the first batch's logits."""

        with torch.no_grad(), _autocast(device, dtype):
            logits = [run.model(**inputs)["logits"] for inputs, _ in run.batches]
        return logits[0]

    return step


def _train_step(run: Run, device: torch.device, dtype: str) -> Callable[[], Tensor]:
    """Return a step that trains ``run`` on each of its batches: forward pass, loss, backward pass, optimiser step."""

    def step() -> Tensor:
        """Train on each batch and return the last loss."""

        for batch in run.batches:
            loss = _loss(run, batch, device, dtype)
            loss.backward()
            run.optimiser.step()
            # Dropped after the step rather than before the next: a case's runs take their steps in
            # turn, and each network's gradients would otherwise stay on the device meanwhile
            run.optimiser.zero_grad(set_to_none=True)
        return loss.detach()

    return step


def _first_call[Result](step: Callable[[], Result], device: torch.device) -> tuple[float, Result]:
    """Return the seconds of ``step``'s first call, which compiles a compiled run, and what it returned.

    A layer that warns that it attends with scaled dot-product attention instead of the kernel
    it was set to raises ``RuntimeError`` with the warning, since the run would measure the
    other kernel.
    """

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", AttentionKernelFallbackWarning)
        _synchronize(device)
        start = time.perf_counter()
        returned = step()
        _synchronize(device)
        seconds = time.perf_counter() - start
    fallbacks = [
        str(warning.message) for warning in caught if issubclass(warning.category, AttentionKernelFallbackWarning)
    ]
    if fallbacks:
        raise RuntimeError(fallbacks[0])
    # The other warnings of the call, which the record above took
    for warning in caught:
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    return seconds, returned


def _error(error: BaseException) -> str:
    """Return ``error`` as one line of a record."""

    return f"{type(error).__name__}: {(str(error).strip().splitlines() or [''])[0][:300]}"


def _free(device: torch.device) -> None:
    """Free the memory that dropped tensors held."""

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _gradients(run: Run, device: torch.device, dtype: str) -> tuple[float, dict[str, Tensor]]:
    """Return the loss of ``run``'s first batch and the gradient of each parameter, in float32, without a step."""

    run.optimiser.zero_grad(set_to_none=True)
    loss = _loss(run, run.batches[0], device, dtype)
    loss.backward()
    gradients = {
        name: parameter.grad.detach().float().clone()
        for name, parameter in run.network.named_parameters()
        if parameter.grad is not None
    }
    run.optimiser.zero_grad(set_to_none=True)
    return float(loss.detach()), gradients


def compare_gradients(
    loss: float, gradients: dict[str, Tensor], expected_loss: float, expected: dict[str, Tensor]
) -> dict[str, Any]:
    """Return how far ``gradients`` and ``loss`` lie from the expected ones, relative to those.

    ``max_relative_difference`` is the largest norm of a parameter's difference over the norm
    of its expected gradient, ``parameter`` the name of that parameter, and
    ``relative_difference`` the norm of all differences over the norm of all expected gradients.
    """

    if gradients.keys() != expected.keys():
        raise ValueError(
            f"the runs give gradients to other parameters: {sorted(gradients.keys() ^ expected.keys())} differ"
        )
    largest, parameter = -1.0, ""
    difference_square, expected_square = 0.0, 0.0
    for name, gradient in gradients.items():
        difference = float((gradient - expected[name]).norm())
        norm = float(expected[name].norm())
        relative = difference / max(norm, 1e-12)
        if relative > largest:
            largest, parameter = relative, name
        difference_square += difference**2
        expected_square += norm**2
    return {
        "max_relative_difference": largest,
        "parameter": parameter,
        "relative_difference": difference_square**0.5 / max(expected_square**0.5, 1e-12),
        "loss_relative_difference": abs(loss - expected_loss) / max(abs(expected_loss), 1e-12),
    }


def relative_difference(values: Tensor, expected: Tensor) -> float:
    """Return the norm of the difference of ``values`` and ``expected`` over the norm of ``expected``, in float32."""

    expected = expected.detach().float()
    return float((values.detach().float() - expected).norm() / expected.norm().clamp_min(1e-12))


def _train_step_peak(run: Run, step: Callable[[], object], device: torch.device) -> dict[str, float]:
    """Return the peak memory of one training step of ``run``, beyond what is allocated before it, in MiB.

    On a CUDA device the allocator's peak. On a CPU the tensors' peak of an uncompiled run:
    ``torch.compile`` compiles nothing under the dispatch mode that counts them.
    """

    # Without the last step's gradients, so that the allocator's peak includes this step's
    run.optimiser.zero_grad(set_to_none=True)
    if device.type != "cuda":
        return {} if run.compiled else _peak_memory(step, device)
    gc.collect()
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    step()
    torch.cuda.synchronize(device)
    return {"train_step_cuda_peak_mb": round((torch.cuda.max_memory_allocated(device) - before) / 2**20, 3)}


def _build_runs(case: Case, size: Size, device: torch.device, backend: str) -> dict[str, Run]:
    """Build the runs of ``case``: its networks on ``device``, their batches, optimisers and compiled wrappers."""

    def optimiser(network: Network) -> torch.optim.Optimizer:
        """Return AdamW over the weights of ``network``, with its fused step on a CUDA device."""

        return torch.optim.AdamW(network.parameters(), lr=1e-4, fused=device.type == "cuda")

    def wrapped(network: Network) -> Callable[..., Any]:
        """Return ``network`` wrapped with ``torch.compile``, which compiles it into one graph at its first call."""

        return torch.compile(network, backend=backend, fullgraph=True)

    # The case's batch, and the network that takes it
    generator = torch.Generator().manual_seed(1)
    padded: list[Batch] = []
    separate: list[Batch] = []
    torch.manual_seed(0)
    if case.kind == "padding":
        batch = left_padded_batch(case, size.vocab_size, generator)
        network = build_network(size, case.seq_len, padding_side="any")
    elif case.kind == "windows":
        batch = full_batch(case, size.vocab_size, generator)
        network = build_network(size, case.seq_len, padding_side="right", sliding_window=case.window)
    elif case.kind == "documents":
        batch, padded = packed_and_padded_batches(case, size.vocab_size, size.document_lengths, generator)
        network = build_network(size, case.seq_len, padding_side="right", documents=True)
    else:
        batch, separate = shared_and_separate_batches(
            case, size.vocab_size, size.prompt_lengths, size.reply_lengths, generator
        )
        network = build_network(size, case.seq_len, padding_side="right", documents=True, continuations=True)
    network.to(device)
    batches = [_to_device(batch, device)]

    # The same weights under each kernel. Flex attention's gradients have no CPU kernel
    flex = copy.deepcopy(network)
    flex.set_run_settings(attention_kernel="flex")
    no_gradients = (
        None if device.type == "cuda" else f"PyTorch computes no gradients of flex attention on a {device.type} device"
    )
    shared = optimiser(network)
    runs = {
        "sdpa": Run(network, batches, network, shared),
        "sdpa_compiled": Run(network, batches, wrapped(network), shared, compiled=True),
        "flex": Run(flex, batches, wrapped(flex), optimiser(flex), compiled=True, trains=no_gradients),
    }
    if padded:
        # The packed rows under the variable-length kernel, uncompiled and compiled
        varlen = copy.deepcopy(network)
        varlen.set_run_settings(attention_kernel="varlen")
        shared = optimiser(varlen)
        runs["varlen"] = Run(varlen, batches, varlen, shared)
        runs["varlen_compiled"] = Run(varlen, batches, wrapped(varlen), shared, compiled=True)
    # What packing and sharing replace: one document per row, or one prompt with one reply
    for name, alone in (("padded", padded), ("separate", separate)):
        if not alone:
            continue
        torch.manual_seed(0)
        rows = build_network(size, int(alone[0][1].shape[1]), padding_side="right").to(device)
        alone = [_to_device(alone_batch, device) for alone_batch in alone]
        shared = optimiser(rows)
        runs[f"{name}_sdpa"] = Run(rows, alone, rows, shared)
        runs[f"{name}_sdpa_compiled"] = Run(rows, alone, wrapped(rows), shared, compiled=True)
    return runs


def measure_case(
    case: Case,
    size: Size,
    *,
    device: torch.device,
    dtype: str,
    backend: str,
    rounds: int,
    round_time: float,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Build the runs of ``case`` and measure them: the gradients' agreement, then the times and the memory.

    ``size`` gives the lengths of the documents, prompts and replies too.
    """

    runs = _build_runs(case, size, device, backend)
    packed = runs["sdpa"]
    result: dict[str, Any] = {
        **asdict(case),
        "padding_side": packed.network.run_settings["padding_side"],
        "blocks_computed": blocks_computed(case, packed.batches[0][0]),
        "parameters": sum(parameter.numel() for parameter in packed.network.parameters()),
    }
    entries: dict[str, dict[str, Any]] = {
        name: {"tokens": run.tokens, "positions": run.positions, "batches": len(run.batches)}
        for name, run in runs.items()
    }
    if "padded_sdpa" in runs:
        result["documents"] = int(packed.batches[0][0]["documents"].max()) + 1
        result["padded_seq_len"] = int(runs["padded_sdpa"].batches[0][1].shape[1])
    if "separate_sdpa" in runs:
        # Among the real tokens: a row's padding is numbered as one more document
        inputs = packed.batches[0][0]
        result["prompts"] = int(inputs["documents"][~inputs["pad_mask"]].max()) + 1
        result["separate_seq_len"] = int(runs["separate_sdpa"].batches[0][1].shape[1])
    result["runs"] = entries
    compile_seconds = {name: 0.0 for name, run in runs.items() if run.compiled}

    def first_call[Result](name: str, step: Callable[[], Result]) -> Result | None:
        """Return what the first call of ``step`` of run ``name`` returns, or None after recording its error."""

        failure = None
        try:
            seconds, returned = _first_call(step, device)
        except Exception as error:  # noqa: BLE001 - a run that fails is a result too
            failure = _error(error)
        # Outside the handler, whose exception holds the tensors of the failed call
        if failure is not None:
            log(f"{case.name}: {name} failed: {failure}")
            entries[name]["error"] = failure
            _free(device)
            return None
        if name in compile_seconds:
            compile_seconds[name] += seconds
        return returned

    def working(training: bool) -> dict[str, Run]:
        """Return the runs to measure in the given mode, set to it: those without an error, and that train if asked."""

        for run in runs.values():
            run.network.train(training)
        return {
            name: run
            for name, run in runs.items()
            if "error" not in entries[name] and not (training and run.trains is not None)
        }

    # The gradients of one training step with the same weights and batch, before any step changes them
    log(f"{case.name}: gradients")
    working(True)
    gradients: dict[str, Any] = {}
    reference: tuple[float, dict[str, Tensor]] | None = None
    for name in ("sdpa", *(name for name in COMPARED_RUNS if name in runs)):
        run = runs[name]
        if run.trains is not None:
            entries[name]["not_measured"] = {"train_step": run.trains}
            gradients[name] = {"not_measured": run.trains}
            continue
        measured = first_call(name, functools.partial(_gradients, run, device, dtype))
        if name == "sdpa":
            reference = measured
        elif reference is None:
            gradients[name] = {"not_measured": "sdpa, whose gradients the others are compared with, failed"}
        elif measured is not None:
            gradients[name] = compare_gradients(*measured, *reference)
        del measured
    result["gradients"] = gradients
    del reference
    _free(device)

    # Forward passes and training steps, with the runs' calls alternating
    for training, make_step, metric in ((False, _forward_step, "forward"), (True, _train_step, "train_step")):
        log(f"{case.name}: {'training steps' if training else 'forward passes'}")
        steps: dict[str, Callable[[], object]] = {
            name: make_step(run, device, dtype) for name, run in working(training).items()
        }
        # The first call of each compiles a compiled run
        returned = {name: first_call(name, step) for name, step in steps.items()}
        steps = {name: step for name, step in steps.items() if "error" not in entries[name]}
        if not training:
            # How far the logits of the real tokens lie from those of sdpa, with the same weights and batch
            real = packed.batches[0][1] != IGNORED_TARGET
            expected = returned.get("sdpa")
            for name in COMPARED_RUNS:
                logits = returned.get(name)
                if isinstance(logits, Tensor) and isinstance(expected, Tensor):
                    entries[name]["logits_relative_difference"] = relative_difference(logits[real], expected[real])
            del expected, logits
        del returned
        failure = None
        try:
            times = _time_alternating(steps, device=device, rounds=rounds, round_time=round_time)
            for name, milliseconds in times.items():
                entries[name][f"{metric}_ms"] = milliseconds
                entries[name][f"{metric}_tokens_per_s"] = round(runs[name].tokens / milliseconds * 1e3, 1)
            if training:
                for name, step in steps.items():
                    entries[name].update(_train_step_peak(runs[name], step, device))
        except Exception as error:  # noqa: BLE001 - what the case measured before stays in its record
            failure = _error(error)
        if failure is not None:
            log(f"{case.name}: {metric} failed: {failure}")
            result[f"{metric}_error"] = failure
            _free(device)
    for name, seconds in compile_seconds.items():
        if "error" not in entries[name]:
            entries[name]["compile_s"] = round(seconds, 1)
    return result


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _numbers(option: str, value: str | None, default: tuple[int, ...], *, minimum: int) -> tuple[int, ...]:
    """Return the integers of the comma-separated ``value`` of ``option``, or ``default`` without one."""

    if value is None:
        return default
    try:
        numbers = tuple(int(part) for part in value.split(","))
    except ValueError:
        raise ValueError(f"{option} must be comma-separated integers, got {value!r}") from None
    if not numbers or any(number < minimum for number in numbers):
        raise ValueError(f"{option} must be integers of at least {minimum}, got {value!r}")
    return numbers


def _length_range(option: str, value: str | None, default: tuple[int, int]) -> tuple[int, int]:
    """Return the shortest and the longest length of the comma-separated ``value`` of ``option``, or ``default``."""

    lengths = _numbers(option, value, default, minimum=1)
    if len(lengths) != 2 or lengths[0] > lengths[1]:
        raise ValueError(f"{option} must be the shortest and the longest length, got {lengths}")
    return lengths[0], lengths[1]


def plan_cases(args: argparse.Namespace, size: Size) -> tuple[list[Case], Size]:
    """Return the cases that ``args`` ask for, in the order of ``CASES``, and ``size`` with the lengths they ask for."""

    kinds = args.cases.split(",") if args.cases else list(CASES)
    unknown = sorted(set(kinds) - set(CASES))
    if unknown:
        raise ValueError(f"--cases must be of {list(CASES)}, got {unknown}")
    seq_lens = _numbers("--seq-lens", args.seq_lens, size.seq_lens, minimum=2)
    windows = _numbers("--windows", args.windows, size.windows, minimum=1)
    replies = _numbers("--continuations", args.continuations, size.continuations, minimum=1)
    size = replace(
        size,
        document_lengths=_length_range("--document-lengths", args.document_lengths, size.document_lengths),
        prompt_lengths=_length_range("--prompt-lengths", args.prompt_lengths, size.prompt_lengths),
        reply_lengths=_length_range("--reply-lengths", args.reply_lengths, size.reply_lengths),
    )
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError(f"--batch-size must be at least 1, got {args.batch_size}")
    if "windows" in kinds and max(windows) >= min(seq_lens):
        raise ValueError(
            f"--windows must be shorter than every sequence length, got windows {windows} at lengths {seq_lens}"
        )
    longest = size.prompt_lengths[1] + max(replies) * size.reply_lengths[1]
    if "continuations" in kinds and longest > min(seq_lens):
        raise ValueError(
            f"--prompt-lengths and --reply-lengths must fit a prompt and its {max(replies)} replies into every row, "
            f"got up to {longest} tokens for rows of {min(seq_lens)}"
        )
    cases: list[Case] = []
    for kind in CASES:
        if kind not in kinds:
            continue
        for seq_len in seq_lens:
            batch_size = args.batch_size or max(1, size.batch_positions // seq_len)
            for window in windows if kind == "windows" else (None,):
                for number in replies if kind == "continuations" else (None,):
                    cases.append(Case(kind, seq_len, batch_size, window, number))
    return cases, size


def default_output(record: dict[str, Any]) -> Path:
    """Return the default path of a result file: the speed test's, with ``attention-`` before it.

    A record of some of the cases only names them at its end, so that runs of other cases at the
    same commit get files of their own.
    """

    cases = record["settings"]["cases"]
    chosen = "" if len(cases) == len(CASES) else "-" + "-".join(cases)
    speed_output = speed.default_output(record)
    return speed_output.with_name(f"attention-{speed_output.stem}{chosen}.json")


def run(args: argparse.Namespace) -> int:
    """Measure the cases and write the result file."""

    # Validate inputs
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"--device must be a cpu or cuda device, got {args.device!r}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"--device {args.device} needs a CUDA device, which PyTorch finds none of on this machine")
    if args.rounds < 1 or args.round_time <= 0:
        raise ValueError(
            f"--rounds must be at least 1 and --round-time above 0, got {args.rounds} and {args.round_time}"
        )
    cases, size = plan_cases(args, SIZES[args.size])
    dtype = args.dtype or ("bfloat16" if device.type == "cuda" else "float32")
    backend = args.backend or ("inductor" if device.type == "cuda" else "aot_eager")
    torch.set_num_threads(args.threads)

    def log(message: str) -> None:
        """Print the progress of the run."""

        print(message, file=sys.stderr, flush=True)

    record: dict[str, Any] = {"format": FORMAT, "created": datetime.now(UTC).isoformat(timespec="seconds")}
    record.update(describe_run(device))
    record["settings"] = {
        "size": args.size,
        "dtype": dtype,
        "backend": backend,
        "rounds": args.rounds,
        "round_time": args.round_time,
        "cases": [kind for kind in CASES if any(case.kind == kind for case in cases)],
        "seq_lens": sorted({case.seq_len for case in cases}),
        "windows": sorted({case.window for case in cases if case.window is not None}, reverse=True),
        "batch_size": args.batch_size,
        **{key: value for key, value in asdict(size).items() if key not in ("seq_lens", "windows", "continuations")},
        "continuations": sorted({case.continuations for case in cases if case.continuations is not None}),
    }
    record["cases"] = {}
    if device.type == "cuda":
        # Some drivers, as under Windows and WSL, let a process go on into the host's memory once
        # the device's is full, far slower and without an error. Limited to what is free now, a run
        # that does not fit raises the out-of-memory error that its record keeps
        index = torch.cuda.current_device() if device.index is None else device.index
        free, total = torch.cuda.mem_get_info(index)
        torch.cuda.set_per_process_memory_fraction(free / total, index)
        record["settings"]["cuda_memory_limit_mb"] = round(free / 2**20)
    output = Path(args.output) if args.output else default_output(record)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Core computation
    started = time.perf_counter()
    with flex_attention_on(device):
        for case in cases:
            torch._dynamo.reset()
            failure = None
            try:
                record["cases"][case.name] = measure_case(
                    case,
                    size,
                    device=device,
                    dtype=dtype,
                    backend=backend,
                    rounds=args.rounds,
                    round_time=args.round_time,
                    log=log,
                )
            except Exception as error:  # noqa: BLE001 - a case that fails is a result too
                failure = _error(error)
            if failure is not None:
                log(f"{case.name}: failed: {failure}")
                record["cases"][case.name] = {**asdict(case), "error": failure}
            # Free the case's models and graphs before the next one is built
            torch._dynamo.reset()
            _free(device)
            # After every case, so that a run that ends early keeps what it measured
            record["seconds"] = round(time.perf_counter() - started, 1)
            output.write_text(json.dumps(record, indent=2) + "\n")
    print(summary(record))
    print(f"Written to {output}")
    return 0


def summary(record: dict[str, Any]) -> str:
    """Return a table of a result file's measurements, and the gradients' differences below each case."""

    def number(entry: dict[str, Any], key: str, width: int, digits: int) -> str:
        """Return the value of ``key`` as a column, or a dash for a run without it."""

        return f"{entry[key]:>{width},.{digits}f}" if key in entry else f"{'-':>{width}}"

    lines = [
        f"{'case':<22}{'run':<24}{'tokens':>8}{'forward tok/s':>15}{'train tok/s':>13}{'peak MiB':>10}{'compile s':>11}"
    ]
    for name, case in record["cases"].items():
        if "error" in case:
            lines.append(f"{name:<22}failed: {case['error']}")
            continue
        for run_name, entry in case["runs"].items():
            if "error" in entry:
                lines.append(f"{name:<22}{run_name:<24}failed: {entry['error']}")
                continue
            peak = "train_step_cuda_peak_mb" if "train_step_cuda_peak_mb" in entry else "train_step_peak_mb"
            lines.append(
                f"{name:<22}{run_name:<24}{entry['tokens']:>8}"
                + number(entry, "forward_tokens_per_s", 15, 0)
                + number(entry, "train_step_tokens_per_s", 13, 0)
                + number(entry, peak, 10, 1)
                + number(entry, "compile_s", 11, 1)
            )
        for run_name, gradients in case["gradients"].items():
            if "not_measured" in gradients:
                lines.append(f"  gradients of {run_name} not measured: {gradients['not_measured']}")
            else:
                lines.append(
                    f"  gradients of {run_name} within {gradients['max_relative_difference']:.2%} of sdpa's "
                    f"({gradients['parameter']}), {gradients['relative_difference']:.2%} taken together"
                )
        for run_name, entry in case["runs"].items():
            if "logits_relative_difference" in entry:
                lines.append(f"  logits of {run_name} within {entry['logits_relative_difference']:.2%} of sdpa's")
        lines.append(f"  blocks computed under the block mask: {case['blocks_computed']:.1%}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the command line of ``python -m benchmarks.attention``."""

    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.attention", description=(__doc__ or "").split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="measure the cases and write a result file")
    run_parser.add_argument("--device", default="cuda", help="device to run on, a CUDA device or cpu (default cuda)")
    run_parser.add_argument("--size", choices=sorted(SIZES), default="gpt2", help="size preset (default gpt2)")
    run_parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        help="float32, or bfloat16 for bfloat16 autocast (default bfloat16 on a CUDA device, float32 on a CPU)",
    )
    run_parser.add_argument("--cases", help=f"comma-separated cases, of {', '.join(CASES)} (default all)")
    run_parser.add_argument("--seq-lens", help="comma-separated sequence lengths instead of the preset's")
    run_parser.add_argument("--windows", help="comma-separated sliding windows instead of the preset's")
    run_parser.add_argument(
        "--document-lengths", help="shortest and longest document, comma-separated, instead of the preset's"
    )
    run_parser.add_argument(
        "--continuations", help="comma-separated numbers of replies of a prompt instead of the preset's"
    )
    run_parser.add_argument(
        "--prompt-lengths", help="shortest and longest prompt, comma-separated, instead of the preset's"
    )
    run_parser.add_argument(
        "--reply-lengths", help="shortest and longest reply, comma-separated, instead of the preset's"
    )
    run_parser.add_argument(
        "--batch-size", type=int, help="rows of every batch (default: as many as give the preset's positions)"
    )
    run_parser.add_argument(
        "--backend", help="torch.compile backend (default inductor on a CUDA device, aot_eager on a CPU)"
    )
    run_parser.add_argument("--threads", type=int, default=1, help="CPU threads of PyTorch (default 1)")
    run_parser.add_argument("--rounds", type=int, default=10, help="timing rounds per run (default 10)")
    run_parser.add_argument(
        "--round-time", type=float, default=0.2, help="seconds of calls per run and round (default 0.2)"
    )
    run_parser.add_argument(
        "--output", help="result file (default: benchmarks/results/attention-<version>-<commit>-...)"
    )
    args = parser.parse_args(argv)
    _check_checkout("benchmarks.attention")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
