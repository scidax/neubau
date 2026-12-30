"""The benchmark of flex attention and the variable-length kernel, run on the CPU at its tiny size."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
import dataclasses
import importlib
import json
import sys

import pytest
import torch

import neubau.sequence_attention as sequence_attention

from helpers import VARLEN_CALLS, run_varlen_stand_in

ROOT = Path(__file__).resolve().parents[2]
RUN = ["run", "--device", "cpu", "--size", "tiny", "--rounds", "2", "--round-time", "0.01"]
# Each kind of case at the tiny size: its name in a record, and the share of the blocks its mask computes
TINY_CASES = {
    "padding": ("padding-256", 0.75),
    "windows": ("windows-256-64", 0.75),
    "documents": ("documents-256", 0.75),
}
NO_GRADIENTS = "PyTorch computes no gradients of flex attention on a cpu device"
# What the layers warn of when the variable-length kernel is asked for on a CPU in float32
NO_VARLEN_KERNEL = (
    "CausalEncoderLayer 'text_encoder_0' attends with scaled dot-product attention, not the "
    "variable-length kernel (attention_kernel='varlen'): it runs on a cpu device, and the variable-length kernel "
    "runs on cuda devices only; it computes in float32, and the variable-length kernel takes float16 and bfloat16 only"
)


@pytest.fixture(scope="module")
def attention() -> Iterator[ModuleType]:
    # The script is no part of the package: it is imported from the repository root, as `python -m` runs it
    sys.path.insert(0, str(ROOT))
    threads = torch.get_num_threads()
    try:
        yield importlib.import_module("benchmarks.attention")
    finally:
        sys.path.remove(str(ROOT))
        for name in [name for name in sys.modules if name.split(".")[0] == "benchmarks"]:
            del sys.modules[name]
        # A run sets PyTorch's threads for the whole process
        torch.set_num_threads(threads)


@pytest.mark.parametrize("kind", sorted(TINY_CASES))
def test_attention_benchmark_records_a_case_on_the_cpu(
    attention: ModuleType, kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = tmp_path / "attention.json"

    assert attention.main([*RUN, "--cases", kind, "--output", str(result)]) == 0

    record = json.loads(result.read_text())
    assert record["format"] == attention.FORMAT
    settings = record["settings"]
    assert (settings["size"], settings["dtype"], settings["backend"]) == ("tiny", "float32", "aot_eager")
    assert settings["cases"] == [kind] and settings["seq_lens"] == [256]
    assert attention.default_output(record).name.startswith(f"attention-{record['neubau']['version']}-")
    assert attention.default_output(record).name.endswith(f"-cpu-tiny-{kind}.json")
    name, blocks = TINY_CASES[kind]
    assert list(record["cases"]) == [name]
    case = record["cases"][name]
    assert (case["kind"], case["seq_len"], case["batch_size"]) == (kind, 256, 2)
    assert case["window"] == (64 if kind == "windows" else None)
    assert case["blocks_computed"] == blocks

    runs = case["runs"]
    packed = ["varlen", "varlen_compiled", "padded_sdpa", "padded_sdpa_compiled"] if kind == "documents" else []
    assert list(runs) == ["sdpa", "sdpa_compiled", "flex", *packed]
    # PyTorch has no variable-length kernel for a CPU: its runs record the layers' warning
    varlen = {run_name: runs.pop(run_name) for run_name in packed[:2]}
    for entry in varlen.values():
        # A record keeps the first 300 characters of an error
        assert entry["error"] == f"RuntimeError: {NO_VARLEN_KERNEL[:300]}"
        assert "forward_ms" not in entry and "train_step_ms" not in entry and "compile_s" not in entry
    assert "error" not in case and not any("error" in entry for entry in runs.values())
    assert sorted(case["gradients"]) == ["flex", "sdpa_compiled"]
    for run_name, entry in runs.items():
        assert 0 < entry["tokens"] <= entry["positions"]
        assert entry["forward_ms"] > 0
        assert entry["forward_tokens_per_s"] == pytest.approx(entry["tokens"] / entry["forward_ms"] * 1e3, rel=1e-3)
        compiled = run_name != "sdpa" and run_name != "padded_sdpa"
        assert ("compile_s" in entry) == compiled
        if run_name == "flex":
            continue
        assert entry["train_step_tokens_per_s"] == pytest.approx(
            entry["tokens"] / entry["train_step_ms"] * 1e3, rel=1e-3
        )
        # The tensors of a compiled step are not counted on a CPU
        assert ("train_step_peak_mb" in entry) == (not compiled)
    # The first quarter of the padded batch's rows is padding; the other cases' rows are full
    assert (runs["sdpa"]["tokens"], runs["sdpa"]["positions"]) == ((384 if kind == "padding" else 512), 512)
    assert runs["flex"]["tokens"] == runs["sdpa_compiled"]["tokens"] == runs["sdpa"]["tokens"]

    # Flex attention's forward pass runs on the CPU and gives the logits of scaled dot-product attention
    flex = runs["flex"]
    assert flex["logits_relative_difference"] < 1e-5
    assert runs["sdpa_compiled"]["logits_relative_difference"] < 1e-5
    # Its gradients have no CPU kernel, so its training step and gradients are not measured
    assert flex["not_measured"] == {"train_step": NO_GRADIENTS}
    assert "train_step_ms" not in flex and "train_step_tokens_per_s" not in flex
    assert case["gradients"]["flex"] == {"not_measured": NO_GRADIENTS}
    compiled_gradients = case["gradients"]["sdpa_compiled"]
    assert compiled_gradients["max_relative_difference"] < 1e-5 and compiled_gradients["parameter"]
    assert compiled_gradients["relative_difference"] < 1e-5 and compiled_gradients["loss_relative_difference"] < 1e-5

    if kind == "documents":
        # The padded rows hold the packed rows' documents, the first ones a second time, and padding
        assert case["documents"] > case["batch_size"] and case["padded_seq_len"] <= 96
        assert runs["padded_sdpa"]["tokens"] >= runs["sdpa"]["tokens"]
        assert runs["padded_sdpa"]["positions"] > runs["padded_sdpa"]["tokens"]
        assert runs["padded_sdpa"]["batches"] == runs["padded_sdpa_compiled"]["batches"] >= 1
    output = capsys.readouterr().out
    assert f"gradients of flex not measured: {NO_GRADIENTS}" in output
    assert f"Written to {result}" in output
    # neubau runs flex attention on CUDA devices only again
    assert sequence_attention.FLEX_ATTENTION_DEVICE_TYPES == ("cuda",)


def test_a_flex_run_whose_layers_fall_back_records_the_warning_instead_of_times(
    attention: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Heads of 8 dimensions, which flex attention's kernels do not take
    small_heads = dataclasses.replace(attention.SIZES["tiny"], num_heads=4)
    monkeypatch.setitem(attention.SIZES, "tiny", small_heads)
    result = tmp_path / "attention.json"

    assert attention.main([*RUN, "--cases", "windows", "--output", str(result)]) == 0

    case = json.loads(result.read_text())["cases"]["windows-256-64"]
    flex = case["runs"]["flex"]
    assert "attends with scaled dot-product attention, not flex attention" in flex["error"]
    assert "its heads have 8 dimensions" in flex["error"]
    assert "forward_ms" not in flex and "compile_s" not in flex
    # The other runs are measured all the same
    for run_name in ("sdpa", "sdpa_compiled"):
        assert case["runs"][run_name]["forward_ms"] > 0 and case["runs"][run_name]["train_step_ms"] > 0
    assert "windows-256-64      flex                  failed: RuntimeError" in attention.summary(
        {"cases": {"windows-256-64": case}}
    )


def test_the_variable_length_runs_are_measured_where_the_kernel_runs(
    attention: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stand-in for the kernel, which has no CPU version
    run_varlen_stand_in(monkeypatch)
    VARLEN_CALLS.clear()
    result = tmp_path / "attention.json"

    assert attention.main([*RUN, "--cases", "documents", "--output", str(result)]) == 0

    case = json.loads(result.read_text())["cases"]["documents-256"]
    assert VARLEN_CALLS and all(call["documents"] == case["documents"] for call in VARLEN_CALLS)
    for run_name in ("varlen", "varlen_compiled"):
        entry = case["runs"][run_name]
        assert "error" not in entry and entry["tokens"] == case["runs"]["sdpa"]["tokens"] == 512
        assert entry["forward_ms"] > 0 and entry["train_step_ms"] > 0
        assert ("compile_s" in entry) == (run_name == "varlen_compiled")
        # The kernel gives the logits and the gradients of the dense mask
        assert entry["logits_relative_difference"] < 1e-5
        gradients = case["gradients"][run_name]
        assert gradients["max_relative_difference"] < 1e-4 and gradients["loss_relative_difference"] < 1e-5
    assert "gradients of varlen_compiled within" in attention.summary({"cases": {"documents-256": case}})
    VARLEN_CALLS.clear()


def test_packed_rows_fill_up_and_the_padded_rows_hold_the_same_documents(attention: ModuleType) -> None:
    case = attention.Case("documents", seq_len=64, batch_size=3)
    generator = torch.Generator().manual_seed(0)

    (inputs, targets), padded = attention.packed_and_padded_batches(case, 50, (5, 20), generator)

    # Every position of the packed rows holds a real token of a document
    assert inputs["input_ids"].shape == (3, 64) and not inputs["pad_mask"].any()
    assert (targets != attention.IGNORED_TARGET).all()
    lengths = [
        int(length) for row in inputs["documents"] for length in torch.unique_consecutive(row, return_counts=True)[1]
    ]
    assert sum(lengths) == 3 * 64 and max(lengths) <= 20
    # Only a row's last document, cut to the positions left, may be shorter than the shortest
    assert sum(length < 5 for length in lengths) <= 3
    # One document per padded row, in batches of the packed batch's positions
    rows = 3 * 64 // max(lengths)
    assert len(padded) == -(-len(lengths) // rows)
    tokens = inputs["input_ids"].flatten()
    starts = [sum(lengths[:number]) for number in range(len(lengths))]
    for number in range(len(padded) * rows):
        padded_inputs, padded_targets = padded[number // rows]
        assert padded_inputs["input_ids"].shape == (rows, max(lengths)) and "documents" not in padded_inputs
        # The last batch is filled with the first documents again
        document = number % len(lengths)
        length, row = lengths[document], number % rows
        assert torch.equal(
            padded_inputs["input_ids"][row, :length], tokens[starts[document] : starts[document] + length]
        )
        assert not padded_inputs["pad_mask"][row, :length].any() and padded_inputs["pad_mask"][row, length:].all()
        assert (padded_targets[row, :length] != attention.IGNORED_TARGET).all()
        assert (padded_targets[row, length:] == attention.IGNORED_TARGET).all()


def test_gradients_are_compared_by_the_largest_relative_difference_of_a_parameter(attention: ModuleType) -> None:
    expected = {"first": torch.tensor([3.0, 4.0]), "second": torch.tensor([0.0, 2.0])}
    gradients = {"first": torch.tensor([3.0, 4.5]), "second": torch.tensor([0.0, 1.0])}

    compared = attention.compare_gradients(1.1, gradients, 1.0, expected)

    assert compared["parameter"] == "second"
    assert compared["max_relative_difference"] == pytest.approx(0.5)
    assert compared["relative_difference"] == pytest.approx((0.5**2 + 1.0**2) ** 0.5 / (5.0**2 + 2.0**2) ** 0.5)
    assert compared["loss_relative_difference"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match=r"the runs give gradients to other parameters: \['second'\] differ"):
        attention.compare_gradients(1.0, {"first": gradients["first"]}, 1.0, expected)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--cases", "padding,prompts"],
            r"--cases must be of \['padding', 'windows', 'documents'\], got \['prompts'\]",
        ),
        (["--seq-lens", "256,long"], "--seq-lens must be comma-separated integers, got '256,long'"),
        (["--seq-lens", "1"], "--seq-lens must be integers of at least 2, got '1'"),
        (["--windows", "256"], r"--windows must be shorter than every sequence length, got windows \(256,\)"),
        (
            ["--document-lengths", "9,8"],
            r"--document-lengths must be the shortest and the longest length, got \(9, 8\)",
        ),
        (["--batch-size", "0"], "--batch-size must be at least 1, got 0"),
        (["--rounds", "0"], "--rounds must be at least 1 and --round-time above 0, got 0 and 0.01"),
        (["--device", "mps"], "--device must be a cpu or cuda device, got 'mps'"),
    ],
)
def test_attention_benchmark_refuses_options_it_cannot_run(
    attention: ModuleType, options: list[str], message: str, tmp_path: Path
) -> None:
    result = tmp_path / "attention.json"

    with pytest.raises(ValueError, match=message):
        attention.main([*RUN, *options, "--output", str(result)])

    assert not result.exists()


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a CUDA device")
def test_attention_benchmark_refuses_a_cuda_device_the_machine_lacks(attention: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--device cuda needs a CUDA device"):
        attention.main([*RUN, "--device", "cuda", "--output", str(tmp_path / "attention.json")])
