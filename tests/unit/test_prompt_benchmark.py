"""The benchmark of a prompt's call, run on the CPU at its tiny size."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
import importlib
import json
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
RUN = ["run", "--device", "cpu", "--size", "tiny", "--rounds", "2", "--round-time", "0.01"]


@pytest.fixture(scope="module")
def prompts() -> Iterator[ModuleType]:
    # The script is no part of the package: it is imported from the repository root, as `python -m` runs it
    sys.path.insert(0, str(ROOT))
    threads = torch.get_num_threads()
    try:
        yield importlib.import_module("benchmarks.prompts")
    finally:
        sys.path.remove(str(ROOT))
        for name in [name for name in sys.modules if name.split(".")[0] == "benchmarks"]:
            del sys.modules[name]
        # A run sets PyTorch's threads for the whole process
        torch.set_num_threads(threads)


def test_prompt_benchmark_records_both_ways_on_the_cpu(
    prompts: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "prompts.json"

    assert prompts.main([*RUN, "--output", str(output)]) == 0

    record = json.loads(output.read_text())
    assert record["format"] == "neubau-prompts/1"
    assert record["settings"]["size"] == "tiny" and record["settings"]["prompt_len"] == 16
    whole, positions = record["results"]["whole"], record["results"]["positions"]
    assert whole["ms_per_call"] > 0 and positions["ms_per_call"] > 0
    # The whole call holds the logits of 4 prompts of 16 positions, the other those of 4 positions
    assert whole["peak_mb"] > positions["peak_mb"] > 0
    assert positions["largest_logit_difference"] < 1e-4
    printed = capsys.readouterr().out
    assert "| Every position |" in printed and "| After the last token only |" in printed
    assert f"Written to {output}" in printed


def test_prompt_benchmark_names_its_result_after_the_run(prompts: ModuleType) -> None:
    record = {
        "neubau": {"version": "0.3.0", "commit": "0123456789", "uncommitted_changes": False},
        "settings": {"size": "gpt2", "dtype": "bfloat16"},
        "environment": {"device": "cuda:0"},
    }

    assert prompts.default_output(record).name == "prompts-0.3.0-0123456-cuda-gpt2-bfloat16.json"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--prompt-len", "64"], "longer than the 32 positions of tiny"),
        (["--prompt-len", "1"], "--prompt-len must be at least 2"),
    ],
)
def test_prompt_benchmark_refuses_prompts_it_cannot_run(
    prompts: ModuleType, tmp_path: Path, options: list[str], message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        prompts.main([*RUN, *options, "--output", str(tmp_path / "prompts.json")])


def test_prompt_benchmark_refuses_a_cuda_device_the_machine_lacks(prompts: ModuleType, tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA device")
    with pytest.raises(SystemExit, match="needs a CUDA device"):
        prompts.main(["run", "--device", "cuda", "--size", "tiny", "--output", str(tmp_path / "prompts.json")])
