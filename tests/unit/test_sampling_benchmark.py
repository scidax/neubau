"""The benchmark of a step's draw with a generator per prompt, run on the CPU at its tiny size."""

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
def sampling() -> Iterator[ModuleType]:
    # The script is no part of the package: it is imported from the repository root, as `python -m` runs it
    sys.path.insert(0, str(ROOT))
    threads = torch.get_num_threads()
    try:
        yield importlib.import_module("benchmarks.sampling")
    finally:
        sys.path.remove(str(ROOT))
        for name in [name for name in sys.modules if name.split(".")[0] == "benchmarks"]:
            del sys.modules[name]
        # A run sets PyTorch's threads for the whole process
        torch.set_num_threads(threads)


def test_sampling_benchmark_records_the_three_draws_on_the_cpu(
    sampling: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "sampling.json"

    assert sampling.main([*RUN, "--top-k", "50", "--top-p", "0.9", "--output", str(output)]) == 0

    record = json.loads(output.read_text())
    assert record["format"] == "neubau-sampling/1"
    settings = record["settings"]
    assert settings["size"] == "tiny" and settings["rows"] == 4 and settings["vocab_size"] == 2000
    assert settings["top_k"] == 50 and settings["top_p"] == 0.9
    assert set(record["results"]) == {"row_by_row", "one_call", "one_generator"}
    assert all(result["ms_per_draw"] > 0 for result in record["results"].values())
    printed = capsys.readouterr().out
    assert "4 rows, vocabulary of 2000, temperature 1.0, top_k 50, top_p 0.9, float32" in printed
    assert "| A generator per prompt, all rows in one call |" in printed
    assert f"Written to {output}" in printed


def test_sampling_benchmark_names_its_result_after_the_run(sampling: ModuleType) -> None:
    record = {
        "neubau": {"version": "0.3.0", "commit": "0123456789", "uncommitted_changes": False},
        "settings": {"size": "gpt2", "dtype": "bfloat16"},
        "environment": {"device": "cuda:0"},
    }

    assert sampling.default_output(record).name == "sampling-0.3.0-0123456-cuda-gpt2-bfloat16.json"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--vocab-size", "1"], "--vocab-size at least 2"),
        (["--temperature", "0"], "--temperature must be above 0"),
    ],
)
def test_sampling_benchmark_refuses_draws_it_cannot_run(
    sampling: ModuleType, tmp_path: Path, options: list[str], message: str
) -> None:
    with pytest.raises(SystemExit, match=message):
        sampling.main([*RUN, *options, "--output", str(tmp_path / "sampling.json")])


def test_sampling_benchmark_refuses_a_cuda_device_the_machine_lacks(sampling: ModuleType, tmp_path: Path) -> None:
    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA device")
    with pytest.raises(SystemExit, match="needs a CUDA device"):
        sampling.main([*RUN[:2], "cuda", *RUN[3:], "--output", str(tmp_path / "sampling.json")])
