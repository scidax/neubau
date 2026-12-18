from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
import importlib.util
import json
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def speed() -> Iterator[ModuleType]:
    # The script is no part of the package, so it is loaded from its file
    name = "neubau_benchmark_speed"
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / "speed.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[name]


def test_speed_benchmark_records_the_models_and_flags_slowdowns(
    speed: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = tmp_path / "speed.json"
    # End to end, as before a release, at the tiny size
    completed = subprocess.run(
        [sys.executable, "-m", "benchmarks.speed", "run", "--size", "tiny", "--rounds", "2", "--round-time", "0.01"]
        + ["--output", str(result)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    record = json.loads(result.read_text())
    assert record["format"] == speed.FORMAT
    assert record["settings"]["size"] == "tiny"
    assert set(record["models"]) == set(speed.MODELS)
    for name, model in record["models"].items():
        implementations = ["neubau"] if name == "population" else ["neubau", "plain"]
        assert [key for key in ("neubau", "plain") if key in model] == implementations
        for implementation in implementations:
            assert model[implementation]["forward_ms"] > 0
            assert model[implementation]["train_step_ms"] > 0
            assert model[implementation]["train_step_peak_mb"] > 0
        if name != "population":
            assert model["max_abs_diff"] <= speed.TOLERANCE
    # The dense language model and the fixed dispatch compile into one graph
    assert record["models"]["dense"]["neubau"]["graph_breaks"] == 0
    assert record["models"]["moe_fixed"]["neubau"]["graph_breaks"] == 0
    assert record["models"]["moe"]["neubau"]["graph_breaks"] > 0

    # Compared with itself, nothing got slower
    assert speed.main(["compare", str(result), str(result)]) == 0
    assert "No slowdown beyond 10%" in capsys.readouterr().out

    slower = json.loads(result.read_text())
    slower["models"]["dense"]["neubau"]["forward_ms"] *= 1.5
    slower["models"]["moe"]["plain"]["train_step_ms"] /= 1.25
    slower["models"]["population"]["neubau"]["train_step_peak_mb"] *= 1.2
    breaks = slower["models"]["moe_fixed"]["neubau"]["graph_breaks"]
    slower["models"]["moe_fixed"]["neubau"]["graph_breaks"] += 1
    slower_path = tmp_path / "slower.json"
    slower_path.write_text(json.dumps(slower))

    assert speed.main(["compare", str(result), str(slower_path)]) == 1
    output = capsys.readouterr().out
    assert "dense forward_ms: +50.0% relative to plain" in output
    # A plain model that got faster makes NEUBAU slower relative to it
    assert "moe train_step_ms: +25.0% relative to plain" in output
    assert "population train_step_peak_mb: +20.0%" in output
    assert f"moe_fixed graph_breaks: {breaks} -> {breaks + 1}" in output
    assert speed.main(["compare", str(result), str(slower_path), "--threshold", "0.6"]) == 1
    assert capsys.readouterr().out.split("Slowdowns beyond 60%:")[1].split() == [
        "moe_fixed",
        "graph_breaks:",
        str(breaks),
        "->",
        str(breaks + 1),
    ]


def test_speed_benchmark_times_compiled_models_and_flags_failures_to_compile(
    speed: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = tmp_path / "compiled.json"
    # AOTAutograd without Inductor compiles in seconds, through the same wrappers and backward passes
    completed = subprocess.run(
        [sys.executable, "-m", "benchmarks.speed", "run", "--size", "tiny", "--rounds", "2", "--round-time", "0.01"]
        + ["--models", "dense,moe", "--compile", "aot_eager", "--output", str(result)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    record = json.loads(result.read_text())
    assert record["settings"]["compile"] == "aot_eager"
    assert speed.default_output(record).name.endswith("-cpu-tiny-compiled.json")
    for model in record["models"].values():
        assert "compile_error" not in model
        for implementation in ("neubau", "plain"):
            entry = model[implementation]
            assert entry["compiled_forward_ms"] > 0 and entry["compiled_train_step_ms"] > 0
            assert entry["compile_s"] > 0
        assert model["compiled_forward_vs_plain"] > 0 and model["compiled_train_step_vs_plain"] > 0
    assert "compiled fwd" in completed.stdout

    slower = json.loads(result.read_text())
    slower["models"]["dense"]["neubau"]["compiled_train_step_ms"] *= 1.5
    slower["models"]["moe"]["compile_error"] = "RuntimeError: no kernel"
    slower_path = tmp_path / "slower.json"
    slower_path.write_text(json.dumps(slower))

    assert speed.main(["compare", str(result), str(slower_path)]) == 1
    output = capsys.readouterr().out
    assert "dense compiled_train_step_ms: +50.0% relative to plain" in output
    assert "moe failed to compile" in output
    assert "compiling failed: RuntimeError: no kernel" in speed.summary(slower)
    # A file without compiled times compares with one that has them on the times both have
    plain_record = json.loads(result.read_text())
    for model in plain_record["models"].values():
        for implementation in ("neubau", "plain"):
            for metric in ("compiled_forward_ms", "compiled_train_step_ms", "compile_s"):
                del model[implementation][metric]
    plain_record["settings"]["compile"] = None
    plain_path = tmp_path / "eager.json"
    plain_path.write_text(json.dumps(plain_record))
    assert speed.main(["compare", str(plain_path), str(result)]) == 0
    output = capsys.readouterr().out
    assert "compile differs: None -> 'aot_eager'" in output
    assert "compiled_forward_ms" not in output
