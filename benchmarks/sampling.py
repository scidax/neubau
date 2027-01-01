"""What a step's draw costs when each prompt samples from a generator of its own.

With one generator per prompt, ``generate`` draws each sequence's tokens from its own generator, so
that they do not depend on the other prompts. The generators are usually on the host while the
logits are on a GPU. This script draws the next token of every row from one batch of logits in three
ways, which take turns, and copies the tokens to the host after each draw, as a step of continuous
batching does:

- ``row_by_row``: as neubau drew up to 0.3.0: the logits move to the generators' device, and
  ``torch.multinomial`` draws for each row alone;
- ``one_call``: as ``generate`` draws now: each generator gives one number, and all rows find their
  tokens among the cumulative probabilities on the logits' device;
- ``one_generator``: ``torch.multinomial`` for all rows with one generator on the logits' device,
  whose tokens depend on the batch.

It records the median time of a draw in each way.

    python -m benchmarks.sampling run
    python -m benchmarks.sampling run --device cuda --dtype bfloat16

The result goes to ``benchmarks/results/sampling-<version>-<commit>-<device>-<size>[-<dtype>].json``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
import argparse
import json
import sys
import time

import torch
from torch import Tensor

from neubau.generation import _probabilities, _Sampling

from benchmarks.speed import RESULTS, _check_checkout, _time_alternating, describe_run

FORMAT = "neubau-sampling/1"
WAYS = ("row_by_row", "one_call", "one_generator")


@dataclass(frozen=True)
class Size:
    """The logits of a step: the rows that draw and the vocabulary they draw from."""

    rows: int
    vocab_size: int


SIZES = {
    # Small enough for a test
    "tiny": Size(4, 2000),
    # A batch of replies over GPT-2's vocabulary, as neubau-lm's reinforcement learning samples
    "gpt2": Size(32, 50257),
}


def measure(
    size: Size,
    *,
    device: torch.device,
    dtype: torch.dtype,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    rounds: int,
    round_time: float,
) -> dict[str, dict[str, float]]:
    """Return the time of a step's draw in each way."""

    logits = 3.0 * torch.randn(size.rows, size.vocab_size, generator=torch.Generator().manual_seed(0))
    logits = logits.to(device, dtype)
    prompts: list[int | None] = list(range(size.rows))
    generators = [torch.Generator().manual_seed(seed) for seed in range(size.rows)]
    per_prompt = _Sampling.of(temperature, top_k, top_p, generators, size.rows)
    shared = _Sampling.of(temperature, top_k, top_p, torch.Generator(device).manual_seed(0), size.rows)

    def row_by_row() -> Tensor:
        probabilities = _probabilities(logits.to("cpu"), temperature=temperature, top_k=top_k, top_p=top_p)
        drawn = [torch.multinomial(probabilities[row], 1, generator=each) for row, each in enumerate(generators)]
        return torch.cat(drawn).to(device).cpu()

    def one_call() -> Tensor:
        return per_prompt.choose(logits, prompts).cpu()

    def one_generator() -> Tensor:
        return shared.choose(logits, prompts).cpu()

    steps: dict[str, Callable[[], Tensor]] = {
        "row_by_row": row_by_row,
        "one_call": one_call,
        "one_generator": one_generator,
    }
    times = _time_alternating(steps, device=device, rounds=rounds, round_time=round_time)
    return {name: {"ms_per_draw": times[name]} for name in steps}


def default_output(record: dict[str, Any]) -> Path:
    """Return the default path of a result file: version, commit, device, size and a dtype other than float32."""

    neubau_info = record["neubau"]
    settings = record["settings"]
    commit = (neubau_info["commit"] or "nocommit")[:7] + ("-changed" if neubau_info["uncommitted_changes"] else "")
    dtype = "" if settings["dtype"] == "float32" else f"-{settings['dtype']}"
    device = str(record["environment"]["device"]).split(":")[0]
    return RESULTS / f"sampling-{neubau_info['version']}-{commit}-{device}-{settings['size']}{dtype}.json"


def summary(record: dict[str, Any]) -> str:
    """Return the result as a table: one row for each way of drawing."""

    settings = record["settings"]
    filters = "".join(f", {name} {settings[name]}" for name in ("top_k", "top_p") if settings[name] is not None)
    lines = [
        f"{settings['rows']} rows, vocabulary of {settings['vocab_size']}, temperature {settings['temperature']}"
        f"{filters}, {settings['dtype']} on {record['environment']['device_name']}",
        "",
        "| Draw | Time per step (ms) |",
        "|---|---:|",
    ]
    labels = {
        "row_by_row": "A generator per prompt, row by row on the host",
        "one_call": "A generator per prompt, all rows in one call",
        "one_generator": "One generator for all rows",
    }
    for way in WAYS:
        lines.append(f"| {labels[way]} | {record['results'][way]['ms_per_draw']:.3f} |")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Measure the draws and write the result file."""

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda needs a CUDA device, and this machine has none")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    overrides = {key: value for key, value in (("rows", args.rows), ("vocab_size", args.vocab_size)) if value}
    size = replace(SIZES[args.size], **overrides)
    if size.rows < 1 or size.vocab_size < 2:
        raise SystemExit("--rows must be at least 1 and --vocab-size at least 2")
    if args.temperature <= 0:
        raise SystemExit("--temperature must be above 0: a temperature of 0 draws nothing")

    record: dict[str, Any] = {"format": FORMAT, "created": datetime.now(UTC).isoformat(timespec="seconds")}
    record.update(describe_run(device))
    record["settings"] = {
        "size": args.size,
        "dtype": args.dtype,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "rounds": args.rounds,
        "round_time": args.round_time,
        **asdict(size),
    }
    started = time.perf_counter()
    record["results"] = measure(
        size,
        device=device,
        dtype=getattr(torch, args.dtype),
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        rounds=args.rounds,
        round_time=args.round_time,
    )
    record["seconds"] = round(time.perf_counter() - started, 1)
    output = Path(args.output) if args.output else default_output(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(summary(record))
    print(f"Written to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""

    parser = argparse.ArgumentParser(prog="python -m benchmarks.sampling", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="measure a step's draw and write a result file")
    run_parser.add_argument("--device", default="cpu", help="device of the logits, such as cpu or cuda (default cpu)")
    run_parser.add_argument("--size", choices=sorted(SIZES), default="gpt2", help="rows and vocabulary (default gpt2)")
    run_parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="float32", help="dtype of the logits"
    )
    run_parser.add_argument("--temperature", type=float, default=1.0, help="temperature of the sampling (default 1)")
    run_parser.add_argument("--top-k", type=int, help="sample from the k most likely tokens")
    run_parser.add_argument("--top-p", type=float, help="sample from the nucleus of this probability")
    run_parser.add_argument("--threads", type=int, default=1, help="CPU threads of PyTorch (default 1)")
    run_parser.add_argument("--rounds", type=int, default=10, help="timing rounds (default 10)")
    run_parser.add_argument("--round-time", type=float, default=0.5, help="seconds of draws per round (default 0.5)")
    run_parser.add_argument("--rows", type=int, help="number of rows instead of the size's")
    run_parser.add_argument("--vocab-size", type=int, help="size of the vocabulary instead of the size's")
    run_parser.add_argument(
        "--output", help="result file (default: benchmarks/results/sampling-<version>-<commit>-...)"
    )
    args = parser.parse_args(argv)
    _check_checkout("benchmarks.sampling")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
