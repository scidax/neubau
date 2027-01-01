"""What a prompt's call costs with every position's logits, and with those after the last token alone.

A key-value cache runs a batch of prompts in one call: every position goes through the layers,
which fills the cache, and generation then reads the logits after each prompt's last token. This
script measures that call twice on one cache, the two taking turns:

- ``whole``: a call of the cache's network, from whose logits the last positions are picked;
- ``positions``: ``cache.network.outputs_at``, which picks the positions before the final norm and
  the projection onto the vocabulary, as ``generate`` does.

For each it records the median time of a call and the peak memory of one call beyond what is
allocated before it, and the largest difference between the two results.

    python -m benchmarks.prompts run
    python -m benchmarks.prompts run --device cuda --dtype bfloat16 --size gpt2

The result goes to ``benchmarks/results/prompts-<version>-<commit>-<device>-<size>[-<dtype>].json``.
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

from neubau import KVCache
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.utils import make_causal_mask

from benchmarks.speed import RESULTS, _check_checkout, _peak_memory, _time_alternating, describe_run

FORMAT = "neubau-prompts/1"
WAYS = ("whole", "positions")


@dataclass(frozen=True)
class Size:
    """A model and the batch of prompts it reads."""

    vocab_size: int
    d_model: int
    num_heads: int
    d_ff: int
    num_layers: int
    max_seq_len: int
    batch_size: int
    prompt_len: int


SIZES = {
    # Small enough for a test, with a vocabulary wide enough for the logits to be its largest tensors
    "tiny": Size(2000, 32, 4, 64, 2, 32, 4, 16),
    # neubau-lm's small preset
    "small": Size(50257, 384, 6, 1536, 6, 256, 32, 128),
    "gpt2": Size(50257, 768, 12, 3072, 12, 1024, 32, 128),
}


def measure(
    size: Size, *, device: torch.device, dtype: torch.dtype, rounds: int, round_time: float
) -> dict[str, dict[str, float]]:
    """Return the time and peak memory of a prompt's call in both ways, and how far their logits differ."""

    torch.manual_seed(0)
    lm = build_default_lm(
        ModelFactorySpec(
            vocab_size=size.vocab_size,
            d_model=size.d_model,
            num_heads=size.num_heads,
            d_ff=size.d_ff,
            max_seq_len=size.max_seq_len,
            num_encoder_layers=size.num_layers,
            attention_dropout_p=0.0,
            ffn_dropout_p=0.0,
        )
    )
    lm = lm.to(device, dtype).eval()
    # Prompts of every length from half the longest on, as a batch of real prompts has
    lengths = torch.linspace(size.prompt_len // 2, size.prompt_len, size.batch_size).long().to(device)
    lengths[-1] = size.prompt_len
    inputs = {
        "input_ids": torch.randint(0, size.vocab_size, (size.batch_size, size.prompt_len), device=device),
        "pad_mask": torch.arange(size.prompt_len, device=device)[None, :] >= lengths[:, None],
        "causal_mask": make_causal_mask(size.prompt_len, device=device),
    }
    rows = torch.arange(size.batch_size, device=device)
    last = lengths - 1

    with KVCache(lm, batch_size=size.batch_size, max_len=size.prompt_len) as cache:

        def whole() -> Tensor:
            cache.reset()
            with torch.no_grad():
                logits: Tensor = cache.network(**inputs)["logits"][rows, last]
            return logits

        def positions() -> Tensor:
            cache.reset()
            with torch.no_grad():
                logits: Tensor = cache.network.outputs_at(last, **inputs)["logits"]
            return logits

        steps: dict[str, Callable[[], Tensor]] = {"whole": whole, "positions": positions}
        times = _time_alternating(steps, device=device, rounds=rounds, round_time=round_time)
        results: dict[str, dict[str, float]] = {}
        for name, step in steps.items():
            peaks = _peak_memory(step, device)
            results[name] = {"ms_per_call": times[name], "peak_mb": peaks["train_step_peak_mb"]}
            if "train_step_cuda_peak_mb" in peaks:
                results[name]["cuda_peak_mb"] = peaks["train_step_cuda_peak_mb"]
        difference = float((whole().float() - positions().float()).abs().max())
    results["positions"]["largest_logit_difference"] = round(difference, 6)
    return results


def default_output(record: dict[str, Any]) -> Path:
    """Return the default path of a result file: version, commit, device, size and a dtype other than float32."""

    neubau_info = record["neubau"]
    settings = record["settings"]
    commit = (neubau_info["commit"] or "nocommit")[:7] + ("-changed" if neubau_info["uncommitted_changes"] else "")
    dtype = "" if settings["dtype"] == "float32" else f"-{settings['dtype']}"
    device = str(record["environment"]["device"]).split(":")[0]
    return RESULTS / f"prompts-{neubau_info['version']}-{commit}-{device}-{settings['size']}{dtype}.json"


def summary(record: dict[str, Any]) -> str:
    """Return the result as a table: one row for each way of running the prompts."""

    settings = record["settings"]
    memory = "cuda_peak_mb" if "cuda_peak_mb" in record["results"]["whole"] else "peak_mb"
    lines = [
        f"{settings['batch_size']} prompts of up to {settings['prompt_len']} tokens, vocabulary of "
        f"{settings['vocab_size']}, {settings['dtype']} on {record['environment']['device_name']}",
        "",
        "| Logits computed | Time per call (ms) | Peak memory of a call (MiB) |",
        "|---|---:|---:|",
    ]
    labels = {"whole": "Every position", "positions": "After the last token only"}
    for way in WAYS:
        result = record["results"][way]
        lines.append(f"| {labels[way]} | {result['ms_per_call']:.2f} | {result[memory]:.1f} |")
    lines.append("")
    lines.append(f"Largest difference of a logit: {record['results']['positions']['largest_logit_difference']}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    """Measure the prompts' call and write the result file."""

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda needs a CUDA device, and this machine has none")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    overrides = {
        key: value for key, value in (("batch_size", args.batch_size), ("prompt_len", args.prompt_len)) if value
    }
    size = replace(SIZES[args.size], **overrides)
    if size.prompt_len > size.max_seq_len:
        raise SystemExit(
            f"--prompt-len {size.prompt_len} is longer than the {size.max_seq_len} positions of {args.size}"
        )
    if size.prompt_len < 2 or size.batch_size < 1:
        raise SystemExit("--prompt-len must be at least 2 and --batch-size at least 1")

    record: dict[str, Any] = {"format": FORMAT, "created": datetime.now(UTC).isoformat(timespec="seconds")}
    record.update(describe_run(device))
    record["settings"] = {
        "size": args.size,
        "dtype": args.dtype,
        "rounds": args.rounds,
        "round_time": args.round_time,
        **asdict(size),
    }
    started = time.perf_counter()
    record["results"] = measure(
        size, device=device, dtype=getattr(torch, args.dtype), rounds=args.rounds, round_time=args.round_time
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

    parser = argparse.ArgumentParser(prog="python -m benchmarks.prompts", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="measure the prompts' call and write a result file")
    run_parser.add_argument("--device", default="cpu", help="device to run on, such as cpu or cuda (default cpu)")
    run_parser.add_argument("--size", choices=sorted(SIZES), default="small", help="model and prompts (default small)")
    run_parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="float32", help="dtype of the weights"
    )
    run_parser.add_argument("--threads", type=int, default=1, help="CPU threads of PyTorch (default 1)")
    run_parser.add_argument("--rounds", type=int, default=10, help="timing rounds (default 10)")
    run_parser.add_argument("--round-time", type=float, default=0.5, help="seconds of calls per round (default 0.5)")
    run_parser.add_argument("--batch-size", type=int, help="number of prompts instead of the size's")
    run_parser.add_argument("--prompt-len", type=int, help="tokens of the longest prompt instead of the size's")
    run_parser.add_argument("--output", help="result file (default: benchmarks/results/prompts-<version>-<commit>-...)")
    args = parser.parse_args(argv)
    _check_checkout("benchmarks.prompts")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
