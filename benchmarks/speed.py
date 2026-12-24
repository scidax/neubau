"""Speed test of NEUBAU's language models against the same models in plain PyTorch.

Run it from the repository root before each release, and compare the result with the previous
release's, so that a slowdown shows before the release:

    python -m benchmarks.speed run
    python -m benchmarks.speed run --device cuda --size medium --dtype bfloat16 --compile
    python -m benchmarks.speed compare benchmarks/results/OLD.json benchmarks/results/NEW.json

``run`` builds representative language models with NEUBAU's factories, all in GPT-2's layout
(pre-norm layers, learned positions, an output head tied to the token embedding), without
dropout and with ``padding_side="right"``:

- ``dense``: ``build_default_lm``.
- ``moe``: ``build_moe_lm``, a top-2 mixture of experts as every layer's feed-forward layer,
  with the grouped dispatch and no capacity limit.
- ``moe_fixed``: the same with ``dispatch="fixed"``, which compiles into one graph.
- ``population``: ``build_population_lm``, layers that route over a shared pool of layers.

The first three have a counterpart written in plain PyTorch (``PlainLM``), the way such models
are commonly written, with copies of the NEUBAU model's weights; ``run`` checks in float32 that
both give the same logits. For each model it records, for NEUBAU and the plain model: the
median time of a forward pass in evaluation mode without gradients (``forward_ms``) and of a
training step, forward pass, cross-entropy loss and backward pass (``train_step_ms``), with the
two models' calls alternating, and the most memory the tensors of a training step hold at once
beyond the weights and inputs (``train_step_peak_mb``; on CUDA also the allocator's peak,
``train_step_cuda_peak_mb``); for NEUBAU also the graphs and graph breaks that ``torch.compile``
makes of the training-mode forward pass (``torch._dynamo.explain``). It writes them to a JSON
file under ``benchmarks/results/``, named after the NEUBAU version and commit, the device and
the size, with the machine, the Python and PyTorch versions and the settings.

With ``--compile`` it also times both models wrapped with ``torch.compile``, with Inductor or
the backend given (``--compile aot_eager``), after the eager ones and alternating as they do:
``compiled_forward_ms`` and ``compiled_train_step_ms``, and the seconds of the first compiled
forward pass and training step, which compile the model (``compile_s``). Compiling takes
minutes per model on a CPU, so it is off by default. A model that fails to compile records the
error (``compile_error``) and the run goes on.

``compare OLD NEW`` prints the changes and exits with status 1 if NEUBAU got slower by more than
``--threshold`` (default 10 %): in a time relative to the plain model where both files have one,
which cancels most of the noise of the machine, otherwise in the time itself, compiled times
included where both files have them; in peak memory; if a model has more graph breaks; or if it
failed to compile. Absolute times are comparable only between runs on the
same machine.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
import argparse
import contextlib
import functools
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import tomllib
import weakref

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import neubau
from neubau import Network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.node_types import (
    CausalEncoderLayer,
    EmbeddingNode,
    FFNExpertNode,
    InputNode,
    LayerNormNode,
    OutputNode,
    PositionalEncodingNode,
    SparseTopKMoELayerNode,
    TiedTokenProjectionNode,
)
from neubau.utils import make_causal_mask

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
FORMAT = "neubau-speed/1"
MODELS = ("dense", "moe", "moe_fixed", "population")
TIME_METRICS = ("forward_ms", "train_step_ms", "compiled_forward_ms", "compiled_train_step_ms")
MEMORY_METRICS = ("train_step_peak_mb", "train_step_cuda_peak_mb")
# Calls before timing; NEUBAU's right-padding check reads the first 8 batches of each mode
WARMUP_CALLS = 10
# Largest difference of the logits that counts as the same, relative to their largest magnitude or 1
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Size:
    """Model and batch sizes of a preset."""

    vocab_size: int
    d_model: int
    num_heads: int
    d_ff: int
    num_layers: int
    # Layers of the input, core and output sections of the MoE language model
    moe_layers: tuple[int, int, int]
    num_experts: int
    batch_size: int
    seq_len: int


SIZES = {
    # For the test that runs this script: seconds on a CPU
    "tiny": Size(64, 32, 2, 64, 2, (1, 1, 1), 4, 2, 16),
    # Per release on a CPU
    "small": Size(2048, 128, 4, 512, 4, (1, 2, 1), 4, 4, 128),
    # Per release on a GPU
    "medium": Size(8192, 512, 8, 2048, 6, (2, 2, 2), 8, 8, 512),
}


# ---------------------------------------------------------------------------
# The models in plain PyTorch
# ---------------------------------------------------------------------------

_ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gelu_tanh": functools.partial(F.gelu, approximate="tanh"),
    "gelu": F.gelu,
    "relu": F.relu,
}


class PlainMLP(torch.nn.Module):
    """Two linear layers with an activation between them."""

    def __init__(self, d_model: int, d_ff: int, activation: str) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(d_model, d_ff)
        self.proj = torch.nn.Linear(d_ff, d_model)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(_ACTIVATIONS[self.activation](self.fc(x)))


class PlainMoE(torch.nn.Module):
    """Top-k mixture of experts without a capacity limit; each expert runs on its tokens in turn."""

    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int, activation: str) -> None:
        super().__init__()
        self.router = torch.nn.Linear(d_model, num_experts)
        self.experts = torch.nn.ModuleList(PlainMLP(d_model, d_ff, activation) for _ in range(num_experts))
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        probs = torch.softmax(self.router(flat).float(), dim=-1).to(flat.dtype)
        top_probs, top_experts = probs.topk(self.top_k, dim=-1)
        top_weights = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = torch.where(top_experts == index)
            if tokens.numel():
                output.index_add_(0, tokens, expert(flat[tokens]) * top_weights[tokens, slots, None])
        return output.view_as(x)


class PlainBlock(torch.nn.Module):
    """Pre-norm Transformer layer with causal self-attention, as in GPT-2."""

    def __init__(self, d_model: int, num_heads: int, mlp: torch.nn.Module) -> None:
        super().__init__()
        self.ln_1 = torch.nn.LayerNorm(d_model)
        self.qkv = torch.nn.Linear(d_model, 3 * d_model)
        self.proj = torch.nn.Linear(d_model, d_model)
        self.ln_2 = torch.nn.LayerNorm(d_model)
        self.mlp = mlp
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv(self.ln_1(x)).view(batch_size, seq_len, 3, self.num_heads, d_model // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch_size, seq_len, d_model))
        return x + self.mlp(self.ln_2(x))


class PlainLM(torch.nn.Module):
    """GPT-2-style language model: token and position embeddings, layers and norms, a tied head."""

    def __init__(self, vocab_size: int, max_len: int, d_model: int, stages: list[torch.nn.Module]) -> None:
        super().__init__()
        self.wte = torch.nn.Embedding(vocab_size, d_model)
        self.wpe = torch.nn.Embedding(max_len, d_model)
        self.stages = torch.nn.ModuleList(stages)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.wte(input_ids) + self.wpe(positions)
        for stage in self.stages:
            x = stage(x)
        return F.linear(x, self.wte.weight)


def _copy(target: torch.nn.Module, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    with torch.no_grad():
        target.weight.copy_(weight)
        if bias is not None:
            target.bias.copy_(bias)


def _plain_mlp(first: torch.nn.Linear, second: torch.nn.Linear, activation: str) -> PlainMLP:
    mlp = PlainMLP(first.in_features, first.out_features, activation)
    _copy(mlp.fc, first.weight, first.bias)
    _copy(mlp.proj, second.weight, second.bias)
    return mlp


def _plain_moe(moe: SparseTopKMoELayerNode) -> PlainMoE:
    gating = moe.gating_node
    experts = list(moe.expert_nodes)
    if moe.capacity_factor > 0 or moe.input_jitter_eps or gating.use_noisy_gating or gating.router_dtype != "fp32":
        raise ValueError(f"PlainMoE computes no capacity limit, jitter or noise and routes in float32: {moe.name!r}")
    if not all(isinstance(expert, FFNExpertNode) for expert in experts):
        raise ValueError(f"PlainMoE takes FFNExpertNode experts only: {moe.name!r}")
    activation = experts[0].activation
    if any(expert.activation != activation or expert.d_ff != experts[0].d_ff for expert in experts):
        raise ValueError(f"PlainMoE takes experts of one size and activation: {moe.name!r}")
    if any(expert.dropout_p for expert in experts):
        raise ValueError(f"PlainMoE takes experts without dropout: {moe.name!r}")
    plain = PlainMoE(moe.d_model, experts[0].d_ff, len(experts), moe.top_k, activation)
    _copy(plain.router, gating.model.weight, gating.model.bias)
    for plain_expert, expert in zip(plain.experts, experts, strict=True):
        _copy(plain_expert.fc, expert.model[0].weight, expert.model[0].bias)
        _copy(plain_expert.proj, expert.model[3].weight, expert.model[3].bias)
    return plain


def _plain_block(layer: CausalEncoderLayer) -> PlainBlock:
    if not layer.norm_first or layer.attention_dropout_p or layer.dropout.p:
        raise ValueError(f"PlainBlock is a pre-norm layer without dropout: {layer.name!r}")
    if layer.ffn_node is None:
        mlp: torch.nn.Module = _plain_mlp(layer.ffn[0], layer.ffn[3], layer.activation)
    elif isinstance(layer.ffn_node, SparseTopKMoELayerNode):
        mlp = _plain_moe(layer.ffn_node)
    else:
        raise ValueError(f"no plain counterpart of {type(layer.ffn_node).__name__} in {layer.name!r}")
    block = PlainBlock(layer.d_model, layer.num_heads, mlp)
    _copy(block.ln_1, layer.norm1.weight, layer.norm1.bias)
    _copy(block.qkv, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    _copy(block.proj, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
    _copy(block.ln_2, layer.norm2.weight, layer.norm2.bias)
    return block


def _plain_norm(node: LayerNormNode) -> torch.nn.LayerNorm:
    norm = torch.nn.LayerNorm(node.normalized_shape, eps=node.eps)
    _copy(norm, node.model.weight, node.model.bias)
    return norm


def plain_copy(network: Network) -> PlainLM:
    """Return ``network`` written in plain PyTorch, with copies of its weights.

    Takes networks that run, in order, a token embedding without scaling, learned positions
    without dropout, pre-norm causal layers with dense or mixture feed-forward layers and layer
    norms, and an output head tied to the embedding. A node that several layers share becomes
    one module.
    """

    embedding: EmbeddingNode | None = None
    positions: PositionalEncodingNode | None = None
    stages: list[torch.nn.Module] = []
    copies: dict[int, torch.nn.Module] = {}
    for key in network.execution_order or []:
        node = network.nodes[key]
        if isinstance(node, (InputNode, OutputNode)):
            continue
        if isinstance(node, EmbeddingNode) and not node.scale and embedding is None:
            embedding = node
        elif isinstance(node, PositionalEncodingNode) and node.encoding == "learned" and not node.dropout_p:
            positions = node
        elif isinstance(node, (CausalEncoderLayer, LayerNormNode)):
            if id(node) not in copies:
                copies[id(node)] = _plain_block(node) if isinstance(node, CausalEncoderLayer) else _plain_norm(node)
            stages.append(copies[id(node)])
        elif isinstance(node, TiedTokenProjectionNode) and embedding is not None and node.embedding_node is embedding:
            continue  # PlainLM's head is tied to its embedding
        else:
            raise ValueError(f"no plain counterpart of node {key!r} ({type(node).__name__})")
    if embedding is None or positions is None:
        raise ValueError(f"network {network.name!r} has no unscaled token embedding and learned positions")
    table = positions.model["position_embedding"].weight
    plain = PlainLM(embedding.vocab_size, table.shape[0], embedding.d_model, stages)
    with torch.no_grad():
        plain.wte.weight.copy_(embedding.model.weight)
        plain.wpe.weight.copy_(table)
    return plain


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_network(name: str, size: Size) -> Network:
    """Build benchmark model ``name`` with NEUBAU's factories."""

    base = ModelFactorySpec(
        vocab_size=size.vocab_size,
        d_model=size.d_model,
        num_heads=size.num_heads,
        d_ff=size.d_ff,
        num_encoder_layers=size.num_layers,
        max_seq_len=size.seq_len,
        norm_first=True,
        activation="gelu_tanh",
        positional_encoding="learned",
        embedding_scale=False,
        attention_dropout_p=0.0,
        ffn_dropout_p=0.0,
        residual_dropout_p=0.0,
        padding_side="right",
    )
    if name == "dense":
        return build_default_lm(base)
    if name in ("moe", "moe_fixed"):
        layers_in, layers_core, layers_out = size.moe_layers
        spec = MoeFactorySpec(
            base=base,
            num_experts=size.num_experts,
            capacity_factor=0.0,
            num_input_layers=layers_in,
            num_shared_encoder_layers=layers_core,
            num_output_layers=layers_out,
            dispatch="fixed" if name == "moe_fixed" else "grouped",
        )
        return build_moe_lm(spec)
    if name == "population":
        return build_population_lm(PopulationFactorySpec(base=base, num_experts=size.num_experts, top_k=2))
    raise ValueError(f"unknown model {name!r}; choose from {list(MODELS)}")


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


class _PeakTensorMemory(TorchDispatchMode):
    """Track the bytes of tensor storage that the operations run under it allocate.

    ``peak`` is the most they held at once. A storage counts from the operation that returns it
    until it is freed; outputs that share storage with an input of their operation, such as
    views and in-place results, count no new memory.
    """

    def __init__(self) -> None:
        super().__init__()
        self.live: set[int] = set()
        self.current = 0
        self.peak = 0

    def _free(self, key: int, nbytes: int) -> None:
        self.live.discard(key)
        self.current -= nbytes

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        output = func(*args, **(kwargs or {}))
        inputs = {
            leaf.untyped_storage().data_ptr() for leaf in tree_leaves((args, kwargs)) if isinstance(leaf, torch.Tensor)
        }
        for leaf in tree_leaves(output):
            if not isinstance(leaf, torch.Tensor):
                continue
            storage = leaf.untyped_storage()
            nbytes = storage.nbytes()
            if not nbytes or id(storage) in self.live or storage.data_ptr() in inputs:
                continue
            self.live.add(id(storage))
            self.current += nbytes
            self.peak = max(self.peak, self.current)
            weakref.finalize(storage, self._free, id(storage), nbytes)
        return output


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_alternating(
    steps: dict[str, Callable[[], object]], *, device: torch.device, rounds: int, round_time: float
) -> dict[str, float]:
    """Return the median milliseconds per call of each step, with the steps' calls alternating in rounds."""

    calls: dict[str, int] = {}
    for name, step in steps.items():
        for _ in range(WARMUP_CALLS):
            step()
        _synchronize(device)
        start = time.perf_counter()
        step()
        _synchronize(device)
        calls[name] = max(1, math.ceil(round_time / max(time.perf_counter() - start, 1e-6)))
    samples: dict[str, list[float]] = {name: [] for name in steps}
    for _ in range(rounds):
        for name, step in steps.items():
            _synchronize(device)
            start = time.perf_counter()
            for _ in range(calls[name]):
                step()
            _synchronize(device)
            samples[name].append((time.perf_counter() - start) / calls[name])
    return {name: round(statistics.median(values) * 1e3, 4) for name, values in samples.items()}


def _peak_memory(step: Callable[[], object], device: torch.device) -> dict[str, float]:
    """Return the peak memory of one call of ``step``, beyond what is allocated before it, in MiB."""

    gc.collect()
    peaks: dict[str, float] = {}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        step()
        torch.cuda.synchronize(device)
        peaks["train_step_cuda_peak_mb"] = round((torch.cuda.max_memory_allocated(device) - before) / 2**20, 3)
    tracker = _PeakTensorMemory()
    with tracker:
        step()
    peaks["train_step_peak_mb"] = round(tracker.peak / 2**20, 3)
    return dict(sorted(peaks.items(), reverse=True))


def _graph_breaks(network: Network, inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Return the graphs and graph breaks of ``torch.compile`` on the training-mode forward pass."""

    network.train()
    explanation = torch._dynamo.explain(network)(**inputs)
    reasons = {str(getattr(reason, "reason", reason)).strip() for reason in explanation.break_reasons}
    reasons = sorted({reason.splitlines()[0][:200] for reason in reasons if reason})
    return {
        "graph_count": int(explanation.graph_count),
        "graph_breaks": int(explanation.graph_break_count),
        "break_reasons": reasons[:10],
    }


def measure_model(
    name: str,
    size: Size,
    *,
    device: torch.device,
    dtype: torch.dtype,
    rounds: int,
    round_time: float,
    log: Callable[[str], None],
    compile_backend: str | None = None,
) -> dict[str, Any]:
    """Build model ``name`` and its plain counterpart and measure both, also compiled with ``compile_backend`` if given."""

    torch.manual_seed(0)
    network = build_network(name, size).to(device)
    plain = plain_copy(network).to(device) if name != "population" else None
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, size.vocab_size, (size.batch_size, size.seq_len), generator=generator)
    targets = torch.randint(0, size.vocab_size, (size.batch_size, size.seq_len), generator=generator)
    input_ids, targets = input_ids.to(device), targets.to(device)
    inputs = {
        "input_ids": input_ids,
        "pad_mask": torch.zeros(size.batch_size, size.seq_len, dtype=torch.bool, device=device),
        "causal_mask": make_causal_mask(size.seq_len, device=device),
    }
    models: dict[str, torch.nn.Module] = {"neubau": network} if plain is None else {"neubau": network, "plain": plain}

    def call(model: Callable[..., Any], model_name: str) -> torch.Tensor:
        """Return the logits of ``model``, the module of ``model_name`` or a compiled wrapper of it."""

        if model_name == "neubau":
            return model(**inputs)["logits"]
        return model(input_ids)

    def logits(model_name: str) -> torch.Tensor:
        return call(models[model_name], model_name)

    result: dict[str, Any] = {
        "parameters": sum(parameter.numel() for parameter in network.parameters()),
        "run_settings": {key: str(value) for key, value in sorted(network.run_settings.items())},
    }

    # The same logits, in float32 before any cast
    if plain is not None:
        network.eval()
        plain.eval()
        with torch.no_grad():
            expected = logits("plain")
            difference = float((logits("neubau") - expected).abs().max())
        scale = max(1.0, float(expected.abs().max()))
        result["max_abs_diff"] = difference
        if difference > TOLERANCE * scale:
            raise RuntimeError(f"{name}: NEUBAU's logits differ from the plain model's by {difference:.3g}")
    for model in models.values():
        model.to(dtype)

    def forward(model_name: str, model: Callable[..., Any] | None = None) -> Callable[[], object]:
        runs = models[model_name] if model is None else model

        def step() -> object:
            with torch.no_grad():
                return call(runs, model_name)

        return step

    def train_step(model_name: str, model: Callable[..., Any] | None = None) -> Callable[[], object]:
        module = models[model_name]
        runs = module if model is None else model

        def step() -> object:
            module.zero_grad(set_to_none=True)
            loss = F.cross_entropy(call(runs, model_name).float().flatten(0, 1), targets.flatten())
            loss.backward()
            return loss

        return step

    log(f"{name}: forward passes")
    for model in models.values():
        model.eval()
    forward_ms = _time_alternating(
        {model_name: forward(model_name) for model_name in models}, device=device, rounds=rounds, round_time=round_time
    )
    log(f"{name}: training steps")
    for model in models.values():
        model.train()
    train_ms = _time_alternating(
        {model_name: train_step(model_name) for model_name in models},
        device=device,
        rounds=rounds,
        round_time=round_time,
    )
    for model_name, model in models.items():
        entry: dict[str, Any] = {"forward_ms": forward_ms[model_name], "train_step_ms": train_ms[model_name]}
        # Without the last step's gradients, so that the allocator's peak includes this step's
        model.zero_grad(set_to_none=True)
        entry.update(_peak_memory(train_step(model_name), device))
        result[model_name] = entry
    if compile_backend is not None:
        log(f"{name}: compiled forward passes and training steps")
        # In wrappers of their own, so that the modules stay as they are
        torch._dynamo.reset()
        wrappers = {model_name: torch.compile(model, backend=compile_backend) for model_name, model in models.items()}
        compile_seconds = dict.fromkeys(models, 0.0)
        try:
            for training, make_step, metric in (
                (False, forward, "compiled_forward_ms"),
                (True, train_step, "compiled_train_step_ms"),
            ):
                for model in models.values():
                    model.train(training)
                steps = {model_name: make_step(model_name, wrappers[model_name]) for model_name in models}
                # The first call of each compiles
                for model_name, step in steps.items():
                    _synchronize(device)
                    start = time.perf_counter()
                    step()
                    _synchronize(device)
                    compile_seconds[model_name] += time.perf_counter() - start
                times = _time_alternating(steps, device=device, rounds=rounds, round_time=round_time)
                for model_name, value in times.items():
                    result[model_name][metric] = value
            for model_name, seconds in compile_seconds.items():
                result[model_name]["compile_s"] = round(seconds, 1)
        except Exception as error:  # noqa: BLE001 - a model that fails to compile is a result too
            message = f"{type(error).__name__}: {(str(error).strip().splitlines() or [''])[0][:200]}"
            log(f"{name}: compiling failed: {message}")
            result["compile_error"] = message
        finally:
            torch._dynamo.reset()
    if plain is not None:
        for metric in TIME_METRICS:
            if metric in result["neubau"] and metric in result["plain"]:
                result[f"{metric.removesuffix('_ms')}_vs_plain"] = round(
                    result["neubau"][metric] / result["plain"][metric], 4
                )
    log(f"{name}: graph breaks")
    result["neubau"].update(_graph_breaks(network, inputs))
    return result


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _cpu_name() -> str:
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def describe_run(device: torch.device) -> dict[str, Any]:
    """Return the NEUBAU version and commit, and the machine and software the run uses."""

    commit = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain", "--untracked-files=no")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    return {
        "neubau": {"version": version, "commit": commit, "uncommitted_changes": bool(changes)},
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.platform(),
            "cpu": _cpu_name(),
            "cpu_count": os.cpu_count(),
            "threads": torch.get_num_threads(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else _cpu_name(),
        },
    }


def default_output(record: dict[str, Any]) -> Path:
    """Return the default path of a result file: version, commit, device, size, a dtype other than float32 and compiling."""

    neubau_info = record["neubau"]
    settings = record["settings"]
    commit = (neubau_info["commit"] or "nocommit")[:7] + ("-changed" if neubau_info["uncommitted_changes"] else "")
    dtype = "" if settings["dtype"] == "float32" else f"-{settings['dtype']}"
    device = str(record["environment"]["device"]).split(":")[0]
    compiled = "-compiled" if settings.get("compile") else ""
    return RESULTS / f"{neubau_info['version']}-{commit}-{device}-{settings['size']}{dtype}{compiled}.json"


def run(args: argparse.Namespace) -> int:
    """Measure the models and write the result file."""

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.set_num_threads(args.threads)
    overrides = {key: value for key, value in (("batch_size", args.batch_size), ("seq_len", args.seq_len)) if value}
    size = replace(SIZES[args.size], **overrides)
    names = args.models.split(",") if args.models else list(MODELS)
    unknown = sorted(set(names) - set(MODELS))
    if unknown:
        raise SystemExit(f"unknown models {unknown}; choose from {list(MODELS)}")

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    record: dict[str, Any] = {"format": FORMAT, "created": datetime.now(UTC).isoformat(timespec="seconds")}
    record.update(describe_run(device))
    record["settings"] = {
        "size": args.size,
        "dtype": args.dtype,
        "rounds": args.rounds,
        "round_time": args.round_time,
        "compile": args.compile,
        **asdict(size),
    }
    started = time.perf_counter()
    record["models"] = {}
    for name in names:
        record["models"][name] = measure_model(
            name,
            size,
            device=device,
            dtype=dtype,
            rounds=args.rounds,
            round_time=args.round_time,
            log=log,
            compile_backend=args.compile,
        )
        # Free the model before the next one is built
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    record["seconds"] = round(time.perf_counter() - started, 1)
    output = Path(args.output) if args.output else default_output(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(summary(record))
    print(f"Written to {output}")
    return 0


def summary(record: dict[str, Any]) -> str:
    """Return a table of a result file's measurements."""

    compiled_metrics = ("compiled_forward_ms", "compiled_train_step_ms")
    compiled = bool(record["settings"].get("compile"))
    header = f"{'model':<12}{'':<8}{'forward ms':>12}{'train ms':>12}"
    header += f"{'compiled fwd':>16}{'compiled train':>16}" if compiled else ""
    lines = [header + f"{'peak MiB':>12}{'graphs':>8}{'breaks':>8}"]
    errors: list[str] = []
    for name, model in record["models"].items():
        if "compile_error" in model:
            errors.append(f"{name}: compiling failed: {model['compile_error']}")
        for implementation in ("neubau", "plain"):
            entry = model.get(implementation)
            if entry is None:
                continue
            columns = f"{entry['forward_ms']:>12.3f}{entry['train_step_ms']:>12.3f}"
            if compiled:
                columns += "".join(
                    f"{entry[metric]:>16.3f}" if metric in entry else f"{'-':>16}" for metric in compiled_metrics
                )
            graphs = f"{entry['graph_count']:>8}{entry['graph_breaks']:>8}" if "graph_count" in entry else ""
            lines.append(f"{name:<12}{implementation:<8}{columns}{entry['train_step_peak_mb']:>12.2f}{graphs}")
    return "\n".join(lines + errors)


def _change(old: float, new: float) -> float:
    return new / old - 1 if old else (0.0 if new == old else math.inf)


def compare_records(old: dict[str, Any], new: dict[str, Any], threshold: float) -> tuple[list[str], list[str]]:
    """Return the report lines and the slowdowns beyond ``threshold`` of ``new`` against ``old``."""

    lines = [
        f"old: NEUBAU {old['neubau']['version']} ({(old['neubau']['commit'] or '?')[:7]}), {old['created']}",
        f"new: NEUBAU {new['neubau']['version']} ({(new['neubau']['commit'] or '?')[:7]}), {new['created']}",
    ]
    for section, keys in (("settings", None), ("environment", ("torch", "device_name", "threads", "platform"))):
        for key in keys or sorted(set(old[section]) | set(new[section])):
            if old[section].get(key) != new[section].get(key):
                lines.append(f"note: {key} differs: {old[section].get(key)!r} -> {new[section].get(key)!r}")
    slowdowns: list[str] = []
    lines.append(f"{'model':<12}{'metric':<26}{'old':>12}{'new':>12}{'change':>9}{'vs plain':>10}")
    for name in sorted(set(old["models"]) | set(new["models"])):
        if name not in old["models"] or name not in new["models"]:
            lines.append(f"{name:<12}only in the {'new' if name in new['models'] else 'old'} file")
            continue
        before, after = old["models"][name], new["models"][name]
        for metric in (*TIME_METRICS, *MEMORY_METRICS):
            if metric not in before["neubau"] or metric not in after["neubau"]:
                continue
            old_value, new_value = before["neubau"][metric], after["neubau"][metric]
            change = _change(old_value, new_value)
            relative = ""
            decisive = change
            if metric in TIME_METRICS and metric in before.get("plain", {}) and metric in after.get("plain", {}):
                decisive = _change(old_value / before["plain"][metric], new_value / after["plain"][metric])
                relative = f"{decisive:>+10.1%}"
            lines.append(f"{name:<12}{metric:<26}{old_value:>12.3f}{new_value:>12.3f}{change:>+9.1%}{relative}")
            if decisive > threshold:
                slowdowns.append(f"{name} {metric}: {decisive:+.1%}" + (" relative to plain" if relative else ""))
        if "compile_error" in after:
            lines.append(f"{name:<12}compiling failed: {after['compile_error']}")
            slowdowns.append(f"{name} failed to compile")
        old_breaks, new_breaks = before["neubau"]["graph_breaks"], after["neubau"]["graph_breaks"]
        lines.append(f"{name:<12}{'graph_breaks':<26}{old_breaks:>12}{new_breaks:>12}")
        if new_breaks > old_breaks:
            slowdowns.append(f"{name} graph_breaks: {old_breaks} -> {new_breaks}")
    return lines, slowdowns


def compare(args: argparse.Namespace) -> int:
    """Compare two result files; return 1 if NEUBAU got slower beyond the threshold."""

    old, new = (json.loads(Path(path).read_text()) for path in (args.old, args.new))
    for path, record in ((args.old, old), (args.new, new)):
        if record.get("format") != FORMAT:
            raise SystemExit(f"{path} is no {FORMAT} result file")
    lines, slowdowns = compare_records(old, new, args.threshold)
    print("\n".join(lines))
    if slowdowns:
        print(f"Slowdowns beyond {args.threshold:.0%}:")
        print("\n".join(f"  {slowdown}" for slowdown in slowdowns))
        return 1
    print(f"No slowdown beyond {args.threshold:.0%}.")
    return 0


def _check_checkout(module: str = "benchmarks.speed") -> None:
    """Refuse to measure a NEUBAU other than this checkout's, such as an installed one, with the script ``module``."""

    imported = Path(neubau.__file__).resolve().parent.parent
    if imported != ROOT:
        raise SystemExit(
            f"NEUBAU was imported from {imported}, not from this checkout ({ROOT}); "
            f"run `python -m {module}` from the repository root"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.speed", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="measure the models and write a result file")
    run_parser.add_argument("--device", default="cpu", help="device to run on, such as cpu or cuda (default cpu)")
    run_parser.add_argument("--size", choices=sorted(SIZES), default="small", help="size preset (default small)")
    run_parser.add_argument(
        "--dtype", choices=("float32", "bfloat16"), default="float32", help="dtype of the timed models"
    )
    run_parser.add_argument("--models", help=f"comma-separated models, of {', '.join(MODELS)} (default all)")
    run_parser.add_argument("--threads", type=int, default=1, help="CPU threads of PyTorch (default 1)")
    run_parser.add_argument("--rounds", type=int, default=10, help="timing rounds per model (default 10)")
    run_parser.add_argument(
        "--round-time", type=float, default=0.2, help="seconds of calls per model and round (default 0.2)"
    )
    run_parser.add_argument("--batch-size", type=int, help="batch size instead of the preset's")
    run_parser.add_argument("--seq-len", type=int, help="sequence length instead of the preset's")
    run_parser.add_argument(
        "--compile",
        nargs="?",
        const="inductor",
        metavar="BACKEND",
        help="also time the models compiled with torch.compile and BACKEND (default inductor); minutes per model on a CPU",
    )
    run_parser.add_argument("--output", help="result file (default: benchmarks/results/<version>-<commit>-...)")
    compare_parser = commands.add_parser("compare", help="compare two result files")
    compare_parser.add_argument("old")
    compare_parser.add_argument("new")
    compare_parser.add_argument(
        "--threshold", type=float, default=0.1, help="largest accepted relative slowdown (default 0.1)"
    )
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare(args)
    _check_checkout()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
