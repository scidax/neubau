from __future__ import annotations

from collections.abc import Callable
import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import CheckpointException
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict
import torch.multiprocessing as mp

from neubau import (
    KVCache,
    Network,
    dense_to_moe,
    gathered_weights,
    generate,
    insert_node,
    load_network,
    load_optimizer_state,
    replace_node,
    save_optimizer_state,
    shard_network,
    spread_experts,
)
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.node_types import SparseTopKMoELayerNode
from neubau.utils import make_causal_mask, walk_child_nodes

pytestmark = pytest.mark.skipif(
    not (dist.is_available() and dist.is_gloo_available()), reason="needs torch.distributed with gloo"
)

WORLD_SIZE = 2
STEPS = 3
# The two-process runs, by the backend of their process group. With gloo the processes train on the
# CPU and compile with aot_eager, which traces forward and backward passes as Inductor does without
# compiling kernels. With NCCL each trains on a CUDA device of its own and compiles with Inductor.
COMPILE_BACKENDS = {"gloo": "aot_eager", "nccl": "inductor"}
# The largest difference allowed from one process's weights and losses ("one process"), and between
# two runs of the same steps, such as an uncompiled and a compiled one ("repeated"). CUDA kernels
# add in another order than the CPU's, and some of them in a different one in each call.
ATOL = {
    "gloo": {"one process": 1e-5, "repeated": 1e-6},
    "nccl": {"one process": 1e-4, "repeated": 1e-4},
}
requires_two_cuda_devices = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.device_count() >= WORLD_SIZE and dist.is_nccl_available()),
    reason=f"needs {WORLD_SIZE} CUDA devices and NCCL",
)
VOCAB = 32
SEQ_LEN = 8
SPEC = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=16,
    num_heads=2,
    d_ff=32,
    num_encoder_layers=2,
    max_seq_len=SEQ_LEN,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
# Without a capacity limit each process routes its tokens as one process routes the whole batch
BUILDERS: dict[str, Callable[[], Network]] = {
    "default": lambda: build_default_lm(SPEC),
    "moe": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)),
    "population": lambda: build_population_lm(PopulationFactorySpec(base=SPEC, capacity_factor=0.0)),
}


def _mixtures_shard() -> bool:
    """Return whether this PyTorch version can shard sparse mixtures (see ``shard_network``)."""

    from torch.distributed.fsdp import FSDPModule

    return hasattr(FSDPModule, "set_reduce_scatter_unused_params")


def _kinds() -> list[str]:
    return [kind for kind in BUILDERS if kind == "default" or _mixtures_shard()]


def _build(kind: str) -> Network:
    torch.manual_seed(0)
    return BUILDERS[kind]().train()


def _device(backend: str, rank: int = 0) -> str:
    """Return the device of process ``rank`` of a run: the CUDA device of its rank with NCCL, the CPU with gloo."""

    return f"cuda:{rank}" if backend == "nccl" else "cpu"


def _batch(step: int, device: str = "cpu") -> torch.Tensor:
    generator = torch.Generator().manual_seed(100 + step)
    return torch.randint(0, VOCAB, (2 * WORLD_SIZE, SEQ_LEN), generator=generator).to(device)


def _loss(lm: Network, input_ids: torch.Tensor) -> torch.Tensor:
    outputs = lm(
        input_ids=input_ids,
        pad_mask=torch.zeros(input_ids.shape, dtype=torch.bool, device=input_ids.device),
        causal_mask=make_causal_mask(SEQ_LEN, device=input_ids.device),
    )
    logits = outputs["logits"].reshape(-1, VOCAB)
    return torch.nn.functional.cross_entropy(logits, input_ids.roll(-1, dims=1).reshape(-1))


def _train(lm: Network, rank: int | None = None, device: str = "cpu") -> None:
    """Train a few steps on the batches, or on this process's share of them."""

    optimiser = torch.optim.SGD(lm.parameters(), lr=0.5)
    for step in range(STEPS):
        input_ids = _batch(step, device)
        _loss(lm, input_ids if rank is None else input_ids.chunk(WORLD_SIZE)[rank]).backward()
        optimiser.step()
        optimiser.zero_grad()


def _adamw(lm: Network) -> torch.optim.AdamW:
    return torch.optim.AdamW(lm.parameters(), lr=0.01, weight_decay=0.1)


def _steps(
    lm: Network, optimiser: torch.optim.Optimizer, steps: range, rank: int | None = None, device: str = "cpu"
) -> list[float]:
    """Train ``lm`` on the batches of ``steps``, or on this process's share of them, and return the losses."""

    losses = []
    for step in steps:
        input_ids = _batch(step, device)
        loss = _loss(lm, input_ids if rank is None else input_ids.chunk(WORLD_SIZE)[rank])
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()
        losses.append(loss.item())
    return losses


# The steps before an optimiser's state is saved, and those after
SAVED_STEPS, LATER_STEPS = range(STEPS), range(STEPS, STEPS + 2)


def _optimiser_state_round(
    kind: str, rank: int, mesh: Any, out_dir: Path, results: dict[str, Any], device: str = "cpu"
) -> None:
    """Train with AdamW, save its state and the weights, and continue; then resume from them in fresh objects."""

    lm = shard_network(_build(kind), mesh)
    optimiser = _adamw(lm)
    _steps(lm, optimiser, SAVED_STEPS, rank, device)
    save_optimizer_state(lm, optimiser, out_dir / f"{kind} optimiser")
    full = get_optimizer_state_dict(lm, optimiser, options=StateDictOptions(full_state_dict=True))
    # A copy: the state holds the optimiser's own tensors, which the later steps change
    results[f"{kind} saved state"] = copy.deepcopy(full)
    with gathered_weights(lm):
        if rank == 0:
            lm.save(parts_dir=out_dir / f"{kind} resumed")
    saved = [lm.object_id]
    dist.broadcast_object_list(saved, src=0)
    results[f"{kind} continued"] = _steps(lm, optimiser, LATER_STEPS, rank, device)
    with gathered_weights(lm):
        results[f"{kind} continued weights"] = {name: weight.detach().clone() for name, weight in lm.named_parameters()}

    resumed = shard_network(Network.load(saved[0], parts_dir=out_dir / f"{kind} resumed").train(), mesh)
    fresh = torch.optim.AdamW(resumed.parameters(), lr=1.0)
    load_optimizer_state(resumed, fresh, out_dir / f"{kind} optimiser")
    results[f"{kind} learning rate"] = fresh.param_groups[0]["lr"]
    results[f"{kind} resumed"] = _steps(resumed, fresh, LATER_STEPS, rank, device)
    results[f"{kind} resumed object"] = saved[0]


# Prompts of this many tokens, extended by this many
PROMPT_LEN, NEW_TOKENS = 3, 4


def _prompts(rank: int | None = None) -> torch.Tensor:
    """Return the prompts, or this process's share of them."""

    prompts = _batch(STEPS + 1)[:, :PROMPT_LEN]
    return prompts if rank is None else prompts.chunk(WORLD_SIZE)[rank]


def _generations(lm: Network, rank: int, device: str = "cpu", compile_backend: str = "aot_eager") -> list[torch.Tensor]:
    """Extend this process's prompts greedily with a cache, eagerly and then compiled with ``compile_backend``."""

    prompts = _prompts(rank).to(device)
    cache = KVCache(lm, batch_size=prompts.shape[0], max_len=PROMPT_LEN + NEW_TOKENS)
    eager, _ = generate(lm, prompts, max_new_tokens=NEW_TOKENS, cache=cache)
    cache.compile(backend=compile_backend)
    compiled, _ = generate(lm, prompts, max_new_tokens=NEW_TOKENS, cache=cache)
    return [eager, compiled]


def _record_full_weights(lm: Network, record: list[tuple[bool, int]]) -> None:
    """Record, at each node's call, whether its weights are full and how many weights of other nodes are."""

    from torch.distributed.tensor import DTensor

    units = lm._node_runners
    for key, unit in units.items():

        def check(module: torch.nn.Module, args: Any, key: str = key) -> None:
            own = all(not isinstance(weight, DTensor) for weight in module.parameters())
            others = sum(
                not isinstance(weight, DTensor)
                for other_key, other in units.items()
                if other_key != key
                for weight in other.parameters()
            )
            record.append((own, others))

        # Runs after FSDP's hook, which gathers the node's weights
        assert isinstance(unit, torch.nn.Module)
        unit.register_forward_pre_hook(check)


def _expect_error(results: dict[str, Any], name: str, run: Callable[[], object]) -> None:
    try:
        run()
    except ValueError as error:
        results[name] = str(error)


def _shard_worker(rank: int, init_file: str, out_dir: str, backend: str = "gloo") -> None:
    """Shard, train, save and load each network in one of two processes, and record what happens.

    ``backend`` is the process group's: with ``"gloo"`` the process trains on the CPU, with
    ``"nccl"`` on the CUDA device of its rank (see ``COMPILE_BACKENDS``).
    """

    from torch.distributed.device_mesh import init_device_mesh

    device, compile_backend = _device(backend, rank), COMPILE_BACKENDS[backend]
    if backend == "nccl":
        # This process's device, which the process group, the mesh and FSDP take as the current one
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    results: dict[str, Any] = {}
    try:
        mesh = init_device_mesh(torch.device(device).type, (WORLD_SIZE,))
        for kind in _kinds():
            # The default mesh for one network, which spans all processes. FSDP builds it on the
            # accelerator if there is one: where the processes of the NCCL run train, while those
            # of the gloo run train on the CPU.
            default_mesh = kind == "population" and (backend == "nccl" or not torch.accelerator.is_available())
            lm = shard_network(_build(kind), None if default_mesh else mesh)
            record: list[tuple[bool, int]] = []
            _record_full_weights(lm, record)
            _train(lm, rank, device)
            results[f"{kind} calls"] = record
            with gathered_weights(lm):
                results[f"{kind} weights"] = {name: weight.detach().clone() for name, weight in lm.named_parameters()}
                if rank == 0:
                    lm.save(parts_dir=Path(out_dir) / kind)
            if rank == 0:
                _expect_error(results, "save error", lambda: lm.save(parts_dir=Path(out_dir) / "sharded"))
            # Every process loads what process 0 saved, then shards it
            saved = [lm.object_id]
            dist.broadcast_object_list(saved, src=0)
            results[f"{kind} object"] = saved[0]
            loaded = shard_network(Network.load(saved[0], parts_dir=Path(out_dir) / kind), mesh)
            input_ids = _batch(STEPS, device).chunk(WORLD_SIZE)[rank]
            with torch.no_grad():
                results[f"{kind} losses"] = [_loss(lm.eval(), input_ids).item(), _loss(loaded.eval(), input_ids).item()]
            results[f"{kind} generated"] = _generations(lm, rank, device, compile_backend)
            if kind != "population":
                compiled = shard_network(_build(kind), None if default_mesh else mesh)
                compiled.compile(backend=compile_backend)
                _train(compiled, rank, device)
                with gathered_weights(compiled):
                    results[f"{kind} compiled weights"] = {
                        name: weight.detach().clone() for name, weight in compiled.named_parameters()
                    }
        for kind in ("default", "moe"):
            if kind in _kinds():
                _optimiser_state_round(kind, rank, mesh, Path(out_dir), results, device)
        _expect_error(results, "sharded twice", lambda: shard_network(lm, mesh))
        _expect_error(results, "unlinked", lambda: shard_network(Network("unlinked"), mesh))
        placed = _build("moe")
        mixture = next(
            visit.node
            for visit in walk_child_nodes(placed.nodes.values())
            if isinstance(visit.node, SparseTopKMoELayerNode)
        )
        mixture.place_experts(["cpu"] * len(mixture.expert_nodes))
        _expect_error(results, "placed experts", lambda: shard_network(placed, mesh))
        if not _mixtures_shard():
            _expect_error(results, "mixtures", lambda: shard_network(_build("moe"), mesh))
    finally:
        torch.save(results, Path(out_dir) / f"rank{rank}.pt")
        dist.destroy_process_group()


def _cuda_worker(rank: int, init_file: str, out_dir: str) -> None:
    """Shard and train each network on the GPU in a process group of one process."""

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=1)
    results: dict[str, Any] = {}
    try:
        mesh = init_device_mesh("cuda", (1,))
        for kind in _kinds():
            lm = shard_network(_build(kind), mesh)
            _train(lm, device="cuda")
            with gathered_weights(lm):
                results[f"{kind} weights"] = {name: weight.detach().cpu() for name, weight in lm.named_parameters()}
            # Weights kept in float32 and gathered in bfloat16 for each call
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            lm = shard_network(_build(kind), mesh, mp_policy=policy)
            _train(lm, device="cuda")
            with gathered_weights(lm):
                results[f"{kind} bf16 dtypes"] = sorted({str(weight.dtype) for weight in lm.parameters()})
            with torch.no_grad():
                results[f"{kind} bf16 loss"] = _loss(lm.eval(), _batch(STEPS, "cuda")).item()
    finally:
        torch.save(results, Path(out_dir) / "cuda.pt")
        dist.destroy_process_group()


@pytest.fixture(
    scope="module", params=["gloo", pytest.param("nccl", marks=[requires_two_cuda_devices, pytest.mark.slow])]
)
def backend(request: pytest.FixtureRequest) -> str:
    """The process group's backend of a two-process run: gloo on the CPU, or NCCL on two CUDA devices."""

    return str(request.param)


@pytest.fixture(scope="module")
def sharded_runs(backend: str, tmp_path_factory: pytest.TempPathFactory) -> tuple[list[dict[str, Any]], Path]:
    """Run ``_shard_worker`` in two processes on ``backend``, and return what each recorded, on the CPU."""

    out_dir = tmp_path_factory.mktemp(f"sharded_{backend}")
    mp.spawn(_shard_worker, args=(str(out_dir / "init"), str(out_dir), backend), nprocs=WORLD_SIZE)
    runs = [torch.load(out_dir / f"rank{rank}.pt", weights_only=True, map_location="cpu") for rank in range(WORLD_SIZE)]
    return runs, out_dir


def _need(kind: str) -> None:
    if kind not in _kinds():
        pytest.skip(f"PyTorch {torch.__version__} cannot shard sparse mixtures")


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_sharded_training_matches_one_process(
    sharded_runs: tuple[list[dict[str, Any]], Path], backend: str, kind: str
) -> None:
    # Two processes with half a batch each train as one process with the whole batch, on a
    # device of the kind they trained on
    _need(kind)
    runs, _ = sharded_runs
    device = _device(backend)
    reference = _build(kind).to(device)
    _train(reference, device=device)
    sharded = runs[0][f"{kind} weights"]
    assert sharded.keys() == dict(reference.named_parameters()).keys()
    for name, weight in reference.named_parameters():
        torch.testing.assert_close(
            sharded[name], weight.detach(), rtol=0.0, atol=ATOL[backend]["one process"], check_device=False, msg=name
        )
        torch.testing.assert_close(runs[1][f"{kind} weights"][name], sharded[name], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_each_node_holds_its_full_weights_only_while_it_runs(
    sharded_runs: tuple[list[dict[str, Any]], Path], kind: str
) -> None:
    _need(kind)
    runs, _ = sharded_runs
    for run in runs:
        calls = run[f"{kind} calls"]
        # A call of each sharded node in each step
        assert len(calls) >= STEPS * 2
        assert all(own and others == 0 for own, others in calls), calls


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_sharded_network_saves_whole_and_loads_into_sharded_or_whole_networks(
    sharded_runs: tuple[list[dict[str, Any]], Path], backend: str, kind: str
) -> None:
    _need(kind)
    runs, out_dir = sharded_runs
    # Loaded and sharded again, the network computes as before on each process: on the CPU the
    # same bits, on a CUDA device up to the order its kernels add in
    for run in runs:
        trained, loaded = run[f"{kind} losses"]
        assert trained == (loaded if backend == "gloo" else pytest.approx(loaded, rel=1e-5))
    # Loaded in one process, it holds the gathered weights
    whole = Network.load(runs[0][f"{kind} object"], parts_dir=out_dir / kind)
    for name, weight in whole.named_parameters():
        torch.testing.assert_close(weight.detach(), runs[0][f"{kind} weights"][name], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("kind", ["default", "moe"])
def test_a_sharded_optimisers_state_resumes_training_on_as_many_processes_or_one(
    sharded_runs: tuple[list[dict[str, Any]], Path], backend: str, kind: str
) -> None:
    _need(kind)
    runs, out_dir = sharded_runs
    # Fresh networks and optimisers on two processes continue as the saved ones did, with the
    # saved learning rate
    for run in runs:
        assert run[f"{kind} learning rate"] == 0.01
        torch.testing.assert_close(
            run[f"{kind} resumed"], run[f"{kind} continued"], rtol=0.0, atol=ATOL[backend]["repeated"]
        )
    # One process loads the shards into the state the two held, and continues with the whole
    # batches as the two did with half each. Its weights are compared through the losses: AdamW
    # turns the rounding noise in the gradients of key biases, which change no output, into steps.
    device = _device(backend)
    whole = Network.load(runs[0][f"{kind} resumed object"], parts_dir=out_dir / f"{kind} resumed").train().to(device)
    optimiser = _adamw(whole)
    load_optimizer_state(whole, optimiser, out_dir / f"{kind} optimiser")
    loaded = get_optimizer_state_dict(whole, optimiser)
    saved = runs[0][f"{kind} saved state"]
    assert loaded["param_groups"] == saved["param_groups"]
    assert loaded["state"].keys() == saved["state"].keys()
    for name, values in saved["state"].items():
        for key, value in values.items():
            torch.testing.assert_close(
                loaded["state"][name][key], value, rtol=0.0, atol=0.0, check_device=False, msg=f"{name} {key}"
            )
    halves = torch.tensor([run[f"{kind} continued"] for run in runs]).mean(dim=0)
    losses = torch.tensor(_steps(whole, optimiser, LATER_STEPS, device=device))
    # Sharded, an expert without tokens gets a zero gradient, with which AdamW still steps it; in
    # one process it gets none and stays. The mixture's losses part after the first step.
    compared = len(LATER_STEPS) if kind == "default" else 1
    torch.testing.assert_close(losses[:compared], halves[:compared], rtol=0.0, atol=ATOL[backend]["one process"])


def test_an_unsharded_optimisers_state_resumes_training(tmp_path: Path) -> None:
    lm = _build("default")
    optimiser = _adamw(lm)
    _steps(lm, optimiser, SAVED_STEPS)
    save_optimizer_state(lm, optimiser, tmp_path / "optimiser")
    lm.save(parts_dir=tmp_path)
    continued = _steps(lm, optimiser, LATER_STEPS)

    resumed = Network.load(lm.object_id, parts_dir=tmp_path).train()
    fresh = _adamw(resumed)
    load_optimizer_state(resumed, fresh, tmp_path / "optimiser")
    assert fresh.state_dict()["state"][0]["step"] == float(len(SAVED_STEPS))
    assert _steps(resumed, fresh, LATER_STEPS) == continued

    # Without the saved state the steps differ
    restarted = Network.load(lm.object_id, parts_dir=tmp_path).train()
    assert _steps(restarted, _adamw(restarted), LATER_STEPS) != continued


def test_an_optimisers_state_loads_while_the_weights_hold_gradients(tmp_path: Path) -> None:
    lm = _build("default")
    optimiser = _adamw(lm)
    _steps(lm, optimiser, SAVED_STEPS)
    save_optimizer_state(lm, optimiser, tmp_path / "optimiser")
    resumed = copy.deepcopy(lm)
    continued = _steps(lm, optimiser, LATER_STEPS)

    # A backward pass before loading leaves gradients, which the load keeps
    _loss(resumed, _batch(0)).backward()
    gradients = {name: weight.grad.clone() for name, weight in resumed.named_parameters()}
    fresh = _adamw(resumed)
    load_optimizer_state(resumed, fresh, tmp_path / "optimiser")
    assert len(fresh.state) == len(optimiser.state)
    assert fresh.state_dict()["state"][0]["step"] == float(len(SAVED_STEPS))
    for name, weight in resumed.named_parameters():
        assert torch.equal(weight.grad, gradients[name])
    fresh.zero_grad()
    assert _steps(resumed, fresh, LATER_STEPS) == continued


def test_saving_or_failing_to_load_leaves_an_optimiser_without_state_as_it_was(tmp_path: Path) -> None:
    lm = _build("default")
    untouched = copy.deepcopy(lm)
    expected = _steps(untouched, _adamw(untouched), SAVED_STEPS)

    optimiser = _adamw(lm)
    save_optimizer_state(lm, optimiser, tmp_path / "optimiser")
    with pytest.raises(CheckpointException):
        load_optimizer_state(lm, optimiser, tmp_path / "missing")
    assert not optimiser.state
    assert all(weight.grad is None for weight in lm.parameters())
    assert _steps(lm, optimiser, SAVED_STEPS) == expected


def test_optimiser_state_needs_an_optimiser_of_the_networks_weights(tmp_path: Path) -> None:
    lm = _build("default")
    other = torch.optim.SGD(_build("default").parameters(), lr=0.1)
    for operation in (save_optimizer_state, load_optimizer_state):
        with pytest.raises(ValueError, match=r"the optimiser trains \d+ weights that network .* does not hold"):
            operation(lm, other, tmp_path)
        with pytest.raises(ValueError, match="needs a torch.optim.Optimizer, got dict"):
            operation(lm, {}, tmp_path)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_a_sharded_network_generates_with_a_cache_as_a_whole_one_does(
    sharded_runs: tuple[list[dict[str, Any]], Path], backend: str, kind: str
) -> None:
    # Each process extends its share of the prompts as one process with the whole network and
    # every prompt does, with a cache's network running eagerly and compiled
    _need(kind)
    runs, out_dir = sharded_runs
    device = _device(backend)
    whole = Network.load(runs[0][f"{kind} object"], parts_dir=out_dir / kind).eval().to(device)
    expected, _ = generate(whole, _prompts().to(device), max_new_tokens=NEW_TOKENS)
    expected = expected.cpu()
    for rank, run in enumerate(runs):
        eager, compiled = run[f"{kind} generated"]
        assert eager.shape == (expected.shape[0] // WORLD_SIZE, NEW_TOKENS)
        assert torch.equal(eager, expected.chunk(WORLD_SIZE)[rank])
        assert torch.equal(compiled, eager)


@pytest.mark.parametrize("kind", ["default", "moe"])
def test_a_compiled_sharded_network_trains_as_an_uncompiled_one(
    sharded_runs: tuple[list[dict[str, Any]], Path], backend: str, kind: str
) -> None:
    _need(kind)
    runs, _ = sharded_runs
    for run in runs:
        for name, weight in run[f"{kind} weights"].items():
            torch.testing.assert_close(
                run[f"{kind} compiled weights"][name], weight, rtol=0.0, atol=ATOL[backend]["repeated"], msg=name
            )


def test_sharded_weights_save_only_when_gathered(sharded_runs: tuple[list[dict[str, Any]], Path]) -> None:
    runs, _ = sharded_runs
    assert "holds sharded weights" in runs[0]["save error"]
    assert "inside neubau.distributed.gathered_weights" in runs[0]["save error"]


def test_shard_network_rejects_what_it_cannot_shard(sharded_runs: tuple[list[dict[str, Any]], Path]) -> None:
    for run in sharded_runs[0]:
        assert "is sharded already" in run["sharded twice"]
        assert "link nodes before sharding" in run["unlinked"]
        assert "placed child nodes on devices of their own" in run["placed experts"]


def test_shard_network_explains_why_it_cannot_shard_mixtures(
    sharded_runs: tuple[list[dict[str, Any]], Path],
) -> None:
    if _mixtures_shard():
        pytest.skip(f"PyTorch {torch.__version__} shards sparse mixtures")
    for run in sharded_runs[0]:
        assert "set_reduce_scatter_unused_params" in run["mixtures"]


@pytest.mark.skipif(not (torch.cuda.is_available() and dist.is_nccl_available()), reason="needs a CUDA device and NCCL")
def test_sharded_network_trains_on_a_cuda_device(tmp_path: Path) -> None:
    mp.spawn(_cuda_worker, args=(str(tmp_path / "init"), str(tmp_path)), nprocs=1)
    results = torch.load(tmp_path / "cuda.pt", weights_only=True)
    for kind in _kinds():
        reference = _build(kind).to("cuda")
        _train(reference, device="cuda")
        for name, weight in reference.named_parameters():
            torch.testing.assert_close(results[f"{kind} weights"][name], weight.detach().cpu(), rtol=0.0, atol=1e-4)
        assert results[f"{kind} bf16 dtypes"] == ["torch.float32"]
        assert torch.isfinite(torch.tensor(results[f"{kind} bf16 loss"]))


def test_spread_experts_refuses_a_sharded_network(tmp_path: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    # A network without mixtures where PyTorch cannot shard them: the refusal comes first
    lm = _build("moe" if "moe" in _kinds() else "default")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        shard_network(lm, init_device_mesh("cpu", (1,)))
        with pytest.raises(ValueError, match="Network 'lm' is sharded, and the experts of a sharded network cannot"):
            spread_experts(lm, ["cpu", "cpu"])
        assert not any(visit.node.placed_child_nodes() for visit in walk_child_nodes(lm.nodes.values()))
    finally:
        dist.destroy_process_group()


def _sharing_attention(twin: bool) -> Network:
    """A network whose layers route to mixtures and compute with the attention and norms of the layers they replace.

    With ``twin`` the network runs the last layer itself as well, before the layer that shares it.
    """

    lm = _build("default")
    if twin:
        layer = dense_to_moe(lm.nodes["text_encoder_1"], num_experts=3, share_layer=True).node
        layer.name = "twin"
        insert_node(lm, "twin", layer, after="text_encoder_1")
    else:
        for key in ("text_encoder_0", "text_encoder_1"):
            replace_node(lm, key, dense_to_moe(lm.nodes[key], num_experts=3, share_layer=True).node)
    return lm.train()


@pytest.mark.parametrize("twin", [False, True], ids=["shared_layers_as_child_nodes", "a_shared_layer_that_runs_too"])
def test_a_network_whose_layers_share_attention_trains_sharded_as_whole(twin: bool, tmp_path: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    if not _mixtures_shard():
        pytest.skip(f"PyTorch {torch.__version__} cannot shard sparse mixtures")
    reference = _sharing_attention(twin)
    _train(reference)
    lm = _sharing_attention(twin)

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        shard_network(lm, init_device_mesh("cpu", (1,)))
        _train(lm)
        with gathered_weights(lm):
            weights = {name: weight.detach().clone() for name, weight in lm.named_parameters()}
            lm.save(parts_dir=tmp_path / "parts")
    finally:
        dist.destroy_process_group()

    # Each weight once, the shared attention's among them, trained as without sharding
    expected = dict(reference.named_parameters())
    assert set(weights) == set(expected)
    for name, weight in weights.items():
        torch.testing.assert_close(weight, expected[name], rtol=0.0, atol=ATOL["gloo"]["repeated"])
    loaded = load_network(lm.object_id, parts_dir=tmp_path / "parts")
    for name, weight in loaded.named_parameters():
        assert torch.equal(weight, weights[name]), name


def test_shard_network_needs_a_process_group() -> None:
    with pytest.raises(ValueError, match="needs an initialised process group"):
        shard_network(_build("default"))


def test_gathered_weights_leave_an_unsharded_network_as_it_is(tmp_path: Path) -> None:
    lm = _build("default")
    weights = list(lm.parameters())
    with gathered_weights(lm) as same:
        assert same is lm
        assert all(inside is before for inside, before in zip(lm.parameters(), weights, strict=True))
        lm.save(parts_dir=tmp_path)
    assert all(after is before for after, before in zip(lm.parameters(), weights, strict=True))
    loaded = Network.load(lm.object_id, parts_dir=tmp_path)
    for (name, weight), loaded_weight in zip(lm.named_parameters(), loaded.parameters(), strict=True):
        torch.testing.assert_close(loaded_weight, weight.detach(), rtol=0.0, atol=0.0, msg=name)
