"""Experts on devices of their own: the cross-device dispatch and the network's device check."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from neubau import Network, load_checkpoint, save_checkpoint, spread_experts
from neubau.constants import NETWORK_PART_FORMAT, NETWORK_PART_FORMAT_WITH_PLACEMENT
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_lm
from neubau.node_types import FFNExpertNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types import moe as moe_module
from neubau.node_types.moe import DISPATCH_NAMES, DispatchName
from neubau.persistence.backend import DEFAULT_BACKEND
from neubau.persistence.networks import network_state_part_dir
from neubau.persistence.validation import validate_network_manifest
from neubau.utils import make_causal_mask, walk_child_nodes

# A stand-in for another device on a machine without one. PyTorch keeps a tensor sent to cpu:0 on
# the CPU, where it reports the device cpu, but cpu:0 is not the device cpu: experts recorded on
# cpu:0 make a mixture on the CPU send their rows "there" and the outputs back. That runs the code
# path of experts on another device: the classes split by device, the copies, the autograd through
# them and the graph breaks. Real copies between devices and autocast on another device type need
# a second device: the tests named "cuda" run the mixture on a GPU with experts on the CPU.
STAND_IN = torch.device("cpu", 0)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
META = torch.device("meta")
SPEC = ModelFactorySpec(vocab_size=32, d_model=16, num_heads=2, d_ff=32, num_encoder_layers=2, max_seq_len=8)
Grads = dict[str, torch.Tensor | None]


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _layer(dispatch: DispatchName, *, capacity_factor: float = 1.25, num_experts: int = 4) -> SparseTopKMoELayerNode:
    torch.manual_seed(0)
    experts = [FFNExpertNode(name=f"expert_{index}", d_model=16, d_ff=32) for index in range(num_experts)]
    return SparseTopKMoELayerNode(
        name="moe",
        d_model=16,
        num_experts=num_experts,
        capacity_factor=capacity_factor,
        gating_node=SoftmaxGatingNode(name="gate", d_model=16, num_experts=num_experts),
        expert_nodes=list(experts),
        dispatch=dispatch,
    )


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 8, 16, generator=generator)
    pad_mask = torch.zeros(3, 8, dtype=torch.bool)
    pad_mask[-1, 5:] = True
    return x, pad_mask


def _run(
    layer: SparseTopKMoELayerNode,
    context: Callable[[], Any] = contextlib.nullcontext,
    call: Callable[..., tuple[torch.Tensor, ...]] | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, Grads]:
    """Return the layer's output and the gradients of the input and of every parameter, on the CPU."""

    for node in layer.child_nodes():
        assert node.model is not None
        node.model.zero_grad(set_to_none=True)
    x, pad_mask = (tensor.to(device) for tensor in _inputs())
    x.requires_grad_(True)
    with context():
        output = (call or layer)(x, pad_mask)[0]
    assert output.device == x.device
    upstream = torch.randn(output.shape, generator=torch.Generator().manual_seed(2)).to(device)
    (output.float() * upstream).sum().backward()
    grads: Grads = {"input": x.grad}
    for node in layer.child_nodes():
        assert node.model is not None
        for name, parameter in node.model.named_parameters():
            grads[f"{node.name}.{name}"] = parameter.grad
    return output.detach().cpu(), {name: None if grad is None else grad.cpu() for name, grad in grads.items()}


def _assert_same(actual: tuple[torch.Tensor, Grads], expected: tuple[torch.Tensor, Grads], **tolerance: Any) -> None:
    torch.testing.assert_close(actual[0], expected[0], **tolerance)
    assert actual[1].keys() == expected[1].keys()
    for name, value in actual[1].items():
        reference = expected[1][name]
        assert (value is None) == (reference is None), name
        if value is not None and reference is not None:
            torch.testing.assert_close(value, reference, msg=name, **tolerance)


@contextlib.contextmanager
def _transfers() -> Iterator[list[torch.device]]:
    """Record the device of each call that runs experts on another device."""

    devices: list[torch.device] = []
    original = moe_module._run_on_device

    def run_on_device(device: torch.device, run: Callable[..., torch.Tensor], *tensors: torch.Tensor) -> torch.Tensor:
        devices.append(device)
        return original(device, run, *tensors)

    with mock.patch.object(moe_module, "_run_on_device", run_on_device):
        yield devices


def _bf16_autocast() -> Any:
    return torch.autocast("cpu", dtype=torch.bfloat16)


@pytest.mark.parametrize("capacity_factor", [1.25, 0.0])
@pytest.mark.parametrize("dispatch", DISPATCH_NAMES)
def test_experts_on_another_device_give_the_outputs_and_gradients_of_one_device(
    dispatch: DispatchName, capacity_factor: float
) -> None:
    layer = _layer(dispatch, capacity_factor=capacity_factor)
    expected = _run(layer)

    layer.expert_devices = (STAND_IN, None, STAND_IN, None)
    with _transfers() as transfers:
        placed = _run(layer)

    # The loop and the grouped dispatch in float32 run each expert on its own, the fixed one
    # each class: one class per device
    assert transfers == [STAND_IN] * (1 if dispatch == "fixed" else 2)
    _assert_same(placed, expected)


def test_the_grouped_kernels_run_each_devices_class_on_its_device() -> None:
    layer = _layer("grouped", capacity_factor=0.0)
    expected = _run(layer, _bf16_autocast)

    layer.expert_devices = (STAND_IN, None, STAND_IN, None)
    with (
        _transfers() as transfers,
        mock.patch.object(
            torch.nn.functional, "grouped_mm", side_effect=torch.nn.functional.grouped_mm, autospec=True
        ) as grouped_mm,
    ):
        placed = _run(layer, _bf16_autocast)

    # Two classes, one per device, of two grouped matrix multiplications each
    assert transfers == [STAND_IN]
    assert grouped_mm.call_count == 4
    _assert_same(placed, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dispatch", DISPATCH_NAMES)
def test_a_compiled_mixture_runs_experts_on_another_device_eagerly(dispatch: DispatchName) -> None:
    layer = _layer(dispatch)
    expected = _run(layer)

    layer.expert_devices = (STAND_IN, None, STAND_IN, None)
    compiled = torch.compile(layer.__call__, backend="aot_eager")
    with _transfers() as transfers:
        placed = _run(layer, call=compiled)

    assert transfers
    _assert_same(placed, expected, rtol=1e-5, atol=1e-6)


def test_a_fixed_mixture_with_experts_on_another_device_is_no_single_graph() -> None:
    layer = _layer("fixed")
    x, pad_mask = _inputs()
    torch.compile(layer.__call__, backend="aot_eager", fullgraph=True)(x, pad_mask)

    layer.expert_devices = (STAND_IN, None, STAND_IN, None)
    with pytest.raises(Exception, match="runs experts on another device eagerly"):
        torch.compile(layer.__call__, backend="aot_eager", fullgraph=True)(x, pad_mask)


def _cuda_autocast() -> Any:
    return torch.autocast("cuda", dtype=torch.bfloat16)


@CUDA
@pytest.mark.parametrize("autocast", [False, True], ids=["float32", "bfloat16-autocast"])
@pytest.mark.parametrize("dispatch", DISPATCH_NAMES)
def test_cuda_mixture_with_experts_on_the_cpu_matches_one_on_the_gpu(dispatch: DispatchName, autocast: bool) -> None:
    layer = _layer(dispatch)
    layer.to("cuda")
    context = _cuda_autocast if autocast else contextlib.nullcontext
    expected = _run(layer, context, device="cuda")

    layer.place_experts(["cpu", None, "cpu", None])
    with _transfers() as transfers:
        placed = _run(layer, context, device="cuda")

    assert [expert.device.type for expert in layer.expert_nodes] == ["cpu", "cuda", "cpu", "cuda"]
    assert transfers and set(transfers) == {torch.device("cpu")}
    tolerance = {"rtol": 5e-2, "atol": 5e-2} if autocast else {"rtol": 1e-4, "atol": 1e-5}
    _assert_same(placed, expected, **tolerance)


@CUDA
@pytest.mark.parametrize("dispatch", DISPATCH_NAMES)
def test_cuda_compiled_mixture_with_experts_on_the_cpu_matches_eager(dispatch: DispatchName) -> None:
    layer = _layer(dispatch)
    layer.to("cuda")
    layer.place_experts(["cpu", None, "cpu", None])
    expected = _run(layer, device="cuda")

    # Inductor for the dispatch that compiles into the graph around it; the others break the graph anyway
    compiled = torch.compile(layer.__call__, backend="inductor" if dispatch == "fixed" else "aot_eager")
    with _transfers() as transfers:
        actual = _run(layer, call=compiled, device="cuda")

    assert transfers
    _assert_same(actual, expected, rtol=1e-4, atol=1e-5)


@CUDA
def test_cuda_language_model_trains_with_experts_on_the_cpu() -> None:
    def train(spread: bool) -> list[float]:
        lm = _moe_lm().train()
        lm.to("cuda")
        if spread:
            spread_experts(lm, ["cuda", "cpu"])
            assert lm.device == torch.device("cuda", 0)
            with pytest.raises(ValueError, match="input 'input_ids' is on cpu, expected cuda:0"):
                lm(**_lm_inputs())
        optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-2)
        generator = torch.Generator().manual_seed(3)
        losses = []
        for _ in range(3):
            inputs = _lm_inputs()
            inputs["input_ids"] = torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len), generator=generator)
            logits = lm(**{name: tensor.to("cuda") for name, tensor in inputs.items()})["logits"]
            targets = inputs["input_ids"].roll(-1, dims=1).to("cuda")
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, SPEC.vocab_size), targets.reshape(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        return losses

    torch.testing.assert_close(train(spread=True), train(spread=False), rtol=1e-4, atol=1e-4)


def _moe_lm() -> Network:
    torch.manual_seed(0)
    return build_moe_lm(MoeFactorySpec(base=SPEC)).eval()


def _mixtures(network: Network) -> list[SparseTopKMoELayerNode]:
    mixtures = {
        id(visit.node): visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    }
    return list(mixtures.values())


def _lm_inputs(device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len), device=device),
        "pad_mask": torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool, device=device),
        "causal_mask": make_causal_mask(SPEC.max_seq_len, device=device),
    }


def test_a_network_with_experts_on_another_device_checks_its_inputs_against_its_main_device() -> None:
    lm = _moe_lm()
    mixture = _mixtures(lm)[0]

    mixture.place_experts([META, None, "meta", None])

    assert mixture.expert_devices == (META, None, META, None)
    assert [expert.device for expert in mixture.expert_nodes] == [META, torch.device("cpu"), META, torch.device("cpu")]
    assert lm.device == torch.device("cpu")
    lm.validate_runtime_ready()
    with pytest.raises(ValueError, match="input 'input_ids' is on meta, expected cpu"):
        lm(**_lm_inputs(META))


def test_an_expert_moved_without_placing_it_is_still_an_error() -> None:
    lm = _moe_lm()
    lm(**_lm_inputs())
    mixture = _mixtures(lm)[0]

    mixture.expert_nodes[1].to(META)

    with pytest.raises(ValueError, match="has nodes on multiple devices"):
        lm(**_lm_inputs())


def test_a_placed_expert_moved_by_itself_is_an_error() -> None:
    lm = _moe_lm()
    mixture = _mixtures(lm)[0]
    mixture.place_experts(["cpu", "cpu", None, None])
    lm(**_lm_inputs())

    mixture.expert_nodes[1].to(META)

    with pytest.raises(ValueError, match="placed on cpu by .* has a tensor on meta; .* must be placed again"):
        _ = lm.device


def test_moving_or_converting_a_network_keeps_placed_experts_on_their_devices() -> None:
    lm = _moe_lm()
    mixture = _mixtures(lm)[0]
    mixture.place_experts(["cpu", "cpu", None, None])
    cpu = torch.device("cpu")

    lm.double()
    with torch.no_grad():
        assert lm(**_lm_inputs())["logits"].dtype == torch.float64
    lm.to(META, torch.float32)

    assert mixture.expert_devices == (cpu, cpu, None, None)
    assert [expert.device for expert in mixture.expert_nodes] == [cpu, cpu, META, META]
    assert mixture.gating_node.device == META and lm.device == META
    assert {parameter.dtype for parameter in lm.parameters()} == {torch.float32}
    # The moves leave no trace on the experts' modules
    assert not any("_apply" in vars(module) for module in lm.modules())

    other = _moe_lm()
    other_mixture = _mixtures(other)[0]
    other_mixture.place_experts([META, None, None, None])
    other.cpu()
    assert [expert.device for expert in other_mixture.expert_nodes] == [META, cpu, cpu, cpu]


@pytest.mark.parametrize("holder", ["compiled", "parent"])
def test_moving_a_module_that_holds_the_network_keeps_placed_experts_on_their_devices(holder: str) -> None:
    def hold(network: Network) -> torch.nn.Module:
        return torch.compile(network) if holder == "compiled" else torch.nn.ModuleList([network])

    lm = _moe_lm()
    mixture = _mixtures(lm)[0]
    mixture.place_experts(["cpu", "cpu", None, None])
    cpu = torch.device("cpu")

    hold(lm).double()
    assert {parameter.dtype for parameter in lm.parameters()} == {torch.float64}
    hold(lm).to(META, torch.float32)

    assert mixture.expert_devices == (cpu, cpu, None, None)
    assert [expert.device for expert in mixture.expert_nodes] == [cpu, cpu, META, META]
    assert mixture.gating_node.device == META and lm.device == META
    assert {parameter.dtype for parameter in lm.parameters()} == {torch.float32}
    assert not any("_apply" in vars(module) for module in lm.modules())

    other = _moe_lm()
    other_mixture = _mixtures(other)[0]
    other_mixture.place_experts([META, None, None, None])
    hold(other).cpu()
    assert [expert.device for expert in other_mixture.expert_nodes] == [META, cpu, cpu, cpu]
    assert other.device == cpu


def test_moving_a_mixture_keeps_its_placed_experts_and_moving_an_expert_moves_it() -> None:
    layer = _layer("grouped")
    layer.place_experts(["cpu", None, "cpu", None])
    cpu = torch.device("cpu")

    layer.to(META)

    assert [expert.device for expert in layer.expert_nodes] == [cpu, META, cpu, META]
    assert layer.gating_node.device == META
    layer.expert_nodes[0].to(META)
    assert layer.expert_nodes[0].device == META


def test_placing_experts_is_seen_once_by_the_cached_device_check() -> None:
    lm = _moe_lm()
    reads: list[str] = []
    original = vars(Network)["device"]

    def read(network: Network) -> torch.device | None:
        reads.append(network.name)
        return original.fget(network)

    with torch.no_grad(), mock.patch.object(Network, "device", property(read)):
        lm(**_lm_inputs())
        for mixture in _mixtures(lm):
            mixture.place_experts(["cpu"] * len(mixture.expert_nodes))
        for _ in range(3):
            lm(**_lm_inputs())

    assert reads == [lm.name, lm.name]


def _manifest(network: Network, parts_dir: Path) -> dict[str, Any]:
    state_id = network.last_saved_state_id
    assert state_id is not None
    return DEFAULT_BACKEND.read_manifest(
        path=network_state_part_dir(parts_dir, network.object_id, state_id) / "network.json"
    )


def test_a_network_saves_the_placement_of_its_experts_and_places_them_again_when_loaded(tmp_path: Path) -> None:
    lm = _moe_lm()
    inputs = _lm_inputs()
    with torch.no_grad():
        expected = lm(**inputs)["logits"]
    state_id = lm.state_id
    node_states = {key: node.state_id for key, node in lm.nodes.items()}
    cpu = torch.device("cpu")

    for mixture in _mixtures(lm):
        mixture.place_experts(["cpu", None, "cpu", None])
    with torch.no_grad():
        torch.testing.assert_close(lm(**inputs)["logits"], expected, rtol=0, atol=0)
    # The placement is part of the network's state, as its run settings are, and of no node's
    assert lm.state_id != state_id
    assert {key: node.state_id for key, node in lm.nodes.items()} == node_states
    lm.save(parts_dir=tmp_path)

    manifest = _manifest(lm, tmp_path)
    assert manifest["format"] == NETWORK_PART_FORMAT_WITH_PLACEMENT
    assert manifest["expert_placement"] == {
        str(mixture.object_id): ["cpu", None, "cpu", None] for mixture in _mixtures(lm)
    }
    loaded = Network.load(lm.object_id, parts_dir=tmp_path).eval()
    assert [mixture.expert_devices for mixture in _mixtures(loaded)] == [(cpu, None, cpu, None)] * 3
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], expected, rtol=0, atol=0)
    assert loaded.state_id == lm.state_id
    unplaced = Network.load(lm.object_id, parts_dir=tmp_path, place_experts=False)
    assert all(mixture.expert_devices is None for mixture in _mixtures(unplaced))

    # A checkpoint places them too, unless told not to
    checkpoint_id = save_checkpoint(name="placed", networks={"lm": lm}, parts_dir=tmp_path)
    for place, devices in ((True, (cpu, None, cpu, None)), (False, None)):
        networks = load_checkpoint(checkpoint_id, parts_dir=tmp_path, place_experts=place).networks
        assert [mixture.expert_devices for mixture in _mixtures(networks["lm"])] == [devices] * 3

    # Without placed experts the network is saved as before
    for mixture in _mixtures(lm):
        mixture.place_experts(None)
    assert lm.state_id == state_id
    lm.save(parts_dir=tmp_path)
    assert _manifest(lm, tmp_path)["format"] == NETWORK_PART_FORMAT
    assert "expert_placement" not in _manifest(lm, tmp_path)


def test_a_saved_placement_on_a_device_the_machine_lacks_is_refused_before_any_expert_moves(tmp_path: Path) -> None:
    lm = _moe_lm()
    for mixture in _mixtures(lm):
        mixture.place_experts(["cpu", None, None, None])
    lm.save(parts_dir=tmp_path)
    moved: list[Any] = []

    with (
        mock.patch("neubau.persistence.networks._device_exists", side_effect=lambda name: False),
        mock.patch.object(SparseTopKMoELayerNode, "place_experts", side_effect=moved.append, autospec=True),
        pytest.raises(
            ValueError,
            match="saved with experts of .* on cpu, which this machine lacks; load it with place_experts=False",
        ),
    ):
        Network.load(lm.object_id, parts_dir=tmp_path)

    assert moved == []
    with mock.patch("neubau.persistence.networks._device_exists", side_effect=lambda name: False):
        loaded = Network.load(lm.object_id, parts_dir=tmp_path, place_experts=False)
    assert all(mixture.expert_devices is None for mixture in _mixtures(loaded))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": NETWORK_PART_FORMAT}, "has an 'expert_placement', which format 'neubau.network.v2' does not take"),
        ({"expert_placement": None}, "'expert_placement' must map mixtures to the devices of their experts"),
        ({"expert_placement": {}}, "'expert_placement' must map mixtures to the devices of their experts"),
        ("all_null", "must list a device name or null per expert, with at least one device"),
        ("not_a_device", "'nowhere' is not a device"),
    ],
)
def test_a_saved_placement_is_validated(tmp_path: Path, changes: Any, message: str) -> None:
    lm = _moe_lm()
    _mixtures(lm)[0].place_experts(["cpu", None, None, None])
    lm.save(parts_dir=tmp_path)
    manifest = _manifest(lm, tmp_path)
    (object_id,) = manifest["expert_placement"]
    if changes == "all_null":
        changes = {"expert_placement": {object_id: [None] * 4}}
    elif changes == "not_a_device":
        changes = {"expert_placement": {object_id: ["nowhere", None, None, None]}}

    with pytest.raises(ValueError, match=message):
        validate_network_manifest(
            {**manifest, **changes}, expected_object_id=lm.object_id, expected_state_id=manifest["state_id"]
        )


def test_placing_no_expert_returns_the_experts_to_the_routers_device() -> None:
    layer = _layer("grouped")
    layer.place_experts(["cpu", "cpu", None, None])
    layer.gating_node.to(META)

    layer.place_experts(None)

    assert layer.expert_devices is None
    assert {expert.device for expert in layer.expert_nodes} == {META}


@pytest.mark.parametrize(
    ("devices", "message"),
    [
        (["cpu"] * 3, r"needs one device per expert \(4\)"),
        ("cpu", r"needs one device per expert \(4\)"),
        (["cpu", "cpu", "nowhere", None], "'nowhere' is not a device"),
    ],
)
def test_placing_experts_validates_the_devices(devices: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _layer("grouped").place_experts(devices)


def test_placing_experts_on_a_device_the_machine_lacks_moves_no_expert() -> None:
    layer = _layer("grouped")
    missing = f"cuda:{torch.cuda.device_count()}"

    with pytest.raises(ValueError, match=f"cannot place experts on {missing}, which this machine lacks"):
        layer.place_experts([META, META, missing, None])

    assert layer.expert_devices is None
    assert {expert.device for expert in layer.expert_nodes} == {torch.device("cpu")}
    x, pad_mask = _inputs()
    assert layer(x, pad_mask)[0].device == torch.device("cpu")


def test_spreading_experts_checks_every_device_before_any_expert_moves() -> None:
    lm = _moe_lm()
    missing = f"cuda:{torch.cuda.device_count()}"

    # Four experts use the first four devices only
    with pytest.raises(ValueError, match=f"spread_experts cannot place experts on {missing}, which this machine"):
        spread_experts(lm, ["cpu", "cpu", META, META, missing])

    assert all(mixture.expert_devices is None for mixture in _mixtures(lm))
    assert {parameter.device for parameter in lm.parameters()} == {torch.device("cpu")}


def test_spreading_experts_gives_each_device_a_contiguous_share_of_each_mixture() -> None:
    lm = _moe_lm()

    spread_experts(lm, ["cpu", META])

    cpu = torch.device("cpu")
    assert [mixture.expert_devices for mixture in _mixtures(lm)] == [(cpu, cpu, META, META)] * 3
    assert lm.device == cpu


@pytest.mark.parametrize("devices", [[], "cpu", ["cpu", "nowhere"]])
def test_spreading_experts_needs_a_sequence_of_devices(devices: Any) -> None:
    with pytest.raises(ValueError, match="devices must be a non-empty sequence of devices"):
        spread_experts(_moe_lm(), devices)


def test_experts_changed_after_placing_them_must_be_placed_again() -> None:
    layer = _layer("grouped")
    layer.place_experts(["cpu", None, None, None])
    layer.expert_nodes = layer.expert_nodes[:3]
    layer.num_experts = 3
    x, pad_mask = _inputs()

    with pytest.raises(ValueError, match="has 3 experts but placed 4; place the experts again"):
        layer(x, pad_mask)
