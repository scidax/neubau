"""Export with torch.export: networks, quantised ones included, run without NEUBAU."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neubau import Network, export_network, quantize
from neubau.export import ANY_LENGTH_MIN_TORCH, _torch_release
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_gpt2_lm,
    build_llama_lm,
    build_moe_lm,
    build_population_image_classifier,
    build_population_lm,
)
from neubau.generation import _any_length_network
from neubau.node_types import FullyConnectedNode, InputNode, OutputNode, SparseTopKMoELayerNode
from neubau.utils import make_causal_mask, walk_child_nodes

# Older PyTorch cannot export sequences of any length; export_network refuses them there
ANY_LENGTH = pytest.mark.skipif(
    _torch_release() < ANY_LENGTH_MIN_TORCH, reason="export with any_length needs PyTorch 2.13 or newer"
)

SPEC = ModelFactorySpec(vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_seq_len=12, num_encoder_layers=2)

# Loads an exported program and runs it on saved inputs in a process that never imports NEUBAU
RUN_ELSEWHERE = """
import sys

import torch

program_path, inputs_path, outputs_path = sys.argv[1:]
program = torch.export.load(program_path)
inputs = torch.load(inputs_path)
with torch.no_grad():
    outputs = program.module()(**inputs)
assert not any(name == "neubau" or name.startswith("neubau.") for name in sys.modules)
torch.save({name: value for name, value in outputs.items()}, outputs_path)
"""


def _inputs(batch: int = 2) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(batch, SPEC.max_seq_len, dtype=torch.bool)
    pad_mask[-1, -3:] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (batch, SPEC.max_seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }


def _lm(kind: str) -> Network:
    torch.manual_seed(0)
    lm = build_default_lm(SPEC).eval()
    if kind == "8-bit":
        quantize(lm, tied_heads=True)
    elif kind == "4-bit":
        quantize(lm, bits=4, group_size=8, tied_heads=True)
    elif kind == "4-bit_outliers":
        quantize(lm, bits=4, group_size=8, tied_heads=True, outlier_features=2, calibration=_inputs())
    return lm


def _logits(network: Network, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return network(**inputs)["logits"]


def test_an_exported_quantised_network_runs_without_neubau(tmp_path: Path) -> None:
    lm = _lm("4-bit_outliers")
    inputs = _inputs()
    expected = _logits(lm, inputs)

    export_network(lm, inputs, tmp_path / "lm.pt2")

    torch.save(inputs, tmp_path / "inputs.pt")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            RUN_ELSEWHERE,
            *(str(tmp_path / name) for name in ("lm.pt2", "inputs.pt", "out.pt")),
        ],
        check=True,
        timeout=300,
    )
    outputs = torch.load(tmp_path / "out.pt")
    assert set(outputs) == {"logits"}
    torch.testing.assert_close(outputs["logits"], expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("kind", ["dense", "8-bit", "4-bit"])
def test_an_exported_network_gives_the_networks_outputs(kind: str, tmp_path: Path) -> None:
    lm = _lm(kind)
    inputs = _inputs()

    program = export_network(lm, inputs, tmp_path / "lm.pt2")
    loaded = torch.export.load(tmp_path / "lm.pt2")

    for exported in (program, loaded):
        with torch.no_grad():
            torch.testing.assert_close(exported.module()(**inputs)["logits"], _logits(lm, inputs), rtol=0, atol=1e-6)
    # The program holds the weights: those of the quantised layers as their integers
    constants = {**dict(program.named_parameters()), **dict(program.named_buffers())}
    if kind == "dense":
        assert all(value.is_floating_point() for value in constants.values())
    else:
        assert any(value.dtype in (torch.int8, torch.uint8) for value in constants.values())


def test_export_traces_evaluation_mode_and_restores_the_modes_and_needs_the_fixed_dispatch_for_mixtures() -> None:
    torch.manual_seed(0)
    spec = dataclasses.replace(SPEC, embedding_dropout_p=0.5, ffn_dropout_p=0.5)
    lm = build_default_lm(spec).train()
    program = export_network(lm, _inputs())
    assert all(module.training for module in lm.modules())
    # Traced without dropout, so the program gives evaluation mode's outputs on every call
    lm.eval()
    with torch.no_grad():
        for _ in range(2):
            torch.testing.assert_close(
                program.module()(**_inputs())["logits"], _logits(lm, _inputs()), rtol=0, atol=1e-6
            )
    lm.train()

    torch.manual_seed(0)
    moe = build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)).eval()
    with pytest.raises(ValueError, match="needs mixtures with dispatch='fixed'"):
        export_network(moe, _inputs())
    moe.set_run_settings(dispatch="fixed")
    program = export_network(moe, _inputs())
    with torch.no_grad():
        torch.testing.assert_close(program.module()(**_inputs())["logits"], _logits(moe, _inputs()), rtol=0, atol=1e-5)

    with pytest.raises(ValueError, match="inputs must map the network's input names to tensors"):
        export_network(lm, {"input_ids": [1, 2]})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="network must be a Network"):
        export_network(torch.nn.Linear(2, 2), _inputs())  # type: ignore[arg-type]


def test_export_refuses_population_layers_that_route_whole_sequences() -> None:
    torch.manual_seed(0)
    network = build_population_image_classifier(PopulationFactorySpec(base=SPEC)).eval()
    network.set_run_settings(dispatch="fixed")
    inputs = {"image": torch.randn(2, 3, 8, 8), "pad_mask": torch.zeros(2, 4, dtype=torch.bool)}
    network(**inputs)

    with pytest.raises(ValueError, match="cannot export population layers that route whole sequences"):
        export_network(network, inputs)


def test_export_refuses_inputs_the_network_does_not_have() -> None:
    lm = _lm("dense")
    # A network without documents would ignore them, and the program would take them
    with_documents = {**_inputs(), "documents": torch.zeros(2, SPEC.max_seq_len, dtype=torch.long)}
    with pytest.raises(ValueError, match=r"Network 'lm' has no inputs \['documents'\]"):
        export_network(lm, with_documents, any_batch=True)


def test_export_restores_the_training_mode_of_modules_the_network_does_not_register() -> None:
    torch.manual_seed(0)
    lms = [
        build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)),
        build_population_lm(PopulationFactorySpec(base=SPEC, capacity_factor=0.0)),
    ]
    for lm in lms:
        lm.set_run_settings(dispatch="fixed")
        lm.train()
        export_network(lm, _inputs())
        # A mixture's own module, which the network does not register, trains on too
        models = [visit.node.model for visit in walk_child_nodes(lm.nodes.values()) if visit.node.model is not None]
        assert all(module.training for model in models for module in model.modules())


def test_export_checks_the_dispatch_the_mixtures_run_with_not_the_one_they_hold() -> None:
    torch.manual_seed(0)
    moe = build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)).eval()
    mixtures = [
        visit.node for visit in walk_child_nodes(moe.nodes.values()) if isinstance(visit.node, SparseTopKMoELayerNode)
    ]
    # The network's value overrides the mixtures' own values, which they hold after the assignment
    moe.set_run_settings(dispatch="fixed")
    for mixture in mixtures:
        mixture.dispatch = "grouped"
    program = export_network(moe, _inputs())
    with torch.no_grad():
        torch.testing.assert_close(program.module()(**_inputs())["logits"], _logits(moe, _inputs()), rtol=0, atol=1e-5)

    moe.set_run_settings(dispatch="grouped")
    for mixture in mixtures:
        mixture.dispatch = "fixed"
    with pytest.raises(ValueError, match="needs mixtures with dispatch='fixed'"):
        export_network(moe, _inputs())


def _shaped(batch: int, length: int) -> dict[str, torch.Tensor]:
    """Return inputs of ``batch`` sequences of ``length`` positions, the first one padded on the left."""

    generator = torch.Generator().manual_seed(2)
    pad_mask = torch.zeros(batch, length, dtype=torch.bool)
    pad_mask[0, : length // 3] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (batch, length), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(length),
    }


def _fixed(network: Network) -> Network:
    network.set_run_settings(dispatch="fixed")
    return network


LAYOUTS = {
    "sinusoidal_tied": lambda: build_default_lm(SPEC),
    "rotary_grouped_window": lambda: build_default_lm(
        dataclasses.replace(
            SPEC,
            positional_encoding="rotary",
            norm="rms",
            gated_ffn=True,
            num_kv_heads=2,
            qk_norm=True,
            sliding_window=4,
        )
    ),
    "learned_post_norm": lambda: build_default_lm(
        dataclasses.replace(SPEC, positional_encoding="learned", norm_first=False, tie_embeddings=False)
    ),
    "mixture_with_capacity": lambda: _fixed(
        build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3, capacity_factor=1.25))
    ),
    # A capacity of 1 pair per expert for the fewest tokens
    "mixture_with_many_experts": lambda: _fixed(
        build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=16, capacity_factor=1.25))
    ),
    "population": lambda: _fixed(build_population_lm(PopulationFactorySpec(base=SPEC))),
    "4-bit": lambda: quantize(build_default_lm(SPEC), bits=4, group_size=8, tied_heads=True),
}


@ANY_LENGTH
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_program_for_any_batch_and_length_gives_the_networks_outputs_at_each(layout: str, tmp_path: Path) -> None:
    torch.manual_seed(0)
    lm = LAYOUTS[layout]().eval()

    export_network(lm, _shaped(3, 7), tmp_path / "lm.pt2", any_batch=True, any_length=True)

    loaded = torch.export.load(tmp_path / "lm.pt2")
    # One size for the batch and one for the length, from 1 sequence and 1 position
    ranges = sorted((int(sizes.lower), str(sizes.upper)) for sizes in loaded.range_constraints.values())
    assert ranges == [(1, str(SPEC.max_seq_len)), (1, "int_oo")]
    program = loaded.module()
    # What the network computes for sequences of other lengths, as with a key-value cache
    reference = _any_length_network(lm).eval()
    for batch, length in ((3, 7), (1, 1), (2, 5), (5, SPEC.max_seq_len), (1, 2)):
        inputs = _shaped(batch, length)
        with torch.no_grad():
            torch.testing.assert_close(program(**inputs)["logits"], reference(**inputs)["logits"], rtol=0, atol=1e-5)
    with pytest.raises(AssertionError, match=f"<= {SPEC.max_seq_len}"):
        program(**_shaped(2, SPEC.max_seq_len + 1))


@ANY_LENGTH
@pytest.mark.parametrize("positions", ["rotary", "learned"])
def test_a_program_for_any_batch_and_length_takes_packed_documents(positions: str) -> None:
    torch.manual_seed(0)
    spec = dataclasses.replace(SPEC, documents=True, positional_encoding=positions)
    lm = build_default_lm(spec).eval()

    def packed(batch: int, length: int) -> dict[str, torch.Tensor]:
        # Two documents per row, the second from the middle on
        documents = (torch.arange(length) >= length // 2).long().expand(batch, length).clone()
        return {**_shaped(batch, length), "documents": documents}

    program = export_network(lm, packed(3, 7), any_batch=True, any_length=True).module()

    reference = _any_length_network(lm).eval()
    for batch, length in ((3, 7), (1, 1), (2, 5), (5, SPEC.max_seq_len), (1, 2)):
        inputs = packed(batch, length)
        with torch.no_grad():
            torch.testing.assert_close(program(**inputs)["logits"], reference(**inputs)["logits"], rtol=0, atol=1e-5)


@ANY_LENGTH
def test_a_program_for_any_length_gives_shorter_sequences_what_the_network_gives_them_padded() -> None:
    lm = _lm("dense").train()
    inputs = _shaped(2, 5)

    program = export_network(lm, inputs, any_length=True).module()

    assert all(module.training for module in lm.modules())
    lm.eval()
    rest = SPEC.max_seq_len - 5
    padded = {
        "input_ids": torch.nn.functional.pad(inputs["input_ids"], (0, rest)),
        "pad_mask": torch.nn.functional.pad(inputs["pad_mask"], (0, rest), value=True),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    with torch.no_grad():
        torch.testing.assert_close(program(**inputs)["logits"], _logits(lm, padded)[:, :5], rtol=0, atol=1e-5)
        # The batch size stays the example's
        with pytest.raises((AssertionError, RuntimeError)):
            program(**_shaped(3, 5))


@ANY_LENGTH
def test_a_program_for_any_length_takes_an_example_cut_from_longer_inputs() -> None:
    lm = _lm("dense").eval()
    full = _shaped(2, SPEC.max_seq_len)
    cut = {
        "input_ids": full["input_ids"][:, :5],
        "pad_mask": full["pad_mask"][:, :5],
        "causal_mask": make_causal_mask(5),
    }

    program = export_network(lm, cut, any_length=True).module()

    # It takes the length the example was cut from too
    with torch.no_grad():
        torch.testing.assert_close(program(**full)["logits"], _logits(lm, full), rtol=0, atol=1e-5)


@ANY_LENGTH
@pytest.mark.parametrize("family", ["llama", "gpt2"])
def test_a_network_of_an_open_model_builder_exports_for_any_length_up_to_its_positions(family: str) -> None:
    torch.manual_seed(0)
    if family == "llama":
        lm = build_llama_lm(
            vocab_size=SPEC.vocab_size,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=SPEC.max_seq_len,
        )
    else:
        lm = build_gpt2_lm(n_layer=2, n_head=4, n_embd=16, n_positions=SPEC.max_seq_len, vocab_size=SPEC.vocab_size)
    lm.eval()

    # Its inputs take any length already, up to the positions its positional encoding reaches
    program = export_network(lm, _shaped(3, 7), any_batch=True, any_length=True).module()

    for batch, length in ((3, 7), (1, 1), (2, SPEC.max_seq_len)):
        inputs = _shaped(batch, length)
        torch.testing.assert_close(program(**inputs)["logits"], _logits(lm, inputs), rtol=0, atol=1e-5)
    with pytest.raises(AssertionError, match=f"<= {SPEC.max_seq_len}"):
        program(**_shaped(2, SPEC.max_seq_len + 1))


@ANY_LENGTH
@pytest.mark.filterwarnings("ignore::neubau.FlexAttentionFallbackWarning")
def test_a_network_that_runs_the_flex_kernel_exports_for_any_length() -> None:
    lm = _lm("dense").eval()
    lm.set_run_settings(attention_kernel="flex")

    program = export_network(lm, _shaped(3, 7), any_length=True).module()

    # Off CUDA the layers attend with scaled dot-product attention, as the network does
    reference = _any_length_network(lm).eval()
    for length in (1, 2, 7, SPEC.max_seq_len):
        inputs = _shaped(3, length)
        with torch.no_grad():
            torch.testing.assert_close(program(**inputs)["logits"], reference(**inputs)["logits"], rtol=0, atol=1e-5)


def test_a_program_for_any_batch_keeps_the_length() -> None:
    lm = _lm("8-bit")

    program = export_network(lm, _inputs(), any_batch=True).module()

    for batch in (1, 5):
        with torch.no_grad():
            torch.testing.assert_close(
                program(**_inputs(batch))["logits"], _logits(lm, _inputs(batch)), rtol=0, atol=1e-6
            )
    with pytest.raises((AssertionError, RuntimeError)):
        program(**_shaped(2, SPEC.max_seq_len - 1))


def test_programs_for_several_shapes_refuse_what_torch_export_would_fix_or_cannot_name() -> None:
    lm = _lm("dense")
    with pytest.raises(ValueError, match=r"at least 2 sequences .* \['input_ids.shape\[0\]', 'pad_mask.shape\[0\]'\]"):
        export_network(lm, _inputs(1), any_batch=True)
    with pytest.raises(ValueError, match=r"at least 2 sequences .* \['causal_mask.shape\[0\]'"):
        export_network(lm, _shaped(2, 1), any_length=True)
    with pytest.raises(ValueError, match="input names that are Python identifiers"):
        export_network(lm, {**_inputs(), "pad-mask": torch.zeros(2)}, any_batch=True)
    with pytest.raises(ValueError, match="any_batch must be True or False"):
        export_network(lm, _inputs(), any_batch="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="any_length must be True or False"):
        export_network(lm, _inputs(), any_length=1)  # type: ignore[arg-type]

    # Without causal layers nothing gives the sequences' length
    mlp = Network(
        name="mlp",
        nodes={"x": InputNode("x", schema=[4]), "fc": FullyConnectedNode("fc", 4, 2), "y": OutputNode("y")},
    )
    mlp.link("x", "fc")
    mlp.link("fc", "y")
    with pytest.raises(ValueError, match="any_length needs a network with causal layers"):
        export_network(mlp, {"x": torch.randn(3, 4)}, any_length=True)
    program = export_network(mlp, {"x": torch.randn(3, 4)}, any_batch=True).module()
    x = torch.randn(6, 4)
    with torch.no_grad():
        torch.testing.assert_close(program(x=x)["y"], mlp(x=x)["y"])

    # A keyword cannot name a parameter of the program's forward
    keyed = Network(
        name="keyed",
        nodes={"x": InputNode("from", schema=[4]), "fc": FullyConnectedNode("fc", 4, 2), "y": OutputNode("y")},
    )
    keyed.link("x", "fc")
    keyed.link("fc", "y")
    with pytest.raises(ValueError, match=r"Python identifiers and no keywords, got \['from'\]"):
        export_network(keyed, {"from": torch.randn(3, 4)}, any_batch=True)


def test_programs_for_any_length_need_a_recent_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    lm = _lm("dense")
    monkeypatch.setattr("neubau.export._torch_release", lambda: (2, 12))

    with pytest.raises(ValueError, match=r"any_length needs PyTorch 2\.13 or newer"):
        export_network(lm, _shaped(3, 7), any_length=True)
    # Other programs do not need it
    program = export_network(lm, _inputs(), any_batch=True).module()
    inputs = _inputs(5)
    with torch.no_grad():
        torch.testing.assert_close(program(**inputs)["logits"], _logits(lm, inputs))


@pytest.mark.parametrize(
    ("version", "release"), [("2.10.0+cpu", (2, 10)), ("2.13.0a0+git1234", (2, 13)), ("3.0.1", (3, 0))]
)
def test_the_pytorch_release_is_read_whatever_its_suffix(
    version: str, release: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch, "__version__", version)

    assert _torch_release() == release


@ANY_LENGTH
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
@pytest.mark.parametrize("kind", ["dense", "4-bit_outliers"])
def test_a_program_exported_on_a_device_runs_there_for_any_batch_and_length(
    kind: str, device: str, tmp_path: Path
) -> None:
    lm = _lm(kind).to(device).eval()

    def placed(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.to(device) for key, value in inputs.items()}

    export_network(lm, placed(_shaped(3, 7)), tmp_path / "lm.pt2", any_batch=True, any_length=True)

    program = torch.export.load(tmp_path / "lm.pt2").module()
    reference = _any_length_network(lm).eval()
    for batch, length in ((3, 7), (1, 1), (5, SPEC.max_seq_len)):
        inputs = placed(_shaped(batch, length))
        with torch.no_grad():
            logits = program(**inputs)["logits"]
            assert logits.device.type == device
            torch.testing.assert_close(logits, reference(**inputs)["logits"], rtol=1e-5, atol=1e-5)
