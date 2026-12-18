"""Export with torch.export: networks, quantised ones included, run without NEUBAU."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neubau import Network, export_network, quantize
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_default_lm, build_moe_lm
from neubau.utils import make_causal_mask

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
