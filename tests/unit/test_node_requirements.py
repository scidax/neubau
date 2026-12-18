"""Node files name what they require of the NEUBAU version that loads them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from neubau import Network, load_network, load_node, save_network, save_node
from neubau.constants import NODE_PART_FORMAT, NODE_PART_FORMAT_WITH_REQUIREMENTS
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import CausalEncoderLayer
from neubau.persistence.backend import DEFAULT_BACKEND
from neubau.persistence.nodes import node_state_part_dir
from neubau.persistence.requirements import KNOWN_REQUIREMENTS, LAYER_OPTIONS, node_requirements
from neubau.quantization import quantize
from neubau.utils import make_causal_mask

D_MODEL, HEADS, D_FF = 16, 4, 24
SMALL = ModelFactorySpec(
    vocab_size=40,
    d_model=D_MODEL,
    num_heads=HEADS,
    d_ff=D_FF,
    num_encoder_layers=2,
    max_seq_len=12,
    norm_first=True,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
LLAMA = replace(
    SMALL,
    activation="silu",
    positional_encoding="rotary",
    embedding_scale=False,
    num_kv_heads=2,
    attention_bias=False,
    norm="rms",
    norm_eps=1e-6,
    gated_ffn=True,
    ffn_bias=False,
    tie_embeddings=False,
)
# A value other than the default for each option of the layers of open models
OPTION_VALUES: dict[str, Any] = {
    "num_kv_heads": 2,
    "head_dim": 6,
    "qk_norm": True,
    "rotary": True,
    "rotary_scaling": {"kind": "linear", "factor": 4.0},
    "attention_bias": False,
    "attention_out_bias": True,
    "norm": "rms",
    "norm_eps": 1e-6,
    "gated_ffn": True,
    "ffn_bias": False,
    "sliding_window": 3,
    "rotary_dim": 2,
}
# The options that an option needs set with it to make a difference
OPTION_NEEDS: dict[str, dict[str, Any]] = {
    "rotary_scaling": {"rotary": True},
    "rotary_dim": {"rotary": True},
    "attention_out_bias": {"attention_bias": False},
}


def _layer(**options: Any) -> CausalEncoderLayer:
    torch.manual_seed(0)
    return CausalEncoderLayer(name="layer", d_model=D_MODEL, num_heads=HEADS, d_ff=D_FF, norm_first=True, **options)


def _manifest_path(parts_dir: Path, node: Any, state_id: str) -> Path:
    return node_state_part_dir(parts_dir, node.object_id, state_id) / "node.json"


def _manifests(parts_dir: Path) -> dict[str, dict[str, Any]]:
    manifests = (DEFAULT_BACKEND.read_manifest(path=path) for path in parts_dir.rglob("node.json"))
    return {manifest["name"]: manifest for manifest in manifests}


def _logits(network: Network) -> torch.Tensor:
    torch.manual_seed(1)
    inputs = {
        "input_ids": torch.randint(0, SMALL.vocab_size, (2, SMALL.max_seq_len)),
        "pad_mask": torch.zeros(2, SMALL.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SMALL.max_seq_len),
    }
    with torch.no_grad():
        return network.eval()(**inputs)["logits"]


def test_requirements_are_named_from_the_configuration_sorted() -> None:
    config = {"rotary": True, "rotary_base": 1e4, "norm": "rms", "activation": "silu", "quantization": {"bits": 8}}

    assert node_requirements(config) == ["activation:silu", "layer_option:norm", "layer_option:rotary", "quantization"]
    assert set(node_requirements(config)) <= KNOWN_REQUIREMENTS
    # What NEUBAU 0.2.0 already had requires nothing
    assert node_requirements({"activation": "gelu_tanh", "encoding": "learned", "norm_first": True}) == []
    assert node_requirements({"encoding": "none"}) == ["positional_encoding:none"]


def test_every_option_a_layer_saves_is_a_requirement() -> None:
    # A new option that the layer saves fails here until it is a requirement
    saved = set(_layer(**OPTION_VALUES).to_persisted_config()) - set(_layer().to_persisted_config())

    assert saved - {"rotary_base"} == set(LAYER_OPTIONS)


@pytest.mark.parametrize("option", LAYER_OPTIONS)
def test_a_layer_with_an_option_older_versions_lack_is_saved_requiring_it(tmp_path: Path, option: str) -> None:
    options = {**OPTION_NEEDS.get(option, {}), option: OPTION_VALUES[option]}
    layer = _layer(**options)
    state_id = save_node(layer, parts_dir=tmp_path)
    manifest = DEFAULT_BACKEND.read_manifest(path=_manifest_path(tmp_path, layer, state_id))

    assert manifest["format"] == NODE_PART_FORMAT_WITH_REQUIREMENTS
    assert manifest["requires"] == sorted(f"layer_option:{name}" for name in options)
    loaded = load_node(layer.object_id, parts_dir=tmp_path)
    assert loaded.to_persisted_config() == layer.to_persisted_config()
    assert loaded.state_id == state_id


def test_networks_that_need_nothing_new_are_saved_as_before(tmp_path: Path) -> None:
    gpt2_like = replace(SMALL, positional_encoding="learned", embedding_scale=False, activation="gelu_tanh")
    for spec in (SMALL, gpt2_like):
        save_network(build_default_lm(spec), parts_dir=tmp_path)

    manifests = list(_manifests(tmp_path).values())
    assert manifests
    assert all(manifest["format"] == NODE_PART_FORMAT and "requires" not in manifest for manifest in manifests)


def test_an_open_model_saves_what_each_node_requires_and_loads_again(tmp_path: Path) -> None:
    lm = build_default_lm(LLAMA)
    save_network(lm, parts_dir=tmp_path)
    manifests = _manifests(tmp_path)

    layer = manifests["text_encoder_1"]
    assert layer["format"] == NODE_PART_FORMAT_WITH_REQUIREMENTS
    assert layer["requires"] == [
        "activation:silu",
        "layer_option:attention_bias",
        "layer_option:ffn_bias",
        "layer_option:gated_ffn",
        "layer_option:norm",
        "layer_option:norm_eps",
        "layer_option:num_kv_heads",
        "layer_option:rotary",
    ]
    assert manifests["text_pos"]["requires"] == ["positional_encoding:none"]
    torch.testing.assert_close(_logits(load_network(lm.object_id, parts_dir=tmp_path)), _logits(lm))


def test_quantised_nodes_require_quantisation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    lm = quantize(build_default_lm(SMALL), bits=8)
    save_network(lm, parts_dir=tmp_path)

    quantised = [manifest for manifest in _manifests(tmp_path).values() if "quantization" in manifest["config"]]
    assert quantised
    for manifest in quantised:
        assert manifest["format"] == NODE_PART_FORMAT_WITH_REQUIREMENTS
        assert "quantization" in manifest["requires"]
    torch.testing.assert_close(_logits(load_network(lm.object_id, parts_dir=tmp_path)), _logits(lm))


def _rewrite(path: Path, **changes: Any) -> None:
    manifest = DEFAULT_BACKEND.read_manifest(path=path)
    for key, value in changes.items():
        if value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    DEFAULT_BACKEND.write_manifest(path=path, payload=manifest)


def test_a_file_that_requires_something_unknown_is_refused(tmp_path: Path) -> None:
    layer = _layer(rotary=True)
    state_id = save_node(layer, parts_dir=tmp_path)
    _rewrite(_manifest_path(tmp_path, layer, state_id), requires=["layer_option:rotary", "layer_option:later"])

    with pytest.raises(ValueError, match="requires 'layer_option:later', which this NEUBAU version does not know"):
        load_node(layer.object_id, parts_dir=tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"requires": None},
        {"requires": []},
        {"requires": "layer_option:rotary"},
        {"format": NODE_PART_FORMAT},
    ],
    ids=["missing", "empty", "not_a_list", "in_format_v2"],
)
def test_a_requires_list_comes_with_format_v3_and_names_something(tmp_path: Path, changes: dict[str, Any]) -> None:
    layer = _layer(rotary=True)
    state_id = save_node(layer, parts_dir=tmp_path)
    _rewrite(_manifest_path(tmp_path, layer, state_id), **changes)

    with pytest.raises(ValueError, match="'requires'"):
        load_node(layer.object_id, parts_dir=tmp_path)
