"""The residual stream widened by a whole factor: copies of every feature, and the same function."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from neubau import Network, quantize, widen_residual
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
    FeedForwardBlock,
    FullyConnectedNode,
    OutputNode,
    PositionalEncodingNode,
)
from neubau.node_types.layer_modules import GroupedQueryAttention
from neubau.transformations import dense_to_shared_moe, replace_node
from neubau.utils import make_causal_mask, walk_child_nodes

SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=16,
    num_heads=4,
    d_ff=32,
    max_seq_len=12,
    num_encoder_layers=2,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
LAYOUTS: dict[str, dict[str, Any]] = {
    "sinusoidal_tied": {},
    "learned_untied": {"positional_encoding": "learned", "tie_embeddings": False},
    "rotary_rms_gated_grouped": {
        "positional_encoding": "rotary",
        "norm": "rms",
        "gated_ffn": True,
        "num_kv_heads": 2,
        "qk_norm": True,
    },
    "mixture": {},
}


def _lm(layout: str) -> Network:
    torch.manual_seed(0)
    if layout == "mixture":
        lm = build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=3))
    else:
        lm = build_default_lm(dataclasses.replace(SPEC, **LAYOUTS[layout]))
    if layout == "learned_untied":
        # A head with a bias, which the factory's untied heads lack
        replace_node(lm, "lm_head", FullyConnectedNode("lm_head", SPEC.d_model, SPEC.vocab_size))
    with torch.no_grad():
        # Biases of zero and norm scales of one would hide biases and scales copied wrongly
        for parameter in lm.parameters():
            if parameter.ndim == 1:
                parameter.add_(torch.randn_like(parameter), alpha=0.1)
    return lm.eval()


def _inputs() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(3, SPEC.max_seq_len, dtype=torch.bool)
    pad_mask[1, -4:] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (3, SPEC.max_seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }


def _logits(network: Network, inputs: dict[str, Tensor]) -> Tensor:
    with torch.no_grad():
        return cast(Tensor, network(**inputs)["logits"])[~inputs["pad_mask"]]


def _widths(network: Network) -> set[int]:
    widths = set()
    for node in network.nodes.values():
        for name in ("d_model", "normalized_shape", "in_features"):
            if getattr(node, name, None) is not None:
                widths.add(int(getattr(node, name)))
                break
    return widths


@pytest.mark.parametrize("factor", [2, 3])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_a_wider_stream_computes_what_the_narrow_one_did(layout: str, factor: int) -> None:
    lm = _lm(layout)
    inputs = _inputs()
    expected = _logits(lm, inputs)
    layers = [key for key, node in lm.nodes.items() if isinstance(node, CausalEncoderLayer)]

    record = widen_residual(lm, factor=factor, generator=torch.Generator().manual_seed(2))

    torch.testing.assert_close(_logits(lm, inputs), expected, rtol=1e-5, atol=1e-5)
    assert record.exact and record.step == f"widen_residual(factor={factor})" and list(record.layers) == layers
    assert record.parameters[1] > factor * 0.9 * record.parameters[0]
    assert _widths(lm) == {16 * factor}
    for key in layers:
        layer = cast(CausalEncoderLayer, lm.nodes[key])
        assert (layer.d_model, layer.head_dim) == (16 * factor, 4) and isinstance(
            layer.self_attn, GroupedQueryAttention
        )
    positions = cast(PositionalEncodingNode, lm.nodes["text_pos"])
    assert positions.encoding == {"sinusoidal_tied": "learned", "rotary_rms_gated_grouped": "none"}.get(
        layout, positions.encoding
    )
    # The new nodes run in the mode the old ones did
    assert not any(
        module.training for node in lm.nodes.values() if node.model is not None for module in node.model.modules()
    )


def test_the_reading_weights_split_into_parts_that_add_up_and_break_the_symmetry() -> None:
    lm = _lm("learned_untied")
    old = cast(CausalEncoderLayer, lm.nodes["text_encoder_0"]).self_attn.in_proj_weight.detach().clone()
    inputs = _inputs()
    trained = {}
    for split_std in (None, 0.0):
        widened = _lm("learned_untied")
        widen_residual(widened, split_std=split_std, generator=torch.Generator().manual_seed(2))
        layer = cast(CausalEncoderLayer, widened.nodes["text_encoder_0"])
        weight = layer.self_attn.in_proj_weight.detach()
        torch.testing.assert_close(weight[:, :16] + weight[:, 16:], old)
        assert torch.equal(weight[:, :16], weight[:, 16:]) is (split_std == 0.0)

        # One step of training: equal parts keep the copies of the stream equal, split ones do not
        widened.train()
        optimizer = torch.optim.SGD(widened.parameters(), lr=0.1)
        logits = cast(Tensor, widened(**inputs)["logits"])
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), inputs["input_ids"].flatten()).backward()
        optimizer.step()
        rows = layer.self_attn.out_proj.weight.detach()
        trained[split_std] = float((rows[:16] - rows[16:]).abs().max())
    assert trained[0.0] == 0.0 and trained[None] > 1e-4
    lm_before = _lm("learned_untied")
    widen_residual(lm_before, split_std=0.5, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(_logits(lm_before, inputs), _logits(lm, inputs), rtol=1e-4, atol=1e-4)


def test_a_shared_pool_widens_once_and_the_wider_network_saves_and_loads(tmp_path: Path) -> None:
    lm = _lm("learned_untied")
    keys = ["text_encoder_0", "text_encoder_1"]
    layers = [cast(CausalEncoderLayer, lm.nodes[key]) for key in keys]
    for key, result in zip(keys, dense_to_shared_moe(layers, experts_per_layer=2, top_k=2), strict=True):
        replace_node(lm, key, result.node)
    lm.eval()
    inputs = _inputs()
    expected = _logits(lm, inputs)

    widen_residual(lm)

    pools = {id(cast(CausalEncoderLayer, lm.nodes[key]).ffn_node) for key in keys}
    assert len(pools) == 1
    torch.testing.assert_close(_logits(lm, inputs), expected, rtol=1e-5, atol=1e-5)
    lm.save(parts_dir=tmp_path)
    loaded = Network.load(lm.object_id, parts_dir=tmp_path).eval()
    torch.testing.assert_close(_logits(loaded, inputs), _logits(lm, inputs), rtol=0.0, atol=0.0)


def test_the_new_nodes_keep_names_settings_dtype_and_the_draws_of_their_generator() -> None:
    lm = _lm("sinusoidal_tied").double()
    lm.set_run_settings(nodes="text_encoder_0", activation_checkpointing=True)
    layer = cast(CausalEncoderLayer, lm.nodes["text_encoder_1"])
    layer.padding_side = "right"
    layer.description, layer.metadata = "second layer", {"source": "test"}
    inputs = _inputs()
    expected = _logits(lm, inputs)

    torch.manual_seed(4)
    widen_residual(lm, generator=torch.Generator().manual_seed(3))

    torch.testing.assert_close(_logits(lm, inputs), expected)
    assert {parameter.dtype for parameter in lm.parameters()} == {torch.float64}
    # The network's settings for a node carry over, and so do the values set on the node itself
    first, second = (cast(CausalEncoderLayer, lm.nodes[key]) for key in ("text_encoder_0", "text_encoder_1"))
    assert first.activation_checkpointing and not second.activation_checkpointing
    assert second._own_run_settings["padding_side"] == "right"
    assert (second.description, second.metadata) == ("second layer", {"source": "test"})
    again = _lm("sinusoidal_tied").double()
    torch.manual_seed(5)
    widen_residual(again, generator=torch.Generator().manual_seed(3))
    assert all(torch.equal(a, b) for a, b in zip(lm.parameters(), again.parameters(), strict=True))


def test_the_new_nodes_keep_the_training_modes_of_the_old_ones() -> None:
    lm = _lm("sinusoidal_tied").train()
    # One layer kept in evaluation mode, and in it one module in training mode
    first = lm.nodes["text_encoder_0"].model
    assert first is not None
    first.eval()
    first.get_submodule("ffn").train()

    widen_residual(lm)

    first = lm.nodes["text_encoder_0"].model
    second = lm.nodes["text_encoder_1"].model
    assert first is not None and second is not None
    assert {name for name, module in first.named_modules() if module.training} == {
        name for name, _ in first.get_submodule("ffn").named_modules(prefix="ffn")
    }
    assert all(module.training for module in second.modules())


def test_the_new_nodes_keep_their_history_frozen_weights_and_statistics(tmp_path: Path) -> None:
    lm = _lm("mixture")
    lm.enable_statistics()
    lm.train()
    with torch.no_grad():
        lm(**_inputs())
    lm.save(parts_dir=tmp_path)
    lm.record_training(100, sources="web")
    lm.nodes["text_embed"].model.requires_grad_(False)
    layers = [key for key, node in lm.nodes.items() if isinstance(node, CausalEncoderLayer)]
    lm.nodes[layers[0]].norm1.requires_grad_(False)
    nodes = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if visit.node.model is not None]
    histories = {node.name: (node.history.parent, node.history.training) for node in nodes}
    statistics = {node.name: node.statistics() for node in nodes}
    required = {name: parameter.requires_grad for name, parameter in lm.named_parameters()}

    widen_residual(lm)

    widened = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if visit.node.model is not None]
    assert {node.name: (node.history.parent, node.history.training) for node in widened} == histories
    assert all(parent is not None for parent, _ in histories.values())
    assert {node.name: node.statistics() for node in widened} == statistics
    assert any(statistics[key]["tokens"] for key in layers)
    after = {name: parameter.requires_grad for name, parameter in lm.named_parameters()}
    assert {name: after[name] for name in required} == required
    assert not all(required.values())


def _parameters(network: Network) -> dict[str, Tensor]:
    return {name: parameter.detach().clone() for name, parameter in network.named_parameters()}


def _unchanged(network: Network, before: dict[str, Tensor]) -> bool:
    after = _parameters(network)
    return set(after) == set(before) and all(torch.equal(after[name], before[name]) for name in before)


def test_networks_that_cannot_widen_are_refused_before_anything_changes() -> None:
    torch.manual_seed(0)
    population = build_population_lm(PopulationFactorySpec(base=SPEC)).eval()
    before = _parameters(population)
    with pytest.raises(ValueError, match="SparseTopKCausalEncoderPopulationLayerNode is not a node type that"):
        widen_residual(population)
    assert _unchanged(population, before)

    lm = _lm("sinusoidal_tied")
    lm.add_node("hidden", OutputNode(name="hidden"))
    lm.link("text_encoder_ln", "hidden")
    before = _parameters(lm)
    with pytest.raises(ValueError, match="the norm 'text_encoder_ln' before it feeds other nodes too"):
        widen_residual(lm)
    assert _unchanged(lm, before)

    lm = _lm("sinusoidal_tied")
    replace_node(lm, "text_encoder_ln", FeedForwardBlock("text_encoder_ln", d_model=16, d_ff=8))
    with pytest.raises(ValueError, match="a tied head needs a layer or RMS norm node before it"):
        widen_residual(lm)

    lm = _lm("learned_untied")
    lm.add_node("features", CausalEncoderLayer("features", d_model=16, num_heads=4, d_ff=8))
    lm.link("lm_head", "features")
    with pytest.raises(ValueError, match="a fully connected node widens only as a head"):
        widen_residual(lm)

    lm = _lm("learned_untied")
    projection = FullyConnectedNode("projection", 16, 16)
    layer = CausalEncoderLayer("text_encoder_1", d_model=16, num_heads=4, d_ff=8, ffn_node=projection)
    replace_node(lm, "text_encoder_1", layer)
    with pytest.raises(
        ValueError, match="'text_encoder_1': it holds FullyConnectedNode 'projection', which widen_resi"
    ):
        widen_residual(lm)

    quantized = quantize(_lm("learned_untied"), copy=True)
    with pytest.raises(ValueError, match="'text_encoder_0': CausalEncoderLayer 'text_encoder_0' is quantised"):
        widen_residual(quantized)
    for factor in (1, 2.0, True):
        with pytest.raises(ValueError, match="factor must be an integer >= 2"):
            widen_residual(_lm("learned_untied"), factor=factor)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="split_std must be a finite number >= 0"):
        widen_residual(_lm("learned_untied"), split_std=-1.0)
