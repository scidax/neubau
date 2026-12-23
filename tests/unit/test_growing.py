"""Recipes that grow trained networks: wider, deeper, with repairs in between, and merged from branches."""

from __future__ import annotations

import dataclasses
import functools
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from neubau import Network, prune_feed_forward, quantize, replace_node, widen_feed_forward
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.growing import (
    GrowthRecord,
    deepen_network,
    grow,
    merge_networks,
    stack_layers,
    widen_network,
    widen_residual,
)
from neubau.node_types import CausalEncoderLayer, FullyConnectedNode, InputNode, OutputNode, SparseTopKMoELayerNode
from neubau.utils import deepcopy_network, make_causal_mask

SPEC = ModelFactorySpec(
    vocab_size=40, d_model=16, num_heads=4, d_ff=32, max_seq_len=12, num_encoder_layers=2, norm_first=True
)


def _inputs() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool)
    pad_mask[1, -3:] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }


def _logits(network: Network, inputs: dict[str, Tensor]) -> Tensor:
    network.eval()
    with torch.no_grad():
        return network(**inputs)["logits"]


def _lm(**options: Any) -> Network:
    torch.manual_seed(0)
    return build_default_lm(dataclasses.replace(SPEC, **options))


def _parameters(network: Network) -> int:
    return sum(parameter.numel() for parameter in network.parameters())


def test_grow_widens_and_deepens_step_by_step_with_a_repair_after_each() -> None:
    lm, inputs = _lm(), _inputs()
    expected = _logits(lm, inputs)
    repaired: list[tuple[str, list[str]]] = []

    def repair(network: Network, record: GrowthRecord) -> None:
        # Changes the weights, as training would; the record's drift is measured before it
        repaired.append((record.step, stack_layers(network)))
        with torch.no_grad():
            network.nodes["text_encoder_ln"].model.weight.add_(0.01)

    records = grow(
        lm,
        [
            functools.partial(widen_network, d_ff=48),
            deepen_network,
            functools.partial(deepen_network, after=["text_encoder_0"], init="copy"),
        ],
        repair=repair,
        inputs=inputs,
    )

    widened, deepened, copied = records
    assert widened.step == "widen_network(d_ff=48)" and widened.layers == ("text_encoder_0", "text_encoder_1")
    assert widened.exact and widened.drift == 0.0
    assert deepened.layers == ("text_encoder_0_grown", "text_encoder_1_grown")
    assert deepened.exact and deepened.drift == 0.0
    # A copy of a trained layer applies its function twice
    assert copied.layers == ("text_encoder_0_grown_1",) and not copied.exact
    assert copied.drift is not None and copied.drift > 0.01
    assert [record.parameters[0] for record in records[1:]] == [record.parameters[1] for record in records[:-1]]
    assert records[-1].parameters[1] == _parameters(lm)
    assert all(before < after for before, after in (record.parameters for record in records))
    # Each repair sees the network as its step left it
    assert repaired == [
        ("widen_network(d_ff=48)", ["text_encoder_0", "text_encoder_1"]),
        (
            "deepen_network(init='zero')",
            ["text_encoder_0", "text_encoder_0_grown", "text_encoder_1", "text_encoder_1_grown"],
        ),
        (
            "deepen_network(init='copy')",
            [
                "text_encoder_0",
                "text_encoder_0_grown_1",
                "text_encoder_0_grown",
                "text_encoder_1",
                "text_encoder_1_grown",
            ],
        ),
    ]
    layers = [lm.nodes[key] for key in stack_layers(lm)]
    assert all(isinstance(layer, CausalEncoderLayer) and layer.ffn[3].in_features == 48 for layer in layers)
    # The copy has the weights of the layer before it, in modules of its own
    original, copy = lm.nodes["text_encoder_0"], lm.nodes["text_encoder_0_grown_1"]
    assert copy.name == "text_encoder_0_grown_1"
    for (name, weight), (_, copied_weight) in zip(original.model.named_parameters(), copy.model.named_parameters()):
        assert torch.equal(weight, copied_weight) and weight is not copied_weight, name
    assert _logits(lm, inputs).shape == expected.shape
    # The grown network trains: every parameter gets a gradient
    lm.train()
    lm(**inputs)["logits"].sum().backward()
    assert all(parameter.grad is not None for parameter in lm.parameters())


def test_deepening_a_post_norm_network_is_not_exact() -> None:
    lm = _lm(norm_first=False)
    # A layer's output norm with a scale and shift of its own, as training gives it: the new layer
    # after it normalises its output again, which the next layer then reads. (With a scale of 1 and
    # a shift of 0 that renormalising changes next to nothing.)
    layer = lm.nodes["text_encoder_0"].model
    assert layer is not None
    with torch.no_grad():
        for module in layer.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.uniform_(0.5, 2.0)
                module.bias.uniform_(-0.5, 0.5)
    expected = _logits(lm, _inputs())

    record = deepen_network(lm, after=["text_encoder_0"])

    assert not record.exact and record.layers == ("text_encoder_0_grown",)
    assert not torch.allclose(_logits(lm, _inputs()), expected, atol=1e-2)


def test_deepening_leaves_the_network_as_it_was_when_a_layer_cannot_be_made() -> None:
    lm = _lm()
    quantize(lm, nodes=["text_encoder_1"])
    keys = list(lm.nodes)

    with pytest.raises(ValueError, match="cannot change quantised layers"):
        deepen_network(lm)

    assert list(lm.nodes) == keys
    assert stack_layers(lm) == ["text_encoder_0", "text_encoder_1"]


def test_widening_keeps_a_shared_expert_pool_shared() -> None:
    torch.manual_seed(0)
    population = build_population_lm(PopulationFactorySpec(base=SPEC))
    inputs = _inputs()
    expected = _logits(population, inputs)
    layers = stack_layers(population)
    pool = population.nodes[layers[0]].ffn_node
    assert pool is not None and all(population.nodes[key].ffn_node is pool for key in layers)
    d_ff = 2 * pool.expert_nodes[0].d_ff

    record = widen_network(population, d_ff=d_ff)

    new_pool = population.nodes[layers[0]].ffn_node
    assert new_pool is not pool and all(population.nodes[key].ffn_node is new_pool for key in layers)
    assert all(expert.model[3].in_features == d_ff for expert in new_pool.expert_nodes)
    assert record.exact and record.layers == tuple(layers)
    torch.testing.assert_close(_logits(population, inputs), expected)


def test_merging_networks_gives_mixtures_of_their_feed_forward_layers_and_the_mean_of_the_rest() -> None:
    base, inputs = _lm(), _inputs()
    real = ~inputs["pad_mask"]
    branches = [deepcopy_network(base) for _ in range(3)]

    # Merging equal networks keeps their function on the real positions; a mixture gives padding zeros
    same = merge_networks(branches[:2], top_k=1)
    torch.testing.assert_close(_logits(same, inputs)[real], _logits(base, inputs)[real])
    assert same.name == base.name and same.object_id != base.object_id
    assert all(same.nodes[key].ffn_node.top_k == 1 for key in stack_layers(same))

    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for branch in branches:
            for parameter in branch.parameters():
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    merged = merge_networks(branches, top_k=2, name="merged")

    assert merged.name == "merged" and list(merged.nodes) == list(base.nodes)
    parameters = dict(merged.named_parameters())
    branch_parameters = [dict(branch.named_parameters()) for branch in branches]
    # The layers' own feed-forward layers make way for the mixtures, child nodes of the layers
    assert {name for name in branch_parameters[0] if name not in parameters} == {
        name for name in branch_parameters[0] if ".ffn." in name
    }
    for name, parameter in parameters.items():
        if name in branch_parameters[0]:
            expected = torch.stack([found[name] for found in branch_parameters]).mean(dim=0)
            torch.testing.assert_close(parameter, expected, msg=name)
        else:
            assert "__child_" in name, name
    for key in stack_layers(merged):
        mixture = merged.nodes[key].ffn_node
        assert isinstance(mixture, SparseTopKMoELayerNode)
        assert mixture.name == f"{key}_moe" and mixture.num_experts == 3 and mixture.top_k == 2
        for index, (expert, branch) in enumerate(zip(mixture.expert_nodes, branches, strict=True)):
            dense = branch.nodes[key].ffn
            torch.testing.assert_close(expert.model[0].weight, dense[0].weight, msg=f"{key} expert {index}")
            torch.testing.assert_close(expert.model[3].weight, dense[3].weight, msg=f"{key} expert {index}")
    # The branches stay as they were, and the merged network trains
    assert all(branch.nodes[key].ffn_node is None for branch in branches for key in stack_layers(branch))
    merged.train()
    merged(**inputs)["logits"].sum().backward()
    assert all(parameter.grad is not None for parameter in merged.parameters())


def test_the_recipes_refuse_what_they_cannot_grow() -> None:
    lm = _lm()
    with pytest.raises(ValueError, match="no stack layers \\['text_encoder_9'\\]"):
        deepen_network(lm, after=["text_encoder_9"])
    with pytest.raises(ValueError, match="after names a layer more than once"):
        deepen_network(lm, after=["text_encoder_0", "text_encoder_0"])
    with pytest.raises(ValueError, match="init must be 'zero' or 'copy'"):
        deepen_network(lm, init="noise")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="d_ff must be larger than the 32 hidden units"):
        widen_network(lm, d_ff=32)
    with pytest.raises(ValueError, match="A growth step must return a GrowthRecord"):
        grow(lm, [lambda network: None])  # type: ignore[list-item,return-value]
    with pytest.raises(ValueError, match="merge_networks needs two or more Networks"):
        merge_networks([lm])
    with pytest.raises(ValueError, match="node 'text_encoder_0' has d_ff=64, where networks\\[0\\] has d_ff=32"):
        merge_networks([lm, _lm(d_ff=64)])
    with pytest.raises(ValueError, match="top_k=3 is larger than the 2 networks"):
        merge_networks([lm, deepcopy_network(lm)], top_k=3)
    with pytest.raises(ValueError, match="top_k must be an integer >= 1, got 1.5"):
        merge_networks([lm, deepcopy_network(lm)], top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="capacity_factor must be a finite number, got nan"):
        merge_networks([lm, deepcopy_network(lm)], capacity_factor=float("nan"))
    quantised = quantize(lm, copy=True)
    with pytest.raises(ValueError, match="merge_networks cannot change quantised layers"):
        merge_networks([quantised, deepcopy_network(quantised)])
    torch.manual_seed(0)
    population = build_population_lm(PopulationFactorySpec(base=SPEC))
    with pytest.raises(ValueError, match="needs a layer with feed-forward layers of its own"):
        merge_networks([population, deepcopy_network(population)])


@pytest.mark.parametrize(
    ("options", "difference"),
    [
        ({"norm_first": False}, "node 'text_encoder_0' has norm_first=False, where networks[0] has norm_first=True"),
        (
            {"activation": "relu"},
            "node 'text_encoder_0' has activation='relu', where networks[0] has activation='gelu'",
        ),
        ({"norm": "rms"}, "node 'text_encoder_0' has norm='rms', where networks[0] has norm at its default"),
        (
            {"positional_encoding": "learned"},
            "node 'text_pos' has encoding='learned', where networks[0] has encoding='sinusoidal'",
        ),
        (
            {"tie_embeddings": False},
            "node 'lm_head' is a FullyConnectedNode, where networks[0] has a TiedTokenProjectionNode",
        ),
    ],
)
def test_merging_refuses_networks_that_differ_in_more_than_their_weights(
    options: dict[str, Any], difference: str
) -> None:
    message = f"networks[1] ('lm') differs from networks[0] ('lm'): {difference}"
    with pytest.raises(ValueError, match=re.escape(message)):
        merge_networks([_lm(), _lm(**options)])


@pytest.mark.parametrize(
    ("dtype", "device"),
    [
        (torch.bfloat16, "cpu"),
        pytest.param(
            torch.float32,
            "mps",
            marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device"),
        ),
    ],
)
def test_merging_refuses_networks_whose_weights_have_another_dtype_or_device(dtype: torch.dtype, device: str) -> None:
    lm = _lm()
    other = deepcopy_network(lm).to(dtype=dtype, device=device)
    found = next(other.parameters())
    message = (
        f"differs from networks[0] ('lm'): its parameter '{next(iter(dict(other.named_parameters())))}' is "
        f"{found.dtype} on {found.device}, where networks[0] has torch.float32 on cpu"
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        merge_networks([lm, other])


def test_merging_takes_a_network_saved_and_loaded_whose_nodes_come_in_another_order(tmp_path: Path) -> None:
    lm, inputs = _lm(), _inputs()
    loaded = Network.load(lm.save(parts_dir=tmp_path), parts_dir=tmp_path)
    assert list(loaded.nodes) != list(lm.nodes)

    merged = merge_networks([lm, loaded], top_k=1)

    real = ~inputs["pad_mask"]
    torch.testing.assert_close(_logits(merged, inputs)[real], _logits(lm, inputs)[real])


def test_merging_refuses_networks_whose_nodes_are_connected_otherwise() -> None:
    def chain(order: list[str]) -> Network:
        nodes = {
            "x": InputNode("x", schema=[4]),
            "a": FullyConnectedNode("a", 4, 4),
            "b": FullyConnectedNode("b", 4, 4),
        }
        network = Network("chain", nodes={**nodes, "y": OutputNode("y")})
        for source, target in zip(["x", *order], [*order, "y"], strict=True):
            network.link(source, target)
        return network

    message = (
        "node 'x' feeds [('b', 0, 0)] (target, output port, input port), where networks[0] has it feed [('a', 0, 0)]"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        merge_networks([chain(["a", "b"]), chain(["b", "a"])])


def test_deepening_after_one_layer_takes_its_key() -> None:
    lm, inputs = _lm(), _inputs()
    expected = _logits(lm, inputs)

    record = deepen_network(lm, after="text_encoder_0")

    assert record.layers == ("text_encoder_0_grown",)
    assert stack_layers(lm) == ["text_encoder_0", "text_encoder_0_grown", "text_encoder_1"]
    torch.testing.assert_close(_logits(lm, inputs), expected)


def test_widening_that_a_layer_cannot_take_leaves_the_network_unchanged() -> None:
    lm, inputs = _lm(), _inputs()
    replace_node(lm, "text_encoder_1", widen_feed_forward(lm.nodes["text_encoder_1"], d_ff=64).node)
    nodes = dict(lm.nodes)
    expected = _logits(lm, inputs)

    # The first layer could take 48 hidden units, the second has 64 already
    with pytest.raises(ValueError, match="d_ff must be larger than the 64 hidden units of 'text_encoder_1', got 48"):
        widen_network(lm, d_ff=48, num_heads=8)

    assert lm.nodes == nodes
    assert [lm.nodes[key].d_ff for key in stack_layers(lm)] == [32, 64]
    torch.testing.assert_close(_logits(lm, inputs), expected, rtol=0.0, atol=0.0)


def test_unit_activity_stays_with_the_units_through_a_train_prune_train_loop() -> None:
    lm, inputs = _lm(attention_dropout_p=0.0, ffn_dropout_p=0.0), _inputs()
    lm.enable_statistics(types=CausalEncoderLayer)

    def train(network: Network) -> None:
        optimiser = torch.optim.SGD(network.parameters(), lr=0.1)
        network.train()
        for _ in range(2):
            optimiser.zero_grad()
            network(**inputs)["logits"].square().mean().backward()
            optimiser.step()

    def counts(statistics: dict[str, Any]) -> list[int]:
        return [round(share * statistics["tokens"]) for share in statistics["unit_activity"]]

    train(lm)
    counted = lm.nodes["text_encoder_0"].statistics()
    removed = [0, 5, 6]
    replace_node(lm, "text_encoder_0", prune_feed_forward(lm.nodes["text_encoder_0"], units=removed).node)
    kept = [unit for unit in range(SPEC.d_ff) if unit not in removed]
    assert lm.nodes["text_encoder_0"].statistics()["unit_activity"] == [counted["unit_activity"][u] for u in kept]

    # A copy that counts from zero counts what the further training adds
    later = deepcopy_network(lm)
    later.nodes["text_encoder_0"].reset_statistics()
    train(lm)
    train(later)
    total, added = lm.nodes["text_encoder_0"].statistics(), later.nodes["text_encoder_0"].statistics()
    assert total["tokens"] == counted["tokens"] + added["tokens"]
    expected = [
        (before + after) / total["tokens"]
        for before, after in zip([counts(counted)[u] for u in kept], counts(added), strict=True)
    ]
    assert total["unit_activity"] == expected


def test_growing_leaves_placed_experts_on_their_devices() -> None:
    # The meta device stands in for another one, as in test_expert_devices.py, and shows where tensors are
    cpu, meta = torch.device("cpu"), torch.device("meta")
    torch.manual_seed(0)
    lm = build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=4))
    layers = stack_layers(lm)
    for key in layers:
        lm.nodes[key].ffn_node.place_experts([meta, None, None, None])

    # Experts on the meta device hold no weights to measure a spread from
    widen_network(lm, d_ff=48, num_heads=8, init_std=0.02)
    deepen_network(lm, after=layers[:1])
    widen_residual(lm, split_std=0.02)

    assert lm.device == cpu
    assert len(stack_layers(lm)) == len(layers) + 1
    for key in stack_layers(lm):
        mixture = lm.nodes[key].ffn_node
        assert isinstance(mixture, SparseTopKMoELayerNode) and mixture.d_model == 2 * SPEC.d_model
        assert mixture.expert_devices == (meta, None, None, None)
        assert [expert.device for expert in mixture.expert_nodes] == [meta, cpu, cpu, cpu]


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_networks_grow_on_their_device_and_keep_their_function(device: str) -> None:
    lm = _lm(positional_encoding="rotary", norm="rms", gated_ffn=True, activation="silu", num_kv_heads=2).to(device)
    inputs = {key: value.to(device) for key, value in _inputs().items()}
    real = ~inputs["pad_mask"]
    expected = _logits(lm, inputs)[real]

    records = grow(
        lm,
        [
            functools.partial(widen_network, d_ff=48, num_heads=8),
            deepen_network,
            functools.partial(widen_residual, factor=2),
        ],
        inputs=inputs,
    )

    assert all(record.exact for record in records)
    torch.testing.assert_close(_logits(lm, inputs)[real], expected, rtol=1e-4, atol=1e-5)
    assert {tensor.device.type for tensor in [*lm.parameters(), *lm.buffers()]} == {device}
    merged = merge_networks([lm, deepcopy_network(lm)], top_k=1)
    torch.testing.assert_close(_logits(merged, inputs)[real], expected, rtol=1e-4, atol=1e-5)
    assert {tensor.device.type for tensor in [*merged.parameters(), *merged.buffers()]} == {device}
    merged.train()
    merged(**inputs)["logits"].sum().backward()
    assert all(parameter.grad is not None for parameter in merged.parameters())


def test_a_population_layer_records_the_width_of_its_widened_pool() -> None:
    torch.manual_seed(0)
    lm = build_population_lm(PopulationFactorySpec(base=SPEC))

    widen_network(lm, d_ff=2 * SPEC.d_ff)

    for key in stack_layers(lm):
        layer = lm.nodes[key]
        assert {expert.d_ff for expert in layer.ffn_node.expert_nodes} == {2 * SPEC.d_ff}
        assert layer.d_ff == 2 * SPEC.d_ff
