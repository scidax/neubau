from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from neubau import Network, generate, load_node, load_node_history, save_node
from neubau.factories import ModelFactorySpec, MoeFactorySpec, PopulationFactorySpec, build_moe_lm, build_population_lm
from neubau.builders.language_inputs import build_text_input_group
from neubau.builders.language_model import build_lm_network
from neubau.factories.common import build_lm_head
from neubau.node_types import (
    CausalEncoderLayer,
    FeedForwardBlock,
    FFNExpertNode,
    FullyConnectedNode,
    SoftmaxGatingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.node_types.moe import DISPATCH_NAMES
from neubau.persistence.nodes import compute_node_state_id
from neubau.utils import deepcopy_network, make_causal_mask, walk_child_nodes


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _layers(
    num_experts: int = 4,
    activations: list[str] | None = None,
    **layer_options: Any,
) -> dict[str, SparseTopKMoELayerNode]:
    """Return a layer for each dispatch, all over the same router and experts, counting statistics."""

    names = activations or ["gelu"] * num_experts
    experts = [
        FFNExpertNode(name=f"expert_{index}", d_model=16, d_ff=32, activation=names[index])  # type: ignore[arg-type]
        for index in range(num_experts)
    ]
    gate = SoftmaxGatingNode(name="gate", d_model=16, num_experts=num_experts)
    layers = {
        dispatch: SparseTopKMoELayerNode(
            name=f"moe_{dispatch}",
            d_model=16,
            num_experts=num_experts,
            gating_node=gate,
            expert_nodes=list(experts),
            dispatch=dispatch,
            **layer_options,
        )
        for dispatch in DISPATCH_NAMES
    }
    for layer in layers.values():
        layer.statistics_enabled = True
    return layers


def _expected(layer: SparseTopKMoELayerNode, x: torch.Tensor, pad_mask: torch.Tensor | None) -> dict[str, Any]:
    """Count the routing of one call from the router's choices and the capacity limit."""

    tokens = x.reshape(-1, x.shape[-1])
    if pad_mask is not None:
        tokens = tokens[~pad_mask.reshape(-1)]
    with torch.no_grad():
        weights = layer.gating_node(tokens)[0]
    choices = torch.topk(weights, k=layer.top_k, dim=-1).indices
    routed = torch.bincount(choices.reshape(-1), minlength=layer.num_experts)
    kept = routed
    if layer.capacity_factor > 0:
        capacity = int((layer.capacity_factor * tokens.shape[0] * layer.top_k) // layer.num_experts + 1)
        kept = routed.clamp(max=capacity)
    return {
        "tokens": tokens.shape[0],
        "expert_tokens": kept.tolist(),
        "dropped_tokens": (routed - kept).tolist(),
    }


def _inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    x = torch.randn(3, 10, 16)
    pad_mask = torch.zeros(3, 10, dtype=torch.bool)
    pad_mask[-1, 6:] = True
    return x, pad_mask


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
@pytest.mark.parametrize("padded", [False, True], ids=["unpadded", "padded"])
def test_the_dispatches_count_the_same_routing(top_k: int, capacity_factor: float, padded: bool) -> None:
    layers = _layers(top_k=top_k, capacity_factor=capacity_factor)
    x, pad_mask = _inputs()
    mask = pad_mask if padded else None
    expected = _expected(layers["grouped"], x, mask)
    for layer in layers.values():
        layer(x, mask)
        assert layer.statistics() == expected, layer.dispatch
    if capacity_factor == 0.5:
        assert sum(expected["dropped_tokens"]) > 0

    # Calls add up
    for layer in layers.values():
        layer(x, mask)
        statistics = layer.statistics()
        assert statistics["tokens"] == 2 * expected["tokens"]
        assert statistics["expert_tokens"] == [2 * count for count in expected["expert_tokens"]]


def test_grouped_classes_count_by_expert() -> None:
    # Under bfloat16 the experts form classes by activation, which reorders them for the grouped
    # dispatch; the statistics stay by expert
    layers = _layers(activations=["gelu", "relu", "gelu", "relu"], capacity_factor=0.5)
    x, pad_mask = _inputs()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for layer in layers.values():
            layer(x, pad_mask)
    assert layers["grouped"].statistics() == layers["loop"].statistics() == layers["fixed"].statistics()
    assert sum(layers["grouped"].statistics()["dropped_tokens"]) > 0


def test_statistics_are_off_by_default_and_count_in_training_mode_only() -> None:
    layer = _layers()["grouped"]
    layer.statistics_enabled = False
    x, pad_mask = _inputs()
    layer(x, pad_mask)
    assert layer.statistics() == {"tokens": 0, "expert_tokens": [0] * 4, "dropped_tokens": [0] * 4}

    layer.statistics_enabled = True
    layer(x, pad_mask)
    counted = layer.statistics()
    assert counted["tokens"] == 26
    assert layer.model is not None
    layer.model.eval()
    layer(x, pad_mask)
    assert layer.statistics() == counted


def test_reset_sets_the_statistics_to_zero() -> None:
    layer = _layers()["fixed"]
    x, pad_mask = _inputs()
    layer(x, pad_mask)
    layer.reset_statistics()
    assert layer.statistics() == {"tokens": 0, "expert_tokens": [0] * 4, "dropped_tokens": [0] * 4}
    layer(x, pad_mask)
    assert layer.statistics()["tokens"] == 26


def test_statistics_are_no_part_of_the_weights_or_the_state_id() -> None:
    layer = _layers()["grouped"]
    state_id = compute_node_state_id(layer)
    assert layer.model is not None
    state_dict_keys = set(layer.model.state_dict())
    layer(*_inputs())
    assert layer.statistics()["tokens"] > 0
    assert set(layer.model.state_dict()) == state_dict_keys
    assert compute_node_state_id(layer) == state_id


def test_a_checkpointed_layer_counts_once() -> None:
    torch.manual_seed(0)
    layer = SparseTopKCausalEncoderPopulationLayerNode(
        name="layer", d_model=16, num_heads=2, d_ff=32, num_experts=4, activation_checkpointing=True
    )
    layer.moe_node.statistics_enabled = True
    x, pad_mask = _inputs()
    output = layer(x.requires_grad_(), pad_mask, make_causal_mask(10))[0]
    counted = layer.moe_node.statistics()
    assert counted["tokens"] == 26
    # Backward recomputes the layer's forward pass, which counts nothing
    output.sum().backward()
    assert layer.moe_node.statistics() == counted


def test_the_sequence_routed_population_counts_the_tokens_of_its_sequences() -> None:
    torch.manual_seed(0)
    layer = SparseTopKEncoderPopulationLayerNode(name="layer", d_model=16, num_heads=2, d_ff=32, num_experts=3)
    layer.statistics_enabled = True
    x, pad_mask = _inputs()
    layer(x, pad_mask)
    with torch.no_grad():
        valid = (~pad_mask).to(x.dtype).unsqueeze(-1)
        scores = layer.gating_node((x * valid).sum(1) / valid.sum(1))[0]
    chosen = torch.topk(scores, k=2, dim=-1).indices
    lengths = (~pad_mask).sum(dim=1)
    expected = [int(lengths[(chosen == expert).any(dim=-1)].sum()) for expert in range(3)]
    assert layer.statistics() == {"tokens": 26, "expert_tokens": expected, "dropped_tokens": [0, 0, 0]}


def _lm_with_a_feed_forward_block() -> Network:
    # A causal layer, then a feed-forward block, which takes no key-value cache of its own
    torch.manual_seed(0)
    spec = ModelFactorySpec()
    inputs = build_text_input_group(vocab_size=spec.vocab_size, d_model=spec.d_model, max_seq_len=spec.max_seq_len)
    layer = CausalEncoderLayer(name="layer", d_model=spec.d_model, num_heads=spec.num_heads, d_ff=spec.d_ff)
    block = FeedForwardBlock(name="block", d_model=spec.d_model, d_ff=spec.d_ff)
    network = build_lm_network(
        input_nodes=inputs, body_nodes=[layer, block], output_head_nodes=build_lm_head(spec, inputs)
    )
    network.train()
    return network


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("family", ["moe", "population", "feed_forward_block"])
def test_generation_counts_nothing_with_or_without_a_key_value_cache(family: str, use_cache: bool) -> None:
    lm = _lm_with_a_feed_forward_block() if family == "feed_forward_block" else _mixture_lm(family, "grouped")
    lm.enable_statistics()
    generate(lm, torch.randint(0, 32, (2, 4)), max_new_tokens=3, use_cache=use_cache)
    # The layers, their mixtures and other nodes alike
    statistics = lm.statistics()
    assert any("attention_entropy" in entry for entry in statistics.values())
    assert all(entry["tokens"] == 0 for entry in statistics.values())
    # The same network counts in its own calls
    lm(**_lm_inputs(ModelFactorySpec()))
    assert all(entry["tokens"] > 0 for entry in lm.statistics().values())


def _modes(nodes: Iterable[Any]) -> list[bool]:
    return [visit.node.model.training for visit in walk_child_nodes(nodes) if visit.node.model is not None]


@pytest.mark.parametrize("family", ["moe", "population"])
def test_a_mixture_in_evaluation_mode_stays_in_it_when_saved_copied_or_given_a_state_id(
    family: str, tmp_path: Path
) -> None:
    lm = _mixture_lm(family, "grouped")
    lm.enable_statistics()
    lm.eval()
    assert not any(_modes(lm.nodes.values()))

    # Each of these rebuilds the mixtures' aggregate modules
    _ = lm.state_id
    lm.save(parts_dir=tmp_path)
    copy = deepcopy_network(lm)
    clones = [node.clone() for node in lm.nodes.values()]

    assert not any(_modes(clones))
    for network in (lm, copy):
        assert not any(_modes(network.nodes.values()))
        network(**_lm_inputs(ModelFactorySpec()))
        assert all(entry["tokens"] == 0 for entry in network.statistics().values())


def test_only_nodes_that_count_statistics_take_the_switch() -> None:
    node = FullyConnectedNode(name="linear", in_features=4, out_features=2)
    with pytest.raises(ValueError, match="counts no statistics"):
        node.statistics_enabled = True
    node.statistics_enabled = False
    assert node.statistics() == {}
    with pytest.raises(ValueError, match="statistics_enabled must be True or False"):
        _layers()["grouped"].statistics_enabled = 1  # type: ignore[assignment]


def test_a_saved_state_records_the_statistics_since_its_parent(tmp_path: Path) -> None:
    layer = _layers()["grouped"]
    x, pad_mask = _inputs()
    layer(x, pad_mask)
    first = layer.statistics()
    save_node(layer, parts_dir=tmp_path)
    assert load_node_history(layer.object_id, parts_dir=tmp_path).statistics == first
    # The node's own statistics run on after a save
    assert layer.statistics() == first

    # The next state records the counts since the first, whatever resets came between
    layer(x, pad_mask)
    layer.reset_statistics()
    layer(x, pad_mask)
    assert layer.history.statistics["tokens"] == 2 * first["tokens"]
    assert layer.gating_node.model is not None
    with torch.no_grad():
        layer.gating_node.model.weight.add_(0.01)
    save_node(layer, parts_dir=tmp_path)
    second = load_node_history(layer.object_id, parts_dir=tmp_path)
    assert second.statistics["tokens"] == 2 * first["tokens"]
    assert layer.history.statistics == {"tokens": 0, "expert_tokens": [0] * 4, "dropped_tokens": [0] * 4}

    # A loaded node starts without counts or the switch
    loaded = load_node(layer.object_id, parts_dir=tmp_path)
    assert not loaded.statistics_enabled
    assert loaded.statistics()["tokens"] == 0
    assert loaded.history.statistics == {}


def test_a_node_that_continues_a_history_counts_its_statistics_from_zero(tmp_path: Path) -> None:
    layer = _layers()["grouped"]
    x, pad_mask = _inputs()
    layer(x, pad_mask)
    first = layer.statistics()
    save_node(layer, parts_dir=tmp_path)
    loaded = load_node(layer.object_id, parts_dir=tmp_path)

    # A layer built anew has counted on its own before it takes the saved weights
    built = _layers()["grouped"]
    built(x, pad_mask)
    assert built.model is not None and loaded.model is not None
    built.model.load_state_dict(loaded.model.state_dict())
    built.continue_history(loaded)
    assert built.history.parent == loaded.history.parent
    assert built.history.statistics == {"tokens": 0, "expert_tokens": [0] * 4, "dropped_tokens": [0] * 4}

    # Its history records what it counts from here, and its own statistics run on
    built(x, pad_mask)
    assert built.history.statistics["tokens"] == first["tokens"]
    assert built.statistics()["tokens"] == 2 * first["tokens"]


def _lm_inputs(spec: ModelFactorySpec) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    pad_mask = torch.zeros(2, spec.max_seq_len, dtype=torch.bool)
    pad_mask[1, -3:] = True
    return {
        "input_ids": torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }


def _mixture_lm(family: str, dispatch: Any, activation_checkpointing: bool = False) -> Network:
    torch.manual_seed(0)
    base = ModelFactorySpec(num_encoder_layers=2, activation_checkpointing=activation_checkpointing)
    if family == "moe":
        network = build_moe_lm(MoeFactorySpec(base=base, dispatch=dispatch, capacity_factor=0.5))
    else:
        network = build_population_lm(PopulationFactorySpec(base=base, dispatch=dispatch, capacity_factor=0.5))
    network.train()
    return network


@pytest.mark.parametrize(("family", "activation_checkpointing"), [("moe", False), ("moe", True), ("population", False)])
def test_a_network_counts_in_one_compiled_graph_as_in_eager_mode(family: str, activation_checkpointing: bool) -> None:
    eager_lm = _mixture_lm(family, "grouped", activation_checkpointing)
    compiled_lm = _mixture_lm(family, "fixed", activation_checkpointing)
    # The mixtures' routing; the layers' statistics have tests of their own
    for network in (eager_lm, compiled_lm):
        network.enable_statistics(types=SparseTopKMoELayerNode)
    inputs = _lm_inputs(ModelFactorySpec())
    compiled = torch.compile(compiled_lm, backend="aot_eager", fullgraph=True)
    for _ in range(2):
        eager_lm(**inputs)["logits"].sum().backward()
        compiled(**inputs)["logits"].sum().backward()

    statistics = compiled_lm.statistics()
    assert statistics == eager_lm.statistics()
    assert statistics
    # Each call routes the 13 tokens of the batch, once for each layer that runs the mixture
    assert all(entry["tokens"] > 0 and entry["tokens"] % (2 * 13) == 0 for entry in statistics.values())
    assert any(sum(entry["dropped_tokens"]) for entry in statistics.values())

    # Resetting in place keeps the compiled graph
    compiled_lm.reset_statistics()
    with torch.compiler.set_stance("fail_on_recompile"):
        compiled(**inputs)
    assert {name: entry["tokens"] for name, entry in compiled_lm.statistics().items()} == {
        name: entry["tokens"] // 2 for name, entry in statistics.items()
    }

    compiled_lm.enable_statistics(False)
    compiled_lm.reset_statistics()
    compiled(**inputs)
    assert all(entry["tokens"] == 0 for entry in compiled_lm.statistics().values())
