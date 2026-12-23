from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from neubau import (
    CausalEncoderLayer,
    FeedForwardBlock,
    FFNExpertNode,
    GatedFeedForward,
    Network,
    SoftmaxGatingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
    deepen_network,
    dense_to_moe,
    dense_to_shared_moe,
    insert_node,
    learned_to_rotary,
    load_network,
    load_node,
    merge_networks,
    output_drift,
    post_norm_to_pre_norm,
    prune_feed_forward,
    replace_ffn_node,
    replace_node,
    save_network,
    save_node,
    shard_network,
    split_expert,
    widen_feed_forward,
    widen_network,
    widen_residual,
    zero_output_layer,
)
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_default_lm, build_moe_lm
from neubau.factories.population import build_population_lm
from neubau.factories.specs import PopulationFactorySpec
from neubau.utils import deepcopy_network, make_causal_mask, walk_child_nodes

SEQ = 8
# Outputs of exact transformations agree up to float32 rounding
EXACT = 1e-5


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.manual_seed(0)
    torch.compiler.reset()
    yield
    torch.compiler.reset()


# The layer options of Llama and Qwen3: rotary positions, grouped-query attention, QK-norm, RMS norms, SwiGLU
OPEN_SPEC: dict[str, Any] = {
    "positional_encoding": "rotary",
    "num_kv_heads": 1,
    "qk_norm": True,
    "attention_bias": False,
    "norm": "rms",
    "gated_ffn": True,
    "ffn_bias": False,
    "activation": "silu",
}


def _lm(*, norm_first: bool, layers: int = 2, **options: Any) -> Network:
    network = build_default_lm(
        ModelFactorySpec(
            num_encoder_layers=layers, norm_first=norm_first, max_seq_len=SEQ, ffn_dropout_p=0.0, **options
        )
    )
    # Train the norms a little away from their initial values
    with torch.no_grad():
        for module in network.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                cast(torch.Tensor, module.weight).copy_(1 + 0.3 * torch.randn_like(module.weight))
                if getattr(module, "bias", None) is not None:
                    module.bias.copy_(0.2 * torch.randn_like(module.bias))
    return network.eval()


def _inputs(batch: int = 3) -> dict[str, torch.Tensor]:
    pad_mask = torch.zeros(batch, SEQ, dtype=torch.bool)
    pad_mask[-1, -3:] = True
    return {
        "input_ids": torch.randint(0, 32, (batch, SEQ)),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SEQ),
    }


def _logits(network: Network | Any, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        return cast(torch.Tensor, network(**inputs)["logits"])


def _valid(logits: torch.Tensor, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return logits[~inputs["pad_mask"]]


def _repair(
    original: Network, transformed: Network, inputs: dict[str, torch.Tensor], steps: int = 30
) -> tuple[float, float]:
    # Train the transformed network towards the original's logits; return the gap before and after
    original.eval()
    target = _valid(_logits(original, inputs), inputs)
    transformed.eval()
    optimizer = torch.optim.Adam(transformed.parameters(), lr=1e-3)
    gaps = []
    for _ in range(steps + 1):
        optimizer.zero_grad()
        gap = (_valid(transformed(**inputs)["logits"], inputs) - target).square().mean()
        gaps.append(float(gap.detach()))
        gap.backward()
        optimizer.step()
    return gaps[0], gaps[-1]


def _round_trip(network: Network, tmp_path: Path) -> Network:
    save_network(network, parts_dir=tmp_path)
    return load_network(network.object_id, parts_dir=tmp_path).eval()


def _compiled_logits(network: Network, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    network.eval()
    return _logits(torch.compile(network, backend="eager", fullgraph=True), inputs)


# Deeper stacks


def test_a_zero_output_layer_deepens_a_pre_norm_stack_exactly(tmp_path: Path) -> None:
    network = _lm(norm_first=True)
    original = deepcopy_network(network)
    inputs = _inputs()

    result = zero_output_layer(cast(CausalEncoderLayer, network.nodes["text_encoder_0"]), name="text_encoder_0b")
    insert_node(network, "text_encoder_0b", result.node, after="text_encoder_0")

    assert result.exact
    assert not cast(torch.nn.Module, result.node.model).training
    order = network.execution_order
    assert order.index("text_encoder_0") < order.index("text_encoder_0b") < order.index("text_encoder_1")
    assert output_drift(original, network, **inputs) < EXACT
    torch.testing.assert_close(_round_trip(network, tmp_path)(**inputs)["logits"], _logits(network, inputs))
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(original, inputs), rtol=0, atol=EXACT)

    # The new layer learns: its output projections get gradients at once
    network.train()
    torch.nn.functional.cross_entropy(
        network(**inputs)["logits"].flatten(0, 1), torch.randint(0, 32, (3 * SEQ,))
    ).backward()
    layer = cast(CausalEncoderLayer, network.nodes["text_encoder_0b"])
    assert layer.self_attn.out_proj.weight.grad is not None
    assert float(layer.self_attn.out_proj.weight.grad.abs().sum()) > 0
    assert float(cast(torch.nn.Linear, layer.ffn[3]).weight.grad.abs().sum()) > 0  # type: ignore[union-attr]


def test_a_zero_output_layer_moves_the_outputs_of_a_post_norm_stack() -> None:
    network = _lm(norm_first=False)
    original = deepcopy_network(network)
    inputs = _inputs()

    result = zero_output_layer(cast(CausalEncoderLayer, network.nodes["text_encoder_0"]), name="text_encoder_0b")
    insert_node(network, "text_encoder_0b", result.node, after="text_encoder_0")

    assert not result.exact
    drift = output_drift(original, network, **inputs)
    print(f"post-norm deepening: drift {drift:.4g}")
    assert 0 < drift < math.inf
    before, after = _repair(original, network, inputs)
    assert after < before


def test_insert_node_rejects_invalid_requests_and_leaves_the_network_unchanged() -> None:
    network = _lm(norm_first=True)
    layer = zero_output_layer(cast(CausalEncoderLayer, network.nodes["text_encoder_0"]), name="new").node
    connections = {source: list(outgoing) for source, outgoing in network.connections.items()}

    with pytest.raises(ValueError, match="already has node 'text_encoder_1'"):
        insert_node(network, "text_encoder_1", layer, after="text_encoder_0")
    with pytest.raises(ValueError, match="has no node 'missing'"):
        insert_node(network, "new", layer, after="missing")
    with pytest.raises(ValueError, match="has no output port 3"):
        insert_node(network, "new", layer, after="text_encoder_0", output_index=3)
    narrow = FeedForwardBlock("narrow", d_model=4, d_ff=8)
    with pytest.raises(ValueError):
        insert_node(network, "narrow", narrow, after="text_encoder_0")

    assert "new" not in network.nodes and "narrow" not in network.nodes
    assert network.connections == connections
    assert network(**_inputs())["logits"].shape == (3, SEQ, 32)


# Wider and narrower layers


def test_a_widened_layer_replaces_the_original_exactly(tmp_path: Path) -> None:
    network = _lm(norm_first=False)
    original = deepcopy_network(network)
    inputs = _inputs()

    result = widen_feed_forward(network.nodes["text_encoder_1"], d_ff=40)
    replace_node(network, "text_encoder_1", result.node)

    assert network.nodes["text_encoder_1"] is result.node
    assert output_drift(original, network, **inputs) < EXACT
    loaded = _round_trip(network, tmp_path)
    assert cast(CausalEncoderLayer, loaded.nodes["text_encoder_1"]).d_ff == 40
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(original, inputs), rtol=0, atol=EXACT)


def test_a_pruned_layer_moves_the_outputs_and_repairs() -> None:
    network = _lm(norm_first=True)
    original = deepcopy_network(network)
    inputs = _inputs()

    result = prune_feed_forward(network.nodes["text_encoder_0"], d_ff=8)
    replace_node(network, "text_encoder_0", result.node)

    assert not result.exact
    drift = output_drift(original, network, **inputs)
    print(f"pruning 16 to 8 hidden units: drift {drift:.4g}")
    assert 0 < drift < math.inf
    before, after = _repair(original, network, inputs)
    assert after < before


def test_replace_node_carries_the_run_settings_set_for_the_node(tmp_path: Path) -> None:
    network = _lm(norm_first=True)
    network.set_run_settings(nodes="text_encoder_1", activation_checkpointing=True)

    replace_node(network, "text_encoder_1", widen_feed_forward(network.nodes["text_encoder_1"], d_ff=24).node)

    layer = cast(CausalEncoderLayer, network.nodes["text_encoder_1"])
    assert layer.activation_checkpointing
    assert not cast(CausalEncoderLayer, network.nodes["text_encoder_0"]).activation_checkpointing
    loaded = _round_trip(network, tmp_path)
    assert cast(CausalEncoderLayer, loaded.nodes["text_encoder_1"]).activation_checkpointing


def test_replace_node_rejects_a_node_that_does_not_fit_and_leaves_the_network_unchanged() -> None:
    network = _lm(norm_first=True)
    original = deepcopy_network(network)
    inputs = _inputs()
    previous = network.nodes["text_encoder_1"]

    with pytest.raises(ValueError, match="has no node 'missing'"):
        replace_node(network, "missing", previous)
    with pytest.raises(ValueError):
        replace_node(network, "text_encoder_1", network.nodes["text_encoder_0"])
    narrow = CausalEncoderLayer("text_encoder_1", d_model=4, num_heads=2, d_ff=8)
    with pytest.raises(ValueError):
        replace_node(network, "text_encoder_1", narrow)

    assert network.nodes["text_encoder_1"] is previous
    assert output_drift(original, network, **inputs) == 0


@pytest.mark.skipif(
    not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
    reason="needs torch.distributed with gloo",
)
def test_a_sharded_network_refuses_to_change_its_nodes(tmp_path: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    network = _lm(norm_first=True)
    pruned = prune_feed_forward(network.nodes["text_encoder_0"], d_ff=8).node
    layer = zero_output_layer(cast(CausalEncoderLayer, network.nodes["text_encoder_0"]), name="new").node
    # One process, as the sharding tests set it up
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        shard_network(network, init_device_mesh("cpu", (1,)))
        nodes, connections = dict(network.nodes), dict(network.connections)

        # The sharded units would keep running the old nodes
        with pytest.raises(ValueError, match="Network 'lm' is sharded, and the nodes of a sharded network must not"):
            replace_node(network, "text_encoder_0", pruned)
        with pytest.raises(ValueError, match="is sharded"):
            insert_node(network, "new", layer, after="text_encoder_0")
        # Its units would no longer gather the locked nodes' weights
        with pytest.raises(ValueError, match="Network 'lm' is sharded, and the nodes of a sharded network must not"):
            network.lock("block", ["text_encoder_0", "text_encoder_1"])
        # The growth steps refuse it before they copy any sharded weight
        for grow_step in (
            lambda: widen_network(network, d_ff=48),
            lambda: widen_residual(network),
            lambda: deepen_network(network),
            lambda: merge_networks([network, network]),
        ):
            with pytest.raises(ValueError, match="Network 'lm' is sharded"):
                grow_step()

        assert network.nodes == nodes and network.connections == connections
    finally:
        torch.distributed.destroy_process_group()


# Mixtures of experts


def test_a_dense_layer_becomes_a_mixture_exactly(tmp_path: Path) -> None:
    network = _lm(norm_first=True)
    original = deepcopy_network(network)
    inputs = _inputs()

    result = dense_to_moe(network.nodes["text_encoder_1"], num_experts=4, top_k=2)
    replace_node(network, "text_encoder_1", result.node)

    assert result.exact
    torch.testing.assert_close(
        _valid(_logits(network, inputs), inputs), _valid(_logits(original, inputs), inputs), rtol=0, atol=EXACT
    )
    loaded = _round_trip(network, tmp_path)
    assert isinstance(cast(CausalEncoderLayer, loaded.nodes["text_encoder_1"]).ffn_node, SparseTopKMoELayerNode)
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    network.set_run_settings(dispatch="fixed")
    compiled = _compiled_logits(network, inputs)
    torch.testing.assert_close(_valid(compiled, inputs), _valid(_logits(original, inputs), inputs), rtol=0, atol=EXACT)


def test_an_expert_of_a_mixture_layer_splits_and_takes_the_network_run_settings(tmp_path: Path) -> None:
    network = build_moe_lm(
        MoeFactorySpec(base=ModelFactorySpec(norm_first=True, max_seq_len=SEQ, ffn_dropout_p=0.0), capacity_factor=0.0)
    ).eval()
    original = deepcopy_network(network)
    inputs = _inputs()
    key = "text_input_processing_encoder_encoder_0"
    layer = cast(CausalEncoderLayer, network.nodes[key])
    mixture = cast(SparseTopKMoELayerNode, layer.ffn_node)
    network.set_run_settings(dispatch="fixed")

    result = split_expert(layer, expert=0)
    replace_node(network, key, result.node)

    split = cast(SparseTopKMoELayerNode, cast(CausalEncoderLayer, network.nodes[key]).ffn_node)
    assert not result.exact
    assert split.num_experts == mixture.num_experts + 1 and split.dispatch == "fixed"
    drift = output_drift(original, network, **inputs)
    print(f"splitting an expert of a top-{mixture.top_k} mixture: drift {drift:.4g}")
    assert 0 < drift < math.inf
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))


# Post-norm to pre-norm


def test_a_post_norm_stack_becomes_pre_norm_and_repairs(tmp_path: Path) -> None:
    network = _lm(norm_first=False, layers=3)
    original = deepcopy_network(network)
    inputs = _inputs()
    keys = [f"text_encoder_{index}" for index in range(3)]

    results = post_norm_to_pre_norm([cast(CausalEncoderLayer, network.nodes[key]) for key in keys])
    for key, result in zip(keys, results, strict=True):
        replace_node(network, key, result.node)

    assert all(cast(CausalEncoderLayer, network.nodes[key]).norm_first for key in keys)
    drift = output_drift(original, network, **inputs)
    print(f"post-norm to pre-norm: drift {drift:.4g}")
    assert 0 < drift < math.inf
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    assert cast(CausalEncoderLayer, loaded.nodes["text_encoder_0"]).norm_first
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    before, after = _repair(original, network, inputs)
    assert after < before


# Single nodes


@pytest.mark.parametrize("operation", ["widen", "moe", "split", "pre_norm"])
def test_transformed_nodes_save_and_load(operation: str, tmp_path: Path) -> None:
    layer = CausalEncoderLayer("layer", d_model=8, num_heads=2, d_ff=16)
    if operation == "widen":
        node: Any = widen_feed_forward(layer, d_ff=24).node
    elif operation == "moe":
        node = dense_to_moe(layer, num_experts=3).node
    elif operation == "split":
        node = split_expert(dense_to_moe(layer, num_experts=3).node, expert=1, noise_std=0.01).node
    else:
        node = post_norm_to_pre_norm([layer])[0].node
    arguments = (torch.randn(2, 5, 8), torch.zeros(2, 5, dtype=torch.bool), make_causal_mask(5))

    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert type(loaded) is type(node) and loaded.to_persisted_config() == node.to_persisted_config()
    assert output_drift(node, loaded, *arguments) == 0


def test_output_drift_rejects_networks_with_outputs_of_other_shapes() -> None:
    first = build_default_lm(ModelFactorySpec(max_seq_len=SEQ))
    second = build_default_lm(ModelFactorySpec(max_seq_len=SEQ, vocab_size=40))
    with pytest.raises(ValueError, match="has shape"):
        output_drift(first, second, **_inputs())


# Layers with the options of open models


def test_a_llama_style_stack_deepens_and_widens_exactly(tmp_path: Path) -> None:
    network = _lm(norm_first=True, **OPEN_SPEC)
    original = deepcopy_network(network)
    inputs = _inputs()

    deeper = zero_output_layer(cast(CausalEncoderLayer, network.nodes["text_encoder_1"]), name="text_encoder_2")
    insert_node(network, "text_encoder_2", deeper.node, after="text_encoder_1")
    wider = widen_feed_forward(network.nodes["text_encoder_0"], d_ff=24)
    replace_node(network, "text_encoder_0", wider.node)

    assert deeper.exact and wider.exact
    layer = cast(CausalEncoderLayer, network.nodes["text_encoder_2"])
    assert layer.rotary and layer.norm == "rms" and layer.gated_ffn and layer.num_kv_heads == 1
    assert output_drift(original, network, **inputs) < EXACT
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(original, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    assert cast(CausalEncoderLayer, loaded.nodes["text_encoder_0"]).d_ff == 24
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    network.train()
    torch.nn.functional.cross_entropy(
        network(**inputs)["logits"].flatten(0, 1), torch.randint(0, 32, (3 * SEQ,))
    ).backward()
    new_weights = [layer.self_attn.out_proj.weight, cast(GatedFeedForward, layer.ffn).down_proj.weight]
    assert all(weight.grad is not None and float(weight.grad.abs().sum()) > 0 for weight in new_weights)


def test_a_post_norm_stack_with_rms_norms_becomes_pre_norm(tmp_path: Path) -> None:
    network = _lm(norm_first=False, layers=2, **OPEN_SPEC)
    original = deepcopy_network(network)
    inputs = _inputs()
    keys = ["text_encoder_0", "text_encoder_1"]

    results = post_norm_to_pre_norm([cast(CausalEncoderLayer, network.nodes[key]) for key in keys])
    for key, result in zip(keys, results, strict=True):
        replace_node(network, key, result.node)

    drift = output_drift(original, network, **inputs)
    print(f"post-norm to pre-norm with RMS norms: drift {drift:.4g}")
    assert 0 < drift < math.inf
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    torch.testing.assert_close(_logits(_round_trip(network, tmp_path), inputs), _logits(network, inputs))
    before, after = _repair(original, network, inputs)
    assert after < before


# Learned to rotary positions


@pytest.mark.parametrize("norm_first", [False, True])
def test_learned_positions_become_rotary_and_repair(norm_first: bool, tmp_path: Path) -> None:
    network = _lm(norm_first=norm_first, positional_encoding="learned")
    original = deepcopy_network(network)
    inputs = _inputs()
    keys = ["text_encoder_0", "text_encoder_1"]

    position_result, results = learned_to_rotary(
        cast(Any, network.nodes["text_pos"]), [cast(CausalEncoderLayer, network.nodes[key]) for key in keys]
    )
    replace_node(network, "text_pos", position_result.node)
    for key, result in zip(keys, results, strict=True):
        replace_node(network, key, result.node)

    # The network is the one the factory builds with rotary positions
    rotary = build_default_lm(
        ModelFactorySpec(
            num_encoder_layers=2,
            norm_first=norm_first,
            max_seq_len=SEQ,
            ffn_dropout_p=0.0,
            positional_encoding="rotary",
        )
    )
    for key in ["text_pos", *keys]:
        assert network.nodes[key].to_persisted_config() == rotary.nodes[key].to_persisted_config()
    drift = output_drift(original, network, **inputs)
    print(f"learned to rotary positions (norm_first={norm_first}): drift {drift:.4g}")
    assert 0 < drift < math.inf
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    assert cast(CausalEncoderLayer, loaded.nodes["text_encoder_1"]).rotary
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    before, after = _repair(original, network, inputs)
    assert after < before


# Shared expert pools


def _population_lm() -> Network:
    spec = PopulationFactorySpec(
        base=ModelFactorySpec(norm_first=True, max_seq_len=SEQ, num_encoder_layers=2, ffn_dropout_p=0.0),
        num_experts=4,
        capacity_factor=0.0,
    )
    return build_population_lm(spec).eval()


def _ffn_nodes(network: Network) -> list[Any]:
    return [node.ffn_node for node in network.nodes.values() if isinstance(node, CausalEncoderLayer)]


def test_a_dense_stack_becomes_one_shared_pool_and_repairs(tmp_path: Path) -> None:
    network = _lm(norm_first=True, layers=3)
    original = deepcopy_network(network)
    inputs = _inputs()
    keys = [f"text_encoder_{index}" for index in range(3)]

    results = dense_to_shared_moe([cast(CausalEncoderLayer, network.nodes[key]) for key in keys], experts_per_layer=2)
    for key, result in zip(keys, results, strict=True):
        replace_node(network, key, result.node)

    pool = cast(SparseTopKMoELayerNode, cast(CausalEncoderLayer, network.nodes["text_encoder_0"]).ffn_node)
    assert all(ffn_node is pool for ffn_node in _ffn_nodes(network)) and pool.num_experts == 6
    # The pool's parameters count once, and the dense layers' feed-forward parameters are gone
    pool_parameters = sum(parameter.numel() for parameter in pool.model.parameters())
    dense_parameters = sum(
        parameter.numel()
        for key in keys
        for parameter in cast(CausalEncoderLayer, original.nodes[key]).ffn.parameters()
    )
    assert sum(parameter.numel() for parameter in network.parameters()) == (
        sum(parameter.numel() for parameter in original.parameters()) - dense_parameters + pool_parameters
    )
    drift = output_drift(original, network, **inputs)
    print(f"three dense layers to one shared pool: drift {drift:.4g}")
    assert 0 < drift < math.inf
    network.set_run_settings(dispatch="fixed")
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    loaded_pools = _ffn_nodes(loaded)
    assert all(ffn_node is loaded_pools[0] for ffn_node in loaded_pools)
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))
    before, after = _repair(original, network, inputs)
    assert after < before


def test_a_transformed_pool_stays_shared_by_every_layer(tmp_path: Path) -> None:
    network = _population_lm()
    original = deepcopy_network(network)
    inputs = _inputs()
    pool = cast(SparseTopKMoELayerNode, _ffn_nodes(network)[0])
    keys = [key for key, node in network.nodes.items() if isinstance(node, CausalEncoderLayer)]
    network.set_run_settings(dispatch="fixed")

    # Widening every expert of the pool keeps the function
    widened = widen_feed_forward(pool, d_ff=pool.expert_nodes[0].d_ff + 8)
    assert replace_ffn_node(network, pool, widened.node) == keys
    assert widened.exact and all(ffn_node is widened.node for ffn_node in _ffn_nodes(network))
    torch.testing.assert_close(
        _valid(_logits(network, inputs), inputs), _valid(_logits(original, inputs), inputs), rtol=0, atol=EXACT
    )

    # Splitting an expert gives every layer the larger pool
    split = split_expert(widened.node, expert=0)
    replace_ffn_node(network, widened.node, split.node)
    layers = [cast(SparseTopKCausalEncoderPopulationLayerNode, network.nodes[key]) for key in keys]
    assert all(layer.ffn_node is split.node and layer.num_experts == pool.num_experts + 1 for layer in layers)
    assert cast(SparseTopKMoELayerNode, split.node).dispatch == "fixed"
    assert not any(visit.node is pool for visit in walk_child_nodes(network.nodes.values()))
    assert 0 < output_drift(original, network, **inputs) < math.inf
    torch.testing.assert_close(_compiled_logits(network, inputs), _logits(network, inputs), rtol=0, atol=EXACT)
    loaded = _round_trip(network, tmp_path)
    loaded_pools = _ffn_nodes(loaded)
    assert all(ffn_node is loaded_pools[0] for ffn_node in loaded_pools)
    torch.testing.assert_close(_logits(loaded, inputs), _logits(network, inputs))


def test_replace_ffn_node_rejects_nodes_that_do_not_fit_and_leaves_the_network_unchanged() -> None:
    network = _population_lm()
    pool = cast(SparseTopKMoELayerNode, _ffn_nodes(network)[0])
    nodes = dict(network.nodes)
    width = pool.d_model // 2
    narrow = SparseTopKMoELayerNode(
        name="narrow",
        d_model=width,
        num_experts=2,
        gating_node=SoftmaxGatingNode(name="narrow_gate", d_model=width, num_experts=2),
        expert_nodes=[FFNExpertNode(name=f"narrow_{index}", d_model=width, d_ff=16) for index in range(2)],
    )

    with pytest.raises(ValueError, match="No layer of network 'lm' has the ffn_node 'narrow'"):
        replace_ffn_node(network, narrow, pool)
    with pytest.raises(ValueError, match=f"has d_model {pool.d_model}, but its new ffn_node 'narrow' has {width}"):
        replace_ffn_node(network, pool, narrow)
    dense = FeedForwardBlock("dense", d_model=pool.d_model, d_ff=16)
    with pytest.raises(ValueError, match="needs a SparseTopKMoELayerNode as its ffn_node, got FeedForwardBlock"):
        replace_ffn_node(network, pool, dense)
    with pytest.raises(ValueError, match="old and new must be nodes"):
        replace_ffn_node(network, pool, "pool")  # type: ignore[arg-type]
    assert network.nodes == nodes and all(ffn_node is pool for ffn_node in _ffn_nodes(network))
