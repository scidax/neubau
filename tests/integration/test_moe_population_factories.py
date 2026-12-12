from __future__ import annotations

import torch

from neubau import Network
from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.factories import (
    FactoryState,
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_moe_networks,
    build_population_networks,
)
from neubau.node_types import (
    FFNExpertNode,
    EncoderLayer,
    InputNode,
    OutputNode,
    SoftmaxGatingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.persistence.networks import load_network, save_network
from neubau.utils import make_causal_mask


def _round_trip_cases(spec_base, networks: dict) -> list[tuple[str, dict, str]]:
    """Return (network_name, inputs, output_key) triples for persistence tests."""

    batch = 2
    seq_len = spec_base.max_seq_len
    patch_count = (spec_base.image_size[0] // spec_base.patch_size) * (spec_base.image_size[1] // spec_base.patch_size)
    lm_inputs = {
        "input_ids": torch.randint(0, spec_base.vocab_size, (batch, seq_len)),
        "pad_mask": torch.zeros(batch, seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(seq_len),
    }
    image_inputs = {
        "image": torch.randn(batch, spec_base.in_channels, *spec_base.image_size),
        "pad_mask": torch.zeros(batch, patch_count, dtype=torch.bool),
    }
    return [
        ("lm", lm_inputs, "logits"),
        ("image_cls", image_inputs, "output"),
        ("image_recon", image_inputs, "reconstruction"),
    ]


def _forward_all(networks: dict, spec_base) -> None:
    """Run a forward pass through every network in a collection."""

    batch = 2
    seq_len = spec_base.max_seq_len
    text_seq_len = seq_len - 1
    patch_count = (spec_base.image_size[0] // spec_base.patch_size) * (spec_base.image_size[1] // spec_base.patch_size)

    lm_out = networks["lm"](
        input_ids=torch.randint(0, spec_base.vocab_size, (batch, seq_len)),
        pad_mask=torch.zeros(batch, seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(seq_len),
    )["logits"]
    assert lm_out.shape == (batch, seq_len, spec_base.vocab_size)

    cls_out = networks["image_cls"](
        image=torch.randn(batch, spec_base.in_channels, *spec_base.image_size),
        pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )["output"]
    assert cls_out.shape == (batch, spec_base.num_classes)

    recon = networks["image_recon"](
        image=torch.randn(batch, spec_base.in_channels, *spec_base.image_size),
        pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )
    assert recon["reconstruction"].shape == (
        batch,
        spec_base.in_channels,
        *spec_base.image_size,
    )
    assert recon["image_embedding"].shape == (batch, spec_base.d_model)

    itc = networks["image_text_contrastive"](
        input_ids=torch.randint(0, spec_base.vocab_size, (batch, text_seq_len)),
        text_pad_mask=torch.zeros(batch, text_seq_len, dtype=torch.bool),
        text_causal_mask=make_causal_mask(text_seq_len),
        image=torch.randn(batch, spec_base.in_channels, *spec_base.image_size),
        image_pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )
    assert itc["image_embedding"].shape == (batch, spec_base.d_model)
    assert itc["text_embedding"].shape == (batch, spec_base.d_model)

    mtp = networks["multi_token_lm"](
        input_ids=torch.randint(0, spec_base.vocab_size, (batch, seq_len)),
        pad_mask=torch.zeros(batch, seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(seq_len),
    )
    assert mtp["multi_token_logits_0"].shape == (batch, seq_len, spec_base.vocab_size)
    assert mtp["multi_token_logits_1"].shape == (batch, seq_len, spec_base.vocab_size)


def test_moe_networks_build_and_forward() -> None:
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec)
    assert set(networks) == {
        "lm",
        "image_cls",
        "image_recon",
        "rl_policy",
        "image_text_contrastive",
        "multi_token_lm",
    }
    _forward_all(networks, spec.base)

    rl_out = networks["rl_policy"](
        states=torch.randn(2, spec.base.rl_obs_dim),
        rl_pad_mask=torch.zeros(2, 1, dtype=torch.bool),
    )["log_probs"]
    assert rl_out.shape == (2, spec.base.rl_num_actions)


def test_population_networks_build_and_forward() -> None:
    spec = PopulationFactorySpec()
    networks = build_population_networks(spec)
    assert set(networks) == {
        "lm",
        "image_cls",
        "image_recon",
        "rl_policy",
        "image_text_contrastive",
        "multi_token_lm",
    }
    _forward_all(networks, spec.base)

    rl_out = networks["rl_policy"](states=torch.randn(2, spec.base.rl_obs_dim))["log_probs"]
    assert rl_out.shape == (2, spec.base.rl_num_actions)


def test_moe_networks_share_body_and_own_experts() -> None:
    state = FactoryState()
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec, state)

    # LM and multi-token LM share text embedding and body nodes.
    lm = networks["lm"]
    mtp = networks["multi_token_lm"]
    assert lm.nodes["text_embed"] is mtp.nodes["text_embed"]
    shared_body = state.shared_nodes[state.cache_key("lm_body")]
    for node in shared_body:
        assert node.name in lm.nodes
        assert lm.nodes[node.name] is mtp.nodes[node.name]

    # MoE FFN layers are owned by encoder layers via ``ffn_node`` (not orphan
    # graph nodes); each owns a gate and expert pool as nested children.
    moe_ffns = [
        node.ffn_node for node in lm.nodes.values() if isinstance(node, EncoderLayer) and node.ffn_node is not None
    ]
    assert moe_ffns
    for moe_ffn in moe_ffns:
        assert isinstance(moe_ffn, SparseTopKMoELayerNode)
        children = moe_ffn.child_nodes()
        assert any(isinstance(child, SoftmaxGatingNode) for child in children)
        expert_children = [child for child in children if isinstance(child, FFNExpertNode)]
        assert len(expert_children) == spec.num_experts

    # The globally shared core MoE FFN pool is one instance reused across networks.
    shared_core = state.shared_nodes[state.cache_key("shared_core_moe_ffn")]
    assert shared_core
    lm_ffn_ids = {
        id(node.ffn_node) for node in lm.nodes.values() if isinstance(node, EncoderLayer) and node.ffn_node is not None
    }
    cls_ffn_ids = {
        id(node.ffn_node)
        for node in networks["image_cls"].nodes.values()
        if isinstance(node, EncoderLayer) and node.ffn_node is not None
    }
    assert {id(node) for node in shared_core} <= (lm_ffn_ids & cls_ffn_ids)


def test_sparse_top2_moe_dispatches_sparsely() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=4)
    moe.configure_from_schema([5, 8])

    call_counts: dict[int, int] = {}
    for index, expert in enumerate(moe.expert_nodes):
        assert expert.model is not None
        original = expert.model.forward

        def make_spy(idx: int, fn):
            def spy(x):
                call_counts[idx] = x.shape[0]
                return fn(x)

            return spy

        expert.model.forward = make_spy(index, original)

    x = torch.randn(5, 8)
    out = moe(x)[0]
    assert out.shape == (5, 8)
    # k=2 per token, 5 tokens -> 10 dispatch slots across 4 experts. No expert
    # can receive all 5 tokens under sparse routing (dense would give every
    # expert all 5).
    assert all(count < 5 for count in call_counts.values())
    assert sum(call_counts.values()) <= 10

    pad_mask = torch.tensor([[False, False, True, True]])
    values = torch.randn(1, 4, 8)
    changed = values.clone()
    changed[pad_mask] = float("nan")
    output = moe(values, pad_mask)[0]
    changed_output = moe(changed, pad_mask)[0]
    assert torch.equal(output[~pad_mask], changed_output[~pad_mask])
    assert torch.equal(output[pad_mask], torch.zeros_like(output[pad_mask]))

    all_padded = torch.randn(1, 3, 8, requires_grad=True)
    zero_output = moe(all_padded, torch.ones(1, 3, dtype=torch.bool))[0]
    assert torch.equal(zero_output, torch.zeros_like(zero_output))
    zero_output.sum().backward()
    assert torch.equal(all_padded.grad, torch.zeros_like(all_padded))


def test_sparse_top2_moe_jitter_only_in_training() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2, input_jitter_eps=0.5)
    network = Network(
        name="moe_network",
        nodes={
            "x": InputNode(name="x", schema=[3, 8]),
            "moe": moe,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "moe")
    network.link("moe", "out")
    network.eval()
    assert moe.model is not None
    assert not moe.model.training
    x = torch.randn(2, 3, 8)
    torch.manual_seed(0)
    out_a = network(x=x)["out"]
    torch.manual_seed(1)
    out_b = network(x=x)["out"]
    assert torch.allclose(out_a, out_b)


def test_sparse_top2_moe_capacity_drops_tokens() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=4, d_ff=8, num_experts=2, capacity_factor=0.5)
    moe.configure_from_schema([8, 4])
    # Force all tokens towards expert 0 via router bias.
    with torch.no_grad():
        assert isinstance(moe.gating_node.model, torch.nn.Linear)
        moe.gating_node.model.weight.zero_()
        moe.gating_node.model.bias.copy_(torch.tensor([10.0, 0.0]))

    # The loop dispatch calls each expert's module, so the spies see how many tokens each keeps.
    moe.dispatch = "loop"
    seen: list[int] = []
    for expert in moe.expert_nodes:
        assert expert.model is not None
        original = expert.model.forward

        def spy(x, *, forward=original):
            seen.append(int(x.shape[0]))
            return forward(x)

        expert.model.forward = spy

    x = torch.randn(1, 8, 4)
    pad_mask = torch.tensor([[False, False, False, True, True, True, True, True]])
    output = moe(x, pad_mask)[0]
    # Capacity uses three valid tokens: floor(0.5 * 3 * 2 / 2) + 1 = 2.
    assert seen == [2, 2]
    assert torch.equal(output[pad_mask], torch.zeros_like(output[pad_mask]))

    # The grouped dispatch keeps the same tokens.
    moe.dispatch = "grouped"
    torch.testing.assert_close(moe(x, pad_mask)[0], output)


def test_gating_node_router_dtype_affects_precision() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2, router_dtype="fp64")
    moe.configure_from_schema([3, 8])
    probs = moe.gating_node(torch.randn(3, 8))[0]
    # Probabilities cast back to input dtype but computed in fp64 internally.
    assert probs.dtype == torch.float32
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)


def test_population_networks_share_expert_pool() -> None:
    state = FactoryState()
    spec = PopulationFactorySpec()
    networks = build_population_networks(spec, state)

    lm = networks["lm"]
    mtp = networks["multi_token_lm"]
    assert lm.nodes["text_embed"] is mtp.nodes["text_embed"]

    # Population layers are graph nodes; their shared experts are nested children.
    population_layers = [
        node for node in lm.nodes.values() if node.type == "sparse_topk_causal_encoder_population_layer"
    ]
    assert population_layers
    shared_children = state.shared_nodes[state.cache_key("population_children", "causal", "text")]
    assert shared_children
    shared_child_ids = {id(node) for node in shared_children}
    graph_child_ids = {id(child) for layer in population_layers for child in layer.child_nodes()}
    assert shared_child_ids <= graph_child_ids
    # LM and multi-token LM reuse the same population layer instances.
    for layer in population_layers:
        assert lm.nodes[layer.name] is mtp.nodes[layer.name]


def test_moe_network_persistence_round_trip(tmp_path) -> None:
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec)
    for name, inputs, output_key in _round_trip_cases(spec.base, networks):
        network = networks[name]
        network.eval()
        expected = network(**inputs)[output_key]
        save_network(network, parts_dir=tmp_path)
        loaded = load_network(network.object_id, parts_dir=tmp_path)
        loaded.eval()
        assert torch.allclose(loaded(**inputs)[output_key], expected), name


def test_moe_shared_ffn_persisted_once_and_restored_shared(tmp_path) -> None:
    state = FactoryState()
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec, state)

    # The shared core MoE FFN pool has a single object id, saved once on disk.
    shared_core = state.shared_nodes[state.cache_key("shared_core_moe_ffn")]
    save_network(networks["lm"], parts_dir=tmp_path)
    save_network(networks["image_cls"], parts_dir=tmp_path)
    nodes_dir = tmp_path / ".nodes"
    for shared_node in shared_core:
        assert (nodes_dir / shared_node.object_id).exists()

    # Reloading both networks with a shared cache restores one shared instance.
    node_cache: dict = {}
    lm = load_network(networks["lm"].object_id, parts_dir=tmp_path, node_cache=node_cache)
    cls = load_network(networks["image_cls"].object_id, parts_dir=tmp_path, node_cache=node_cache)
    lm_ffn = {
        n.ffn_node.name: n.ffn_node for n in lm.nodes.values() if isinstance(n, EncoderLayer) and n.ffn_node is not None
    }
    cls_ffn = {
        n.ffn_node.name: n.ffn_node
        for n in cls.nodes.values()
        if isinstance(n, EncoderLayer) and n.ffn_node is not None
    }
    shared_names = {node.name for node in shared_core}
    assert shared_names
    for name in shared_names:
        assert lm_ffn[name] is cls_ffn[name]


def test_population_network_persistence_round_trip(tmp_path) -> None:
    spec = PopulationFactorySpec()
    networks = build_population_networks(spec)
    for name, inputs, output_key in _round_trip_cases(spec.base, networks):
        network = networks[name]
        network.eval()
        expected = network(**inputs)[output_key]
        save_network(network, parts_dir=tmp_path)
        loaded = load_network(network.object_id, parts_dir=tmp_path)
        loaded.eval()
        assert torch.allclose(loaded(**inputs)[output_key], expected), name


def _encoder_layers(networks: dict[str, Network]) -> list[EncoderLayer]:
    """Return every encoder layer in the networks, including population experts."""

    layers: list[EncoderLayer] = []
    for network in networks.values():
        for node in network.nodes.values():
            if isinstance(node, SparseTopKEncoderPopulationLayerNode):
                layers.extend(node.expert_nodes)
            elif isinstance(node, EncoderLayer):
                layers.append(node)
    return layers


def test_moe_and_population_factories_pass_norm_and_residual_dropout_options() -> None:
    base = ModelFactorySpec(norm_first=True)
    moe_networks = build_moe_networks(MoeFactorySpec(base=base, ffn_dropout_p=0.1, residual_dropout_p=0.05))
    population_networks = build_population_networks(
        PopulationFactorySpec(base=base, ffn_dropout_p=0.1, residual_dropout_p=0.05)
    )

    for networks in (moe_networks, population_networks):
        layers = _encoder_layers(networks)
        assert layers
        assert all(layer.norm_first for layer in layers)
        assert all(layer.dropout.p == 0.05 for layer in layers)
        _forward_all(networks, base)
    population_lm_layers = [
        node
        for node in population_networks["lm"].nodes.values()
        if isinstance(node, SparseTopKCausalEncoderPopulationLayerNode)
    ]
    assert population_lm_layers


def test_moe_and_population_factories_keep_post_norm_by_default() -> None:
    for networks in (build_moe_networks(MoeFactorySpec()), build_population_networks(PopulationFactorySpec())):
        layers = _encoder_layers(networks)
        assert layers
        assert not any(layer.norm_first for layer in layers)
        assert all(layer.residual_dropout_p is None for layer in layers)
