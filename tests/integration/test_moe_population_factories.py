from __future__ import annotations

import torch

from baukasten_core.factories import (
    FactoryState,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_moe_networks,
    build_population_networks,
)
from baukasten_core.node_types import (
    FFNExpertNode,
    SoftmaxGatingNode,
    SparseTop2MoELayerNode,
)
from baukasten_core.factories.moe import build_moe_text_inputs
from baukasten_core.factories.population import build_population_text_inputs
from baukasten_core.persistence.networks import load_network, save_network
from baukasten_core.utils import make_causal_mask


def _round_trip_cases(spec_base, networks: dict) -> list[tuple[str, dict, str]]:
    """Return (network_name, inputs, output_key) triples for persistence tests."""

    batch = 2
    seq_len = spec_base.max_seq_len
    patch_count = (spec_base.image_size[0] // spec_base.patch_size) * (
        spec_base.image_size[1] // spec_base.patch_size
    )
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


def test_exported_text_input_helpers_bind_fresh_factory_state() -> None:
    moe_spec = MoeFactorySpec()
    moe_state = FactoryState()
    build_moe_text_inputs(moe_spec, moe_state)
    assert moe_state.bound_spec == moe_spec

    population_spec = PopulationFactorySpec()
    population_state = FactoryState()
    build_population_text_inputs(population_spec, population_state)
    assert population_state.bound_spec == population_spec


def _forward_all(networks: dict, spec_base) -> None:
    """Run a forward pass through every network in a collection."""

    batch = 2
    seq_len = spec_base.max_seq_len
    text_seq_len = seq_len - 1
    patch_count = (spec_base.image_size[0] // spec_base.patch_size) * (
        spec_base.image_size[1] // spec_base.patch_size
    )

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
        node.ffn_node
        for node in lm.nodes.values()
        if getattr(node, "ffn_node", None) is not None
    ]
    assert moe_ffns
    for moe_ffn in moe_ffns:
        assert isinstance(moe_ffn, SparseTop2MoELayerNode)
        children = moe_ffn.child_nodes()
        assert any(isinstance(child, SoftmaxGatingNode) for child in children)
        expert_children = [child for child in children if isinstance(child, FFNExpertNode)]
        assert len(expert_children) == spec.num_experts

    # The globally shared core MoE FFN pool is one instance reused across networks.
    shared_core = state.shared_nodes[state.cache_key("shared_core_moe_ffn")]
    assert shared_core
    lm_ffn_ids = {id(node.ffn_node) for node in lm.nodes.values() if getattr(node, "ffn_node", None)}
    cls_ffn_ids = {
        id(node.ffn_node)
        for node in networks["image_cls"].nodes.values()
        if getattr(node, "ffn_node", None)
    }
    assert {id(node) for node in shared_core} <= (lm_ffn_ids & cls_ffn_ids)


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
    shared_children = state.shared_nodes[
        state.cache_key("population_children", "causal", "text")
    ]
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
    lm_ffn = {n.ffn_node.name: n.ffn_node for n in lm.nodes.values() if getattr(n, "ffn_node", None)}
    cls_ffn = {n.ffn_node.name: n.ffn_node for n in cls.nodes.values() if getattr(n, "ffn_node", None)}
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
