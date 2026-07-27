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
from baukasten_core.persistence.networks import load_network, save_network
from baukasten_core.utils import make_causal_mask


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


def test_moe_networks_share_body_and_register_experts() -> None:
    state = FactoryState()
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec, state)

    # LM and multi-token LM share text embedding and body nodes.
    lm = networks["lm"]
    mtp = networks["multi_token_lm"]
    assert lm.nodes["text_embed"] is mtp.nodes["text_embed"]
    shared_body = state.shared_nodes["lm_body"]
    for node in shared_body:
        assert node.name in lm.nodes
        assert lm.nodes[node.name] is mtp.nodes[node.name]

    # MoE FFN layer child nodes are registered in the graph; each owns a gate
    # and expert pool as nested children.
    moe_layers = [node for node in lm.nodes.values() if isinstance(node, SparseTop2MoELayerNode)]
    assert moe_layers
    for moe_layer in moe_layers:
        children = moe_layer.child_nodes()
        assert any(isinstance(child, SoftmaxGatingNode) for child in children)
        expert_children = [child for child in children if isinstance(child, FFNExpertNode)]
        assert len(expert_children) == spec.num_experts


def test_population_networks_share_expert_pool() -> None:
    state = FactoryState()
    spec = PopulationFactorySpec()
    networks = build_population_networks(spec, state)

    lm = networks["lm"]
    mtp = networks["multi_token_lm"]
    assert lm.nodes["text_embed"] is mtp.nodes["text_embed"]

    # Shared population experts (child nodes) are registered in the graph.
    child_nodes = state.shared_nodes["population_children:causal:text"]
    assert child_nodes
    for node in child_nodes:
        assert node.name in lm.nodes


def test_moe_network_forward_is_deterministic() -> None:
    # MoE FFN layers attach to encoder layers via ``ffn_node``; that association
    # is not yet restored by core persistence, so we assert forward determinism
    # instead of a save/load round trip here (population LM covers persistence).
    spec = MoeFactorySpec()
    networks = build_moe_networks(spec)
    network = networks["image_recon"]
    network.eval()
    batch = 2
    patch_count = (spec.base.image_size[0] // spec.base.patch_size) * (
        spec.base.image_size[1] // spec.base.patch_size
    )
    inputs = {
        "image": torch.randn(batch, spec.base.in_channels, *spec.base.image_size),
        "pad_mask": torch.zeros(batch, patch_count, dtype=torch.bool),
    }
    first = network(**inputs)["reconstruction"]
    second = network(**inputs)["reconstruction"]
    assert torch.allclose(first, second)


def test_population_network_persistence_round_trip(tmp_path) -> None:
    spec = PopulationFactorySpec()
    networks = build_population_networks(spec)
    network = networks["lm"]
    batch = 2
    seq_len = spec.base.max_seq_len
    inputs = {
        "input_ids": torch.randint(0, spec.base.vocab_size, (batch, seq_len)),
        "pad_mask": torch.zeros(batch, seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(seq_len),
    }
    expected = network(**inputs)["logits"]
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert torch.allclose(loaded(**inputs)["logits"], expected)
