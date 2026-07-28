from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from baukasten_core.factories import (
    FactoryState,
    ModelFactorySpec,
    build_default_image_classifier,
    build_default_lm,
    build_default_multi_token_lm,
    build_default_networks,
    build_default_rl_policy,
)
from baukasten_core.factories.specs import spec_fingerprint
from baukasten_core.persistence.networks import load_network, save_network
from baukasten_core.utils import make_causal_mask

from helpers import pad_mask


@dataclass(frozen=True)
class _FingerprintSpec:
    values: dict[str, int]


@dataclass(frozen=True)
class _OtherFingerprintSpec:
    values: dict[str, int]


def test_default_factories_build_tiny_networks() -> None:
    spec = ModelFactorySpec()
    lm = build_default_lm(spec)
    lm_out = lm(
        input_ids=torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        pad_mask=torch.zeros(2, spec.max_seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(spec.max_seq_len),
    )["logits"]
    assert lm_out.shape == (2, spec.max_seq_len, spec.vocab_size)

    image_cls = build_default_image_classifier(spec)
    patch_count = (spec.image_size[0] // spec.patch_size) * (spec.image_size[1] // spec.patch_size)
    image_out = image_cls(
        image=torch.randn(2, spec.in_channels, *spec.image_size),
        pad_mask=torch.zeros(2, patch_count, dtype=torch.bool),
    )["output"]
    assert image_out.shape == (2, spec.num_classes)

    policy = build_default_rl_policy(spec)
    assert policy(states=torch.randn(2, spec.rl_obs_dim))["log_probs"].shape == (2, spec.rl_num_actions)


def test_mtp_offset_count_matches_head_offsets() -> None:
    spec = ModelFactorySpec(mtp_head_offsets=(1, 2, 3))
    network = build_default_multi_token_lm(spec)
    out = network(
        input_ids=torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        pad_mask=pad_mask(2, spec.max_seq_len),
        causal_mask=make_causal_mask(spec.max_seq_len),
    )
    assert "multi_token_logits_2" in out
    assert "multi_token_logits_3" not in out


def test_default_factories_share_nodes_through_factory_state() -> None:
    state = FactoryState()
    spec = ModelFactorySpec()
    lm = build_default_lm(spec, state)
    second = build_default_lm(spec, state)
    assert lm.nodes["text_embed"] is second.nodes["text_embed"]


def test_factory_state_rejects_spec_mismatch() -> None:
    state = FactoryState()
    build_default_lm(ModelFactorySpec(d_model=8), state)
    with pytest.raises(ValueError, match="different spec"):
        build_default_lm(ModelFactorySpec(d_model=16), state)


def test_factory_state_allows_matching_spec() -> None:
    state = FactoryState()
    spec = ModelFactorySpec(d_model=8)
    first = build_default_lm(spec, state)
    second = build_default_lm(spec, state)
    assert first.nodes["text_embed"] is second.nodes["text_embed"]


def test_factory_state_cache_keys_use_deterministic_spec_fingerprint() -> None:
    spec = ModelFactorySpec()
    matching_spec = ModelFactorySpec()
    state = FactoryState()

    with pytest.raises(ValueError, match="bound"):
        state.cache_key("body")

    state.bind_spec(spec)
    fingerprint = spec_fingerprint(spec)
    assert fingerprint == spec_fingerprint(matching_spec)
    assert len(fingerprint) == 64
    assert state.cache_key("body", "causal", "text") == (
        f"body:{fingerprint}:causal:text"
    )
    assert fingerprint != spec_fingerprint(ModelFactorySpec(d_model=16))
    assert spec_fingerprint(_FingerprintSpec({"b": 2, "a": 1})) == (
        spec_fingerprint(_FingerprintSpec({"a": 1, "b": 2}))
    )
    assert spec_fingerprint(_FingerprintSpec({"a": 1})) != spec_fingerprint(
        _OtherFingerprintSpec({"a": 1})
    )


def test_build_default_networks_builds_and_forwards_full_collection() -> None:
    spec = ModelFactorySpec()
    networks = build_default_networks(spec)
    assert set(networks) == {
        "lm",
        "image_cls",
        "image_recon",
        "rl_policy",
        "image_text_contrastive",
        "multi_token_lm",
    }

    batch = 2
    seq_len = spec.max_seq_len
    text_seq_len = seq_len - 1
    patch_count = (spec.image_size[0] // spec.patch_size) * (spec.image_size[1] // spec.patch_size)

    assert networks["lm"](
        input_ids=torch.randint(0, spec.vocab_size, (batch, seq_len)),
        pad_mask=torch.zeros(batch, seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(seq_len),
    )["logits"].shape == (batch, seq_len, spec.vocab_size)

    assert networks["image_cls"](
        image=torch.randn(batch, spec.in_channels, *spec.image_size),
        pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )["output"].shape == (batch, spec.num_classes)

    recon = networks["image_recon"](
        image=torch.randn(batch, spec.in_channels, *spec.image_size),
        pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )
    assert recon["reconstruction"].shape == (batch, spec.in_channels, *spec.image_size)
    assert recon["image_embedding"].shape == (batch, spec.d_model)

    assert networks["rl_policy"](
        states=torch.randn(batch, spec.rl_obs_dim),
    )["log_probs"].shape == (batch, spec.rl_num_actions)

    itc = networks["image_text_contrastive"](
        input_ids=torch.randint(0, spec.vocab_size, (batch, text_seq_len)),
        text_pad_mask=torch.zeros(batch, text_seq_len, dtype=torch.bool),
        text_causal_mask=make_causal_mask(text_seq_len),
        image=torch.randn(batch, spec.in_channels, *spec.image_size),
        image_pad_mask=torch.zeros(batch, patch_count, dtype=torch.bool),
    )
    assert itc["image_embedding"].shape == (batch, spec.d_model)
    assert itc["text_embedding"].shape == (batch, spec.d_model)

    mtp = networks["multi_token_lm"](
        input_ids=torch.randint(0, spec.vocab_size, (batch, seq_len)),
        pad_mask=torch.zeros(batch, seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(seq_len),
    )
    assert mtp["multi_token_logits_0"].shape == (batch, seq_len, spec.vocab_size)


def test_build_default_networks_shares_text_body() -> None:
    state = FactoryState()
    spec = ModelFactorySpec()
    networks = build_default_networks(spec, state)
    lm = networks["lm"]
    mtp = networks["multi_token_lm"]
    itc = networks["image_text_contrastive"]
    assert lm.nodes["text_embed"] is mtp.nodes["text_embed"]
    shared_body = state.shared_nodes[state.cache_key("causal_body")]
    for node in shared_body:
        assert lm.nodes[node.name] is mtp.nodes[node.name]
        assert lm.nodes[node.name] is itc.nodes[node.name]


def test_default_network_persistence_round_trip(tmp_path) -> None:
    spec = ModelFactorySpec()
    networks = build_default_networks(spec)
    patch_count = (spec.image_size[0] // spec.patch_size) * (spec.image_size[1] // spec.patch_size)
    network = networks["image_recon"]
    network.eval()
    inputs = {
        "image": torch.randn(2, spec.in_channels, *spec.image_size),
        "pad_mask": torch.zeros(2, patch_count, dtype=torch.bool),
    }
    expected = network(**inputs)["reconstruction"]
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    loaded.eval()
    assert torch.allclose(loaded(**inputs)["reconstruction"], expected)
