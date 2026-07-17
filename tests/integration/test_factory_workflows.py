from __future__ import annotations

import torch

from baukasten_core.factories import (
    FactoryState,
    ModelFactorySpec,
    build_default_image_classifier,
    build_default_lm,
    build_default_rl_policy,
)
from baukasten_core.utils import make_causal_mask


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


def test_default_factories_share_nodes_through_factory_state() -> None:
    state = FactoryState()
    spec = ModelFactorySpec()
    lm = build_default_lm(spec, state)
    second = build_default_lm(spec, state)
    assert lm.nodes["text_embed"] is second.nodes["text_embed"]
