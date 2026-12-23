from __future__ import annotations

import dataclasses

import pytest
import torch

from neubau import Network
from neubau.factories import (
    FactoryState,
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_image_classifier,
    build_default_lm,
    build_default_networks,
    build_default_rl_policy,
    build_moe_lm,
    build_moe_networks,
    build_population_lm,
    build_population_networks,
)
from neubau.node_types import (
    CausalEncoderLayer,
    EmbeddingNode,
    EncoderLayer,
    LayerNormNode,
    PositionalEncodingNode,
    TiedTokenProjectionNode,
)
from neubau.persistence.networks import load_network, save_network
from neubau.utils import make_causal_mask, walk_child_nodes

from helpers import assert_networks_behave_identically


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


def test_default_factories_build_pre_norm_bodies_that_end_in_layer_norm(tmp_path) -> None:
    spec = ModelFactorySpec(num_encoder_layers=2, norm_first=True)
    networks = build_default_networks(spec)
    encoder_layers = [
        node for network in networks.values() for node in network.nodes.values() if isinstance(node, EncoderLayer)
    ]
    assert {type(layer) for layer in encoder_layers} == {CausalEncoderLayer, EncoderLayer}
    assert all(layer.norm_first for layer in encoder_layers)

    # The final norm a pre-norm stack needs feeds the LM head.
    lm = networks["lm"]
    assert isinstance(lm.nodes["text_encoder_ln"], LayerNormNode)
    assert [connection.target for connection in lm.connections["text_encoder_1"]] == ["text_encoder_ln"]
    assert [connection.target for connection in lm.connections["text_encoder_ln"]] == ["lm_head"]

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)
    assert all(loaded.nodes[f"text_encoder_{index}"].norm_first for index in range(2))
    inputs = {
        "input_ids": torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        "pad_mask": torch.zeros(2, spec.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }
    assert_networks_behave_identically(lm, loaded, inputs, output_key="logits")


def _gpt2_like_spec() -> ModelFactorySpec:
    """A tiny spec with every GPT-2 option: pre-norm, tanh GELU, learned positions, no scale, GPT-2's dropout."""

    d_model = 16
    return ModelFactorySpec(
        vocab_size=97,
        d_model=d_model,
        num_heads=2,
        d_ff=4 * d_model,
        num_encoder_layers=2,
        max_seq_len=32,
        norm_first=True,
        activation="gelu_tanh",
        positional_encoding="learned",
        embedding_scale=False,
        embedding_dropout_p=0.1,
        ffn_dropout_p=0.0,
        residual_dropout_p=0.1,
    )


def _dropout_sites(network: Network) -> dict[str, set[float]]:
    """Return the dropout probabilities of a network's token inputs and encoder layers, by site."""

    nodes = [visit.node for visit in walk_child_nodes(network.nodes.values())]
    layers = [node for node in nodes if isinstance(node, EncoderLayer) and node.ffn_node is None]
    return {
        "embeddings": {
            node.dropout_p for node in nodes if isinstance(node, PositionalEncodingNode) and node.name == "text_pos"
        },
        "attention": {layer.self_attn.dropout for layer in layers},
        "residual": {layer.dropout.p for layer in layers},
        "feed_forward": {layer.ffn[2].p for layer in layers},
    }


def test_gpt2_configured_language_model_has_gpt2_dropout() -> None:
    lm = build_default_lm(_gpt2_like_spec())
    # GPT-2: embd_pdrop, attn_pdrop and resid_pdrop of 0.1, and no dropout inside the MLP
    assert _dropout_sites(lm) == {"embeddings": {0.1}, "attention": {0.1}, "residual": {0.1}, "feed_forward": {0.0}}
    # residual_dropout_p=None takes ffn_dropout_p, so GPT-2's residual dropout needs its own value
    without_residual = dataclasses.replace(_gpt2_like_spec(), residual_dropout_p=None)
    assert _dropout_sites(build_default_lm(without_residual))["residual"] == {0.0}

    lm.train()
    pad_mask = torch.zeros(2, 32, dtype=torch.bool)
    inputs = {"input_ids": torch.randint(0, 97, (2, 32)), "pad_mask": pad_mask, "causal_mask": make_causal_mask(32)}
    assert not torch.equal(lm(**inputs)["logits"], lm(**inputs)["logits"])
    lm.eval()
    assert torch.equal(lm(**inputs)["logits"], lm(**inputs)["logits"])


def test_model_factory_spec_dropout_reaches_every_default_network() -> None:
    spec = ModelFactorySpec(
        embedding_dropout_p=0.05, attention_dropout_p=0.2, ffn_dropout_p=0.3, residual_dropout_p=0.4
    )
    networks = build_default_networks(spec)
    expected = {"attention": {0.2}, "residual": {0.4}, "feed_forward": {0.3}}
    for name in ("lm", "multi_token_lm", "image_text_contrastive"):
        assert _dropout_sites(networks[name]) == {"embeddings": {0.05}, **expected}, name
    for name in ("image_cls", "image_recon"):
        assert _dropout_sites(networks[name]) == {"embeddings": set(), **expected}, name


def test_default_factories_keep_their_dropout_by_default() -> None:
    networks = build_default_networks(ModelFactorySpec())
    layer_dropout = {"attention": {0.1}, "residual": {0.1}, "feed_forward": {0.1}}
    for name in ("lm", "multi_token_lm", "image_text_contrastive"):
        assert _dropout_sites(networks[name]) == {"embeddings": {0.0}, **layer_dropout}, name
    for name in ("image_cls", "image_recon"):
        assert _dropout_sites(networks[name]) == {"embeddings": set(), **layer_dropout}, name


@pytest.mark.parametrize("family", ["moe", "population"])
def test_family_language_models_take_embedding_dropout_from_the_base_spec(family: str) -> None:
    base = ModelFactorySpec(embedding_dropout_p=0.1, attention_dropout_p=0.3)
    if family == "moe":
        lm = build_moe_lm(MoeFactorySpec(base=base))
    else:
        lm = build_population_lm(PopulationFactorySpec(base=base))
    positions = lm.nodes["text_pos"]
    assert isinstance(positions, PositionalEncodingNode) and positions.dropout_p == 0.1
    # The layer dropout of these families comes from their own spec (default 0)
    attention_rates = {
        visit.node.self_attn.dropout
        for visit in walk_child_nodes(lm.nodes.values())
        if hasattr(visit.node, "self_attn")
    }
    assert attention_rates == {0.0}


def test_gpt2_configured_language_model_has_gpt2_parameter_count() -> None:
    spec = _gpt2_like_spec()
    lm = build_default_lm(spec)

    vocab, positions, d, layers = spec.vocab_size, spec.max_seq_len, spec.d_model, spec.num_encoder_layers
    # wte + wpe + per layer (ln_1, attn c_attn + c_proj, ln_2, mlp c_fc + c_proj) + ln_f; lm_head is tied.
    gpt2_count = vocab * d + positions * d + layers * (4 * d + 4 * d**2 + 4 * d + 8 * d**2 + 5 * d) + 2 * d
    assert sum(parameter.numel() for parameter in lm.parameters()) == gpt2_count

    embed, pos = lm.nodes["text_embed"], lm.nodes["text_pos"]
    assert isinstance(embed, EmbeddingNode) and embed.scale is False
    assert isinstance(pos, PositionalEncodingNode) and pos.encoding == "learned"
    head = lm.nodes["lm_head"]
    assert isinstance(head, TiedTokenProjectionNode) and head.embedding_node is embed
    assert isinstance(lm.nodes["text_encoder_ln"], LayerNormNode)
    for index in range(layers):
        layer = lm.nodes[f"text_encoder_{index}"]
        assert isinstance(layer, CausalEncoderLayer) and layer.norm_first
        assert isinstance(layer.ffn[1], torch.nn.GELU) and layer.ffn[1].approximate == "tanh"


def test_gpt2_configured_language_model_survives_save_and_load(tmp_path) -> None:
    spec = _gpt2_like_spec()
    lm = build_default_lm(spec)
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    loaded_pos = loaded.nodes["text_pos"]
    loaded_embed = loaded.nodes["text_embed"]
    assert isinstance(loaded_pos, PositionalEncodingNode) and loaded_pos.encoding == "learned"
    assert isinstance(loaded_embed, EmbeddingNode) and loaded_embed.scale is False
    for index in range(spec.num_encoder_layers):
        loaded_layer = loaded.nodes[f"text_encoder_{index}"]
        assert isinstance(loaded_layer, CausalEncoderLayer) and loaded_layer.activation == "gelu_tanh"
    assert sum(p.numel() for p in loaded.parameters()) == sum(p.numel() for p in lm.parameters())
    inputs = {
        "input_ids": torch.randint(1, spec.vocab_size, (2, spec.max_seq_len)),
        "pad_mask": torch.zeros(2, spec.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(spec.max_seq_len),
    }
    assert_networks_behave_identically(lm, loaded, inputs, output_key="logits")


def test_moe_and_population_language_models_take_token_options_from_their_base_spec() -> None:
    base = ModelFactorySpec(positional_encoding="learned", embedding_scale=False)
    for lm in (build_moe_lm(MoeFactorySpec(base=base)), build_population_lm(PopulationFactorySpec(base=base))):
        embed, pos = lm.nodes["text_embed"], lm.nodes["text_pos"]
        assert isinstance(embed, EmbeddingNode) and embed.scale is False
        assert isinstance(pos, PositionalEncodingNode) and pos.encoding == "learned"


def test_default_factories_keep_previous_token_inputs_and_activation_by_default() -> None:
    networks = build_default_networks(ModelFactorySpec())
    embed = networks["lm"].nodes["text_embed"]
    assert isinstance(embed, EmbeddingNode) and embed.scale is True
    positional_nodes = [
        node
        for network in networks.values()
        for node in network.nodes.values()
        if isinstance(node, PositionalEncodingNode)
    ]
    assert positional_nodes
    assert {node.encoding for node in positional_nodes} == {"sinusoidal"}
    encoder_layers = [
        node for network in networks.values() for node in network.nodes.values() if isinstance(node, EncoderLayer)
    ]
    assert encoder_layers
    assert {layer.activation for layer in encoder_layers} == {"gelu"}


def test_default_factories_keep_post_norm_by_default() -> None:
    networks = build_default_networks(ModelFactorySpec())
    encoder_layers = [
        node for network in networks.values() for node in network.nodes.values() if isinstance(node, EncoderLayer)
    ]
    assert encoder_layers
    assert not any(layer.norm_first for layer in encoder_layers)


@pytest.mark.parametrize("norm_first", [False, True])
def test_language_models_give_finite_logits_for_left_padded_batches_in_eval_mode(norm_first: bool) -> None:
    base = ModelFactorySpec(num_encoder_layers=2, norm_first=norm_first)
    networks = {
        "default": build_default_lm(base),
        "moe": build_moe_lm(MoeFactorySpec(base=base)),
        "population": build_population_lm(PopulationFactorySpec(base=base)),
    }
    seq_len = base.max_seq_len
    pad_mask = torch.zeros(3, seq_len, dtype=torch.bool)
    pad_mask[0, :3] = True  # left padding
    pad_mask[1] = True  # a fully padded sequence
    input_ids = torch.randint(1, base.vocab_size, (3, seq_len)).masked_fill(pad_mask, 0)

    for name, network in networks.items():
        network.eval()
        with torch.no_grad():
            logits = network(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(seq_len))["logits"]
        assert torch.isfinite(logits).all(), name


@pytest.mark.parametrize("padding_idx", [None, 3])
def test_every_factory_family_passes_padding_idx_to_its_token_embeddings(padding_idx: int | None) -> None:
    base = ModelFactorySpec(padding_idx=padding_idx)
    families = {
        "default": build_default_networks(base),
        "moe": build_moe_networks(MoeFactorySpec(base=base)),
        "population": build_population_networks(PopulationFactorySpec(base=base)),
    }
    for family, networks in families.items():
        embeddings = [
            node for network in networks.values() for node in network.nodes.values() if isinstance(node, EmbeddingNode)
        ]
        # Every family has token inputs: the language models and the image-text model.
        assert embeddings, family
        assert {node.padding_idx for node in embeddings} == {padding_idx}, family


@pytest.mark.parametrize("family", ["default", "moe", "population"])
def test_every_network_of_a_family_takes_the_activation_and_token_options(family: str) -> None:
    base = ModelFactorySpec(activation="gelu_tanh", positional_encoding="learned", embedding_scale=False)
    if family == "default":
        networks = build_default_networks(base)
    elif family == "moe":
        networks = build_moe_networks(MoeFactorySpec(base=base))
    else:
        networks = build_population_networks(PopulationFactorySpec(base=base))
    nodes_by_network = {
        name: {visit.node.name: visit.node for visit in walk_child_nodes(network.nodes.values())}
        for name, network in networks.items()
    }
    for name, nodes in nodes_by_network.items():
        assert {node.activation for node in nodes.values() if hasattr(node, "activation")} <= {"gelu_tanh"}, name
        assert {node.scale for node in nodes.values() if isinstance(node, EmbeddingNode)} <= {False}, name
        positions = {node.name: node.encoding for node in nodes.values() if isinstance(node, PositionalEncodingNode)}
        # Text inputs take the spec's encoding; vision inputs keep sinusoidal positions.
        assert all(node_name.startswith(("text_", "vision_")) for node_name in positions), name
        assert {encoding for node_name, encoding in positions.items() if node_name.startswith("text_")} <= {"learned"}
        assert {encoding for node_name, encoding in positions.items() if node_name.startswith("vision_")} <= {
            "sinusoidal"
        }
    # The vision bodies and the contrastive model's text inputs are where an option could be missed.
    for name in ("image_cls", "image_recon", "image_text_contrastive"):
        assert any(isinstance(node, EncoderLayer) for node in nodes_by_network[name].values()), name
    contrastive = nodes_by_network["image_text_contrastive"]
    assert isinstance(contrastive["text_pos"], PositionalEncodingNode)
    assert contrastive["text_pos"].encoding == "learned"
    assert isinstance(contrastive["text_embed"], EmbeddingNode)
    assert contrastive["text_embed"].scale is False


def test_factories_warn_when_right_padding_check_has_no_effect() -> None:
    with pytest.warns(UserWarning, match="right_padding_check='always' has no effect"):
        build_default_lm(ModelFactorySpec(right_padding_check="always"))
