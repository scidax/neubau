from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.builders import build_seq2seq_transformer_network
from baukasten_core.callables import register_callable
from baukasten_core.factories import build_default_lm
from baukasten_core.factories.specs import ModelFactorySpec
from baukasten_core.node_types import (
    EmbeddingNode,
    FullyConnectedNode,
    InputNode,
    OutputNode,
    PreprocessingNode,
    ReLUNode,
    TiedTokenProjectionNode,
)
from baukasten_core.persistence import (
    load_checkpoint,
    load_network,
    load_node,
    save_checkpoint,
    save_network,
    save_node,
)
from baukasten_core.persistence.nodes import _state_dict_digest
from baukasten_core.utils import duplicate_network_object_ids

from helpers import assert_networks_behave_identically, causal_mask, pad_mask


def _double_tensor(x: torch.Tensor) -> torch.Tensor:
    """Test preprocessing step doubling its input."""

    return x * 2.0


register_callable("test.double_tensor", _double_tensor)


def _network() -> Network:
    nodes = {
        "features": InputNode(name="features", schema=[3]),
        "hidden": FullyConnectedNode(name="hidden", in_features=3, out_features=4),
        "relu": ReLUNode(name="relu"),
        "output_node": OutputNode(name="output"),
    }
    network = Network(name="persist", nodes=nodes)
    network.link("features", "hidden")
    network.link("hidden", "relu")
    network.link("relu", "output_node")
    return network


def test_node_persistence_round_trip(tmp_path) -> None:
    network = _network()
    node = network.nodes["hidden"]
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.model is not None
    assert node.model is not None
    assert loaded.name == node.name
    assert torch.equal(
        next(loaded.model.parameters()).detach(),
        next(node.model.parameters()).detach(),
    )


def test_unbatched_flag_survives_persistence(tmp_path) -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4, 4], unbatched=True),
        "out": OutputNode(name="out"),
    }
    network = Network(name="unbatched", nodes=nodes)
    network.link("x", "out")
    save_network(network, parts_dir=tmp_path)
    reloaded = load_network(network.object_id, parts_dir=tmp_path)
    assert isinstance(reloaded.nodes["x"], InputNode)
    assert reloaded.nodes["x"].unbatched is True


def test_reloaded_node_forward_matches_original(tmp_path) -> None:
    network = _network()
    node = network.nodes["hidden"]
    x = torch.randn(2, 3)
    expected = node(x)[0]
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert torch.allclose(loaded(x)[0], expected)


def test_network_persistence_round_trip(tmp_path) -> None:
    network = _network()
    x = torch.randn(2, 3)
    expected = network(features=x)["output"]
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert torch.allclose(loaded(features=x)["output"], expected)


def test_reloaded_masked_network_behaves_identically(tmp_path) -> None:
    network = build_seq2seq_transformer_network(
        name="s2s_persist",
        src_vocab_size=20,
        tgt_vocab_size=20,
        d_model=16,
        num_heads=4,
        d_ff=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_len=6,
    )
    batch, seq = 2, 6
    inputs = {
        "src_ids": torch.randint(0, 20, (batch, seq)),
        "tgt_in_ids": torch.randint(0, 20, (batch, seq)),
        "src_pad_mask": pad_mask(batch, seq),
        "tgt_pad_mask": pad_mask(batch, seq),
        "causal_mask": causal_mask(seq),
    }
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert_networks_behave_identically(network, loaded, inputs, output_key="logits")


def test_checkpoint_round_trip_preserves_network_sharing(tmp_path) -> None:
    network = _network()
    checkpoint_id = save_checkpoint(name="bundle", networks={"main": network}, parts_dir=tmp_path)
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    assert loaded.networks["main"](features=torch.randn(2, 3))["output"].shape == (2, 4)


def test_network_metadata_round_trips(tmp_path) -> None:
    nodes = {"x": InputNode(name="x", schema=[2]), "out": OutputNode(name="out")}
    network = Network(name="meta", nodes=nodes)
    network.link("x", "out")
    save_network(network, parts_dir=tmp_path, metadata={"epoch": 7})
    reloaded = load_network(network.object_id, parts_dir=tmp_path)
    assert reloaded.metadata == {"epoch": 7}


def test_checkpoint_load_returns_name_phase_metadata(tmp_path) -> None:
    from baukasten_core.persistence import LoadedCheckpoint

    nodes = {"x": InputNode(name="x", schema=[2]), "out": OutputNode(name="out")}
    network = Network(name="ckpt", nodes=nodes)
    network.link("x", "out")
    checkpoint_id = save_checkpoint(
        name="bundle",
        networks={"main": network},
        parts_dir=tmp_path,
        phase="in_progress",
        metadata={"step": 42},
    )
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    assert isinstance(loaded, LoadedCheckpoint)
    assert loaded.name == "bundle"
    assert loaded.phase == "in_progress"
    assert loaded.metadata == {"step": 42}
    assert set(loaded.networks) == {"main"}


def test_checkpoint_preserves_cross_network_shared_node(tmp_path) -> None:
    shared = FullyConnectedNode(name="shared", in_features=3, out_features=3)
    common = {
        "in_a": InputNode(name="in_a", schema=[3]),
        "in_b": InputNode(name="in_b", schema=[3]),
        "shared": shared,
        "out_a": OutputNode(name="out_a"),
        "out_b": OutputNode(name="out_b"),
    }
    net_a = Network(name="a", nodes=common)
    net_a.link("in_a", "shared")
    net_a.link("shared", "out_a")
    net_b = Network(name="b", nodes=common)
    net_b.link("in_b", "shared")
    net_b.link("shared", "out_b")

    checkpoint_id = save_checkpoint(name="pair", networks={"a": net_a, "b": net_b}, parts_dir=tmp_path)
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    assert loaded.networks["a"].nodes["shared"] is loaded.networks["b"].nodes["shared"]


def test_loaded_network_duplicate_object_ids_preserves_internal_sharing(tmp_path) -> None:
    network = _network()
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    old_network_id = loaded.object_id
    old_hidden_id = loaded.nodes["hidden"].object_id
    duplicate_network_object_ids(loaded)
    assert loaded.object_id != old_network_id
    assert loaded.nodes["hidden"].object_id != old_hidden_id


def test_node_metadata_round_trips(tmp_path) -> None:
    network = _network()
    node = network.nodes["hidden"]
    save_node(node, parts_dir=tmp_path, metadata={"note": "hidden-layer"})
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.metadata["note"] == "hidden-layer"


def test_state_id_is_deterministic_and_weight_sensitive() -> None:
    network = _network()
    node = network.nodes["hidden"]
    first_id = node.state_id
    assert node.state_id == first_id  # deterministic
    with torch.no_grad():
        assert node.model is not None
        next(node.model.parameters()).add_(1.0)
    assert node.state_id != first_id  # weight change alters identity


def test_state_digest_supports_bfloat16_and_sparse() -> None:
    bf16 = {"w": torch.randn(3, 4).to(torch.bfloat16)}
    sparse = {"w": torch.randn(3, 4).to_sparse()}
    assert _state_dict_digest(bf16) is not None
    assert _state_dict_digest(sparse) is not None
    # Deterministic and identity-sensitive.
    assert _state_dict_digest(bf16) == _state_dict_digest(
        {"w": bf16["w"].clone()}
    )
    assert _state_dict_digest({"w": torch.zeros(2)}) != _state_dict_digest(
        {"w": torch.ones(2)}
    )


def _tied_lm_network() -> Network:
    from baukasten_core.node_types import (
        EmbeddingNode,
        LayerNormNode,
        PositionalEncodingNode,
        TiedTokenProjectionNode,
    )

    embed = EmbeddingNode(name="embed", vocab_size=20, d_model=8)
    nodes = {
        "input_ids": InputNode(name="input_ids", schema=[5]),
        "embed": embed,
        "pos": PositionalEncodingNode(name="pos", d_model=8, max_len=5),
        "norm": LayerNormNode(name="norm", normalized_shape=8),
        "lm_head": TiedTokenProjectionNode(name="lm_head", embedding_node=embed, d_model=8),
        "logits": OutputNode(name="logits"),
    }
    network = Network(name="tied_lm", nodes=nodes)
    network.link("input_ids", "embed")
    network.link("embed", "pos")
    network.link("pos", "norm")
    network.link("norm", "lm_head")
    network.link("lm_head", "logits")
    return network


def test_tied_embedding_identity_survives_train_save_reload(tmp_path) -> None:
    network = _tied_lm_network()
    # Establish initial saved states before "training" perturbs the embedding.
    save_network(network, parts_dir=tmp_path)
    with torch.no_grad():
        embed = network.nodes["embed"]
        assert isinstance(embed, EmbeddingNode)
        assert isinstance(embed.model, torch.nn.Embedding)
        embed.model.weight.add_(1.0)
    save_network(network, parts_dir=tmp_path)

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    embed = loaded.nodes["embed"]
    head = loaded.nodes["lm_head"]
    assert isinstance(embed, EmbeddingNode)
    assert isinstance(head, TiedTokenProjectionNode)
    # The tied head must reference the network's canonical embedding instance.
    assert head.embedding_node is embed
    # Mutating the embedding weight is reflected in the tied projection.
    with torch.no_grad():
        assert isinstance(embed.model, torch.nn.Embedding)
        embed.model.weight.add_(2.0)
    assert isinstance(head.embedding_node.model, torch.nn.Embedding)
    assert torch.equal(head.embedding_node.model.weight, embed.model.weight)
    out = loaded(input_ids=torch.randint(0, 20, (2, 5)))["logits"]
    assert out.shape == (2, 5, 20)


def test_preprocessing_node_round_trips_steps(tmp_path) -> None:
    node = PreprocessingNode(name="prep", steps=[_double_tensor])
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    x = torch.ones(3)
    assert torch.equal(loaded(x)[0], x * 2.0)


def test_preprocessing_node_rejects_unregistered_step(tmp_path) -> None:
    node = PreprocessingNode(name="prep", steps=[lambda t: t + 1])
    with pytest.raises(ValueError, match="unregistered callable"):
        save_node(node, parts_dir=tmp_path)


def test_tied_head_standalone_round_trips_embedding(tmp_path) -> None:
    embedding = EmbeddingNode(name="embed", vocab_size=16, d_model=8)
    head = TiedTokenProjectionNode(name="head", embedding_node=embedding, d_model=8)
    save_node(head, parts_dir=tmp_path)
    loaded = load_node(head.object_id, parts_dir=tmp_path)
    assert isinstance(loaded.embedding_node, EmbeddingNode)
    x = torch.randn(2, 4, 8)
    assert torch.allclose(loaded(x)[0], head(x)[0], atol=1e-6)


def test_tied_head_shares_embedding_in_network(tmp_path) -> None:
    network = build_default_lm(ModelFactorySpec())
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    embed = loaded.nodes["text_embed"]
    head = loaded.nodes["lm_head"]
    assert isinstance(head, TiedTokenProjectionNode)
    assert head.embedding_node is embed


def test_disconnected_node_persists(tmp_path) -> None:
    network = Network(
        name="with_orphan",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "fc": FullyConnectedNode(name="fc", in_features=4, out_features=2),
            "out": OutputNode(name="out"),
            "orphan": FullyConnectedNode(name="orphan", in_features=4, out_features=4),
        },
    )
    network.link("x", "fc")
    network.link("fc", "out")
    with torch.no_grad():
        orphan = network.nodes["orphan"]
        assert orphan.model is not None
        next(orphan.model.parameters()).fill_(1.5)

    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert "orphan" in loaded.nodes
    assert loaded.nodes["orphan"].model is not None
    assert network.nodes["orphan"].model is not None
    assert torch.allclose(
        next(loaded.nodes["orphan"].model.parameters()),
        next(network.nodes["orphan"].model.parameters()),
    )


def test_old_checkpoint_states_pinned_against_pruning(tmp_path) -> None:
    network = _network()
    node = network.nodes["hidden"]
    # First checkpoint pins the current node/network states.
    checkpoint_a = save_checkpoint(
        name="a", networks={"main": network}, parts_dir=tmp_path, keep_n_previous_states=0
    )

    # Train further and save several new checkpoints, exceeding retention windows.
    for _ in range(4):
        with torch.no_grad():
            assert node.model is not None
            next(node.model.parameters()).add_(0.5)
        save_checkpoint(
            name="b", networks={"main": network}, parts_dir=tmp_path, keep_n_previous_states=0
        )

    # Checkpoint A's referenced states must still be loadable.
    loaded = load_checkpoint(checkpoint_a, parts_dir=tmp_path)
    assert loaded.networks["main"](features=torch.randn(2, 3))["output"].shape == (2, 4)
