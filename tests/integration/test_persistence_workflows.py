from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.builders import build_seq2seq_transformer_network
from baukasten_core.node_types import (
    FullyConnectedNode,
    InputNode,
    OutputNode,
    ReLUNode,
)
from baukasten_core.persistence import (
    load_checkpoint,
    load_network,
    load_node,
    save_checkpoint,
    save_network,
    save_node,
)
from baukasten_core.utils import duplicate_network_object_ids

from helpers import assert_networks_behave_identically, causal_mask, pad_mask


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
    assert loaded.name == node.name
    assert torch.equal(
        next(loaded.model.parameters()).detach(),
        next(node.model.parameters()).detach(),
    )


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
        next(node.model.parameters()).add_(1.0)
    assert node.state_id != first_id  # weight change alters identity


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
        network.nodes["embed"].model.weight.add_(1.0)
    save_network(network, parts_dir=tmp_path)

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    embed = loaded.nodes["embed"]
    head = loaded.nodes["lm_head"]
    # The tied head must reference the network's canonical embedding instance.
    assert head.embedding_node is embed
    # Mutating the embedding weight is reflected in the tied projection.
    with torch.no_grad():
        embed.model.weight.add_(2.0)
    assert torch.equal(head.embedding_node.model.weight, embed.model.weight)
    out = loaded(input_ids=torch.randint(0, 20, (2, 5)))["logits"]
    assert out.shape == (2, 5, 20)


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
            next(node.model.parameters()).add_(0.5)
        save_checkpoint(
            name="b", networks={"main": network}, parts_dir=tmp_path, keep_n_previous_states=0
        )

    # Checkpoint A's referenced states must still be loadable.
    loaded = load_checkpoint(checkpoint_a, parts_dir=tmp_path)
    assert loaded.networks["main"](features=torch.randn(2, 3))["output"].shape == (2, 4)
