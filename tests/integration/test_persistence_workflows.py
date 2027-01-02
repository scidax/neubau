from __future__ import annotations

import copy
import gc
import itertools
from pathlib import Path
from typing import Any

import pytest
import torch

from neubau import Network
from neubau.builders import build_seq2seq_transformer_network
from neubau.callables import register_callable
from neubau.factories import build_default_lm, build_population_lm
from neubau.factories.specs import ModelFactorySpec, PopulationFactorySpec
from neubau.node_types import (
    WILDCARD_DIM,
    CausalEncoderLayer,
    EmbeddingNode,
    EncoderLayer,
    Dropout2dNode,
    DropoutNode,
    FullyConnectedNode,
    InputNode,
    LayerNormNode,
    MaskedTokenMeanPoolNode,
    Node,
    OutputNode,
    PositionalEncodingNode,
    PreprocessingNode,
    ReLUNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    TiedTokenProjectionNode,
    CompositeNode,
)
from neubau.persistence import (
    load_checkpoint,
    load_network,
    load_node,
    save_checkpoint,
    save_network,
    save_node,
)
from neubau.persistence.backend import DEFAULT_BACKEND, read_current_state_id
from neubau.persistence.checkpoints import checkpoint_part_dir
from neubau.persistence.networks import network_part_dir, network_state_part_dir
from neubau.persistence.nodes import (
    compute_node_state_id,
    node_part_dir,
    node_state_part_dir,
    node_weights_file,
)
from neubau.utils import duplicate_network_object_ids

from helpers import assert_networks_behave_identically, causal_mask, pad_mask


def _double_tensor(x: torch.Tensor) -> torch.Tensor:
    """Test preprocessing step doubling its input."""

    return x * 2.0


register_callable("test.double_tensor", _double_tensor)


class _TiedLinearNode(Node):
    """Test node with two module paths sharing one Parameter object."""

    def __init__(self, name: str, width: int) -> None:
        super().__init__(name=name)
        self.width = int(width)
        left = torch.nn.Linear(self.width, self.width)
        right = torch.nn.Linear(self.width, self.width)
        right.weight = left.weight
        self.model = torch.nn.ModuleDict({"left": left, "right": right})
        self.trainable = True

    def to_persisted_config(self) -> dict[str, Any]:
        """Return tied-layer width."""

        return {"width": self.width}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> _TiedLinearNode:
        """Reconstruct tied test layers."""

        return cls(name=name, width=int(payload["width"]))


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


def test_node_load_preserves_dtype_and_accepts_map_location(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=4)
    assert node.model is not None
    node.model.to(dtype=torch.float64)
    inputs = torch.randn(2, 3, dtype=torch.float64)
    expected = node(inputs)[0]
    node.save(parts_dir=tmp_path)

    loaded = FullyConnectedNode.load(
        node.object_id,
        parts_dir=tmp_path,
        map_location=torch.device("cpu"),
    )

    assert loaded.model is not None
    assert next(loaded.model.parameters()).dtype == torch.float64
    assert next(loaded.model.parameters()).device == torch.device("cpu")
    assert torch.equal(loaded(inputs)[0], expected)


def test_assigned_load_preserves_parameter_alias_identity(tmp_path: Path) -> None:
    node = _TiedLinearNode(name="tied", width=4)
    assert node.model is not None
    node.model.to(dtype=torch.float64)
    save_node(node, parts_dir=tmp_path)

    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert loaded.model is not None
    left = loaded.model["left"]
    right = loaded.model["right"]
    assert left.weight is right.weight
    assert left.weight.dtype == torch.float64
    assert len(list(loaded.model.parameters())) == 3


def test_checkpoint_load_propagates_dtype_and_map_location(tmp_path: Path) -> None:
    network = _network().to(dtype=torch.float64)
    checkpoint_id = save_checkpoint(name="dtype", networks={"model": network}, parts_dir=tmp_path)

    loaded = load_checkpoint(
        checkpoint_id,
        parts_dir=tmp_path,
        map_location="cpu",
    ).networks["model"]

    assert all(parameter.dtype == torch.float64 for parameter in loaded.parameters())
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())
    inputs = torch.randn(2, 3, dtype=torch.float64)
    assert torch.equal(
        loaded(features=inputs)["output"],
        network(features=inputs)["output"],
    )


@pytest.mark.parametrize("node_cls", [DropoutNode, Dropout2dNode])
def test_dropout_persistence_preserves_inplace(tmp_path: Path, node_cls: type) -> None:
    node = node_cls(name="drop", p=0.25, inplace=True)
    save_node(node, parts_dir=tmp_path)

    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert loaded.inplace is True
    assert loaded.model is not None
    assert loaded.model.inplace is True
    legacy = node_cls.from_persisted_config(name="legacy", payload={"p": 0.25})
    assert legacy.inplace is False


def test_node_write_failure_preserves_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=4)
    old_state_id = save_node(node, parts_dir=tmp_path)
    with torch.no_grad():
        assert node.model is not None
        next(node.model.parameters()).add_(1.0)
    new_state_id = compute_node_state_id(node)

    def fail_write_manifest(*, path: Path, payload: dict[str, Any]) -> None:
        _ = path, payload
        raise OSError("injected manifest write failure")

    monkeypatch.setattr(DEFAULT_BACKEND, "write_atomic_manifest", fail_write_manifest)

    with pytest.raises(OSError, match="injected manifest write failure"):
        save_node(node, parts_dir=tmp_path)

    object_path = node_part_dir(tmp_path, node.object_id)
    assert read_current_state_id(object_path, object_id=node.object_id) == old_state_id
    assert node.last_saved_state_id == old_state_id
    assert not node_state_part_dir(tmp_path, node.object_id, new_state_id).exists()


def test_node_save_repairs_corrupt_weight_state(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=4)
    state_id = save_node(node, parts_dir=tmp_path)
    weights_path = node_weights_file(node.object_id, parts_dir=tmp_path)
    assert weights_path is not None and weights_path.is_file()
    weights_path.write_bytes(b"truncated")

    assert save_node(node, parts_dir=tmp_path) == state_id

    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.model is not None
    assert node.model is not None
    assert torch.equal(
        next(loaded.model.parameters()),
        next(node.model.parameters()),
    )


def test_node_save_repairs_valid_but_wrong_weight_state(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=4)
    state_id = save_node(node, parts_dir=tmp_path)
    weights_path = node_weights_file(node.object_id, parts_dir=tmp_path)
    assert weights_path is not None and weights_path.is_file()
    assert node.model is not None
    wrong_state = {key: torch.zeros_like(value) for key, value in node.model.state_dict().items()}
    DEFAULT_BACKEND.write_state_dict(path=weights_path, state_dict=wrong_state)

    assert save_node(node, parts_dir=tmp_path) == state_id

    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.model is not None
    assert torch.equal(
        next(loaded.model.parameters()),
        next(node.model.parameters()),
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
    save_network(network, parts_dir=tmp_path, metadata={"epoch": 7})
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert torch.allclose(loaded(features=x)["output"], expected)
    assert loaded.metadata == {"epoch": 7}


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


def _any_length_copy(network: Network, name: str) -> Network:
    """Reuse every node of `network` behind inputs whose dimensions are all wildcards."""

    nodes: dict[str, Node] = dict(network.nodes)
    for key, node in network.nodes.items():
        if isinstance(node, InputNode):
            nodes[key] = InputNode(name=node.name, schema=[WILDCARD_DIM] * len(node.schema))
    copy = Network(name=name, nodes=nodes)
    for connections in network.connections.values():
        for connection in connections:
            copy.link(
                connection.source,
                connection.target,
                output_index=connection.output_index,
                input_index=connection.input_index,
            )
    return copy


@pytest.mark.parametrize("first_len", [5, WILDCARD_DIM])
def test_checkpoint_keeps_a_node_shared_by_fixed_and_wildcard_length_networks(tmp_path, first_len: int) -> None:
    shared = FullyConnectedNode(name="shared", in_features=3, out_features=3)
    networks: dict[str, Network] = {}
    for name, seq_len in (("first", first_len), ("second", 5 if first_len == WILDCARD_DIM else WILDCARD_DIM)):
        network = Network(
            name=name,
            nodes={
                "x": InputNode(name="x", schema=[seq_len, 3]),
                "shared": shared,
                "out": OutputNode(name="out"),
            },
        )
        network.link("x", "shared")
        network.link("shared", "out")
        networks[name] = network

    checkpoint_id = save_checkpoint(name="lengths", networks=networks, parts_dir=tmp_path)
    saved_state_id = shared.last_saved_state_id
    assert shared.input_schemas == [[first_len, 3]]
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)

    loaded_shared = loaded.networks["first"].nodes["shared"]
    assert loaded.networks["second"].nodes["shared"] is loaded_shared
    # Recomputed from the loaded node, not read back from the checkpoint
    assert loaded_shared.state_id == saved_state_id
    x = torch.randn(2, 5, 3)
    for name in networks:
        assert torch.allclose(loaded.networks[name](x=x)["out"], networks[name](x=x)["out"])


@pytest.mark.parametrize(
    "lengths",
    list(itertools.permutations([WILDCARD_DIM, 5, 6])),
    ids=lambda lengths: "-".join("any" if length == WILDCARD_DIM else str(length) for length in lengths),
)
def test_checkpoint_of_a_node_shared_by_any_length_and_two_fixed_lengths_loads(tmp_path, lengths) -> None:
    # Loading rebuilds the networks in their saved order, which need not be the order in
    # which they were built; the shared node must keep its interface either way.
    shared = FullyConnectedNode(name="shared", in_features=3, out_features=3)
    networks: dict[str, Network] = {}
    built = [length for length in (WILDCARD_DIM, 5, 6) if length in lengths]
    for seq_len in built:
        name = "any" if seq_len == WILDCARD_DIM else f"len{seq_len}"
        network = Network(
            name=name,
            nodes={"x": InputNode(name="x", schema=[seq_len, 3]), "shared": shared, "out": OutputNode(name="out")},
        )
        network.link("x", "shared")
        network.link("shared", "out")
        networks[name] = network
    ordered = {("any" if length == WILDCARD_DIM else f"len{length}"): None for length in lengths}
    saved_networks = {name: networks[name] for name in ordered}

    checkpoint_id = save_checkpoint(name="lengths", networks=saved_networks, parts_dir=tmp_path)
    saved_state_id = shared.last_saved_state_id
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)

    loaded_shared = loaded.networks["any"].nodes["shared"]
    assert all(network.nodes["shared"] is loaded_shared for network in loaded.networks.values())
    assert loaded_shared.state_id == saved_state_id
    assert loaded_shared.input_schemas == [[WILDCARD_DIM, 3]]
    for name, network in saved_networks.items():
        seq_len = 5 if name == "any" else int(name.removeprefix("len"))
        x = torch.randn(2, seq_len, 3)
        assert torch.allclose(loaded.networks[name](x=x)["out"], network(x=x)["out"])

    # Saving the loaded networks again writes no new state for the shared node.
    save_checkpoint(name="lengths-again", networks=loaded.networks, parts_dir=tmp_path)
    assert loaded_shared.last_saved_state_id == saved_state_id


def test_loaded_node_can_be_used_at_another_fixed_length(tmp_path) -> None:
    # A node loaded on its own keeps its saved interface only where a network matches it
    # up to wildcard lengths; another fixed length configures it afresh, as a new node.
    node = FullyConnectedNode(name="shared", in_features=3, out_features=3)
    network = Network(
        name="len5",
        nodes={"x": InputNode(name="x", schema=[5, 3]), "shared": node, "out": OutputNode(name="out")},
    )
    network.link("x", "shared")
    network.link("shared", "out")
    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    assert loaded.input_schemas == [[5, 3]]

    other = Network(
        name="len7",
        nodes={"x": InputNode(name="x", schema=[7, 3]), "shared": loaded, "out": OutputNode(name="out")},
    )
    other.link("x", "shared")
    other.link("shared", "out")
    assert loaded.input_schemas == [[7, 3]]
    assert other(x=torch.randn(2, 7, 3))["out"].shape == (2, 7, 3)


def _lm_inputs(token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    batch, seq_len = token_ids.shape
    return {"input_ids": token_ids, "pad_mask": pad_mask(batch, seq_len), "causal_mask": causal_mask(seq_len)}


def test_fixed_length_lm_nodes_run_any_length_in_a_wildcard_network_and_stay_shared(tmp_path) -> None:
    spec = ModelFactorySpec(positional_encoding="learned")
    lm = build_default_lm(spec)
    any_length = _any_length_copy(lm, "any_length_lm")
    lm.eval()
    any_length.eval()

    # Causal attention: a prefix computes what the same positions compute in the full sequence.
    token_ids = torch.randint(1, spec.vocab_size, (2, spec.max_seq_len))
    full_logits = lm(**_lm_inputs(token_ids))["logits"]
    for seq_len in (1, 5, spec.max_seq_len):
        prefix_logits = any_length(**_lm_inputs(token_ids[:, :seq_len]))["logits"]
        assert torch.allclose(prefix_logits, full_logits[:, :seq_len], atol=1e-6)
    with pytest.raises(ValueError, match="encodes at most max_len=8 positions, got an input of length 9"):
        any_length(**_lm_inputs(torch.randint(1, spec.vocab_size, (2, spec.max_seq_len + 1))))

    checkpoint_id = save_checkpoint(name="lengths", networks={"lm": lm, "any": any_length}, parts_dir=tmp_path)
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    loaded_lm, loaded_any = loaded.networks["lm"], loaded.networks["any"]
    for key, node in lm.nodes.items():
        if not isinstance(node, InputNode):
            assert loaded_any.nodes[key] is loaded_lm.nodes[key], key
    loaded_lm.eval()
    loaded_any.eval()
    assert torch.allclose(loaded_any(**_lm_inputs(token_ids[:, :5]))["logits"], full_logits[:, :5], atol=1e-6)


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


def test_state_id_sees_weights_replaced_by_tensors_of_the_same_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import neubau.persistence.nodes as persistence_nodes

    digest = persistence_nodes.state_dict_digest
    digests: list[str | None] = []

    def counted(state: dict[str, torch.Tensor]) -> str | None:
        digests.append(digest(state))
        return digests[-1]

    monkeypatch.setattr(persistence_nodes, "state_dict_digest", counted)
    network = _network()
    node = network.nodes["hidden"]
    assert node.model is not None
    linear = node.model
    first_id = node.state_id
    assert node.state_id == first_id and len(digests) == 1  # the unchanged weights are hashed once

    # Each replacement has the shape, dtype and version of the weight it replaces
    def at_version(tensor: torch.Tensor, version: int) -> torch.Tensor:
        with torch.no_grad():
            while tensor._version < version:
                tensor.mul_(1.0)
        assert tensor._version == version
        return tensor

    first_values = linear.weight.detach().clone()
    second_values = first_values + 1.0
    linear.weight = at_version(torch.nn.Parameter(second_values.clone()), linear.weight._version)
    second_id = node.state_id
    assert second_id != first_id
    version = linear.weight._version
    linear.weight.data = first_values.clone()
    assert linear.weight._version == version
    assert node.state_id == first_id
    swapped = at_version(torch.nn.Parameter(second_values.clone()), linear.weight._version)
    torch.utils.swap_tensors(linear.weight, swapped)
    assert node.state_id == second_id
    assert len(digests) == 4
    # A copy keeps nothing of the cache, which holds weak references to the weights' storage
    copied = copy.deepcopy(node)
    assert copied.state_id == second_id and len(digests) == 5
    del copied
    gc.collect()
    assert node.state_id == second_id and len(digests) == 5


def test_saving_writes_weights_changed_through_data_under_their_own_state(tmp_path: Path) -> None:
    network = _network()
    node = network.nodes["hidden"]
    assert node.model is not None
    network.save(parts_dir=tmp_path)
    old_state = node.state_id
    # In place through .data, as some EMA updates write, which leaves the version counter alone
    node.model.weight.data.add_(1.0)
    expected = node.model.weight.detach().clone()

    for parts_dir in (tmp_path, tmp_path / "fresh"):
        loaded = Network.load(network.save(parts_dir=parts_dir), parts_dir=parts_dir)
        assert torch.equal(loaded.nodes["hidden"].model.weight, expected)
    # Saving hashed the weights afresh, so the state ID sees the change from then on
    assert node.state_id != old_state


def test_masked_token_mean_pool_persistence_round_trip(tmp_path) -> None:
    node = MaskedTokenMeanPoolNode(name="pool")
    node.configure_from_schemas([[3, 4], [3]])

    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert isinstance(loaded, MaskedTokenMeanPoolNode)
    assert loaded.input_schemas == [[3, 4], [3]]
    assert loaded.output_schemas == [[4]]


def _tied_lm_network() -> Network:
    from neubau.node_types import (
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
    checkpoint_a = save_checkpoint(name="a", networks={"main": network}, parts_dir=tmp_path, keep_n_previous_states=0)

    # Train further and save several new checkpoints, exceeding retention windows.
    for _ in range(4):
        with torch.no_grad():
            assert node.model is not None
            next(node.model.parameters()).add_(0.5)
        save_checkpoint(name="b", networks={"main": network}, parts_dir=tmp_path, keep_n_previous_states=0)

    # Checkpoint A's referenced states must still be loadable.
    loaded = load_checkpoint(checkpoint_a, parts_dir=tmp_path)
    assert loaded.networks["main"](features=torch.randn(2, 3))["output"].shape == (2, 4)


def test_current_network_pins_referenced_non_current_node_state(tmp_path) -> None:
    network = _network()
    network_state_id = save_network(network, parts_dir=tmp_path, keep_n_previous_states=0)
    hidden = network.nodes["hidden"]
    referenced_node_state_id = hidden.last_saved_state_id
    assert referenced_node_state_id is not None

    for _ in range(3):
        with torch.no_grad():
            assert hidden.model is not None
            next(hidden.model.parameters()).add_(0.25)
        save_node(hidden, parts_dir=tmp_path, keep_n_previous_states=0)

    assert (node_part_dir(tmp_path, hidden.object_id) / "states" / referenced_node_state_id).exists()
    loaded = load_network(
        network.object_id,
        parts_dir=tmp_path,
        state_id=network_state_id,
    )
    assert loaded(features=torch.randn(2, 3))["output"].shape == (2, 4)


def test_unrelated_checkpoint_preserves_standalone_node_retention(tmp_path) -> None:
    standalone = FullyConnectedNode(name="standalone", in_features=3, out_features=3)
    for _ in range(4):
        with torch.no_grad():
            assert standalone.model is not None
            next(standalone.model.parameters()).add_(0.5)
        save_node(standalone, parts_dir=tmp_path, keep_n_previous_states=2)

    states_path = node_part_dir(tmp_path, standalone.object_id) / "states"
    retained_before = {path.name for path in states_path.iterdir() if path.is_dir()}
    assert len(retained_before) == 3

    save_checkpoint(
        name="unrelated",
        networks={"main": _network()},
        parts_dir=tmp_path,
        keep_n_previous_states=0,
    )

    retained_after = {path.name for path in states_path.iterdir() if path.is_dir()}
    assert retained_after == retained_before
    for state_id in retained_after:
        loaded = load_node(
            standalone.object_id,
            parts_dir=tmp_path,
            state_id=state_id,
        )
        assert loaded.model is not None


def test_unrelated_checkpoint_preserves_standalone_network_retention(tmp_path) -> None:
    standalone = _network()
    hidden = standalone.nodes["hidden"]
    for _ in range(4):
        with torch.no_grad():
            assert hidden.model is not None
            next(hidden.model.parameters()).add_(0.5)
        save_network(standalone, parts_dir=tmp_path, keep_n_previous_states=2)

    states_path = network_part_dir(tmp_path, standalone.object_id) / "states"
    retained_before = {path.name for path in states_path.iterdir() if path.is_dir()}
    assert len(retained_before) == 3

    save_checkpoint(
        name="unrelated",
        networks={"main": _network()},
        parts_dir=tmp_path,
        keep_n_previous_states=0,
    )

    retained_after = {path.name for path in states_path.iterdir() if path.is_dir()}
    assert retained_after == retained_before
    for state_id in retained_after:
        loaded = load_network(
            standalone.object_id,
            parts_dir=tmp_path,
            state_id=state_id,
        )
        assert loaded(features=torch.randn(2, 3))["output"].shape == (2, 4)


def test_nested_composite_internal_network_state_remains_reachable(tmp_path) -> None:
    inner = Network(
        name="inner_ffn",
        nodes={
            "inner_input": InputNode(name="inner_input", schema=[3, 4]),
            "inner_pad_mask": InputNode(name="inner_pad_mask", schema=[3]),
            "inner_fc": FullyConnectedNode(name="inner_fc", in_features=4, out_features=4),
            "inner_output": OutputNode(name="inner_output"),
        },
    )
    inner.link("inner_input", "inner_fc")
    inner.link("inner_fc", "inner_output")
    composite = CompositeNode(
        name="composite_ffn",
        network=inner,
        input_node_names=["inner_input", "inner_pad_mask"],
        output_node_names=["inner_output"],
    )
    encoder = EncoderLayer(
        name="encoder",
        d_model=4,
        num_heads=2,
        d_ff=8,
        ffn_node=composite,
    )
    outer = Network(
        name="outer",
        nodes={
            "x": InputNode(name="x", schema=[3, 4]),
            "encoder": encoder,
            "out": OutputNode(name="out"),
        },
    )
    outer.link("x", "encoder")
    outer.link("encoder", "out")

    checkpoint_id = save_checkpoint(
        name="nested",
        networks={"outer": outer},
        parts_dir=tmp_path,
        keep_n_previous_states=0,
    )
    referenced_internal_state_id = inner.last_saved_state_id
    assert referenced_internal_state_id is not None

    inner_fc = inner.nodes["inner_fc"]
    with torch.no_grad():
        assert inner_fc.model is not None
        next(inner_fc.model.parameters()).add_(1.0)
    save_network(inner, parts_dir=tmp_path, keep_n_previous_states=0)

    assert network_state_part_dir(tmp_path, inner.object_id, referenced_internal_state_id).exists()
    loaded = load_checkpoint(checkpoint_id, parts_dir=tmp_path)
    output = loaded.networks["outer"](x=torch.randn(2, 3, 4))["out"]
    assert output.shape == (2, 3, 4)


def test_checkpoint_phase_changes_content_state_id(tmp_path) -> None:
    network = _network()
    checkpoint_id = "phase-checkpoint"
    save_checkpoint(
        name="phase",
        networks={"main": network},
        parts_dir=tmp_path,
        checkpoint_object_id=checkpoint_id,
        phase="in_progress",
        keep_n_previous_states=1,
    )
    first_state_id = read_current_state_id(checkpoint_part_dir(tmp_path, checkpoint_id), object_id=checkpoint_id)

    save_checkpoint(
        name="phase",
        networks={"main": network},
        parts_dir=tmp_path,
        checkpoint_object_id=checkpoint_id,
        phase="final",
        keep_n_previous_states=1,
    )
    second_state_id = read_current_state_id(checkpoint_part_dir(tmp_path, checkpoint_id), object_id=checkpoint_id)

    assert first_state_id != second_state_id
    assert load_checkpoint(checkpoint_id, parts_dir=tmp_path, state_id=first_state_id).phase == "in_progress"
    assert load_checkpoint(checkpoint_id, parts_dir=tmp_path, state_id=second_state_id).phase == "final"


def _causal_layer_network(layer: Node) -> Network:
    """Wire one causal encoder layer and a final layer norm between masked inputs."""

    network = Network(
        name="causal_layer",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "pad_mask": InputNode(name="pad_mask", schema=[5]),
            "causal_mask": InputNode(name="causal_mask", schema=[5, 5]),
            "layer": layer,
            "final_ln": LayerNormNode(name="final_ln", normalized_shape=8),
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "layer", input_index=0)
    network.link("pad_mask", "layer", input_index=1)
    network.link("causal_mask", "layer", input_index=2)
    network.link("layer", "final_ln")
    network.link("final_ln", "out")
    return network


_LAYER_OPTIONS: dict[str, Any] = {
    "norm_first": True,
    "residual_dropout_p": 0.25,
    "padding_side": "right",
    "activation_checkpointing": True,
}


@pytest.mark.parametrize(
    "layer",
    [
        CausalEncoderLayer(name="layer", d_model=8, num_heads=2, d_ff=16, **_LAYER_OPTIONS),
        SparseTopKCausalEncoderPopulationLayerNode(
            name="layer", d_model=8, num_heads=2, d_ff=16, num_experts=3, **_LAYER_OPTIONS
        ),
    ],
    ids=["causal_encoder_layer", "causal_population_layer"],
)
def test_layer_options_survive_network_round_trip(tmp_path, layer: CausalEncoderLayer) -> None:
    network = _causal_layer_network(layer)
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)

    loaded_layer = loaded.nodes["layer"]
    assert isinstance(loaded_layer, type(layer))
    assert loaded_layer.norm_first is True
    assert loaded_layer.residual_dropout_p == pytest.approx(0.25)
    assert loaded_layer.dropout.p == pytest.approx(0.25)
    assert loaded_layer.padding_side == "right"
    assert loaded_layer.activation_checkpointing is True
    inputs = {"x": torch.randn(2, 5, 8), "pad_mask": pad_mask(2, 5), "causal_mask": causal_mask(5)}
    inputs["pad_mask"][1, -2:] = True
    assert_networks_behave_identically(network, loaded, inputs, output_key="out")


@pytest.mark.parametrize(
    "layer",
    [
        CausalEncoderLayer(name="layer", d_model=8, num_heads=2, d_ff=16, activation="gelu_tanh"),
        SparseTopKCausalEncoderPopulationLayerNode(
            name="layer", d_model=8, num_heads=2, d_ff=16, num_experts=3, activation="gelu_tanh"
        ),
    ],
    ids=["causal_encoder_layer", "causal_population_layer"],
)
def test_gelu_tanh_activation_survives_network_round_trip(tmp_path, layer: CausalEncoderLayer) -> None:
    network = _causal_layer_network(layer)
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)

    loaded_layer = loaded.nodes["layer"]
    assert isinstance(loaded_layer, type(layer))
    assert loaded_layer.activation == "gelu_tanh"
    inputs = {"x": torch.randn(2, 5, 8), "pad_mask": pad_mask(2, 5), "causal_mask": causal_mask(5)}
    assert_networks_behave_identically(network, loaded, inputs, output_key="out")


# Layer configuration keys written by neubau 0.1.0, and the keys added since.
_POST_V0_1_LAYER_KEYS = {
    "norm_first",
    "residual_dropout_p",
    "padding_side",
    "right_padding_check",
    "activation_checkpointing",
}
_V0_1_ENCODER_LAYER_KEYS = {"d_model", "num_heads", "d_ff", "attention_dropout_p", "ffn_dropout_p", "activation"}
_V0_1_CAUSAL_POPULATION_KEYS = {
    "d_model",
    "num_heads",
    "d_ff",
    "num_experts",
    "top_k",
    "dropout_p",
    "activation",
    "router_dtype",
    "use_noisy_gating",
    "capacity_factor",
}


def test_layers_saved_without_new_options_load_as_in_0_1_0(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    networks = {
        "default": build_default_lm(ModelFactorySpec()),
        "population": build_population_lm(PopulationFactorySpec()),
    }

    # Save the way neubau 0.1.0 did: the layer configuration lacks the new fields. Encoder
    # layers saved attention_dropout_p in 0.1.0; the causal population layer did not.
    for layer_cls, new_keys in (
        (EncoderLayer, _POST_V0_1_LAYER_KEYS),
        (CausalEncoderLayer, _POST_V0_1_LAYER_KEYS),
        (SparseTopKCausalEncoderPopulationLayerNode, _POST_V0_1_LAYER_KEYS | {"attention_dropout_p"}),
    ):
        current_config = layer_cls.to_persisted_config

        def old_config(self: Node, _current: Any = current_config, _new_keys: set[str] = new_keys) -> dict[str, Any]:
            config = _current(self)
            return {key: value for key, value in config.items() if key not in _new_keys}

        monkeypatch.setattr(layer_cls, "to_persisted_config", old_config)
    for network in networks.values():
        save_network(network, parts_dir=tmp_path)
    monkeypatch.undo()

    seq_len = ModelFactorySpec().max_seq_len
    inputs = {
        "input_ids": torch.randint(1, ModelFactorySpec().vocab_size, (2, seq_len)),
        "pad_mask": pad_mask(2, seq_len),
        "causal_mask": causal_mask(seq_len),
    }
    for network in networks.values():
        layers = [node for node in network.nodes.values() if isinstance(node, CausalEncoderLayer)]
        assert layers
        for layer in layers:
            manifest_path = node_state_part_dir(tmp_path, layer.object_id, str(layer.last_saved_state_id)) / "node.json"
            saved_keys = set(DEFAULT_BACKEND.read_manifest(path=manifest_path)["config"]) - {"child_node_refs"}
            assert saved_keys in (_V0_1_ENCODER_LAYER_KEYS, _V0_1_CAUSAL_POPULATION_KEYS)

        loaded = load_network(network.object_id, parts_dir=tmp_path)
        for layer in layers:
            loaded_layer = loaded.nodes[layer.name]
            assert isinstance(loaded_layer, CausalEncoderLayer)
            assert loaded_layer.norm_first is False
            assert loaded_layer.residual_dropout_p is None
            assert loaded_layer.dropout.p == pytest.approx(layer.dropout.p)
            assert loaded_layer.padding_side == "any"
            assert loaded_layer.right_padding_check == "first"
            assert loaded_layer.activation_checkpointing is False
        assert_networks_behave_identically(network, loaded, inputs, output_key="logits")


def _saved_node_manifest(parts_dir: Path, node: Node) -> dict[str, Any]:
    """Read the manifest of a node's last saved state."""

    return DEFAULT_BACKEND.read_manifest(
        path=node_state_part_dir(parts_dir, node.object_id, str(node.last_saved_state_id)) / "node.json"
    )


def test_learned_positions_survive_network_round_trip(tmp_path) -> None:
    positions = PositionalEncodingNode(name="pos", d_model=8, max_len=6, dropout_p=0.1, encoding="learned")
    network = Network(
        name="learned_positions",
        nodes={"x": InputNode(name="x", schema=[5, 8]), "pos": positions, "out": OutputNode(name="out")},
    )
    network.link("x", "pos")
    network.link("pos", "out")
    with torch.no_grad():
        assert isinstance(positions.model, torch.nn.ModuleDict)
        positions.model["position_embedding"].weight.add_(torch.randn(6, 8))

    save_network(network, parts_dir=tmp_path)
    assert _saved_node_manifest(tmp_path, positions)["weights"]["num_params"] == 6 * 8
    loaded = load_network(network.object_id, parts_dir=tmp_path)

    loaded_positions = loaded.nodes["pos"]
    assert isinstance(loaded_positions, PositionalEncodingNode)
    assert loaded_positions.encoding == "learned"
    assert isinstance(loaded_positions.model, torch.nn.ModuleDict)
    assert torch.equal(
        loaded_positions.model["position_embedding"].weight, positions.model["position_embedding"].weight
    )
    assert_networks_behave_identically(network, loaded, {"x": torch.randn(2, 5, 8)}, output_key="out")


ACCELERATORS = [
    device
    for device, available in (("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available()))
    if available
]


@pytest.mark.parametrize(
    "device", ACCELERATORS or [pytest.param("mps", marks=pytest.mark.skip(reason="needs MPS or CUDA"))]
)
def test_a_network_loads_to_another_device_with_the_tensors_it_does_not_save(tmp_path: Path, device: str) -> None:
    # Sinusoidal positions are a buffer that is not saved, next to the saved weights of a layer
    positions = PositionalEncodingNode(name="pos", d_model=8, max_len=6, dropout_p=0.0)
    network = Network(
        name="sinusoidal_positions",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "pos": positions,
            "fc": FullyConnectedNode(name="fc", in_features=8, out_features=4),
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "pos")
    network.link("pos", "fc")
    network.link("fc", "out")
    save_network(network, parts_dir=tmp_path)

    loaded = load_network(network.object_id, parts_dir=tmp_path, map_location=device)

    assert {tensor.device.type for tensor in [*loaded.parameters(), *loaded.buffers()]} == {device}
    inputs = torch.randn(2, 5, 8)
    network.eval()
    loaded.eval()
    expected = network(x=inputs)["out"]
    torch.testing.assert_close(loaded(x=inputs.to(device))["out"].cpu(), expected)


def test_frozen_weights_stay_frozen_through_saving_and_loading(tmp_path: Path) -> None:
    spec = ModelFactorySpec(vocab_size=20, d_model=8, num_heads=2, d_ff=16, max_seq_len=6, num_encoder_layers=2)
    lm = build_default_lm(spec)
    state_ids = {key: compute_node_state_id(node) for key, node in lm.nodes.items()}
    lm.nodes["text_embed"].model.requires_grad_(False)
    for name, parameter in lm.nodes["text_encoder_1"].model.named_parameters():
        parameter.requires_grad_("norm" not in name)

    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path)

    def flags(network: Network) -> dict[str, bool]:
        """Return whether each parameter of ``network`` trains, by name."""

        return {name: parameter.requires_grad for name, parameter in network.named_parameters()}

    assert flags(loaded) == flags(lm)
    assert not all(flags(loaded).values()) and any(flags(loaded).values())
    # Nodes without frozen weights save as before; freezing gives a node a new state, also the
    # head that saves the tied embedding weight
    changed = {key for key, node in lm.nodes.items() if compute_node_state_id(node) != state_ids[key]}
    assert changed == {"text_embed", "lm_head", "text_encoder_1"}


def test_positional_encodings_saved_without_encoding_load_as_sinusoidal(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = build_default_lm(ModelFactorySpec())
    positions = network.nodes["text_pos"]
    assert isinstance(positions, PositionalEncodingNode)

    # Save the way neubau 0.1.0 did: the configuration has no encoding field.
    current_config = PositionalEncodingNode.to_persisted_config

    def old_config(self: PositionalEncodingNode) -> dict[str, Any]:
        config = current_config(self)
        config.pop("encoding")
        return config

    monkeypatch.setattr(PositionalEncodingNode, "to_persisted_config", old_config)
    save_network(network, parts_dir=tmp_path)
    monkeypatch.undo()
    old_manifest = _saved_node_manifest(tmp_path, positions)
    assert set(old_manifest["config"]) == {"d_model", "max_len", "dropout_p"}
    assert old_manifest["weights"]["num_params"] == 0

    loaded = load_network(network.object_id, parts_dir=tmp_path)
    loaded_positions = loaded.nodes["text_pos"]
    assert isinstance(loaded_positions, PositionalEncodingNode)
    assert loaded_positions.encoding == "sinusoidal"
    assert loaded_positions.model is not None and loaded_positions.model.state_dict() == {}
    seq_len = ModelFactorySpec().max_seq_len
    inputs = {
        "input_ids": torch.randint(1, ModelFactorySpec().vocab_size, (2, seq_len)),
        "pad_mask": pad_mask(2, seq_len),
        "causal_mask": causal_mask(seq_len),
    }
    assert_networks_behave_identically(network, loaded, inputs, output_key="logits")

    # Saved again, the sinusoidal node records its encoding and still saves no weights.
    save_network(loaded, parts_dir=tmp_path)
    new_manifest = _saved_node_manifest(tmp_path, loaded_positions)
    assert new_manifest["config"]["encoding"] == "sinusoidal"
    assert new_manifest["weights"]["num_params"] == 0


class _PartsDir:
    """An os.PathLike that is neither a str nor a Path."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return str(self._path)


@pytest.mark.parametrize("as_parts_dir", [str, _PartsDir], ids=["str", "pathlike"])
def test_persistence_takes_parts_dir_as_str_or_pathlike(tmp_path, as_parts_dir) -> None:
    node = FullyConnectedNode(name="fc", in_features=3, out_features=2)
    network = Network(name="n", nodes={"x": InputNode(name="x", schema=[3]), "fc": node, "out": OutputNode(name="out")})
    network.link("x", "fc")
    network.link("fc", "out")
    parts_dir = as_parts_dir(tmp_path / "parts")

    save_node(node, parts_dir=parts_dir)
    assert load_node(node.object_id, parts_dir=parts_dir).state_id == node.state_id
    save_network(network, parts_dir=parts_dir)
    assert load_network(network.object_id, parts_dir=parts_dir).nodes["fc"].state_id == node.state_id
    checkpoint_id = save_checkpoint(name="c", networks={"n": network}, parts_dir=parts_dir)
    x = torch.randn(2, 3)
    loaded = load_checkpoint(checkpoint_id, parts_dir=parts_dir)
    assert torch.equal(loaded.networks["n"](x=x)["out"], network(x=x)["out"])

    assert node_part_dir(parts_dir, node.object_id) == node_part_dir(tmp_path / "parts", node.object_id)
    assert checkpoint_part_dir(parts_dir, checkpoint_id).is_dir()
