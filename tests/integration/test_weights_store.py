"""Weights lie under the digest of their contents, once for every node state that holds them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from neubau.factories import build_llama_lm
from neubau.node_types.dense import FullyConnectedNode
from neubau.persistence import load_network, load_node, node_weights_file, save_node
from neubau.persistence.backend import DEFAULT_BACKEND, stored_weights_path, weights_file
from neubau.persistence.gc import collect_unreachable_states
from neubau.persistence.nodes import compute_node_state_id, node_state_part_dir
from neubau.persistence.validation import state_dict_digest
from neubau.utils import freeze_network, make_causal_mask


def _node(name: str = "node") -> FullyConnectedNode:
    return FullyConnectedNode(name=name, in_features=3, out_features=4)


def _state(node: FullyConnectedNode) -> dict[str, torch.Tensor]:
    assert node.model is not None
    return dict(node.model.state_dict())


def _stored(parts_dir: Path) -> list[str]:
    """The names of the files in the weights store."""

    return sorted(path.name for path in (parts_dir / ".weights").iterdir())


def _manifest(parts_dir: Path, node: FullyConnectedNode, state_id: str) -> tuple[Path, dict[str, Any]]:
    path = node_state_part_dir(parts_dir, node.object_id, state_id) / "node.json"
    return path, DEFAULT_BACKEND.read_manifest(path=path)


def _change(node: FullyConnectedNode, by: float = 1.0) -> None:
    assert node.model is not None
    with torch.no_grad():
        next(node.model.parameters()).add_(by)


def test_a_nodes_weights_are_written_under_their_digest_and_its_state_holds_the_manifest_alone(tmp_path: Path) -> None:
    node = _node()
    state_id = save_node(node, parts_dir=tmp_path)
    digest = state_dict_digest(_state(node))
    assert digest is not None

    _, manifest = _manifest(tmp_path, node, state_id)
    assert manifest["weights"]["digest"] == digest
    assert manifest["weights"]["path"] == stored_weights_path(digest) == f".weights/{digest}.pt"
    assert _stored(tmp_path) == [f"{digest}.pt"]
    assert node_weights_file(node.object_id, parts_dir=tmp_path) == weights_file(tmp_path, digest)
    state_path = node_state_part_dir(tmp_path, node.object_id, state_id)
    assert [path.name for path in state_path.iterdir()] == ["node.json"]


def test_freezing_a_saved_node_writes_a_new_state_and_no_second_copy_of_its_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = _node()
    trainable_state = save_node(node, parts_dir=tmp_path)
    stored = _stored(tmp_path)
    written: list[Path] = []
    write = DEFAULT_BACKEND.write_atomic_state_dict

    def recorded(*, path: Path, state_dict: dict[str, Any]) -> None:
        written.append(path)
        write(path=path, state_dict=state_dict)

    monkeypatch.setattr(DEFAULT_BACKEND, "write_atomic_state_dict", recorded)
    assert node.model is not None
    node.model.requires_grad_(False)

    frozen_state = save_node(node, parts_dir=tmp_path)

    assert frozen_state != trainable_state
    assert not written and _stored(tmp_path) == stored
    files = {
        node_weights_file(node.object_id, parts_dir=tmp_path, state_id=state)
        for state in (trainable_state, frozen_state)
    }
    assert len(files) == 1
    # Each state loads as it was saved: the same weights, training or not
    for state, trains in ((trainable_state, True), (frozen_state, False)):
        loaded = load_node(node.object_id, parts_dir=tmp_path, state_id=state)
        assert loaded.model is not None
        assert all(parameter.requires_grad is trains for parameter in loaded.model.parameters())
        for name, value in _state(node).items():
            assert torch.equal(loaded.model.state_dict()[name], value)


def test_a_model_frozen_after_its_first_save_is_saved_again_without_its_weights(tmp_path: Path) -> None:
    config: dict[str, Any] = dict(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = build_llama_lm(**config).eval()
    model.save(parts_dir=tmp_path)
    trainable_state = model.last_saved_state_id
    stored = {path.name: path.stat().st_mtime_ns for path in (tmp_path / ".weights").iterdir()}
    assert stored

    freeze_network(model).save(parts_dir=tmp_path)
    frozen_state = model.last_saved_state_id

    # New states of the network and of every node with weights, and the files of the first save
    assert trainable_state is not None and frozen_state not in (None, trainable_state)
    assert {path.name: path.stat().st_mtime_ns for path in (tmp_path / ".weights").iterdir()} == stored
    assert not list(tmp_path.glob(".nodes/*/states/*/weights.pt"))
    loaded = load_network(model.object_id, parts_dir=tmp_path).eval()
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    tokens = torch.randint(0, 50, (2, 8))
    inputs = {"input_ids": tokens, "pad_mask": torch.zeros(2, 8, dtype=torch.bool), "causal_mask": make_causal_mask(8)}
    assert torch.equal(loaded(**inputs)["logits"], model(**inputs)["logits"])
    # The first state is still there and trains
    before = load_network(model.object_id, parts_dir=tmp_path, state_id=trainable_state)
    assert all(parameter.requires_grad for parameter in before.parameters())


def test_nodes_with_equal_weights_share_one_file(tmp_path: Path) -> None:
    node = _node("first")
    twin = _node("second")
    assert node.model is not None and twin.model is not None
    twin.model.load_state_dict(node.model.state_dict())
    assert twin.object_id != node.object_id

    save_node(node, parts_dir=tmp_path)
    save_node(twin, parts_dir=tmp_path)

    assert len(_stored(tmp_path)) == 1
    assert node_weights_file(node.object_id, parts_dir=tmp_path) == node_weights_file(
        twin.object_id, parts_dir=tmp_path
    )
    # Each trains on as a node of its own
    _change(twin)
    save_node(twin, parts_dir=tmp_path)
    assert len(_stored(tmp_path)) == 2
    assert torch.equal(_state(load_node(node.object_id, parts_dir=tmp_path))["weight"], _state(node)["weight"])


def test_pruned_states_take_their_weights_with_them_unless_another_state_holds_them(tmp_path: Path) -> None:
    node = _node("first")
    twin = _node("second")
    assert node.model is not None and twin.model is not None
    twin.model.load_state_dict(node.model.state_dict())
    save_node(node, parts_dir=tmp_path, keep_n_previous_states=0)
    save_node(twin, parts_dir=tmp_path, keep_n_previous_states=0)
    shared = _stored(tmp_path)

    # The first node's old state goes, and its weights stay for the second node
    _change(node)
    save_node(node, parts_dir=tmp_path, keep_n_previous_states=0)
    assert len(_stored(tmp_path)) == 2 and set(shared) < set(_stored(tmp_path))

    # Once no state holds them, they go too
    _change(twin, by=2.0)
    save_node(twin, parts_dir=tmp_path, keep_n_previous_states=0)
    stored = _stored(tmp_path)
    assert len(stored) == 2 and not set(shared) & set(stored)
    for saved in (node, twin):
        loaded = load_node(saved.object_id, parts_dir=tmp_path)
        assert torch.equal(_state(loaded)["weight"], _state(saved)["weight"])


def test_collecting_removes_what_an_interrupted_write_left_and_nothing_else(tmp_path: Path) -> None:
    node = _node()
    save_node(node, parts_dir=tmp_path)
    (stored,) = _stored(tmp_path)
    store = tmp_path / ".weights"
    (store / f".{stored}.tmp-abc123").write_bytes(b"half a file")
    (store / "notes.txt").write_text("not a weight file", encoding="utf-8")

    collect_unreachable_states(tmp_path)

    assert _stored(tmp_path) == sorted([stored, "notes.txt"])


@pytest.mark.parametrize("damage", ["truncated", "other weights"])
def test_a_damaged_file_is_written_again_when_a_new_state_refers_to_it(tmp_path: Path, damage: str) -> None:
    node = _node()
    save_node(node, parts_dir=tmp_path)
    path = node_weights_file(node.object_id, parts_dir=tmp_path)
    assert path is not None
    if damage == "truncated":
        path.write_bytes(b"truncated")
    else:
        DEFAULT_BACKEND.write_state_dict(
            path=path, state_dict={k: torch.zeros_like(v) for k, v in _state(node).items()}
        )
    assert node.model is not None
    node.model.requires_grad_(False)

    frozen_state = save_node(node, parts_dir=tmp_path)

    assert node_weights_file(node.object_id, parts_dir=tmp_path, state_id=frozen_state) == path
    loaded = load_node(node.object_id, parts_dir=tmp_path)
    for name, value in _state(node).items():
        assert torch.equal(_state(loaded)[name], value)


def test_a_failed_save_leaves_no_weights_of_the_state_it_did_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = _node()
    save_node(node, parts_dir=tmp_path)
    stored = _stored(tmp_path)
    _change(node)

    def fail(*, path: Path, payload: dict[str, Any]) -> None:
        raise OSError("injected manifest write failure")

    monkeypatch.setattr(DEFAULT_BACKEND, "write_atomic_manifest", fail)
    with pytest.raises(OSError, match="injected"):
        save_node(node, parts_dir=tmp_path)

    assert _stored(tmp_path) == stored
    # A state that only changes what trains fails the same way, and the weights it shares stay
    monkeypatch.undo()
    reloaded = load_node(node.object_id, parts_dir=tmp_path)
    assert reloaded.model is not None
    reloaded.model.requires_grad_(False)
    monkeypatch.setattr(DEFAULT_BACKEND, "write_atomic_manifest", fail)
    with pytest.raises(OSError, match="injected"):
        save_node(reloaded, parts_dir=tmp_path)
    assert _stored(tmp_path) == stored


def test_a_manifest_cannot_name_the_file_of_other_weights(tmp_path: Path) -> None:
    node, other = _node("first"), _node("second")
    state_id = save_node(node, parts_dir=tmp_path)
    save_node(other, parts_dir=tmp_path)
    other_digest = state_dict_digest(_state(other))
    assert other_digest is not None
    path, manifest = _manifest(tmp_path, node, state_id)
    manifest["weights"]["path"] = stored_weights_path(other_digest)
    DEFAULT_BACKEND.write_manifest(path=path, payload=manifest)

    with pytest.raises(ValueError, match="weight path must be 'weights.pt' or"):
        load_node(node.object_id, parts_dir=tmp_path)
    with pytest.raises(ValueError, match="weight path"):
        node_weights_file(node.object_id, parts_dir=tmp_path)


def test_a_state_with_its_weights_in_its_own_directory_still_loads_and_stays_where_it_is(tmp_path: Path) -> None:
    # As development versions between 0.3.0 and this one wrote them: the digest of the contents,
    # and the file beside the manifest
    node = _node()
    state_id = save_node(node, parts_dir=tmp_path)
    stored = node_weights_file(node.object_id, parts_dir=tmp_path)
    assert stored is not None
    path, manifest = _manifest(tmp_path, node, state_id)
    own = path.parent / "weights.pt"
    stored.rename(own)
    manifest["weights"]["path"] = "weights.pt"
    DEFAULT_BACKEND.write_manifest(path=path, payload=manifest)
    assert _stored(tmp_path) == []

    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert loaded.last_saved_state_id == state_id == compute_node_state_id(loaded)
    assert node_weights_file(node.object_id, parts_dir=tmp_path) == own
    for name, value in _state(node).items():
        assert torch.equal(_state(loaded)[name], value)
    # Saved again it is the state that is there, and collecting leaves its file alone
    assert save_node(loaded, parts_dir=tmp_path) == state_id
    collect_unreachable_states(tmp_path)
    assert own.is_file() and _stored(tmp_path) == []
    # A new state of these weights writes them to the store
    assert loaded.model is not None
    loaded.model.requires_grad_(False)
    frozen_state = save_node(loaded, parts_dir=tmp_path)
    assert frozen_state != state_id and len(_stored(tmp_path)) == 1
