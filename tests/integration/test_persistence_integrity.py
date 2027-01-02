from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pytest
import torch

from neubau import Network
from neubau.constants import NODE_PART_FORMAT, NODE_WEIGHTS_BACKEND_FORMAT, SERIALIZED_DIGEST_WEIGHTS_FORMAT
from neubau.node_types import FullyConnectedNode, InputNode, OutputNode
from neubau.persistence import (
    load_checkpoint,
    load_network,
    load_node,
    save_checkpoint,
    save_network,
    save_node,
)
from neubau.persistence.backend import (
    DEFAULT_BACKEND,
    read_current_state_id,
)
from neubau.persistence.checkpoints import (
    checkpoint_part_dir,
    checkpoint_state_part_dir,
)
import neubau.persistence.checkpoints as persistence_checkpoints
from neubau.persistence.gc import collect_unreachable_states
from neubau.persistence.networks import network_state_part_dir
import neubau.persistence.networks as persistence_networks
from neubau.persistence.nodes import node_part_dir, node_state_part_dir, node_weights_file
import neubau.persistence.nodes as persistence_nodes
from neubau.persistence.validation import serialized_state_dict_digest, state_dict_digest


StoreName = Literal["nodes", "networks", "checkpoints"]


def _network() -> Network:
    network = Network(
        name="integrity",
        nodes={
            "input": InputNode(name="input", schema=[3]),
            "hidden": FullyConnectedNode(name="hidden", in_features=3, out_features=2),
            "output": OutputNode(name="output"),
        },
    )
    network.link("input", "hidden")
    network.link("hidden", "output")
    return network


def _saved_bundle(tmp_path: Path) -> tuple[str, Network, FullyConnectedNode]:
    network = _network()
    checkpoint_id = save_checkpoint(
        name="integrity",
        networks={"main": network},
        parts_dir=tmp_path,
        keep_n_previous_states=0,
    )
    node = network.nodes["hidden"]
    assert isinstance(node, FullyConnectedNode)
    return checkpoint_id, network, node


def _manifest_path(
    tmp_path: Path,
    store_name: StoreName,
    checkpoint_id: str,
    network: Network,
    node: FullyConnectedNode,
) -> Path:
    if store_name == "checkpoints":
        state_id = read_current_state_id(checkpoint_part_dir(tmp_path, checkpoint_id), object_id=checkpoint_id)
        return checkpoint_state_part_dir(tmp_path, checkpoint_id, state_id) / "checkpoint.json"
    if store_name == "networks":
        assert network.last_saved_state_id is not None
        return network_state_part_dir(tmp_path, network.object_id, network.last_saved_state_id) / "network.json"
    assert node.last_saved_state_id is not None
    return node_state_part_dir(tmp_path, node.object_id, node.last_saved_state_id) / "node.json"


def test_node_load_rejects_tampered_weights_before_class_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    assert node.model is not None
    wrong_state = {key: torch.zeros_like(value) for key, value in node.model.state_dict().items()}
    DEFAULT_BACKEND.write_state_dict(path=_weights_path(tmp_path, node, state_id), state_dict=wrong_state)

    def fail_import(import_path: str) -> type[Any]:
        raise AssertionError(f"class import occurred for {import_path}")

    monkeypatch.setattr(persistence_nodes, "_import_class", fail_import)

    with pytest.raises(ValueError, match="weight digest mismatch"):
        load_node(node.object_id, parts_dir=tmp_path)


def test_node_class_import_accepts_node_subclasses() -> None:
    import_path = f"{FullyConnectedNode.__module__}.{FullyConnectedNode.__qualname__}"
    assert persistence_nodes._import_class(import_path) is FullyConnectedNode


@pytest.mark.parametrize(
    "import_path",
    ["subprocess.Popen", "os.system", "neubau.network.Network", "neubau.node_types.dense.MissingNode"],
)
def test_node_class_import_rejects_paths_that_are_not_node_classes(import_path: str) -> None:
    with pytest.raises(ValueError, match="Node subclass|Cannot import class"):
        persistence_nodes._import_class(import_path)


def _rewrite_node_format(tmp_path: Path, node: FullyConnectedNode, state_id: str, node_format: str) -> None:
    manifest_path = node_state_part_dir(tmp_path, node.object_id, state_id) / "node.json"
    manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    assert manifest["format"] == NODE_PART_FORMAT
    manifest["format"] = node_format
    DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)


def test_node_files_written_by_neubau_0_1_0_still_load(tmp_path: Path) -> None:
    # 0.1.0 wrote the same content under the marker neubau.node.v1; the marker is not part
    # of the state id.
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    _rewrite_node_format(tmp_path, node, state_id, "neubau.node.v1")

    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert loaded.state_id == state_id
    assert loaded.model is not None and node.model is not None
    for key, value in node.model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[key], value)


@contextmanager
def _writing_weights_as_neubau_0_3_0() -> Iterator[None]:
    # 0.3.0 recorded a digest of the weights as torch.save serialises them, under the format
    # torch.state_dict.v1, and worked out the state ID from that digest
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(persistence_nodes, "state_dict_digest", serialized_state_dict_digest)
        patch.setattr(persistence_nodes, "NODE_WEIGHTS_BACKEND_FORMAT", SERIALIZED_DIGEST_WEIGHTS_FORMAT)
        # and kept the weights in the state's own directory
        patch.setattr(persistence_nodes, "stored_weights_path", lambda digest: "weights.pt")
        yield


def _node_manifest(parts_dir: Path, node: Any, state_id: str) -> dict[str, Any]:
    return DEFAULT_BACKEND.read_manifest(path=node_state_part_dir(parts_dir, node.object_id, state_id) / "node.json")


def _weights_entry(parts_dir: Path, node: Any, state_id: str) -> dict[str, Any]:
    return dict(_node_manifest(parts_dir, node, state_id)["weights"])


def _weights_path(parts_dir: Path, node: Any, state_id: str) -> Path:
    path = node_weights_file(node.object_id, parts_dir=parts_dir, state_id=state_id)
    assert path is not None and path.is_file()
    return path


def test_node_weights_are_saved_with_a_digest_of_their_contents(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    assert node.model is not None

    weights = _weights_entry(tmp_path, node, state_id)

    assert weights["format"] == NODE_WEIGHTS_BACKEND_FORMAT == "torch.state_dict.v2"
    assert weights["digest"] == state_dict_digest(dict(node.model.state_dict()))


def test_node_files_with_the_weight_digest_of_neubau_0_3_0_still_load(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    with _writing_weights_as_neubau_0_3_0():
        state_id = save_node(node, parts_dir=tmp_path)
    assert _weights_entry(tmp_path, node, state_id)["format"] == "torch.state_dict.v1"

    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert loaded.last_saved_state_id == state_id
    assert loaded.model is not None and node.model is not None
    for key, value in node.model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[key], value)

    # Saved again, the same weights get a state of the current format, which follows the old one
    new_state_id = save_node(loaded, parts_dir=tmp_path)
    assert new_state_id != state_id
    assert _weights_entry(tmp_path, loaded, new_state_id)["format"] == NODE_WEIGHTS_BACKEND_FORMAT
    assert _node_manifest(tmp_path, loaded, new_state_id)["history"]["parent"]["state_id"] == state_id
    reloaded = load_node(node.object_id, parts_dir=tmp_path)
    assert reloaded.last_saved_state_id == new_state_id
    assert reloaded.model is not None
    for key, value in node.model.state_dict().items():
        assert torch.equal(reloaded.model.state_dict()[key], value)


def test_a_checkpoint_of_neubau_0_3_0_is_loaded_and_saved_in_the_current_format(tmp_path: Path) -> None:
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    with _writing_weights_as_neubau_0_3_0():
        checkpoint_id, network, node = _saved_bundle(old_dir)
    assert _weights_entry(old_dir, node, str(node.last_saved_state_id))["format"] == "torch.state_dict.v1"

    loaded = load_checkpoint(checkpoint_id, parts_dir=old_dir)
    save_checkpoint(
        name="integrity",
        networks=loaded.networks,
        parts_dir=new_dir,
        checkpoint_object_id=checkpoint_id,
        metadata=loaded.metadata,
        phase=loaded.phase,
    )

    resaved = load_checkpoint(checkpoint_id, parts_dir=new_dir).networks["main"]
    hidden = resaved.nodes["hidden"]
    assert _weights_entry(new_dir, hidden, str(hidden.last_saved_state_id))["format"] == NODE_WEIGHTS_BACKEND_FORMAT
    inputs = torch.randn(4, 3)
    assert torch.equal(resaved(input=inputs)["output"], network(input=inputs)["output"])


def test_changed_weights_in_a_file_of_neubau_0_3_0_are_refused_with_what_the_digest_depends_on(
    tmp_path: Path,
) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    with _writing_weights_as_neubau_0_3_0():
        state_id = save_node(node, parts_dir=tmp_path)
    assert node.model is not None
    wrong_state = {key: torch.zeros_like(value) for key, value in node.model.state_dict().items()}
    assert _weights_entry(tmp_path, node, state_id)["path"] == "weights.pt"
    DEFAULT_BACKEND.write_state_dict(path=_weights_path(tmp_path, node, state_id), state_dict=wrong_state)

    with pytest.raises(ValueError, match="weight digest mismatch.*depends on the build of PyTorch"):
        load_node(node.object_id, parts_dir=tmp_path)


def test_node_load_refuses_a_weight_format_it_does_not_read(tmp_path: Path) -> None:
    # The weights' format is no part of the state ID, like the node's
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    manifest_path = node_state_part_dir(tmp_path, node.object_id, state_id) / "node.json"
    manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    manifest["weights"]["format"] = "torch.state_dict.v9"
    DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)

    with pytest.raises(ValueError, match=r"weight format mismatch: expected one of .*got 'torch.state_dict.v9'"):
        load_node(node.object_id, parts_dir=tmp_path)


def test_node_load_refuses_a_format_it_does_not_read(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    _rewrite_node_format(tmp_path, node, state_id, "neubau.node.v4")

    with pytest.raises(ValueError, match="format mismatch.*newer neubau version"):
        load_node(node.object_id, parts_dir=tmp_path)


def test_node_load_rejects_noncanonical_weight_path(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    manifest_path = node_state_part_dir(tmp_path, node.object_id, state_id) / "node.json"
    manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    manifest["weights"]["path"] = "../weights.pt"
    DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)

    with pytest.raises(ValueError, match="weight path"):
        load_node(node.object_id, parts_dir=tmp_path)


def test_node_load_rejects_manifest_symlink_escape(tmp_path: Path) -> None:
    node = FullyConnectedNode(name="node", in_features=3, out_features=2)
    state_id = save_node(node, parts_dir=tmp_path)
    manifest_path = node_state_part_dir(tmp_path, node.object_id, state_id) / "node.json"
    outside_manifest = tmp_path / "outside-node.json"
    outside_manifest.write_bytes(manifest_path.read_bytes())
    manifest_path.unlink()
    manifest_path.symlink_to(outside_manifest)

    with pytest.raises(ValueError, match="escapes root"):
        load_node(node.object_id, parts_dir=tmp_path)


@pytest.mark.parametrize("store_name", ["nodes", "networks", "checkpoints"])
def test_load_rejects_manifest_content_hash_mismatch(
    tmp_path: Path,
    store_name: StoreName,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_id, network, node = _saved_bundle(tmp_path)
    manifest_path = _manifest_path(tmp_path, store_name, checkpoint_id, network, node)
    manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    manifest["metadata"] = {"tampered": True}
    DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)

    if store_name == "nodes":
        monkeypatch.setattr(
            persistence_nodes,
            "_import_class",
            lambda path: pytest.fail(f"imported node class {path}"),
        )
        with pytest.raises(ValueError, match="content hash mismatch"):
            load_node(node.object_id, parts_dir=tmp_path)
        return
    elif store_name == "networks":
        monkeypatch.setattr(
            persistence_networks,
            "load_node",
            lambda *args, **kwargs: pytest.fail("loaded network dependency"),
        )
        with pytest.raises(ValueError, match="content hash mismatch"):
            load_network(network.object_id, parts_dir=tmp_path)
        return
    else:
        monkeypatch.setattr(
            persistence_checkpoints,
            "load_network",
            lambda *args, **kwargs: pytest.fail("loaded checkpoint dependency"),
        )
        with pytest.raises(ValueError, match="content hash mismatch"):
            load_checkpoint(checkpoint_id, parts_dir=tmp_path)


def test_network_load_rejects_unsafe_node_reference(tmp_path: Path) -> None:
    network = _network()
    state_id = save_network(network, parts_dir=tmp_path)
    manifest_path = network_state_part_dir(tmp_path, network.object_id, state_id) / "network.json"
    manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
    manifest["nodes"]["hidden"]["object_id"] = "../escape"
    DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)

    with pytest.raises(ValueError, match="object_id"):
        load_network(network.object_id, parts_dir=tmp_path)


@pytest.mark.parametrize("store_name", ["nodes", "networks", "checkpoints"])
@pytest.mark.parametrize("corruption", ["format", "object_id", "content", "missing", "malformed"])
def test_gc_aborts_all_deletion_for_invalid_retained_manifest(
    tmp_path: Path, store_name: StoreName, corruption: str
) -> None:
    checkpoint_id, network, node = _saved_bundle(tmp_path)
    orphan_state_id = "0" * 64
    assert orphan_state_id != node.last_saved_state_id
    orphan_path = node_part_dir(tmp_path, node.object_id) / "states" / orphan_state_id
    orphan_path.mkdir()
    manifest_path = _manifest_path(tmp_path, store_name, checkpoint_id, network, node)

    if corruption == "missing":
        manifest_path.unlink()
    elif corruption == "malformed":
        manifest_path.write_text("{not-json", encoding="utf-8")
    else:
        manifest = DEFAULT_BACKEND.read_manifest(path=manifest_path)
        if corruption == "format":
            manifest["format"] = "unsupported"
        elif corruption == "object_id":
            manifest["object_id"] = "wrong-object"
        else:
            manifest["metadata"] = {"tampered": True}
        DEFAULT_BACKEND.write_manifest(path=manifest_path, payload=manifest)

    with pytest.raises((OSError, ValueError)):
        collect_unreachable_states(tmp_path)

    assert orphan_path.exists()
