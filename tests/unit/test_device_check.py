from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import io
import re
from unittest import mock

import pytest
import torch

from helpers import dense_network
from neubau import Network
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.node_types import CompositeNode, FullyConnectedNode, InputNode, OutputNode
from neubau.utils import make_causal_mask

META = torch.device("meta")
SPEC = ModelFactorySpec(num_encoder_layers=2)


@contextlib.contextmanager
def _device_reads() -> Iterator[list[str]]:
    """Record the name of the network each time its ``device`` walks its nodes."""

    reads: list[str] = []
    original = vars(Network)["device"]

    def read(network: Network) -> torch.device | None:
        reads.append(network.name)
        return original.fget(network)

    with mock.patch.object(Network, "device", property(read)):
        yield reads


def _features(device: torch.device | str = "cpu") -> torch.Tensor:
    return torch.randn(2, 4, device=device)


def _mismatch(expected: str) -> str:
    return re.escape(f"Network.forward for network 'dense': input 'features' is on cpu, expected {expected}")


def test_forward_works_out_the_device_once() -> None:
    network = dense_network()

    with _device_reads() as reads, torch.no_grad():
        for _ in range(3):
            network(features=_features())

    assert reads == ["dense"]


@pytest.mark.parametrize(
    "build",
    [
        lambda: build_default_lm(SPEC),
        lambda: build_moe_lm(MoeFactorySpec(base=SPEC)),
        lambda: build_population_lm(PopulationFactorySpec(base=SPEC)),
    ],
    ids=["default", "moe", "population"],
)
def test_forward_passes_of_language_models_leave_the_device_worked_out(build: Callable[[], Network]) -> None:
    torch.manual_seed(0)
    lm = build().eval()
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len)),
        "pad_mask": torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    with torch.no_grad():
        lm(**inputs)

        with _device_reads() as reads:
            for _ in range(3):
                lm(**inputs)

    assert reads == []


def test_moving_the_network_is_seen() -> None:
    network = dense_network()
    network(features=_features())

    network.to(META)
    with pytest.raises(ValueError, match=_mismatch("meta")):
        network(features=_features())
    assert network(features=_features(META))["output"].device == META

    network.to_empty(device="cpu")
    assert network(features=_features())["output"].device == torch.device("cpu")


def test_a_node_moved_on_its_own_is_seen() -> None:
    network = dense_network()
    network(features=_features())

    network.nodes["head"].to(META)

    with pytest.raises(ValueError, match="has nodes on multiple devices"):
        network(features=_features())


def test_a_shared_node_moved_through_another_network_is_seen() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    first = Network(
        name="first",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "shared": shared,
            "head": FullyConnectedNode(name="head", in_features=4, out_features=2),
            "out": OutputNode(name="out"),
        },
    )
    first.link("x", "shared")
    first.link("shared", "head")
    first.link("head", "out")
    second = Network(
        name="second",
        nodes={"x": InputNode(name="x", schema=[4]), "shared": shared, "out": OutputNode(name="out")},
    )
    second.link("x", "shared")
    second.link("shared", "out")
    first(x=_features())

    second.to(META)

    with pytest.raises(ValueError, match="'first' has nodes on multiple devices"):
        first(x=_features())


@pytest.mark.parametrize(
    "move",
    [
        lambda composite: composite.to(META),
        lambda composite: composite.network.to(META),
        lambda composite: composite.network.nodes["hidden"].to(META),
    ],
    ids=["composite", "internal network", "internal node"],
)
def test_a_move_inside_a_composite_node_is_seen(move: Callable[[CompositeNode], object]) -> None:
    network = dense_network()
    composite = network.lock("block", ["hidden", "relu"])
    network(features=_features())

    move(composite)

    with pytest.raises(ValueError, match="'dense' has nodes on multiple devices"):
        network(features=_features())


def test_a_node_added_on_another_device_is_seen() -> None:
    network = dense_network()
    network(features=_features())

    network.add_node("spare", FullyConnectedNode(name="spare", in_features=4, out_features=4).to(META))

    with pytest.raises(ValueError, match="has nodes on multiple devices"):
        network(features=_features())


@pytest.mark.parametrize(
    "move",
    [
        lambda network: [node.model.to(META) for node in network.nodes.values() if node.model is not None],
        lambda network: network.load_state_dict(
            {name: tensor.to(META) for name, tensor in network.state_dict().items()}, assign=True
        ),
    ],
    ids=["node modules", "assigned parameters"],
)
def test_tensors_moved_directly_through_pytorch_raise_no_false_mismatch(move: Callable[[Network], object]) -> None:
    network = dense_network()
    network(features=_features())

    move(network)

    # The network works its device out again before it raises, so inputs on the new device run.
    assert network.device == META
    assert network(features=_features(META))["output"].device == META
    with pytest.raises(ValueError, match=_mismatch("meta")):
        network(features=_features())


def test_a_network_loaded_onto_another_device_checks_against_that_device() -> None:
    network = dense_network()
    network(features=_features())
    buffer = io.BytesIO()
    torch.save(network, buffer)
    buffer.seek(0)

    loaded = torch.load(buffer, map_location="meta", weights_only=False)

    with pytest.raises(ValueError, match=_mismatch("meta")):
        loaded(features=_features())
    assert loaded(features=_features(META))["output"].device == META
