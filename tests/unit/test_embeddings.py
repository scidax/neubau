from __future__ import annotations

import pytest
import torch

from neubau import Network
from neubau.node_types import WILDCARD_DIM, InputNode, OutputNode, PositionalEncodingNode

D_MODEL, MAX_LEN = 8, 5


def _positions_network(positions: PositionalEncodingNode, seq_len: int) -> Network:
    network = Network(
        name="positions",
        nodes={
            "x": InputNode(name="x", schema=[seq_len, D_MODEL]),
            "pos": positions,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "pos")
    network.link("pos", "out")
    return network


def test_input_longer_than_max_len_is_rejected_when_called() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN)
    assert positions(torch.randn(2, MAX_LEN, D_MODEL))[0].shape == (2, MAX_LEN, D_MODEL)

    expected = r"PositionalEncodingNode 'pos' encodes at most max_len=5 positions, got an input of length 6"
    with pytest.raises(ValueError, match=expected):
        positions(torch.randn(2, MAX_LEN + 1, D_MODEL))

    # A wildcard length passes graph validation, so the runtime check is what catches it.
    network = _positions_network(positions, WILDCARD_DIM)
    assert network(x=torch.randn(2, 3, D_MODEL))["out"].shape == (2, 3, D_MODEL)
    with pytest.raises(ValueError, match=expected):
        network(x=torch.randn(2, MAX_LEN + 1, D_MODEL))


def test_schema_longer_than_max_len_is_rejected_with_the_same_message() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN)
    expected = r"PositionalEncodingNode 'pos' encodes at most max_len=5 positions, got an input of length 7"
    with pytest.raises(ValueError, match=expected):
        positions.configure_from_schema([MAX_LEN + 2, D_MODEL])

    network = _positions_network(positions, MAX_LEN + 2)
    with pytest.raises(ValueError, match=expected):
        network(x=torch.randn(2, MAX_LEN + 2, D_MODEL))
