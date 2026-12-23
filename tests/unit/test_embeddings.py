from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from neubau import Network
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import WILDCARD_DIM, EmbeddingNode, InputNode, OutputNode, PositionalEncodingNode

D_MODEL, MAX_LEN = 8, 5
GPT2_LAYOUT: dict[str, Any] = {
    "norm_first": True,
    "activation": "gelu_tanh",
    "positional_encoding": "learned",
    "embedding_scale": False,
}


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


def _position_table(positions: PositionalEncodingNode) -> torch.Tensor:
    assert isinstance(positions.model, torch.nn.ModuleDict)
    return positions.model["position_embedding"].weight


@pytest.mark.parametrize("encoding", ["sinusoidal", "learned"])
def test_input_longer_than_max_len_is_rejected_when_called(encoding: str) -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, encoding=encoding)
    assert positions(torch.randn(2, MAX_LEN, D_MODEL))[0].shape == (2, MAX_LEN, D_MODEL)

    expected = r"PositionalEncodingNode 'pos' encodes at most max_len=5 positions, got an input of length 6"
    with pytest.raises(ValueError, match=expected):
        positions(torch.randn(2, MAX_LEN + 1, D_MODEL))

    # A wildcard length passes graph validation, so the runtime check is what catches it.
    network = _positions_network(positions, WILDCARD_DIM)
    assert network(x=torch.randn(2, 3, D_MODEL))["out"].shape == (2, 3, D_MODEL)
    with pytest.raises(ValueError, match=expected):
        network(x=torch.randn(2, MAX_LEN + 1, D_MODEL))


@pytest.mark.parametrize("encoding", ["sinusoidal", "learned"])
def test_schema_longer_than_max_len_is_rejected_with_the_same_message(encoding: str) -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, encoding=encoding)
    expected = r"PositionalEncodingNode 'pos' encodes at most max_len=5 positions, got an input of length 7"
    with pytest.raises(ValueError, match=expected):
        positions.configure_from_schema([MAX_LEN + 2, D_MODEL])

    network = _positions_network(positions, MAX_LEN + 2)
    with pytest.raises(ValueError, match=expected):
        network(x=torch.randn(2, MAX_LEN + 2, D_MODEL))


def test_sinusoidal_positions_are_the_fixed_table_and_save_no_state() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, dropout_p=0.1)
    assert positions.model is not None
    positions.model.eval()
    x = torch.randn(2, 4, D_MODEL)

    # The table of the original Transformer: sin on even, cos on odd features.
    position = torch.arange(MAX_LEN, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, D_MODEL, 2, dtype=torch.float32) * (-math.log(10000.0) / D_MODEL))
    table = torch.zeros(MAX_LEN, D_MODEL)
    table[:, 0::2] = torch.sin(position * div_term)
    table[:, 1::2] = torch.cos(position * div_term)

    assert positions.encoding == "sinusoidal"
    assert torch.equal(positions(x)[0], x + table[:4])
    assert positions.trainable is False
    assert list(positions.model.parameters()) == []
    assert positions.model.state_dict() == {}


def test_learned_positions_equal_an_embedding_lookup_of_positions() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, dropout_p=0.1, encoding="learned")
    assert positions.model is not None
    positions.model.eval()
    reference = torch.nn.Embedding(MAX_LEN, D_MODEL)
    reference.load_state_dict({"weight": _position_table(positions).detach()})
    x = torch.randn(2, 4, D_MODEL)

    assert torch.equal(positions(x)[0], x + reference(torch.arange(4)))
    assert positions.trainable is True
    assert set(positions.model.state_dict()) == {"position_embedding.weight"}
    assert _position_table(positions).shape == (MAX_LEN, D_MODEL)


def test_learned_positions_train_only_the_rows_they_use() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, encoding="learned")
    positions(torch.randn(2, 3, D_MODEL))[0].square().sum().backward()

    gradient = _position_table(positions).grad
    assert gradient is not None
    assert bool((gradient[:3] != 0).any(dim=-1).all())
    assert torch.equal(gradient[3:], torch.zeros(MAX_LEN - 3, D_MODEL))


def test_learned_positions_start_from_gpt2_initialisation() -> None:
    torch.manual_seed(0)
    positions = PositionalEncodingNode(name="pos", d_model=64, max_len=1024, encoding="learned")
    table = _position_table(positions).detach()

    assert abs(float(table.mean())) < 1e-3
    assert float(table.std()) == pytest.approx(0.02, rel=0.02)


def test_learned_positions_apply_dropout_after_the_addition() -> None:
    positions = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, dropout_p=1.0, encoding="learned")
    assert positions.model is not None
    positions.model.train()
    assert torch.equal(positions(torch.randn(2, 4, D_MODEL))[0], torch.zeros(2, 4, D_MODEL))


def test_encoding_is_persisted_config_and_defaults_to_sinusoidal_for_old_payloads() -> None:
    learned = PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, encoding="learned")
    config = learned.to_persisted_config()
    assert config == {"d_model": D_MODEL, "max_len": MAX_LEN, "dropout_p": 0.0, "encoding": "learned"}
    assert PositionalEncodingNode.from_persisted_config(name="pos", payload=config).encoding == "learned"

    # Configuration as saved by NEUBAU 0.1.0, before encoding existed.
    old_payload = {"d_model": D_MODEL, "max_len": MAX_LEN, "dropout_p": 0.1}
    restored = PositionalEncodingNode.from_persisted_config(name="pos", payload=old_payload)
    assert restored.encoding == "sinusoidal"
    assert restored.model is not None and restored.model.state_dict() == {}


def test_unknown_positional_encoding_is_rejected() -> None:
    expected = r"encoding must be one of \['sinusoidal', 'learned', 'none'\], got 'rotary'"
    with pytest.raises(ValueError, match=expected):
        PositionalEncodingNode(name="pos", d_model=D_MODEL, max_len=MAX_LEN, encoding="rotary")


def test_embedding_trains_every_token_by_default() -> None:
    torch.manual_seed(0)
    node = EmbeddingNode(name="emb", vocab_size=6, d_model=4)
    assert node.padding_idx is None
    assert isinstance(node.model, torch.nn.Embedding)
    weight = node.model.weight
    assert float(weight[0].detach().abs().sum()) > 0

    node(torch.tensor([[0, 1, 0]]))[0].sum().backward()
    assert weight.grad is not None
    assert float(weight.grad[0].abs().sum()) > 0


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("padding_idx", [None, 0])
def test_embedding_starts_from_pytorchs_draw_divided_by_the_root_of_the_width(
    scale: bool, padding_idx: int | None
) -> None:
    torch.manual_seed(0)
    reference = torch.nn.Embedding(2000, 64, padding_idx=padding_idx)
    next_draw = torch.rand(3)

    torch.manual_seed(0)
    node = EmbeddingNode(name="emb", vocab_size=2000, d_model=64, padding_idx=padding_idx, scale=scale)
    assert torch.equal(torch.rand(3), next_draw)
    assert isinstance(node.model, torch.nn.Embedding)
    weight = node.model.weight.detach()
    assert torch.equal(weight, reference.weight.detach() / 8.0)
    assert float(weight[1:].std()) == pytest.approx(64**-0.5, rel=0.02)
    assert node.model.weight.requires_grad


@pytest.mark.parametrize("layout", [{}, GPT2_LAYOUT], ids=["default", "gpt2"])
def test_the_first_loss_of_a_tied_language_model_stays_moderate(layout: dict[str, Any]) -> None:
    vocab_size, seq_len, d_model = 1000, 16, 256
    torch.manual_seed(0)
    spec = ModelFactorySpec(
        vocab_size=vocab_size, d_model=d_model, num_heads=4, d_ff=1024, max_seq_len=seq_len, **layout
    )
    network = build_default_lm(spec)
    network.eval()
    tokens = torch.randint(0, vocab_size, (8, seq_len + 1))
    with torch.no_grad():
        logits = network(
            input_ids=tokens[:, :-1],
            pad_mask=torch.zeros(8, seq_len, dtype=torch.bool),
            causal_mask=torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1),
        )["logits"]
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    # The final norm's output has length sqrt(d_model) and a token's vector length 1, so the
    # tied head scores the current token at most about sqrt(d_model) = 16 above the others.
    # Vectors from a standard normal are sqrt(d_model) long and gave a loss of about 240.
    assert float(loss) < math.sqrt(d_model) + 1.0


def test_embedding_padding_token_starts_at_zero_and_gets_no_gradient() -> None:
    node = EmbeddingNode(name="emb", vocab_size=6, d_model=4, padding_idx=0)
    assert isinstance(node.model, torch.nn.Embedding)
    weight = node.model.weight
    assert torch.equal(weight[0], torch.zeros(4))

    node(torch.tensor([[0, 1, 0]]))[0].sum().backward()
    assert weight.grad is not None
    assert torch.equal(weight.grad[0], torch.zeros(4))
    assert float(weight.grad[1].abs().sum()) > 0


@pytest.mark.parametrize("padding_idx", [None, 0, 3])
def test_embedding_padding_idx_survives_its_persisted_config(padding_idx: int | None) -> None:
    node = EmbeddingNode(name="emb", vocab_size=6, d_model=4, padding_idx=padding_idx)
    config = node.to_persisted_config()
    assert config["padding_idx"] == padding_idx

    loaded = EmbeddingNode.from_persisted_config(name="emb", payload=config)
    assert loaded.padding_idx == padding_idx
    assert isinstance(loaded.model, torch.nn.Embedding)
    assert loaded.model.padding_idx == padding_idx


def test_embedding_saved_by_0_1_0_keeps_its_padding_token() -> None:
    # NEUBAU 0.1.0 always saved padding_idx, with 0 as its default.
    payload = {"vocab_size": 6, "d_model": 4, "padding_idx": 0, "scale": True}
    assert EmbeddingNode.from_persisted_config(name="emb", payload=payload).padding_idx == 0
