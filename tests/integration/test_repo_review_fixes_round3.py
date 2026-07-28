from __future__ import annotations

import pytest
import torch

from baukasten_core import Network, load_network, save_network
from baukasten_core.builders import build_causal_encoder_nodes
from baukasten_core.factories.default import build_default_multi_token_lm
from baukasten_core.factories.specs import ModelFactorySpec
from baukasten_core.node_types import (
    DecoderLayer,
    EmbeddingNode,
    InputNode,
    OutputNode,
    WILDCARD_DIM,
)
from baukasten_core.node_types.transformer_heads import MultiTokenPredictionHeadNode
from baukasten_core.persistence import (
    LoadedCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from baukasten_core.utils import make_causal_mask

from helpers import causal_mask, pad_mask


# Point 1: length-one schema dims are exact, not wildcards; -1 is the wildcard.
def test_input_node_exact_length_one_dim_rejects_mismatch() -> None:
    node = InputNode(name="x", schema=[1])
    assert node(torch.randn(4, 1))[0].shape == (4, 1)
    with pytest.raises(ValueError, match="does not match schema"):
        node(torch.randn(4, 3))


def test_input_node_wildcard_dim_matches_any_size() -> None:
    node = InputNode(name="x", schema=[WILDCARD_DIM])
    assert node(torch.randn(4, 7))[0].shape == (4, 7)
    assert node(torch.randn(4, 2))[0].shape == (4, 2)


# Point 2: unbatched (T, T) causal masks validate against a [T, T] schema.
def test_unbatched_causal_mask_schema_matches_square_mask() -> None:
    node = InputNode(name="causal_mask", schema=[5, 5], unbatched=True)
    mask = make_causal_mask(5)
    assert node(mask)[0].shape == (5, 5)
    with pytest.raises(ValueError, match="does not match schema"):
        node(make_causal_mask(6))


def test_unbatched_flag_survives_persistence(tmp_path) -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4, 4], unbatched=True),
        "out": OutputNode(name="out"),
    }
    network = Network(name="unbatched", nodes=nodes)
    network.link("x", "out")
    save_network(network, parts_dir=tmp_path)
    reloaded = load_network(network.object_id, parts_dir=tmp_path)
    assert reloaded.nodes["x"].unbatched is True


# Point 3: decoder validates memory/mask schemas at construction time.
def test_decoder_rejects_wrong_memory_schema() -> None:
    decoder = DecoderLayer(name="dec", d_model=8, num_heads=2, d_ff=16)
    good = [[4, 8], [4], [4, 8], [4], [4, 4]]
    assert decoder.configure_from_schemas(good) == [[4, 8]]
    bad_memory = [[4, 8], [4], [4, 16], [4], [4, 4]]
    with pytest.raises(ValueError, match="expected memory schema"):
        decoder.configure_from_schemas(bad_memory)


# Point 4: decoder attention dropout is wired into the MHA modules.
def test_decoder_attention_dropout_passed_to_mha() -> None:
    decoder = DecoderLayer(
        name="dec", d_model=8, num_heads=2, d_ff=16, attention_dropout_p=0.3
    )
    assert decoder.self_attn.dropout == pytest.approx(0.3)
    assert decoder.cross_attn.dropout == pytest.approx(0.3)


# Point 5: MTP uses head offsets as the single source of truth and shifts tokens.
def test_mtp_offset_count_matches_head_offsets() -> None:
    spec = ModelFactorySpec(mtp_head_offsets=(1, 2, 3))
    network = build_default_multi_token_lm(spec)
    out = network(
        input_ids=torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        pad_mask=pad_mask(2, spec.max_seq_len),
        causal_mask=make_causal_mask(spec.max_seq_len),
    )
    assert "multi_token_logits_2" in out
    assert "multi_token_logits_3" not in out


def test_mtp_head_shifts_tokens_by_offset() -> None:
    embedding = EmbeddingNode(name="emb", vocab_size=6, d_model=8, padding_idx=0)
    # Use a linear adapter so the head is a deterministic function of shifted input.
    head_off1 = MultiTokenPredictionHeadNode(
        name="h1", embedding_node=embedding, d_model=8,
        adapter_hidden_dim=8, adapter_type="linear", offset=1,
    )
    head_off2 = MultiTokenPredictionHeadNode(
        name="h2", embedding_node=embedding, d_model=8,
        adapter_hidden_dim=8, adapter_type="linear", offset=2,
    )
    # Share adapter weights so only the offset shift differs.
    head_off2.model.load_state_dict(head_off1.model.state_dict())
    hidden = torch.randn(1, 5, 8)
    logits1 = head_off1(hidden)[0]
    logits2 = head_off2(hidden)[0]
    assert logits2.shape == (1, 5, 6)
    # offset=2 rolls hidden left by 1: position t of head2 == position t+1 of head1.
    assert torch.allclose(logits2[:, :4], logits1[:, 1:5], atol=1e-5)
    # Trailing position reads zeroed hidden state (no valid target position).
    zero_logits = head_off2(torch.zeros(1, 1, 8))[0][:, 0]
    assert torch.allclose(logits2[:, 4], zero_logits, atol=1e-5)


# Point 6: duplicate node names are rejected instead of silently aliasing.
def test_duplicate_node_names_rejected() -> None:
    nodes = {
        "a": InputNode(name="dup", schema=[2]),
        "b": InputNode(name="dup", schema=[2]),
        "out": OutputNode(name="out"),
    }
    with pytest.raises(ValueError, match="duplicate node names"):
        Network(name="net", nodes=nodes)


# Point 7: forward does not rebuild module registration every call.
def test_forward_keeps_module_registration_stable() -> None:
    body = build_causal_encoder_nodes(
        d_model=8, num_heads=2, d_ff=16, num_encoder_layers=1, prefix=""
    )
    nodes = {
        "x": InputNode(name="x", schema=[5, 8]),
        "pad_mask": InputNode(name="pad_mask", schema=[5]),
        "causal_mask": InputNode(name="causal_mask", schema=[5, 5], unbatched=True),
        **body,
        "output": OutputNode(name="output"),
    }
    network = Network(name="stable", nodes=nodes)
    network.link("x", "encoder_0", input_index=0)
    network.link("pad_mask", "encoder_0", input_index=1)
    network.link("causal_mask", "encoder_0", input_index=2)
    network.link("encoder_0", "encoder_ln")
    network.link("encoder_ln", "output")

    kwargs = dict(
        x=torch.randn(2, 5, 8),
        pad_mask=pad_mask(2, 5),
        causal_mask=make_causal_mask(5),
    )
    network(**kwargs)
    modules_before = network._node_modules
    network(**kwargs)
    assert network._node_modules is modules_before
    assert network._structure_dirty is False


# Point 8: network metadata and checkpoint name/phase/metadata survive load.
def test_network_metadata_round_trips(tmp_path) -> None:
    nodes = {"x": InputNode(name="x", schema=[2]), "out": OutputNode(name="out")}
    network = Network(name="meta", nodes=nodes)
    network.link("x", "out")
    save_network(network, parts_dir=tmp_path, metadata={"epoch": 7})
    reloaded = load_network(network.object_id, parts_dir=tmp_path)
    assert reloaded.metadata == {"epoch": 7}


def test_checkpoint_load_returns_name_phase_metadata(tmp_path) -> None:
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
