from __future__ import annotations

from typing import cast

import pytest
import torch

from neubau import Network
from neubau.builders import (
    build_causal_body,
    build_encoder_body,
    build_multitask_seq2seq_transformer_networks,
    build_seq2seq_transformer_network,
    build_shared_encoder_nodes,
    build_sparse_top2_moe_ffn_node,
    build_text_input_group,
    build_text_input_nodes,
    MultitaskTrainingTask,
)
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_image_classifier,
    build_default_multi_token_lm,
    build_default_networks,
    build_default_rl_policy,
    build_moe_networks,
    build_population_networks,
)
from neubau.constants import WILDCARD_DIM
from neubau.node_types import (
    CausalEncoderLayer,
    CompositeNode,
    CrossAttentionNode,
    DecoderLayer,
    EmbeddingNode,
    EncoderLayer,
    FullyConnectedNode,
    InputNode,
    LayerNormNode,
    MultiHeadAttentionNode,
    Node,
    OutputNode,
    PositionalEncodingNode,
    PreprocessingNode,
    ReLUNode,
    SelfAttentionNode,
)
from neubau.utils import make_causal_mask

from helpers import causal_mask, pad_mask


def test_dense_regularization_stack_forward() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[6]),
        "fc1": FullyConnectedNode(name="fc1", in_features=6, out_features=8),
        "relu": ReLUNode(name="relu"),
        "fc2": FullyConnectedNode(name="fc2", in_features=8, out_features=3),
        "output": OutputNode(name="output"),
    }
    network = Network(name="dense_reg", nodes=nodes)
    for source, target in [("x", "fc1"), ("fc1", "relu"), ("relu", "fc2"), ("fc2", "output")]:
        network.link(source, target)
    assert network(x=torch.randn(4, 6))["output"].shape == (4, 3)


def test_transformer_encoder_stack_with_masks_forward() -> None:
    body = build_shared_encoder_nodes(d_model=8, num_heads=2, d_ff=16, num_encoder_layers=2, prefix="")
    nodes = {
        "x": InputNode(name="x", schema=[5, 8]),
        "pad_mask": InputNode(name="pad_mask", schema=[5]),
        **body,
        "output": OutputNode(name="output"),
    }
    network = Network(name="encoder_stack", nodes=nodes)
    previous = "x"
    for node in body.values():
        if node.type == "encoder_layer":
            network.link(previous, node.name, input_index=0)
            network.link("pad_mask", node.name, input_index=1)
        else:
            network.link(previous, node.name)
        previous = node.name
    network.link(previous, "output")
    out = network(x=torch.randn(2, 5, 8), pad_mask=pad_mask(2, 5))["output"]
    assert out.shape == (2, 5, 8)


@pytest.mark.parametrize("norm_first", [False, True])
def test_encoder_bodies_pass_layer_options_and_keep_trailing_norm(norm_first: bool) -> None:
    for build_body, layer_cls, prefix in (
        (build_causal_body, CausalEncoderLayer, "text_"),
        (build_encoder_body, EncoderLayer, "image_"),
    ):
        body = build_body(
            d_model=8,
            num_heads=2,
            d_ff=16,
            num_encoder_layers=2,
            ffn_dropout_p=0.1,
            norm_first=norm_first,
            residual_dropout_p=0.2,
        )
        *layers, final_norm = body
        assert [type(layer) for layer in layers] == [layer_cls, layer_cls]
        for layer in layers:
            assert isinstance(layer, EncoderLayer)
            assert layer.norm_first is norm_first
            assert layer.dropout.p == pytest.approx(0.2)
            assert layer.ffn[2].p == pytest.approx(0.1)
        assert isinstance(final_norm, LayerNormNode)
        assert final_norm.name == f"{prefix}encoder_ln"


def test_text_input_builders_pass_position_and_embedding_scale_options() -> None:
    sizes = {"vocab_size": 11, "d_model": 8, "max_seq_len": 6}
    default_nodes = build_text_input_group(**sizes)
    default_embed, default_pos = default_nodes["text_embed"], default_nodes["text_pos"]
    assert isinstance(default_embed, EmbeddingNode) and default_embed.scale is True
    assert isinstance(default_pos, PositionalEncodingNode) and default_pos.encoding == "sinusoidal"

    for nodes, prefix in (
        (build_text_input_group(positional_encoding="learned", embedding_scale=False, **sizes), "text_"),
        (build_text_input_nodes(positional_encoding="learned", embedding_scale=False, prefix="src_", **sizes), "src_"),
    ):
        embed, positions = nodes[f"{prefix}embed"], nodes[f"{prefix}pos"]
        assert isinstance(embed, EmbeddingNode) and embed.scale is False
        assert isinstance(positions, PositionalEncodingNode) and positions.encoding == "learned"
        assert positions.max_len == 6
        # Without the sqrt(d_model) scale the node returns PyTorch's embedding lookup unchanged.
        token_ids = torch.randint(0, 11, (2, 6))
        assert isinstance(embed.model, torch.nn.Embedding)
        assert torch.equal(embed(token_ids)[0], embed.model(token_ids))


def test_multi_head_attention_variants_forward() -> None:
    batch, seq, d_model = 2, 4, 8
    query = torch.randn(batch, seq, d_model)
    mask = pad_mask(batch, seq)
    causal = causal_mask(seq)

    mha = MultiHeadAttentionNode(name="mha", d_model=d_model, num_heads=2)
    assert mha(query, query, query, mask, causal)[0].shape == (batch, seq, d_model)

    self_attn = SelfAttentionNode(name="self", d_model=d_model, num_heads=2)
    assert self_attn(query, mask)[0].shape == (batch, seq, d_model)

    cross = CrossAttentionNode(name="cross", d_model=d_model, num_heads=2)
    memory = torch.randn(batch, seq + 1, d_model)
    assert cross(query, memory, pad_mask(batch, seq + 1))[0].shape == (batch, seq, d_model)


def test_transformer_layers_enforce_runtime_port_counts() -> None:
    encoder = EncoderLayer(name="enc", d_model=8, num_heads=2, d_ff=16)
    causal_encoder = CausalEncoderLayer(name="causal", d_model=8, num_heads=2, d_ff=16)
    decoder = DecoderLayer(name="dec", d_model=8, num_heads=2, d_ff=16)

    assert encoder.configure_from_schemas([[4, 8], [4]]) == [[4, 8]]
    with pytest.raises(ValueError, match="expected 1 or 2 input schemas"):
        encoder.configure_from_schemas([[4, 8], [4], [4, 4]])

    assert causal_encoder.configure_from_schemas([[4, 8], [4], [4, 4]]) == [[4, 8]]
    assert causal_encoder.input_schemas == [[4, 8], [4], [4, 4]]
    assert causal_encoder.configure_from_schemas([[4, 8], [4], [4, 4], [4]]) == [[4, 8]]
    assert causal_encoder.configure_from_schemas([[4, 8], [4], [4, 4], [4], [4]]) == [[4, 8]]
    for incomplete in ([[4, 8]], [[4, 8], [4]]):
        with pytest.raises(ValueError, match="expected 3 to 5 input schemas"):
            causal_encoder.configure_from_schemas(incomplete)
    with pytest.raises(ValueError, match="expected 3 to 5 input schemas"):
        causal_encoder.configure_from_schemas([[4, 8], [4], [4, 4], [4], [4], [4]])

    x = torch.randn(2, 4, 8)
    padding = torch.zeros(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="block every future"):
        causal_encoder(x, padding, torch.zeros(4, 4, dtype=torch.bool))
    with pytest.raises(TypeError):
        causal_encoder(x, padding)  # type: ignore[call-arg]

    for incomplete in (
        [[4, 8]],
        [[4, 8], [4]],
        [[4, 8], [4], [5, 8]],
        [[4, 8], [4], [5, 8], [5]],
    ):
        with pytest.raises(ValueError, match="expected 5 input schemas"):
            decoder.configure_from_schemas(incomplete)


def test_decoder_attention_dropout_passed_to_mha() -> None:
    decoder = DecoderLayer(name="dec", d_model=8, num_heads=2, d_ff=16, attention_dropout_p=0.3)
    assert decoder.self_attn.dropout == pytest.approx(0.3)
    assert decoder.cross_attn.dropout == pytest.approx(0.3)


def test_mtp_head_keeps_hidden_positions_fixed_across_offsets() -> None:
    from neubau.node_types.transformer_heads import MultiTokenPredictionHeadNode

    embedding = EmbeddingNode(name="emb", vocab_size=6, d_model=8, padding_idx=0)
    head_off1 = MultiTokenPredictionHeadNode(
        name="h1",
        embedding_node=embedding,
        d_model=8,
        adapter_hidden_dim=8,
        adapter_type="linear",
        offset=1,
    )
    head_off2 = MultiTokenPredictionHeadNode(
        name="h2",
        embedding_node=embedding,
        d_model=8,
        adapter_hidden_dim=8,
        adapter_type="linear",
        offset=2,
    )
    # Share adapter weights so offset metadata is the only difference.
    assert head_off1.model is not None
    assert head_off2.model is not None
    head_off2.model.load_state_dict(head_off1.model.state_dict())
    hidden = torch.randn(1, 5, 8)
    logits1 = head_off1(hidden)[0]
    logits2 = head_off2(hidden)[0]
    assert logits2.shape == (1, 5, 6)
    assert torch.allclose(logits2, logits1, atol=1e-5)

    changed_future = hidden.clone()
    changed_future[:, 1] += 10.0
    changed_logits = head_off2(changed_future)[0]
    assert torch.allclose(changed_logits[:, 0], logits2[:, 0], atol=1e-5)
    assert not torch.allclose(changed_logits[:, 1], logits2[:, 1], atol=1e-5)


def test_moe_layer_node_forward() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=3)
    out = moe(torch.randn(2, 5, 8))
    assert out[0].shape == (2, 5, 8)


def test_preprocessing_node_multi_step_forward() -> None:
    node = PreprocessingNode(
        name="prep",
        steps=[lambda x: x * 2.0, lambda x: x + 1.0],
    )
    result = node(torch.ones(2, 3))[0]
    assert torch.equal(result, torch.full((2, 3), 3.0))


def test_composite_node_wraps_subnetwork_forward() -> None:
    from neubau.node_types import CompositeNode

    inner_nodes = {
        "input_key": InputNode(name="inner_in", schema=[3]),
        "fc_key": FullyConnectedNode(name="inner_fc", in_features=3, out_features=3),
        "output_key": OutputNode(name="inner_out"),
    }
    inner = Network(name="inner", nodes=inner_nodes)
    inner.link("input_key", "fc_key")
    inner.link("fc_key", "output_key")
    composite = CompositeNode(
        name="composite",
        network=inner,
        input_node_names=["input_key"],
        output_node_names=["output_key"],
    )
    nodes = {
        "x": InputNode(name="x", schema=[3]),
        "composite": composite,
        "output": OutputNode(name="output"),
    }
    network = Network(name="outer", nodes=nodes)
    network.link("x", "composite")
    network.link("composite", "output")
    assert network(x=torch.randn(2, 3))["output"].shape == (2, 3)


def test_manual_tied_embedding_lm_forward() -> None:
    from neubau.node_types import TiedTokenProjectionNode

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
    out = network(input_ids=torch.randint(0, 20, (2, 5)))["logits"]
    assert out.shape == (2, 5, 20)


def test_seq2seq_builder_network_forward() -> None:
    network = build_seq2seq_transformer_network(
        name="s2s",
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
    out = network(
        src_ids=torch.randint(0, 20, (batch, seq)),
        tgt_in_ids=torch.randint(0, 20, (batch, seq)),
        src_pad_mask=pad_mask(batch, seq),
        tgt_pad_mask=pad_mask(batch, seq),
        causal_mask=causal_mask(seq),
    )["logits"]
    assert out.shape == (batch, seq, 20)


def test_seq2seq_builder_preserves_numeric_layer_order_above_ten() -> None:
    network = build_seq2seq_transformer_network(
        name="deep_s2s",
        src_vocab_size=8,
        tgt_vocab_size=8,
        d_model=4,
        num_heads=1,
        d_ff=8,
        num_encoder_layers=11,
        num_decoder_layers=11,
        max_len=3,
    )

    assert any(connection.target == "enc_10" for connection in network.connections["enc_9"])
    assert any(connection.target == "dec_10" for connection in network.connections["dec_9"])
    assert not any(connection.target == "enc_2" for connection in network.connections["enc_10"])
    assert not any(connection.target == "dec_2" for connection in network.connections["dec_10"])


def test_multitask_seq2seq_shares_body_nodes() -> None:
    networks = build_multitask_seq2seq_transformer_networks(
        tasks=[
            MultitaskTrainingTask("a", 10, 10),
            MultitaskTrainingTask("b", 12, 12),
        ],
        d_model=16,
        num_heads=4,
        d_ff=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_len=6,
    )
    assert set(networks) == {"a", "b"}
    # Shared encoder/decoder body nodes are the same objects across tasks.
    assert networks["a"].nodes["enc_0"] is networks["b"].nodes["enc_0"]
    assert networks["a"].nodes["dec_0"] is networks["b"].nodes["dec_0"]
    # Task-local embeddings differ.
    assert networks["a"].nodes["src_emb_a"] is not networks["b"].nodes["src_emb_b"]


def test_default_multi_token_lm_factory_forward() -> None:
    spec = ModelFactorySpec()
    network = build_default_multi_token_lm(spec)
    out = network(
        input_ids=torch.randint(0, spec.vocab_size, (2, spec.max_seq_len)),
        pad_mask=pad_mask(2, spec.max_seq_len),
        causal_mask=make_causal_mask(spec.max_seq_len),
    )
    assert out["multi_token_logits_0"].shape == (2, spec.max_seq_len, spec.vocab_size)
    assert f"multi_token_logits_{len(spec.mtp_head_offsets) - 1}" in out


def test_default_image_and_rl_factories_forward() -> None:
    spec = ModelFactorySpec()
    image_cls = build_default_image_classifier(spec)
    patch_count = (spec.image_size[0] // spec.patch_size) * (spec.image_size[1] // spec.patch_size)
    image_out = image_cls(
        image=torch.randn(2, spec.in_channels, *spec.image_size),
        pad_mask=pad_mask(2, patch_count),
    )["output"]
    assert image_out.shape == (2, spec.num_classes)

    policy = build_default_rl_policy(spec)
    log_probs = policy(states=torch.randn(2, spec.rl_obs_dim))["log_probs"]
    assert log_probs.shape == (2, spec.rl_num_actions)
    assert torch.allclose(log_probs.exp().sum(dim=1), torch.ones(2))


def test_network_lock_collapses_subgraph_in_place() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc1": FullyConnectedNode(name="fc1", in_features=4, out_features=8),
        "relu": ReLUNode(name="relu"),
        "fc2": FullyConnectedNode(name="fc2", in_features=8, out_features=2),
        "out": OutputNode(name="out"),
    }
    network = Network(name="lockable", nodes=nodes)
    for source, target in [("x", "fc1"), ("fc1", "relu"), ("relu", "fc2"), ("fc2", "out")]:
        network.link(source, target)
    x = torch.randn(3, 4)
    network.eval()
    expected = network(x=x)["out"]

    composite = network.lock("block", ["fc1", "relu", "fc2"])
    assert composite.type == "composite_node"
    assert set(network.nodes) == {"x", "block", "out"}
    network.eval()
    assert torch.allclose(network(x=x)["out"], expected, atol=1e-6)


def test_encoder_layer_clone_keeps_module_aliasing() -> None:
    from neubau.node_types import EncoderLayer

    layer = EncoderLayer(name="enc", d_model=8, num_heads=2, d_ff=16)
    clone = cast(EncoderLayer, layer.clone())
    assert clone.model is not None
    assert layer.model is not None
    assert isinstance(clone.model, torch.nn.ModuleDict)

    # Aggregate model submodules must be the same objects as the layer attrs.
    assert clone.self_attn is clone.model["self_attn"]
    assert clone.norm1 is clone.model["norm1"]
    assert clone.ffn is clone.model["ffn"]

    # Clone parameters are independent copies of the original.
    assert clone.object_id != layer.object_id
    with torch.no_grad():
        for parameter in clone.model.parameters():
            parameter.add_(1.0)
    original_norm1 = layer.norm1.weight.detach().clone()
    assert not torch.equal(clone.norm1.weight.detach(), original_norm1)
    assert torch.equal(layer.norm1.weight.detach(), original_norm1)

    # Forward uses the same (cloned) parameters the optimizer/persistence sees.
    clone.model.eval()
    x = torch.randn(2, 5, 8)
    out = clone(x)[0]
    assert out.shape == (2, 5, 8)


def test_encoder_layer_clone_shares_ffn_child() -> None:
    from neubau.builders import build_sparse_top2_moe_ffn_node
    from neubau.node_types import EncoderLayer

    ffn_node = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    layer = EncoderLayer(name="enc", d_model=8, num_heads=2, d_ff=16, ffn_node=ffn_node)
    clone = cast(EncoderLayer, layer.clone())
    assert clone.ffn_node is ffn_node


def test_locked_encoder_layer_forward_matches_after_update() -> None:
    from neubau.node_types import EncoderLayer

    nodes = {
        "x": InputNode(name="x", schema=[5, 8]),
        "enc": EncoderLayer(name="enc", d_model=8, num_heads=2, d_ff=16),
        "out": OutputNode(name="out"),
    }
    network = Network(name="enc_lock", nodes=nodes)
    network.link("x", "enc")
    network.link("enc", "out")
    x = torch.randn(3, 5, 8)
    network.eval()
    expected = network(x=x)["out"]

    composite = network.lock("block", ["enc"])
    assert composite.type == "composite_node"
    network.eval()
    assert torch.allclose(network(x=x)["out"], expected, atol=1e-5)


def test_lock_preserves_tie_between_locked_embedding_and_head() -> None:
    from neubau.node_types import EmbeddingNode, TiedTokenProjectionNode

    embedding = EmbeddingNode(name="embedding", vocab_size=16, d_model=4)
    head = TiedTokenProjectionNode(name="head", embedding_node=embedding, d_model=4)
    network = Network(
        name="tied_lock",
        nodes={
            "tokens": InputNode(name="tokens", schema=[3]),
            "embedding": embedding,
            "head": head,
            "out": OutputNode(name="out"),
        },
    )
    network.link("tokens", "embedding")
    network.link("embedding", "head")
    network.link("head", "out")
    tokens = torch.randint(0, 16, (2, 3))
    expected = network(tokens=tokens)["out"]

    composite = network.lock("tied", ["embedding", "head"])
    locked_embedding = composite.network.nodes["embedding"]
    locked_head = composite.network.nodes["head"]

    assert isinstance(locked_head, TiedTokenProjectionNode)
    assert locked_head.embedding_node is locked_embedding
    # lock() moves nodes rather than cloning, so identity is preserved.
    assert locked_embedding is embedding
    assert torch.allclose(network(tokens=tokens)["out"], expected)


def test_lock_preserves_expert_shared_with_unlocked_node() -> None:
    from neubau.node_types import EncoderLayer

    ffn_node = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    layer_a = EncoderLayer(name="enc_a", d_model=8, num_heads=2, d_ff=16, ffn_node=ffn_node)
    layer_b = EncoderLayer(name="enc_b", d_model=8, num_heads=2, d_ff=16, ffn_node=ffn_node)
    network = Network(
        name="shared_expert_lock",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "enc_a": layer_a,
            "enc_b": layer_b,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "enc_a")
    network.link("enc_a", "enc_b")
    network.link("enc_b", "out")

    network.lock("block_a", ["enc_a"])

    # The expert stays shared: enc_b still references the same object that was
    # moved into the composite rather than a forked clone.
    locked_a = network.nodes["block_a"].network.nodes["enc_a"]
    assert locked_a.ffn_node is network.nodes["enc_b"].ffn_node


def test_lock_rejects_name_colliding_with_existing_node_name() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc1": FullyConnectedNode(name="fc1", in_features=4, out_features=8),
        "fc2_key": FullyConnectedNode(name="shared", in_features=8, out_features=2),
        "out": OutputNode(name="out"),
    }
    network = Network(name="collision", nodes=nodes)
    for source, target in [("x", "fc1"), ("fc1", "fc2_key"), ("fc2_key", "out")]:
        network.link(source, target)

    with pytest.raises(ValueError, match="duplicates existing node name"):
        network.lock("shared", ["fc1"])


@pytest.mark.parametrize("padding_idx", [None, 0])
def test_seq2seq_builders_pass_padding_idx_to_their_embeddings(padding_idx: int | None) -> None:
    single = build_seq2seq_transformer_network(
        name="translate", src_vocab_size=7, tgt_vocab_size=9, padding_idx=padding_idx
    )
    multitask = build_multitask_seq2seq_transformer_networks(
        tasks=[MultitaskTrainingTask(task_name="a", src_vocab_size=7, tgt_vocab_size=9)],
        padding_idx=padding_idx,
    )
    for network in (single, *multitask.values()):
        embeddings = [node for node in network.nodes.values() if isinstance(node, EmbeddingNode)]
        assert len(embeddings) == 2
        assert {node.padding_idx for node in embeddings} == {padding_idx}


def _composite_of_any_length() -> CompositeNode:
    inner = Network(
        name="inner",
        nodes={
            "x": InputNode(name="x", schema=[WILDCARD_DIM, 3]),
            "fc": FullyConnectedNode(name="fc", in_features=3, out_features=4),
            "out": OutputNode(name="out"),
        },
    )
    inner.link("x", "fc")
    inner.link("fc", "out")
    return CompositeNode(name="composite", network=inner, input_node_names=["x"], output_node_names=["out"])


def _outer_network(name: str, node: Node, schema: list[int]) -> Network:
    outer = Network(
        name=name,
        nodes={"x": InputNode(name="x", schema=schema), "composite": node, "out": OutputNode(name="out")},
    )
    outer.link("x", "composite")
    outer.link("composite", "out")
    return outer


def test_composite_with_a_wildcard_input_takes_any_concrete_length() -> None:
    for schema in ([5, 3], [7, 3], [WILDCARD_DIM, 3]):
        outer = _outer_network("outer", _composite_of_any_length(), schema)
        seq_len = 6 if schema[0] == WILDCARD_DIM else schema[0]
        assert outer(x=torch.randn(2, seq_len, 3))["out"].shape == (2, seq_len, 4)

    # Shared like any other node: an any-length network configured first lets the
    # composite serve several fixed lengths.
    shared = _composite_of_any_length()
    for name, seq_len in (("any", WILDCARD_DIM), ("len5", 5), ("len7", 7)):
        outer = _outer_network(name, shared, [seq_len, 3])
        length = 6 if seq_len == WILDCARD_DIM else seq_len
        assert outer(x=torch.randn(2, length, 3))["out"].shape == (2, length, 4)

    with pytest.raises(ValueError, match="schema mismatch"):
        _outer_network("wrong_width", _composite_of_any_length(), [5, 2])(x=torch.randn(2, 5, 2))


def test_composite_with_a_fixed_input_refuses_other_and_wildcard_lengths() -> None:
    for schema in ([6, 3], [WILDCARD_DIM, 3]):
        inner = Network(
            name="inner",
            nodes={
                "x": InputNode(name="x", schema=[5, 3]),
                "fc": FullyConnectedNode(name="fc", in_features=3, out_features=4),
                "out": OutputNode(name="out"),
            },
        )
        inner.link("x", "fc")
        inner.link("fc", "out")
        composite = CompositeNode(name="composite", network=inner, input_node_names=["x"], output_node_names=["out"])
        with pytest.raises(ValueError, match="schema mismatch"):
            _outer_network("outer", composite, schema)(x=torch.randn(2, 6, 3))


@pytest.mark.parametrize(
    ("build_networks", "spec", "shared_text_body"),
    [
        (build_default_networks, ModelFactorySpec(), {"text_encoder_0", "text_encoder_ln"}),
        (
            build_moe_networks,
            MoeFactorySpec(),
            {
                "text_input_processing_encoder_encoder_0",
                "text_input_processing_ln",
                "text_core_processing_encoder_encoder_0",
                "text_core_processing_ln",
            },
        ),
        (
            build_population_networks,
            PopulationFactorySpec(),
            {"text_causal_population_population_layer_0", "text_causal_population_ln"},
        ),
    ],
    ids=["default", "moe", "population"],
)
def test_network_sets_share_what_their_docstrings_say(build_networks, spec, shared_text_body) -> None:
    networks = build_networks(spec)
    lm = networks["lm"].nodes

    def shared_with_lm(name: str) -> set[str]:
        return {key for key, node in networks[name].nodes.items() if key in lm and lm[key] is node}

    text_inputs = {"input_ids", "pad_mask", "causal_mask", "text_embed", "text_pos"}
    assert text_inputs | shared_text_body <= shared_with_lm("multi_token_lm")
    # The contrastive network shares the text body, not the text inputs.
    assert shared_with_lm("image_text_contrastive") == shared_text_body
