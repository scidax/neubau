from __future__ import annotations

import pytest
import torch

from neubau.builders.transformer_parts import build_sparse_topk_causal_encoder_population_nodes
from neubau.node_types import (
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
)

from helpers import causal_mask, pad_mask


def _population(top_k: int = 2, num_experts: int = 3) -> SparseTopKEncoderPopulationLayerNode:
    return SparseTopKEncoderPopulationLayerNode(
        name="pop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=num_experts,
        top_k=top_k,
    )


def test_population_layer_returns_five_tuple_with_expected_shapes() -> None:
    node = _population(num_experts=3)
    batch, seq = 2, 5
    result = node(torch.randn(batch, seq, 8), pad_mask(batch, seq))
    assert len(result) == 5
    output, importance, selected, z_loss, entropy = result
    assert output.shape == (batch, seq, 8)
    assert importance.shape == (3,)
    assert selected.shape == (3,)
    assert z_loss.shape == ()
    assert entropy.shape == ()


def test_population_layer_selected_counts_respect_top_k() -> None:
    batch, seq = 4, 5
    node = _population(top_k=2, num_experts=3)
    _, _, selected, _, _ = node(torch.randn(batch, seq, 8), pad_mask(batch, seq))
    # Each sequence routes to exactly top_k experts.
    assert float(selected.sum()) == float(batch * 2)


def test_population_configure_from_schemas_output_schema() -> None:
    node = _population(num_experts=3)
    output_schemas = node.configure_from_schemas([[5, 8], [5]])
    assert output_schemas == [[5, 8], [3], [3], [], []]


def test_causal_population_requires_causal_mask() -> None:
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=3,
        top_k=2,
    )
    batch, seq = 2, 5
    result = node(torch.randn(batch, seq, 8), pad_mask(batch, seq), causal_mask(seq))
    assert len(result) == 5
    assert result[0].shape == (batch, seq, 8)


def test_causal_population_routing_preserves_prefix_invariance() -> None:
    torch.manual_seed(0)
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=3,
        top_k=2,
    )
    assert node.model is not None
    node.model.eval()
    batch, seq = 2, 5
    inputs = torch.randn(batch, seq, 8)
    mask = pad_mask(batch, seq)
    causal = causal_mask(seq)
    expected = node(inputs, mask, causal)[0]

    changed = inputs.clone()
    changed[:, 3:] += 50.0
    actual = node(changed, mask, causal)[0]

    assert torch.allclose(actual[:, :3], expected[:, :3], atol=1e-6)


def test_causal_population_statistics_exclude_padding() -> None:
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=3,
        top_k=2,
    )
    batch, seq = 2, 5
    mask = torch.zeros(batch, seq, dtype=torch.bool)
    mask[0, -1] = True
    result = node(torch.randn(batch, seq, 8), mask, causal_mask(seq))

    assert float(result[2].sum()) == float((batch * seq - 1) * 2)
    assert torch.equal(result[0][0, -1], torch.zeros(8))


def test_causal_population_fully_padded_batch_is_finite_zero() -> None:
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=3,
        top_k=2,
    )
    batch, seq = 2, 5
    result = node(
        torch.randn(batch, seq, 8),
        torch.ones(batch, seq, dtype=torch.bool),
        causal_mask(seq),
    )

    for value in result:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0


def test_population_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        SparseTopKEncoderPopulationLayerNode(name="bad", d_model=8, num_heads=2, d_ff=16, num_experts=1)
    with pytest.raises(ValueError):
        SparseTopKEncoderPopulationLayerNode(name="bad", d_model=8, num_heads=2, d_ff=16, num_experts=3, top_k=5)


def test_causal_population_ffn_compute_is_topk_sparse() -> None:
    # With one token routed to top_k experts, at most top_k FFN experts should
    # run regardless of how large the expert pool is.
    num_experts, top_k = 8, 2
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop",
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_experts=num_experts,
        top_k=top_k,
    )

    invoked: set[str] = set()
    for expert in node.expert_nodes:
        original = expert.model

        def counting_forward(x: torch.Tensor, _name: str = expert.name, _model=original) -> torch.Tensor:
            invoked.add(_name)
            return _model(x)

        expert.model = counting_forward  # type: ignore[assignment]

    batch, seq = 1, 1
    no_pad = torch.zeros(batch, seq, dtype=torch.bool)
    node(torch.randn(batch, seq, 8), no_pad, causal_mask(seq))

    # A single token selects exactly top_k experts, independent of pool size.
    assert 1 <= len(invoked) <= top_k
    assert len(invoked) < num_experts


def test_causal_population_layer_attention_dropout_defaults_to_dropout_p_and_is_saved() -> None:
    sizes = {"d_model": 8, "num_heads": 2, "d_ff": 16, "num_experts": 3, "top_k": 2}
    assert SparseTopKCausalEncoderPopulationLayerNode(name="a", dropout_p=0.1, **sizes).self_attn.dropout == 0.1
    layer = SparseTopKCausalEncoderPopulationLayerNode(name="b", dropout_p=0.1, attention_dropout_p=0.2, **sizes)
    assert layer.self_attn.dropout == 0.2

    payload = layer.to_persisted_config()
    assert payload["attention_dropout_p"] == 0.2
    restored = SparseTopKCausalEncoderPopulationLayerNode.from_persisted_config(name="b", payload=payload)
    assert restored.self_attn.dropout == 0.2
    # A layer saved by NEUBAU 0.1.0 has no attention_dropout_p and used dropout_p.
    del payload["attention_dropout_p"]
    restored = SparseTopKCausalEncoderPopulationLayerNode.from_persisted_config(name="b", payload=payload)
    assert restored.self_attn.dropout == 0.1


def test_causal_population_layer_builds_its_mixture_with_the_given_dispatch() -> None:
    sizes = {"d_model": 8, "num_heads": 2, "d_ff": 16, "num_experts": 3}
    assert SparseTopKCausalEncoderPopulationLayerNode(name="a", **sizes).moe_node.dispatch == "grouped"
    assert SparseTopKCausalEncoderPopulationLayerNode(name="b", dispatch="loop", **sizes).moe_node.dispatch == "loop"


def test_encoder_population_layer_gives_zero_statistics_for_an_empty_batch() -> None:
    node = SparseTopKEncoderPopulationLayerNode(name="pop", d_model=8, num_heads=2, d_ff=16, num_experts=3)
    x = torch.randn(0, 5, 8, requires_grad=True)
    result = node(x, torch.zeros(0, 5, dtype=torch.bool))

    assert result[0].shape == (0, 5, 8)
    for value in result[1:]:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0
    sum(value.sum() for value in result).backward()


@pytest.mark.parametrize("seq", [0, 5])
def test_causal_population_layer_gives_zero_statistics_without_tokens(seq: int) -> None:
    node = SparseTopKCausalEncoderPopulationLayerNode(name="cpop", d_model=8, num_heads=2, d_ff=16, num_experts=3)
    batch = 0 if seq else 2
    x = torch.randn(batch, seq, 8)
    result = node(x, torch.zeros(batch, seq, dtype=torch.bool), causal_mask(seq))

    assert result[0].shape == x.shape
    for value in result[1:]:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0


def test_causal_population_builder_passes_capacity_factor() -> None:
    body_nodes, _ = build_sparse_topk_causal_encoder_population_nodes(
        prefix="p_", num_layers=2, d_model=8, num_heads=2, d_ff=16, num_experts=3, capacity_factor=0.0
    )
    layers = [node for node in body_nodes if isinstance(node, SparseTopKCausalEncoderPopulationLayerNode)]
    assert len(layers) == 2
    assert {layer.moe_node.capacity_factor for layer in layers} == {0.0}


def test_causal_population_layer_without_capacity_limit_is_causal() -> None:
    # A capacity limit ranks tokens across the batch, so a later token can decide whether an
    # earlier one is dropped. Without one, changing later tokens leaves earlier outputs alone.
    torch.manual_seed(0)
    node = SparseTopKCausalEncoderPopulationLayerNode(
        name="cpop", d_model=8, num_heads=2, d_ff=16, num_experts=3, top_k=1, capacity_factor=0.0
    )
    seq = 6
    x = torch.randn(4, seq, 8)
    changed = x.clone()
    changed[:, 4:] = torch.randn(4, seq - 4, 8)
    no_padding = torch.zeros(4, seq, dtype=torch.bool)
    with torch.no_grad():
        before = node(x, no_padding, causal_mask(seq))[0]
        after = node(changed, no_padding, causal_mask(seq))[0]

    torch.testing.assert_close(before[:, :4], after[:, :4])
