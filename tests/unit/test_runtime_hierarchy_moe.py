from __future__ import annotations

import pytest
import torch

from baukasten_core import Network
from baukasten_core.node_types import (
    CompositeNode,
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    MoELayerNode,
    OutputNode,
    SoftmaxGatingNode,
    SparseTopKMoELayerNode,
)
from baukasten_core.utils import resolve_router_dtype


def test_resolve_router_dtype() -> None:
    assert resolve_router_dtype("fp32") == torch.float32
    assert resolve_router_dtype("fp64") == torch.float64
    assert resolve_router_dtype(None) is None


def test_composite_reaches_disconnected_parameters_and_training_mode() -> None:
    disconnected = FullyConnectedNode(
        name="disconnected", in_features=3, out_features=3
    )
    inner = Network(
        name="inner",
        nodes={
            "disconnected": disconnected,
            "inner_in": InputNode(name="inner_in", schema=[3]),
            "connected": FullyConnectedNode(
                name="connected", in_features=3, out_features=3
            ),
            "inner_out": OutputNode(name="inner_out"),
        },
    )
    inner.link("inner_in", "connected")
    inner.link("connected", "inner_out")
    composite = CompositeNode(
        name="composite",
        network=inner,
        input_node_names=["inner_in"],
        output_node_names=["inner_out"],
    )
    outer = Network(
        name="outer",
        nodes={
            "x": InputNode(name="x", schema=[3]),
            "composite": composite,
            "out": OutputNode(name="out"),
        },
    )
    outer.link("x", "composite")
    outer.link("composite", "out")

    assert composite.child_nodes() == list(inner.nodes.values())
    assert disconnected.model is not None
    disconnected_parameter_ids = {id(parameter) for parameter in disconnected.model.parameters()}
    outer_parameter_ids = [id(parameter) for parameter in outer.parameters()]
    assert disconnected_parameter_ids <= set(outer_parameter_ids)
    assert all(
        outer_parameter_ids.count(parameter_id) == 1
        for parameter_id in disconnected_parameter_ids
    )

    outer.to(dtype=torch.float64)
    assert all(
        parameter.dtype == torch.float64
        for parameter in disconnected.model.parameters()
    )

    outer.eval()
    assert not composite.model.training
    assert not inner.training
    assert not disconnected.model.training
    outer.train()
    assert composite.model.training
    assert inner.training
    assert disconnected.model.training


def test_moe_rejects_router_expert_count_mismatch() -> None:
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    expert = FFNExpertNode(name="expert", d_model=8, d_ff=16)

    with pytest.raises(ValueError, match="expected 2 expert nodes, got 1"):
        MoELayerNode(name="moe", gating_node=gate, expert_nodes=[expert])


def test_sparse_moe_rejects_declared_router_dimension_mismatch() -> None:
    gate = SoftmaxGatingNode(name="gate", d_model=4, num_experts=2)
    experts = [
        FFNExpertNode(name=f"expert_{index}", d_model=4, d_ff=16)
        for index in range(2)
    ]

    with pytest.raises(ValueError, match="gating_node d_model 4 does not match 8"):
        SparseTopKMoELayerNode(
            name="moe",
            d_model=8,
            num_experts=2,
            gating_node=gate,
            expert_nodes=experts,
        )


def test_sparse_moe_rejects_expert_dimension_mismatch() -> None:
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    experts = [
        FFNExpertNode(name="expert_0", d_model=8, d_ff=16),
        FFNExpertNode(name="expert_1", d_model=4, d_ff=16),
    ]

    with pytest.raises(ValueError, match="expert 1 d_model 4 does not match 8"):
        SparseTopKMoELayerNode(
            name="moe",
            d_model=8,
            num_experts=2,
            gating_node=gate,
            expert_nodes=experts,
        )


def test_sparse_top2_moe_requires_two_experts() -> None:
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=1)
    expert = FFNExpertNode(name="expert", d_model=8, d_ff=16)

    with pytest.raises(ValueError, match="num_experts must be >= 2"):
        SparseTopKMoELayerNode(
            name="moe",
            d_model=8,
            num_experts=1,
            gating_node=gate,
            expert_nodes=[expert],
        )


def _sparse_moe(num_experts: int, top_k: int) -> SparseTopKMoELayerNode:
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=num_experts)
    experts = [
        FFNExpertNode(name=f"expert_{index}", d_model=8, d_ff=16)
        for index in range(num_experts)
    ]
    return SparseTopKMoELayerNode(
        name="moe",
        d_model=8,
        num_experts=num_experts,
        top_k=top_k,
        gating_node=gate,
        expert_nodes=experts,
    )


def test_sparse_moe_rejects_invalid_top_k() -> None:
    with pytest.raises(ValueError, match="top_k must be in"):
        _sparse_moe(num_experts=3, top_k=4)
    with pytest.raises(ValueError, match="top_k must be in"):
        _sparse_moe(num_experts=3, top_k=0)


def test_sparse_moe_router_stats_shapes_and_topk_counts() -> None:
    num_experts, top_k = 4, 3
    moe = _sparse_moe(num_experts=num_experts, top_k=top_k)
    batch, seq = 2, 5
    x = torch.randn(batch, seq, 8)
    pad = torch.zeros(batch, seq, dtype=torch.bool)

    output, importance, selected, z_loss, entropy = moe(
        x, pad, return_router_stats=True
    )

    assert output.shape == (batch, seq, 8)
    assert importance.shape == (num_experts,)
    assert selected.shape == (num_experts,)
    assert z_loss.shape == ()
    assert entropy.shape == ()
    # Every valid token selects exactly top_k experts.
    assert float(selected.sum()) == float(batch * seq * top_k)


def test_sparse_moe_topk_dispatch_runs_at_most_topk_experts() -> None:
    num_experts, top_k = 8, 2
    moe = _sparse_moe(num_experts=num_experts, top_k=top_k)

    invoked: set[str] = set()
    for expert in moe.expert_nodes:
        model = expert.model

        def counting(x: torch.Tensor, _name: str = expert.name, _m=model) -> torch.Tensor:
            invoked.add(_name)
            return _m(x)

        expert.model = counting  # type: ignore[assignment]

    # Single token can select at most top_k experts, independent of pool size.
    moe(torch.randn(1, 1, 8), torch.zeros(1, 1, dtype=torch.bool))
    assert 1 <= len(invoked) <= top_k
    assert len(invoked) < num_experts

