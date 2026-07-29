from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from baukasten_core import Network
from baukasten_core.builders import build_sparse_top2_moe_ffn_node
from baukasten_core.node_types import (
    CausalEncoderLayer,
    CompositeNode,
    EncoderLayer,
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    Node,
    OutputNode,
    SoftmaxGatingNode,
    SparseTop2MoELayerNode,
)


def _sparse_moe(
    *,
    capacity_factor: float = 1.25,
    input_jitter_eps: float | None = None,
) -> SparseTop2MoELayerNode:
    return build_sparse_top2_moe_ffn_node(
        name="moe",
        d_model=4,
        d_ff=8,
        num_experts=2,
        capacity_factor=capacity_factor,
        input_jitter_eps=input_jitter_eps,
    )


def test_network_eval_disables_jitter_on_unregistered_moe_coordinator() -> None:
    moe = _sparse_moe(input_jitter_eps=0.5)
    network = Network(
        name="moe_network",
        nodes={
            "x": InputNode(name="x", schema=[3, 4]),
            "moe": moe,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "moe")
    network.link("moe", "out")

    network.eval()

    assert moe.model is not None
    assert not moe.model.training
    x = torch.randn(2, 3, 4)
    torch.manual_seed(0)
    output_a = network(x=x)["out"]
    torch.manual_seed(1)
    output_b = network(x=x)["out"]
    assert torch.equal(output_a, output_b)


def test_sparse_moe_masked_capacity_uses_only_valid_tokens() -> None:
    moe = _sparse_moe(capacity_factor=0.5)
    with torch.no_grad():
        assert isinstance(moe.gating_node.model, torch.nn.Linear)
        moe.gating_node.model.weight.zero_()
        moe.gating_node.model.bias.copy_(torch.tensor([10.0, 0.0]))

    call_sizes: list[int] = []
    for expert in moe.expert_nodes:
        assert expert.model is not None
        original_forward = expert.model.forward

        def spy(x: Tensor, *, forward: Any = original_forward) -> Tensor:
            call_sizes.append(int(x.shape[0]))
            return forward(x)

        expert.model.forward = spy

    x = torch.randn(1, 8, 4)
    pad_mask = torch.tensor([[False, False, False, True, True, True, True, True]])
    output = moe(x, pad_mask)[0]

    assert call_sizes == [2, 2]
    assert torch.equal(output[pad_mask], torch.zeros_like(output[pad_mask]))


def test_sparse_moe_masked_output_ignores_padded_values() -> None:
    moe = _sparse_moe(capacity_factor=0.5)
    moe.model.eval()
    pad_mask = torch.tensor([[False, False, True, True, True, True]])
    x = torch.randn(1, 6, 4)
    changed = x.clone()
    changed[pad_mask] = float("nan")

    output = moe(x, pad_mask)[0]
    changed_output = moe(changed, pad_mask)[0]

    assert torch.equal(output[~pad_mask], changed_output[~pad_mask])
    assert torch.equal(output[pad_mask], torch.zeros_like(output[pad_mask]))
    assert torch.equal(changed_output[pad_mask], torch.zeros_like(changed_output[pad_mask]))


def test_sparse_moe_all_padded_skips_children_and_returns_differentiable_zeros() -> None:
    moe = _sparse_moe(input_jitter_eps=0.5)

    def fail(*args: Any, **kwargs: Any) -> Tensor:
        raise AssertionError("masked MoE child should not execute")

    assert moe.gating_node.model is not None
    moe.gating_node.model.forward = fail
    for expert in moe.expert_nodes:
        assert expert.model is not None
        expert.model.forward = fail

    x = torch.randn(2, 3, 4, requires_grad=True)
    output = moe(x, torch.ones(2, 3, dtype=torch.bool))[0]

    assert output.requires_grad
    assert torch.equal(output, torch.zeros_like(output))
    output.sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad, torch.zeros_like(x.grad))


@pytest.mark.parametrize(
    ("pad_mask", "message"),
    [
        (torch.zeros(2, 3), "dtype=bool"),
        (torch.zeros(2, 2, dtype=torch.bool), "must have shape"),
        (torch.zeros(2, 3, dtype=torch.bool, device="meta"), "expected cpu"),
    ],
)
def test_sparse_moe_rejects_invalid_masks(pad_mask: Tensor, message: str) -> None:
    moe = _sparse_moe()
    with pytest.raises(ValueError, match=message):
        moe(torch.randn(2, 3, 4), pad_mask)


class RecordingSparseMoE(SparseTop2MoELayerNode):
    """Sparse MoE test double recording padding-mask handoff."""

    def __init__(self) -> None:
        super().__init__(
            name="recording_moe",
            d_model=4,
            num_experts=2,
            gating_node=SoftmaxGatingNode(name="gate", d_model=4, num_experts=2),
            expert_nodes=[
                FFNExpertNode(name="expert_0", d_model=4, d_ff=8),
                FFNExpertNode(name="expert_1", d_model=4, d_ff=8),
            ],
        )
        self.seen_pad_mask: Tensor | None = None

    def __call__(
        self, x: Tensor, pad_mask: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        self.seen_pad_mask = pad_mask
        return (torch.zeros_like(x),)


class OneArgumentFFN(Node):
    """Custom FFN test double accepting only hidden states."""

    def __init__(self) -> None:
        super().__init__(name="custom_ffn")
        self.called = False

    def __call__(self, x: Tensor) -> tuple[Tensor, ...]:
        self.called = True
        return (torch.zeros_like(x),)


@pytest.mark.parametrize("layer_type", [EncoderLayer, CausalEncoderLayer])
def test_encoder_hands_pad_mask_to_sparse_moe(layer_type: type[EncoderLayer]) -> None:
    moe = RecordingSparseMoE()
    layer = layer_type(
        name="encoder", d_model=4, num_heads=2, d_ff=8, ffn_node=moe
    )
    x = torch.randn(2, 3, 4)
    pad_mask = torch.tensor([[False, False, True], [False, True, True]])

    if isinstance(layer, CausalEncoderLayer):
        layer(x, pad_mask, torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1))
    else:
        layer(x, pad_mask)

    assert moe.seen_pad_mask is pad_mask


@pytest.mark.parametrize("layer_type", [EncoderLayer, CausalEncoderLayer])
def test_encoder_keeps_one_argument_custom_ffn_compatibility(
    layer_type: type[EncoderLayer],
) -> None:
    custom_ffn = OneArgumentFFN()
    layer = layer_type(
        name="encoder", d_model=4, num_heads=2, d_ff=8, ffn_node=custom_ffn
    )
    x = torch.randn(2, 3, 4)
    pad_mask = torch.zeros(2, 3, dtype=torch.bool)

    if isinstance(layer, CausalEncoderLayer):
        layer(x, pad_mask, torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1))
    else:
        layer(x, pad_mask)

    assert custom_ffn.called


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

    assert inner.execution_order is not None
    assert [node.name for node in composite.child_nodes()] == [
        *(inner.nodes[key].name for key in inner.execution_order),
        "disconnected",
    ]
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
