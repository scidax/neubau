from __future__ import annotations

from typing import Any, Literal
from unittest import mock

import pytest
import torch

from neubau.node_types import FFNExpertNode, SoftmaxGatingNode, SparseTopKMoELayerNode


def _experts(num_experts: int, d_model: int, d_ff: int, activations: list[str] | None = None) -> list[FFNExpertNode]:
    names = activations or ["gelu"] * num_experts
    return [
        FFNExpertNode(name=f"expert_{index}", d_model=d_model, d_ff=d_ff, activation=names[index])  # type: ignore[arg-type]
        for index in range(num_experts)
    ]


def _layer(
    experts: list[FFNExpertNode],
    *,
    gate: SoftmaxGatingNode,
    dispatch: Literal["grouped", "loop"],
    capacity_factor: float = 1.25,
    top_k: int = 2,
) -> SparseTopKMoELayerNode:
    return SparseTopKMoELayerNode(
        name=f"moe_{dispatch}",
        d_model=experts[0].d_model,
        num_experts=len(experts),
        top_k=top_k,
        capacity_factor=capacity_factor,
        gating_node=gate,
        expert_nodes=list(experts),
        dispatch=dispatch,
    )


def _run(layer: SparseTopKMoELayerNode, x: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return layer(x, pad_mask, return_router_stats=True)


def _gradients(
    layer: SparseTopKMoELayerNode, x: torch.Tensor, pad_mask: torch.Tensor, upstream: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Return the gradients of every expert and router weight and of the input."""

    for node in layer.child_nodes():
        assert node.model is not None
        node.model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    output = layer(x, pad_mask)[0]
    (output * upstream).sum().backward()
    grads = {"input": x.grad.clone()}  # type: ignore[union-attr]
    for node in layer.child_nodes():
        assert node.model is not None
        for name, parameter in node.model.named_parameters():
            assert parameter.grad is not None, f"{node.name}.{name} got no gradient"
            grads[f"{node.name}.{name}"] = parameter.grad.clone()
    return grads


def _count_grouped_mm() -> Any:
    return mock.patch.object(
        torch.nn.functional, "grouped_mm", side_effect=torch.nn.functional.grouped_mm, autospec=True
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_dispatch_compiles_and_matches_eager(dtype: torch.dtype) -> None:
    # torch.compile traces grouped_mm only in bfloat16, so float32 runs the experts block by block there.
    torch.manual_seed(0)
    experts = _experts(num_experts=4, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=4)
    layer = _layer(experts, gate=gate, dispatch="grouped", capacity_factor=0.0)
    for node in layer.child_nodes():
        assert node.model is not None
        node.model.to(dtype)
    x = torch.randn(2, 6, 8, dtype=dtype)
    pad_mask = torch.zeros(2, 6, dtype=torch.bool)
    pad_mask[1, 4:] = True

    expected = layer(x, pad_mask)[0]
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend="aot_eager")
    torch.testing.assert_close(compiled(x, pad_mask)[0], expected)


@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
def test_grouped_dispatch_matches_the_loop(capacity_factor: float) -> None:
    torch.manual_seed(0)
    experts = _experts(num_experts=4, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=4)
    grouped = _layer(experts, gate=gate, dispatch="grouped", capacity_factor=capacity_factor)
    loop = _layer(experts, gate=gate, dispatch="loop", capacity_factor=capacity_factor)
    x = torch.randn(3, 14, 8)
    pad_mask = torch.zeros(3, 14, dtype=torch.bool)
    pad_mask[1, 10:] = True
    pad_mask[2, 3:] = True

    with _count_grouped_mm() as grouped_mm:
        grouped_result = _run(grouped, x, pad_mask)
    assert grouped_mm.call_count == 2
    loop_result = _run(loop, x, pad_mask)

    for grouped_value, loop_value in zip(grouped_result, loop_result, strict=True):
        torch.testing.assert_close(grouped_value, loop_value)
    upstream = torch.randn(3, 14, 8)
    grouped_grads = _gradients(grouped, x, pad_mask, upstream)
    loop_grads = _gradients(loop, x, pad_mask, upstream)
    assert grouped_grads.keys() == loop_grads.keys()
    for name, value in grouped_grads.items():
        torch.testing.assert_close(value, loop_grads[name], msg=name)


def test_grouped_dispatch_drops_the_same_pairs_as_the_loop_at_capacity() -> None:
    torch.manual_seed(1)
    experts = _experts(num_experts=4, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=4)
    grouped = _layer(experts, gate=gate, dispatch="grouped", capacity_factor=0.5)
    loop = _layer(experts, gate=gate, dispatch="loop", capacity_factor=0.5)
    x = torch.randn(1, 40, 8)
    pad_mask = torch.zeros(1, 40, dtype=torch.bool)

    # 40 tokens with top-2 routing over 4 experts give 20 pairs per expert on average,
    # against a capacity of 0.5 * 40 * 2 // 4 + 1 = 11, so pairs are dropped.
    selected = _run(loop, x, pad_mask)[2]
    assert float(selected.max()) > 11
    torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0])


def test_grouped_dispatch_runs_expert_blocks_when_grouped_kernels_cannot() -> None:
    torch.manual_seed(2)
    # d_model 6 in float32 is 24 bytes, not a multiple of 16; mixed activations differ per expert.
    cases = [
        (_experts(num_experts=3, d_model=6, d_ff=16), 6),
        (_experts(num_experts=3, d_model=8, d_ff=16, activations=["gelu", "relu", "gelu"]), 8),
    ]
    for experts, d_model in cases:
        gate = SoftmaxGatingNode(name="gate", d_model=d_model, num_experts=3)
        grouped = _layer(experts, gate=gate, dispatch="grouped")
        loop = _layer(experts, gate=gate, dispatch="loop")
        x = torch.randn(2, 9, d_model)
        pad_mask = torch.zeros(2, 9, dtype=torch.bool)
        pad_mask[0, 7:] = True
        with _count_grouped_mm() as grouped_mm:
            grouped_output = grouped(x, pad_mask)[0]
        assert grouped_mm.call_count == 0
        torch.testing.assert_close(grouped_output, loop(x, pad_mask)[0])
        upstream = torch.randn(2, 9, d_model)
        loop_grads = _gradients(loop, x, pad_mask, upstream)
        for name, value in _gradients(grouped, x, pad_mask, upstream).items():
            torch.testing.assert_close(value, loop_grads[name], msg=name)


def test_grouped_dispatch_in_bfloat16_matches_the_loop_up_to_rounding() -> None:
    torch.manual_seed(3)
    experts = _experts(num_experts=4, d_model=16, d_ff=32)
    gate = SoftmaxGatingNode(name="gate", d_model=16, num_experts=4)
    grouped = _layer(experts, gate=gate, dispatch="grouped")
    loop = _layer(experts, gate=gate, dispatch="loop")
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(torch.bfloat16)
    x = torch.randn(2, 12, 16, dtype=torch.bfloat16)
    pad_mask = torch.zeros(2, 12, dtype=torch.bool)

    with _count_grouped_mm() as grouped_mm:
        grouped_output = grouped(x, pad_mask)[0]
    assert grouped_mm.call_count == 2
    torch.testing.assert_close(grouped_output, loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dispatch", ["grouped", "loop"])
def test_sparse_moe_runs_under_bfloat16_autocast(dispatch: Literal["grouped", "loop"]) -> None:
    torch.manual_seed(6)
    experts = _experts(num_experts=4, d_model=16, d_ff=32)
    gate = SoftmaxGatingNode(name="gate", d_model=16, num_experts=4)
    layer = _layer(experts, gate=gate, dispatch=dispatch)
    reference = _layer(experts, gate=gate, dispatch="loop")
    x = torch.randn(2, 12, 16)
    pad_mask = torch.zeros(2, 12, dtype=torch.bool)
    pad_mask[1, 8:] = True

    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer(x, pad_mask)[0]
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, reference(x, pad_mask)[0], rtol=3e-2, atol=3e-2)


def test_grouped_dispatch_keeps_expert_identity_when_an_expert_is_added() -> None:
    torch.manual_seed(4)
    experts = _experts(num_experts=4, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=4)
    layer = _layer(experts, gate=gate, dispatch="grouped")
    x = torch.randn(2, 6, 8)
    pad_mask = torch.zeros(2, 6, dtype=torch.bool)
    layer(x, pad_mask)
    weights_before = {
        expert.name: {name: value.clone() for name, value in expert.model.state_dict().items()}  # type: ignore[union-attr]
        for expert in experts
    }

    added = FFNExpertNode(name="expert_4", d_model=8, d_ff=16)
    grown = _layer(
        [*experts, added],
        gate=SoftmaxGatingNode(name="gate_5", d_model=8, num_experts=5),
        dispatch="grouped",
    )
    loop = _layer(list(grown.expert_nodes), gate=grown.gating_node, dispatch="loop")  # type: ignore[arg-type]

    assert all(old is new for old, new in zip(experts, grown.expert_nodes[:4], strict=True))
    for expert in experts:
        for name, value in expert.model.state_dict().items():  # type: ignore[union-attr]
            assert torch.equal(value, weights_before[expert.name][name])
    torch.testing.assert_close(grown(x, pad_mask)[0], loop(x, pad_mask)[0])


def test_sparse_moe_rejects_unknown_dispatch() -> None:
    experts = _experts(num_experts=2, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    with pytest.raises(ValueError, match="dispatch must be 'grouped' or 'loop', got 'sorted'"):
        _layer(experts, gate=gate, dispatch="sorted")  # type: ignore[arg-type]


def test_sparse_moe_dispatch_is_persisted_and_defaults_to_grouped_for_older_payloads() -> None:
    experts = _experts(num_experts=2, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    layer = _layer(experts, gate=gate, dispatch="loop")

    payload = layer.to_persisted_config()
    assert payload["dispatch"] == "loop"
    restored = SparseTopKMoELayerNode.from_persisted_storage(name="moe", payload=payload, child_nodes=[gate, *experts])
    assert restored.dispatch == "loop"

    older = {key: value for key, value in payload.items() if key != "dispatch"}
    restored_older = SparseTopKMoELayerNode.from_persisted_storage(
        name="moe", payload=older, child_nodes=[gate, *experts]
    )
    assert restored_older.dispatch == "grouped"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_dispatch_on_cuda_in_bfloat16_matches_the_loop() -> None:
    torch.manual_seed(5)
    device = torch.device("cuda")
    experts = _experts(num_experts=8, d_model=64, d_ff=256)
    gate = SoftmaxGatingNode(name="gate", d_model=64, num_experts=8)
    grouped = _layer(experts, gate=gate, dispatch="grouped", capacity_factor=0.0)
    loop = _layer(experts, gate=gate, dispatch="loop", capacity_factor=0.0)
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(device)
    x = torch.randn(4, 100, 64, device=device)
    pad_mask = torch.zeros(4, 100, dtype=torch.bool, device=device)
    pad_mask[1, 60:] = True

    with torch.autocast("cuda", dtype=torch.bfloat16), _count_grouped_mm() as grouped_mm:
        grouped_output = grouped(x, pad_mask)[0]
        loop_output = loop(x, pad_mask)[0]
    assert grouped_mm.call_count == 2
    torch.testing.assert_close(grouped_output, loop_output, rtol=3e-2, atol=3e-2)
