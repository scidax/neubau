from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from typing import Any, Literal
from unittest import mock

import pytest
import torch
import torch.autograd.forward_ad as forward_ad
import torch.nn.utils.prune

from neubau.node_types import FFNExpertNode, SoftmaxGatingNode, SparseTopKMoELayerNode


def _experts(
    num_experts: int, d_model: int, d_ff: int, activations: list[str] | None = None, dropout_p: float = 0.0
) -> list[FFNExpertNode]:
    names = activations or ["gelu"] * num_experts
    return [
        FFNExpertNode(name=f"expert_{index}", d_model=d_model, d_ff=d_ff, activation=names[index], dropout_p=dropout_p)  # type: ignore[arg-type]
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


def _pair(
    num_experts: int = 4, d_model: int = 16, d_ff: int = 32, **layer_options: Any
) -> tuple[SparseTopKMoELayerNode, SparseTopKMoELayerNode]:
    """Return a grouped and a loop layer over the same router and experts."""

    experts = _experts(num_experts, d_model, d_ff, dropout_p=layer_options.pop("dropout_p", 0.0))
    gate = SoftmaxGatingNode(name="gate", d_model=d_model, num_experts=num_experts)
    return (
        _layer(experts, gate=gate, dispatch="grouped", **layer_options),
        _layer(experts, gate=gate, dispatch="loop", **layer_options),
    )


def _inputs(
    batch: int, seq_len: int, d_model: int, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch, seq_len, d_model, dtype=dtype)
    pad_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    pad_mask[-1, seq_len // 2 :] = True
    return x, pad_mask


def _run(layer: SparseTopKMoELayerNode, x: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return layer(x, pad_mask, return_router_stats=True)


def _gradients(
    layer: SparseTopKMoELayerNode,
    x: torch.Tensor,
    pad_mask: torch.Tensor,
    upstream: torch.Tensor,
    context: Callable[[], Any] = contextlib.nullcontext,
) -> dict[str, torch.Tensor | None]:
    """Return the gradients of every expert and router parameter and of the input."""

    for node in layer.child_nodes():
        assert node.model is not None
        node.model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    with context():
        output = layer(x, pad_mask)[0]
    (output.float() * upstream).sum().backward()
    grads: dict[str, torch.Tensor | None] = {"input": x.grad.clone()}  # type: ignore[union-attr]
    for node in layer.child_nodes():
        assert node.model is not None
        for name, parameter in node.model.named_parameters():
            grads[f"{node.name}.{name}"] = None if parameter.grad is None else parameter.grad.clone()
    return grads


def _assert_same_gradients(
    grouped: dict[str, torch.Tensor | None],
    loop: dict[str, torch.Tensor | None],
    *,
    bfloat16_steps: int = 0,
    **tolerance: float,
) -> None:
    """Assert equal gradients, with ``atol`` at least ``bfloat16_steps`` steps of bfloat16 at each one's largest entry.

    A product in bfloat16 rounds each term it sums to about 2**-7 of the term's size, so an entry
    that sums terms as large as the gradient's largest entries can be off by that much, however
    small the entry itself is.
    """

    assert grouped.keys() == loop.keys()
    for name, value in grouped.items():
        expected = loop[name]
        assert (value is None) == (expected is None), name
        if value is not None and expected is not None:
            widened = dict(tolerance)
            if bfloat16_steps:
                step = torch.finfo(torch.bfloat16).eps * float(expected.abs().max())
                widened["atol"] = max(widened["atol"], bfloat16_steps * step)
            torch.testing.assert_close(value, expected, msg=name, **widened)


@contextlib.contextmanager
def _count_grouped_mm() -> Iterator[Any]:
    with mock.patch.object(
        torch.nn.functional, "grouped_mm", side_effect=torch.nn.functional.grouped_mm, autospec=True
    ) as grouped_mm:
        yield grouped_mm


def _bf16_autocast() -> Any:
    return torch.autocast("cpu", dtype=torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grouped_dispatch_compiles_and_matches_eager(dtype: torch.dtype) -> None:
    # float32 runs the experts block by block, bfloat16 through grouped_mm.
    torch.manual_seed(0)
    grouped, _ = _pair(capacity_factor=0.0)
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(dtype)
    x, pad_mask = _inputs(2, 6, 16, dtype)

    expected = grouped(x, pad_mask)[0]
    torch._dynamo.reset()
    compiled = torch.compile(grouped, backend="aot_eager")
    torch.testing.assert_close(compiled(x, pad_mask)[0], expected)


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
def test_grouped_dispatch_in_float32_matches_the_loop(capacity_factor: float, top_k: int) -> None:
    # In float32 the grouped dispatch runs each expert's module on its block.
    torch.manual_seed(0)
    grouped, loop = _pair(capacity_factor=capacity_factor, top_k=top_k)
    x, pad_mask = _inputs(3, 14, 16)

    with _count_grouped_mm() as grouped_mm:
        grouped_result = _run(grouped, x, pad_mask)
    assert grouped_mm.call_count == 0
    loop_result = _run(loop, x, pad_mask)
    for grouped_value, loop_value in zip(grouped_result, loop_result, strict=True):
        torch.testing.assert_close(grouped_value, loop_value)
    upstream = torch.randn(3, 14, 16)
    _assert_same_gradients(_gradients(grouped, x, pad_mask, upstream), _gradients(loop, x, pad_mask, upstream))


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
def test_grouped_kernels_under_bfloat16_autocast_match_the_loop(capacity_factor: float, top_k: int) -> None:
    torch.manual_seed(1)
    grouped, loop = _pair(capacity_factor=capacity_factor, top_k=top_k)
    x, pad_mask = _inputs(3, 20, 16)

    with _bf16_autocast(), _count_grouped_mm() as grouped_mm:
        grouped_output = grouped(x, pad_mask)[0]
    assert grouped_mm.call_count == 2
    with _bf16_autocast():
        loop_output = loop(x, pad_mask)[0]
    torch.testing.assert_close(grouped_output, loop_output, rtol=2e-2, atol=2e-2)
    upstream = torch.randn(3, 20, 16)
    _assert_same_gradients(
        _gradients(grouped, x, pad_mask, upstream, _bf16_autocast),
        _gradients(loop, x, pad_mask, upstream, _bf16_autocast),
        rtol=5e-2,
        atol=5e-2,
    )


@pytest.mark.parametrize("top_k", [1, 2])
def test_both_dispatches_keep_the_same_pairs_at_capacity(top_k: int) -> None:
    # With top_k=1 every combine weight is 1, so the router probability decides, then the
    # token position.
    torch.manual_seed(2)
    grouped, loop = _pair(capacity_factor=0.5, top_k=top_k)
    x = torch.randn(1, 40, 16)
    pad_mask = torch.zeros(1, 40, dtype=torch.bool)

    selected = _run(loop, x, pad_mask)[2]
    capacity = int(0.5 * 40 * top_k // 4 + 1)
    assert float(selected.max()) > capacity
    for dtype_context in (contextlib.nullcontext, _bf16_autocast):
        with dtype_context():
            torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)


def test_capacity_keeps_the_higher_router_probability_and_then_the_earlier_token() -> None:
    from neubau.node_types.moe import _capacity_order

    combine = torch.tensor([1.0, 1.0, 1.0, 0.5, 1.0])
    probs = torch.tensor([0.6, 0.9, 0.6, 0.99, 0.7])
    assert _capacity_order(combine, probs).tolist() == [1, 4, 0, 2, 3]


def test_capacity_takes_the_form_for_torch_export_only_in_a_traced_thread() -> None:
    # torch.compiler.is_exporting() reads a process-wide flag, so it is True in eager code too while
    # another thread exports
    grouped, _ = _pair(capacity_factor=1.25)
    with (
        mock.patch.object(torch.compiler, "is_exporting", return_value=True),
        mock.patch.object(torch, "sym_int", wraps=torch.sym_int) as sym_int,
    ):
        assert grouped._capacity(10, 2, 4) == 7
        assert not sym_int.called
        with mock.patch.object(torch.compiler, "is_dynamo_compiling", return_value=True):
            assert grouped._capacity(10, 2, 4) == 7
        assert sym_int.called


@pytest.mark.parametrize("context", [contextlib.nullcontext, _bf16_autocast], ids=["float32", "bf16-autocast"])
def test_experts_without_tokens_get_no_gradient(context: Callable[[], Any]) -> None:
    torch.manual_seed(3)
    grouped, loop = _pair()
    gate_model = grouped.gating_node.model
    assert isinstance(gate_model, torch.nn.Linear)
    with torch.no_grad():
        gate_model.bias[3] = -1e4
    x, pad_mask = _inputs(2, 10, 16)
    upstream = torch.randn(2, 10, 16)

    with _count_grouped_mm() as grouped_mm:
        grouped_grads = _gradients(grouped, x, pad_mask, upstream, context)
    assert grouped_mm.call_count == (2 if context is _bf16_autocast else 0)
    assert grouped_grads["expert_3.0.weight"] is None and grouped_grads["expert_3.3.bias"] is None
    assert grouped_grads["expert_0.0.weight"] is not None
    _assert_same_gradients(grouped_grads, _gradients(loop, x, pad_mask, upstream, context), rtol=5e-2, atol=5e-2)


def _grouped_classes(layer: SparseTopKMoELayerNode, x: torch.Tensor, pad_mask: torch.Tensor) -> list[int]:
    """Return how many experts each grouped matrix multiplication covers, under bfloat16 autocast."""

    with _bf16_autocast(), _count_grouped_mm() as grouped_mm:
        layer(x, pad_mask)
    return [int(call.kwargs["offs"].numel()) for call in grouped_mm.call_args_list]


def test_experts_in_different_modes_run_their_own_dropout() -> None:
    # Freezing an expert with eval() turns its dropout off, so it leaves the class of the
    # training experts. Dropout with p=1 zeroes the hidden units of every training expert, which
    # makes the outputs comparable with the loop's.
    torch.manual_seed(4)
    grouped, loop = _pair(dropout_p=0.3)
    x, pad_mask = _inputs(2, 12, 16)
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.train()
    assert _grouped_classes(grouped, x, pad_mask) == [4, 4]

    for expert in grouped.expert_nodes:
        assert isinstance(expert.model, torch.nn.Sequential)
        expert.model[2].p = 1.0
    for frozen, classes in (((0,), [3, 3]), ((1, 2), [2, 2, 2, 2]), ((0, 1, 2, 3), [4, 4])):
        for expert in grouped.expert_nodes:
            assert expert.model is not None
            expert.model.train()
        for index in frozen:
            frozen_model = grouped.expert_nodes[index].model
            assert frozen_model is not None
            frozen_model.eval()
        assert _grouped_classes(grouped, x, pad_mask) == classes
        with _bf16_autocast():
            torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)


def test_an_expert_whose_dropout_changed_runs_its_own_module() -> None:
    torch.manual_seed(6)
    grouped, loop = _pair(capacity_factor=0.0)
    x, pad_mask = _inputs(2, 12, 16)
    expert_model = grouped.expert_nodes[2].model
    assert isinstance(expert_model, torch.nn.Sequential)
    expert_model[2].p = 0.5
    assert _grouped_classes(grouped, x, pad_mask) == [3, 3]
    # Only the changed expert draws a dropout mask; without a capacity its block holds its rows
    # in token order, as in the loop, so both dispatches draw the same mask
    outputs = []
    for layer in (grouped, loop):
        torch.manual_seed(5)
        with _bf16_autocast():
            outputs.append(layer(x, pad_mask)[0])
    torch.testing.assert_close(outputs[0], outputs[1], rtol=2e-2, atol=2e-2)


class _OffsetLinear(torch.nn.Linear):
    """A Linear whose forward adds an offset, as a low-rank adapter would add its delta."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input) + 1.0


def test_experts_whose_modules_override_forward_or_have_hooks_run_their_own_modules() -> None:
    torch.manual_seed(7)
    x, pad_mask = _inputs(2, 12, 16)

    grouped, loop = _pair()
    expert_model = grouped.expert_nodes[1].model
    assert isinstance(expert_model, torch.nn.Sequential)
    replacement = _OffsetLinear(16, 32)
    replacement.load_state_dict(expert_model[0].state_dict())
    expert_model[0] = replacement
    assert _grouped_classes(grouped, x, pad_mask) == [3, 3]
    with _bf16_autocast():
        torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)

    grouped, _ = _pair()
    calls: list[int] = []
    expert_model = grouped.expert_nodes[0].model
    assert isinstance(expert_model, torch.nn.Sequential)
    handle = expert_model[3].register_forward_hook(lambda *_: calls.append(1))
    assert _grouped_classes(grouped, x, pad_mask) == [3, 3]
    assert calls
    handle.remove()
    assert _grouped_classes(grouped, x, pad_mask) == [4, 4]

    handle = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
    try:
        assert _grouped_classes(grouped, x, pad_mask) == []
    finally:
        handle.remove()


def test_a_pruned_expert_trains_for_several_steps() -> None:
    # Pruning recomputes the weight in a forward pre-hook, which the grouped kernels skip.
    torch.manual_seed(8)
    grouped, _ = _pair()
    expert_model = grouped.expert_nodes[0].model
    assert isinstance(expert_model, torch.nn.Sequential)
    torch.nn.utils.prune.l1_unstructured(expert_model[0], name="weight", amount=0.5)
    parameters = [parameter for node in grouped.child_nodes() for parameter in node.model.parameters()]  # type: ignore[union-attr]
    optimiser = torch.optim.SGD(parameters, lr=0.1)
    x, pad_mask = _inputs(2, 12, 16)
    for _ in range(3):
        optimiser.zero_grad()
        with _bf16_autocast():
            grouped(x, pad_mask)[0].float().sum().backward()
        optimiser.step()
    assert _grouped_classes(grouped, x, pad_mask) == [3, 3]


def test_a_float64_layer_under_bfloat16_autocast_stays_in_float64() -> None:
    torch.manual_seed(9)
    grouped, loop = _pair()
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.double()
    x, pad_mask = _inputs(2, 12, 16, torch.float64)
    assert _grouped_classes(grouped, x, pad_mask) == []
    with _bf16_autocast():
        torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0])


def test_grouped_dispatch_runs_expert_blocks_when_grouped_kernels_cannot() -> None:
    torch.manual_seed(10)
    # d_model 12 in bfloat16 is 24 bytes, not a multiple of 16
    experts = _experts(num_experts=3, d_model=12, d_ff=32)
    gate = SoftmaxGatingNode(name="gate", d_model=12, num_experts=3)
    grouped = _layer(experts, gate=gate, dispatch="grouped")
    loop = _layer(experts, gate=gate, dispatch="loop")
    x, pad_mask = _inputs(2, 9, 12)
    assert _grouped_classes(grouped, x, pad_mask) == []
    with _bf16_autocast():
        torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0])
    upstream = torch.randn(2, 9, 12)
    _assert_same_gradients(
        _gradients(grouped, x, pad_mask, upstream, _bf16_autocast),
        _gradients(loop, x, pad_mask, upstream, _bf16_autocast),
    )


@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
def test_experts_of_different_classes_run_in_a_group_each(capacity_factor: float) -> None:
    # The two activations make two classes, [0, 2] and [1, 3]; expert 4 is alone in its class
    # and runs its own module.
    torch.manual_seed(15)
    experts = _experts(num_experts=5, d_model=16, d_ff=32, activations=["gelu", "relu", "gelu", "relu", "relu"])
    experts[4] = FFNExpertNode(name="expert_4", d_model=16, d_ff=64, activation="relu")
    gate = SoftmaxGatingNode(name="gate", d_model=16, num_experts=5)
    grouped = _layer(experts, gate=gate, dispatch="grouped", capacity_factor=capacity_factor)
    loop = _layer(experts, gate=gate, dispatch="loop", capacity_factor=capacity_factor)
    x, pad_mask = _inputs(2, 9, 16)
    assert _grouped_classes(grouped, x, pad_mask) == [2, 2, 2, 2]
    with _bf16_autocast():
        torch.testing.assert_close(grouped(x, pad_mask)[0], loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)
    upstream = torch.randn(2, 9, 16)
    _assert_same_gradients(
        _gradients(grouped, x, pad_mask, upstream, _bf16_autocast),
        _gradients(loop, x, pad_mask, upstream, _bf16_autocast),
        rtol=5e-2,
        atol=5e-2,
    )


def test_grouped_kernels_on_bfloat16_weights_match_the_loop_up_to_rounding() -> None:
    torch.manual_seed(11)
    grouped, loop = _pair()
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(torch.bfloat16)
    x, pad_mask = _inputs(2, 12, 16, torch.bfloat16)

    with _count_grouped_mm() as grouped_mm:
        grouped_output = grouped(x, pad_mask)[0]
    assert grouped_mm.call_count == 2
    torch.testing.assert_close(grouped_output, loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dispatch", ["grouped", "loop"])
def test_sparse_moe_runs_under_bfloat16_autocast(dispatch: Literal["grouped", "loop"]) -> None:
    torch.manual_seed(12)
    grouped, loop = _pair()
    layer = grouped if dispatch == "grouped" else loop
    x, pad_mask = _inputs(2, 12, 16)

    with _bf16_autocast(), _count_grouped_mm() as grouped_mm:
        output = layer(x, pad_mask)[0]
    assert grouped_mm.call_count == (2 if dispatch == "grouped" else 0)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, loop(x, pad_mask)[0], rtol=3e-2, atol=3e-2)


def test_grouped_dispatch_keeps_expert_identity_when_an_expert_is_added() -> None:
    torch.manual_seed(13)
    experts = _experts(num_experts=4, d_model=16, d_ff=32)
    gate = SoftmaxGatingNode(name="gate", d_model=16, num_experts=4)
    layer = _layer(experts, gate=gate, dispatch="grouped")
    x, pad_mask = _inputs(2, 6, 16)
    with _bf16_autocast():
        layer(x, pad_mask)
    weights_before = {
        expert.name: {name: value.clone() for name, value in expert.model.state_dict().items()}  # type: ignore[union-attr]
        for expert in experts
    }

    added = FFNExpertNode(name="expert_4", d_model=16, d_ff=32)
    grown = _layer(
        [*experts, added],
        gate=SoftmaxGatingNode(name="gate_5", d_model=16, num_experts=5),
        dispatch="grouped",
    )
    loop = _layer(list(grown.expert_nodes), gate=grown.gating_node, dispatch="loop")  # type: ignore[arg-type]

    assert all(old is new for old, new in zip(experts, grown.expert_nodes[:4], strict=True))
    for expert in experts:
        for name, value in expert.model.state_dict().items():  # type: ignore[union-attr]
            assert torch.equal(value, weights_before[expert.name][name])
    with _bf16_autocast():
        torch.testing.assert_close(grown(x, pad_mask)[0], loop(x, pad_mask)[0], rtol=2e-2, atol=2e-2)


def test_sparse_moe_rejects_unknown_dispatch() -> None:
    experts = _experts(num_experts=2, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    with pytest.raises(ValueError, match="dispatch must be 'grouped', 'loop' or 'fixed', got 'sorted'"):
        _layer(experts, gate=gate, dispatch="sorted")  # type: ignore[arg-type]
    layer = _layer(experts, gate=gate, dispatch="grouped")
    with pytest.raises(ValueError, match="got 'Grouped'"):
        layer.dispatch = "Grouped"  # type: ignore[assignment]
    layer.dispatch = "loop"
    assert layer.dispatch == "loop"


def test_sparse_moe_dispatch_is_a_run_setting_and_defaults_to_grouped() -> None:
    experts = _experts(num_experts=2, d_model=8, d_ff=16)
    gate = SoftmaxGatingNode(name="gate", d_model=8, num_experts=2)
    layer = _layer(experts, gate=gate, dispatch="loop")

    payload = layer.to_persisted_config()
    assert "dispatch" not in payload
    assert SparseTopKMoELayerNode.RUN_SETTINGS == {"dispatch": "grouped", "kv_cache": None}
    restored = SparseTopKMoELayerNode.from_persisted_storage(name="moe", payload=payload, child_nodes=[gate, *experts])
    assert restored.dispatch == "grouped"

    # A configuration that holds the setting still sets it.
    restored_with_dispatch = SparseTopKMoELayerNode.from_persisted_storage(
        name="moe", payload={**payload, "dispatch": "loop"}, child_nodes=[gate, *experts]
    )
    assert restored_with_dispatch.dispatch == "loop"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("capacity_factor", [0.0, 1.25])
def test_grouped_dispatch_on_cuda_in_bfloat16_matches_the_loop(capacity_factor: float) -> None:
    torch.manual_seed(14)
    device = torch.device("cuda")
    grouped, loop = _pair(num_experts=8, d_model=64, d_ff=256, capacity_factor=capacity_factor)
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(device)
    x = torch.randn(4, 100, 64, device=device)
    pad_mask = torch.zeros(4, 100, dtype=torch.bool, device=device)
    pad_mask[1, 60:] = True

    def cuda_autocast() -> Any:
        return torch.autocast("cuda", dtype=torch.bfloat16)

    with cuda_autocast(), _count_grouped_mm() as grouped_mm:
        grouped_output = grouped(x, pad_mask)[0]
        loop_output = loop(x, pad_mask)[0]
    assert grouped_mm.call_count == 2
    torch.testing.assert_close(grouped_output, loop_output, rtol=3e-2, atol=3e-2)
    upstream = torch.randn(4, 100, 64, device=device)
    # The router's gradients sum over 400 tokens and reach about 20, where one step of bfloat16 is
    # 0.125: on an RTX 4090 the two dispatches differ by one such step, and each is as far from
    # float32 as the other
    _assert_same_gradients(
        _gradients(grouped, x, pad_mask, upstream, cuda_autocast),
        _gradients(loop, x, pad_mask, upstream, cuda_autocast),
        bfloat16_steps=2,
        rtol=5e-2,
        atol=5e-2,
    )


@pytest.mark.parametrize("dispatch", ["grouped", "loop", "fixed"])
@pytest.mark.parametrize("shape", [(0, 4, 8), (2, 0, 8)])
@pytest.mark.parametrize("with_pad_mask", [False, True])
def test_input_without_tokens_gives_zero_output_and_statistics(
    dispatch: Literal["grouped", "loop", "fixed"], shape: tuple[int, int, int], with_pad_mask: bool
) -> None:
    node = SparseTopKMoELayerNode(
        name="moe",
        d_model=8,
        num_experts=3,
        gating_node=SoftmaxGatingNode(name="gate", d_model=8, num_experts=3),
        expert_nodes=[FFNExpertNode(name=f"expert_{index}", d_model=8, d_ff=16) for index in range(3)],
        dispatch=dispatch,
    )
    x = torch.randn(*shape, requires_grad=True)
    pad_mask = torch.zeros(shape[:2], dtype=torch.bool) if with_pad_mask else None
    result = node(x, pad_mask, return_router_stats=True)

    assert result[0].shape == x.shape
    for value in result[1:]:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0
    sum(value.sum() for value in result).backward()


def test_forward_mode_differentiation_and_function_transforms_run_the_experts_own_modules() -> None:
    torch.manual_seed(12)
    grouped, loop = _pair(capacity_factor=0.0)
    for node in grouped.child_nodes():
        assert node.model is not None
        node.model.to(torch.bfloat16)
    x, pad_mask = _inputs(2, 6, 16, torch.bfloat16)
    tangent = torch.randn_like(x)
    with forward_ad.dual_level():
        tangents = [
            forward_ad.unpack_dual(layer(forward_ad.make_dual(x, tangent), pad_mask)[0]).tangent
            for layer in (grouped, loop)
        ]
    torch.testing.assert_close(tangents[0], tangents[1])

    expert = grouped.expert_nodes[0].model
    assert expert is not None
    parameters = {name: parameter.detach() for name, parameter in expert.named_parameters()}

    def loss(values: dict[str, torch.Tensor], layer: SparseTopKMoELayerNode) -> torch.Tensor:
        own = torch.func.functional_call(expert, values, (x,))
        return own.float().sum() + layer(x, pad_mask)[0].float().sum()

    grouped_gradients, loop_gradients = (torch.func.grad(loss)(parameters, layer) for layer in (grouped, loop))
    for name in parameters:
        torch.testing.assert_close(grouped_gradients[name], loop_gradients[name])


def test_a_pad_mask_breaks_no_graph_before_the_grouped_dispatchs_eager_block() -> None:
    # The padded rows are marked rather than gathered, so the only break is the eager block,
    # which reads the block sizes.
    torch.manual_seed(14)
    grouped, _ = _pair()
    x, pad_mask = _inputs(2, 8, 16)
    torch._dynamo.reset()
    try:
        with _bf16_autocast():
            explanation = torch._dynamo.explain(grouped)(x, pad_mask)
    finally:
        torch._dynamo.reset()
    reasons = {str(getattr(reason, "reason", reason)).splitlines()[0] for reason in explanation.break_reasons}
    assert reasons == {"Skip inlining `torch.compiler.disable()`d function"}


def test_a_compiled_grouped_dispatch_is_not_compiled_again_for_other_block_sizes() -> None:
    # Code compiled after the dispatch's host synchronisation would be specialised to the block
    # sizes, such as which of 16 experts get no pairs, and compiled again for most batches.
    torch.manual_seed(13)
    grouped, _ = _pair(num_experts=16)
    x, pad_mask = _inputs(2, 8, 16)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(grouped, backend="eager")
        with _bf16_autocast():
            compiled(x, pad_mask)
            with torch._dynamo.config.patch(error_on_recompile=True):
                for _ in range(4):
                    compiled(torch.randn_like(x), pad_mask)
    finally:
        torch._dynamo.reset()
