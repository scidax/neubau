from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from typing import Any
from unittest import mock

import pytest
import torch

from neubau.node_types import FFNExpertNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types import moe as moe_module
from neubau.node_types.moe import DISPATCH_NAMES

Grads = dict[str, torch.Tensor | None]


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _experts(
    num_experts: int = 4, d_model: int = 16, d_ff: int = 32, activations: list[str] | None = None
) -> list[FFNExpertNode]:
    names = activations or ["gelu"] * num_experts
    return [
        FFNExpertNode(name=f"expert_{index}", d_model=d_model, d_ff=d_ff, activation=names[index])  # type: ignore[arg-type]
        for index in range(num_experts)
    ]


def _layers(experts: list[FFNExpertNode], **layer_options: Any) -> dict[str, SparseTopKMoELayerNode]:
    """Return a layer for each dispatch, all over the same router and experts."""

    gate = SoftmaxGatingNode(name="gate", d_model=experts[0].d_model, num_experts=len(experts))
    return {
        dispatch: SparseTopKMoELayerNode(
            name=f"moe_{dispatch}",
            d_model=experts[0].d_model,
            num_experts=len(experts),
            gating_node=gate,
            expert_nodes=list(experts),
            dispatch=dispatch,
            **layer_options,
        )
        for dispatch in DISPATCH_NAMES
    }


def _inputs(batch: int, seq_len: int, d_model: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch, seq_len, d_model)
    pad_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    pad_mask[-1, seq_len // 2 :] = True
    return x, pad_mask


def _gradients(
    layer: SparseTopKMoELayerNode,
    x: torch.Tensor,
    pad_mask: torch.Tensor | None,
    upstream: torch.Tensor,
    context: Callable[[], Any] = contextlib.nullcontext,
    call: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> Grads:
    """Return the gradients of the input and of every router and expert parameter."""

    for node in layer.child_nodes():
        assert node.model is not None
        node.model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    with context():
        output = (call or layer)(x, pad_mask)[0]
    (output.float() * upstream).sum().backward()
    grads: Grads = {"input": x.grad}
    for node in layer.child_nodes():
        assert node.model is not None
        for name, parameter in node.model.named_parameters():
            grads[f"{node.name}.{name}"] = parameter.grad
    return grads


def _assert_same_gradients(fixed: Grads, reference: Grads, *, bfloat16_steps: int = 0, **tolerance: float) -> None:
    """Assert equal gradients, where the fixed dispatch gives zeros for the reference's missing ones.

    ``bfloat16_steps`` widens ``atol`` to that many steps of bfloat16 at each gradient's largest
    entry: a product in bfloat16 rounds each term it sums to about 2**-7 of the term's size, so an
    entry that sums terms as large as the largest entries can be off by that much, however small.
    """

    assert fixed.keys() == reference.keys()
    for name, expected in reference.items():
        actual = fixed[name]
        assert actual is not None, name
        target = torch.zeros_like(actual) if expected is None else expected
        widened = dict(tolerance)
        if bfloat16_steps:
            step = torch.finfo(torch.bfloat16).eps * float(target.abs().max())
            widened["atol"] = max(widened["atol"], bfloat16_steps * step)
        torch.testing.assert_close(actual, target, msg=name, **widened)


@contextlib.contextmanager
def _count_baddbmm() -> Iterator[Any]:
    with mock.patch.object(torch, "baddbmm", side_effect=torch.baddbmm) as baddbmm:
        yield baddbmm


@contextlib.contextmanager
def _count_grouped_mm() -> Iterator[Any]:
    grouped_mm = torch.nn.functional.grouped_mm
    with mock.patch.object(torch.nn.functional, "grouped_mm", side_effect=grouped_mm) as counted:
        yield counted


def _bf16_autocast() -> Any:
    return torch.autocast("cpu", dtype=torch.bfloat16)


@pytest.mark.parametrize("training", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("capacity_factor", [0.0, 1.25, 0.5])
def test_fixed_dispatch_keeps_the_pairs_of_the_other_dispatches(
    capacity_factor: float, top_k: int, training: bool
) -> None:
    torch.manual_seed(0)
    layers = _layers(_experts(), capacity_factor=capacity_factor, top_k=top_k)
    assert layers["fixed"].model is not None
    layers["fixed"].model.train(training)
    x, pad_mask = _inputs(3, 14, 16)

    results = {dispatch: layer(x, pad_mask, return_router_stats=True) for dispatch, layer in layers.items()}
    if capacity_factor == 0.5:
        # The limit counts the 35 tokens, not the 42 rows, and drops pairs
        capacity = int(capacity_factor * 35 * top_k // 4 + 1)
        assert capacity < int(capacity_factor * 42 * top_k // 4 + 1)
        assert float(results["loop"][2].max()) > capacity
    upstream = torch.randn(3, 14, 16)
    fixed_grads = _gradients(layers["fixed"], x, pad_mask, upstream)
    for reference in ("loop", "grouped"):
        for actual, expected in zip(results["fixed"], results[reference], strict=True):
            torch.testing.assert_close(actual, expected)
        _assert_same_gradients(fixed_grads, _gradients(layers[reference], x, pad_mask, upstream))


@pytest.mark.parametrize("float64", [True, False], ids=["on-device", "on-host"])
def test_the_capacity_limit_of_the_tokens_is_the_one_the_host_computes(
    monkeypatch: pytest.MonkeyPatch, float64: bool
) -> None:
    if not float64:
        # As on a device without float64, such as MPS
        monkeypatch.setattr(moe_module, "_DEVICE_TYPES_WITHOUT_FLOAT64", ("cpu", "mps"))
    layer = _layers(_experts())["fixed"]
    rows = 64
    # With 0.7, 2 and 7 the limit for 45 tokens in float32 would be one less
    for capacity_factor, k, num_experts in ((1.25, 2, 4), (0.7, 2, 7), (1.1, 1, 3), (0.5, 3, 8)):
        layer.capacity_factor = capacity_factor
        for tokens in range(rows + 1):
            limit = layer._token_capacity(torch.arange(rows) < tokens, k, num_experts)
            assert limit.dtype == torch.long and limit.shape == ()
            assert int(limit) == layer._capacity(tokens, k, num_experts), (capacity_factor, k, num_experts, tokens)

    # The fixed dispatch keeps the pairs of the loop with padding at capacity
    torch.manual_seed(0)
    layers = _layers(_experts(), capacity_factor=0.5)
    x, pad_mask = _inputs(3, 14, 16)
    torch.testing.assert_close(layers["fixed"](x, pad_mask)[0], layers["loop"](x, pad_mask)[0])


def test_input_jitter_without_padding_draws_the_same_noise() -> None:
    torch.manual_seed(1)
    layers = _layers(_experts(), input_jitter_eps=0.5)
    assert layers["fixed"].model is not None
    layers["fixed"].model.train()
    x = torch.randn(2, 9, 16)
    outputs = []
    for dispatch in ("fixed", "loop"):
        torch.manual_seed(2)
        outputs.append(layers[dispatch](x)[0])
    torch.testing.assert_close(outputs[0], outputs[1])


@pytest.mark.parametrize("capacity_factor", [0.0, 1.25])
def test_fixed_dispatch_runs_a_class_in_batched_matrix_multiplications(capacity_factor: float) -> None:
    torch.manual_seed(3)
    layers = _layers(_experts(), capacity_factor=capacity_factor)
    x, pad_mask = _inputs(3, 20, 16)

    with _count_baddbmm() as baddbmm, _count_grouped_mm() as grouped_mm:
        fixed_output = layers["fixed"](x, pad_mask)[0]
    assert (baddbmm.call_count, grouped_mm.call_count) == (2, 0)
    torch.testing.assert_close(fixed_output, layers["loop"](x, pad_mask)[0])


@pytest.mark.parametrize("capacity_factor", [0.0, 1.25])
def test_a_class_of_all_experts_computes_only_the_pairs_it_keeps_under_autocast(capacity_factor: float) -> None:
    # In bfloat16 the class runs in grouped matrix multiplications over one row per pair: the
    # kept pairs, and the dropped and padded ones on zero weights, rather than four blocks.
    torch.manual_seed(3)
    layers = _layers(_experts(), capacity_factor=capacity_factor)
    x, pad_mask = _inputs(3, 20, 16)

    with _bf16_autocast(), _count_baddbmm() as baddbmm, _count_grouped_mm() as grouped_mm:
        fixed_output = layers["fixed"](x, pad_mask)[0]
    assert (baddbmm.call_count, grouped_mm.call_count) == (0, 2)
    assert grouped_mm.call_args.args[0].shape[0] == 3 * 20 * 2
    assert fixed_output.dtype == torch.float32
    upstream = torch.randn(3, 20, 16)
    fixed_grads = _gradients(layers["fixed"], x, pad_mask, upstream, _bf16_autocast)
    for reference in ("loop", "grouped"):
        with _bf16_autocast():
            torch.testing.assert_close(fixed_output, layers[reference](x, pad_mask)[0], rtol=2e-2, atol=2e-2)
        _assert_same_gradients(
            fixed_grads, _gradients(layers[reference], x, pad_mask, upstream, _bf16_autocast), rtol=5e-2, atol=5e-2
        )


def test_experts_of_different_classes_run_in_batched_multiplications_each() -> None:
    # The two activations make two classes, [0, 2] and [1, 3]; expert 4 is alone in its class
    # and runs its own module.
    torch.manual_seed(4)
    experts = _experts(num_experts=5, activations=["gelu", "relu", "gelu", "relu", "relu"])
    experts[4] = FFNExpertNode(name="expert_4", d_model=16, d_ff=64, activation="relu")
    layers = _layers(experts, capacity_factor=0.5)
    x, pad_mask = _inputs(2, 9, 16)

    with _count_baddbmm() as baddbmm:
        fixed_output = layers["fixed"](x, pad_mask)[0]
    assert baddbmm.call_count == 4
    torch.testing.assert_close(fixed_output, layers["loop"](x, pad_mask)[0])
    upstream = torch.randn(2, 9, 16)
    _assert_same_gradients(
        _gradients(layers["fixed"], x, pad_mask, upstream), _gradients(layers["loop"], x, pad_mask, upstream)
    )


def test_experts_with_hooks_run_their_own_modules_on_their_blocks() -> None:
    # neubau-lm returns each expert's output in its input's dtype with a forward hook.
    torch.manual_seed(5)
    layers = _layers(_experts(), capacity_factor=1.25)
    x, pad_mask = _inputs(2, 12, 16)
    seen_rows: list[int] = []

    def in_input_dtype(module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
        seen_rows.append(int(inputs[0].shape[0]))
        return output.to(inputs[0].dtype)

    expert_model = layers["fixed"].expert_nodes[0].model
    assert expert_model is not None
    handle = expert_model.register_forward_hook(in_input_dtype)
    with _bf16_autocast(), _count_baddbmm() as baddbmm:
        fixed_output = layers["fixed"](x, pad_mask)[0]
    assert baddbmm.call_count == 2
    # The hook fires once and sees the whole block, filler included: the capacity for all 24 rows
    assert seen_rows == [int(1.25 * 24 * 2 // 4 + 1)]
    with _bf16_autocast():
        torch.testing.assert_close(fixed_output, layers["loop"](x, pad_mask)[0], rtol=2e-2, atol=2e-2)
    handle.remove()

    handle = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
    try:
        with _count_baddbmm() as baddbmm:
            torch.testing.assert_close(layers["fixed"](x, pad_mask)[0], layers["loop"](x, pad_mask)[0])
        assert baddbmm.call_count == 0
    finally:
        handle.remove()


class _NormalisingExpert(FFNExpertNode):
    """An expert that scales its input rows to unit length first, whose output for a zero row is NaN."""

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:  # type: ignore[override]
        assert self.model is not None
        return (self.model(x / x.norm(dim=-1, keepdim=True)),)


@pytest.mark.parametrize("padded", [False, True])
def test_filler_on_which_an_expert_is_not_finite_reaches_no_token(padded: bool) -> None:
    torch.manual_seed(8)
    experts = [_NormalisingExpert(name=f"expert_{index}", d_model=16, d_ff=32) for index in range(4)]
    layers = _layers(experts, capacity_factor=2.0)
    x, pad_mask = _inputs(2, 12, 16)
    mask = pad_mask if padded else None
    blocks: list[torch.Tensor] = []
    expert_model = experts[0].model
    assert expert_model is not None
    handle = expert_model.register_forward_hook(lambda module, args, output: blocks.append(output))

    with torch.no_grad():
        output = layers["fixed"](x, mask)[0]
    handle.remove()

    # The expert's output for its filler rows of zeros is NaN, which reaches no token
    assert torch.isnan(blocks[0]).any()
    assert bool(torch.isfinite(output).all())
    torch.testing.assert_close(output, layers["loop"](x, mask)[0])
    upstream = torch.randn(2, 12, 16)
    fixed_grads = _gradients(layers["fixed"], x, mask, upstream)
    loop_grads = _gradients(layers["loop"], x, mask, upstream)
    assert fixed_grads["input"] is not None and bool(torch.isfinite(fixed_grads["input"]).all())
    torch.testing.assert_close(fixed_grads["input"], loop_grads["input"])


def test_experts_without_tokens_get_a_zero_gradient() -> None:
    torch.manual_seed(6)
    layers = _layers(_experts())
    gate_model = layers["fixed"].gating_node.model
    assert isinstance(gate_model, torch.nn.Linear)
    with torch.no_grad():
        gate_model.bias[3] = -1e4
    x, pad_mask = _inputs(2, 10, 16)
    upstream = torch.randn(2, 10, 16)

    grouped_grads = _gradients(layers["grouped"], x, pad_mask, upstream)
    fixed_grads = _gradients(layers["fixed"], x, pad_mask, upstream)
    assert grouped_grads["expert_3.0.weight"] is None
    expert_grad = fixed_grads["expert_3.0.weight"]
    assert expert_grad is not None and torch.count_nonzero(expert_grad) == 0
    _assert_same_gradients(fixed_grads, grouped_grads)


@pytest.mark.parametrize("context", [contextlib.nullcontext, _bf16_autocast], ids=["float32", "bf16-autocast"])
@pytest.mark.parametrize("dispatch", ["fixed", "grouped"])
def test_padded_rows_reach_neither_the_output_nor_a_gradient(dispatch: str, context: Callable[[], Any]) -> None:
    torch.manual_seed(7)
    layers = _layers(_experts(), capacity_factor=1.0)
    x, pad_mask = _inputs(2, 10, 16)
    x[pad_mask] = float("nan")
    tolerance = {} if context is contextlib.nullcontext else {"rtol": 5e-2, "atol": 5e-2}

    with context():
        results = {name: layers[name](x, pad_mask, return_router_stats=True) for name in (dispatch, "loop")}
    for actual, expected in zip(results[dispatch], results["loop"], strict=True):
        torch.testing.assert_close(actual, expected, **tolerance)
    upstream = torch.randn(2, 10, 16)
    grads = _gradients(layers[dispatch], x, pad_mask, upstream, context)
    assert all(grad is None or torch.isfinite(grad).all() for grad in grads.values())
    reference = _gradients(layers["loop"], x, pad_mask, upstream, context)
    if dispatch == "fixed":
        _assert_same_gradients(grads, reference, **tolerance)
    else:
        assert grads.keys() == reference.keys()
        for name, expected in reference.items():
            torch.testing.assert_close(grads[name], expected, msg=name, **tolerance)


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("capacity_factor", [1.25, 0.5])
def test_the_kept_pairs_are_those_of_the_other_dispatches_at_capacity_under_autocast(
    capacity_factor: float, top_k: int
) -> None:
    torch.manual_seed(9)
    layers = _layers(_experts(), capacity_factor=capacity_factor, top_k=top_k)
    x, pad_mask = _inputs(3, 14, 16)

    with _bf16_autocast(), _count_grouped_mm() as grouped_mm:
        results = {dispatch: layer(x, pad_mask, return_router_stats=True) for dispatch, layer in layers.items()}
    assert grouped_mm.call_count == 4  # fixed and grouped, two each
    upstream = torch.randn(3, 14, 16)
    fixed_grads = _gradients(layers["fixed"], x, pad_mask, upstream, _bf16_autocast)
    for reference in ("loop", "grouped"):
        for actual, expected in zip(results["fixed"], results[reference], strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        _assert_same_gradients(
            fixed_grads, _gradients(layers[reference], x, pad_mask, upstream, _bf16_autocast), rtol=5e-2, atol=5e-2
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("capacity_factor", [0.0, 0.5])
def test_the_fixed_dispatch_on_cuda_in_bfloat16_matches_the_loop_and_compiles_to_one_graph(
    capacity_factor: float,
) -> None:
    # Where PyTorch's grouped matrix multiplications read nothing on the host, the class runs
    # in them over the kept pairs; elsewhere, such as on compute capability 8.x, in blocks.
    torch.manual_seed(15)
    device = torch.device("cuda")
    layers = _layers(_experts(num_experts=8, d_model=64, d_ff=256), capacity_factor=capacity_factor)
    for layer in (layers["fixed"], layers["loop"]):
        assert layer.model is not None
        layer.model.to(device)
    x = torch.randn(4, 100, 64, device=device)
    pad_mask = torch.zeros(4, 100, dtype=torch.bool, device=device)
    pad_mask[1, 60:] = True

    def cuda_autocast() -> Any:
        return torch.autocast("cuda", dtype=torch.bfloat16)

    with cuda_autocast(), _count_baddbmm() as baddbmm, _count_grouped_mm() as grouped_mm:
        fixed_output = layers["fixed"](x, pad_mask)[0]
    kept_pairs = torch.cuda.get_device_capability(device)[0] in (9, 10)
    assert (baddbmm.call_count, grouped_mm.call_count) == ((0, 2) if kept_pairs else (2, 0))
    with cuda_autocast():
        torch.testing.assert_close(fixed_output, layers["loop"](x, pad_mask)[0], rtol=3e-2, atol=3e-2)
    upstream = torch.randn(4, 100, 64, device=device)
    fixed_grads = _gradients(layers["fixed"], x, pad_mask, upstream, cuda_autocast)
    assert all(grad is not None and torch.isfinite(grad).all() for grad in fixed_grads.values())
    # The router's gradients sum over 400 tokens and reach about 16, where one step of bfloat16 is
    # 0.125: on an RTX 4090 the two dispatches differ by one such step
    _assert_same_gradients(
        fixed_grads,
        _gradients(layers["loop"], x, pad_mask, upstream, cuda_autocast),
        bfloat16_steps=2,
        rtol=5e-2,
        atol=5e-2,
    )
    compiled = torch.compile(layers["fixed"], fullgraph=True)
    with cuda_autocast():
        compiled_output = compiled(x, pad_mask)[0]
    # Compiled, the router's probabilities round differently, so two tokens whose probabilities
    # tie in bfloat16 at the capacity's cut-off may swap, which changes both of them whole (on an
    # RTX 4090, one such pair of 400 tokens). Every other token matches, and without a capacity
    # every token does.
    matching = torch.isclose(compiled_output, fixed_output, rtol=3e-2, atol=3e-2).all(dim=-1)
    assert int((~matching).sum()) <= (0 if capacity_factor == 0.0 else 4)


def test_grouped_and_fixed_draw_the_same_input_jitter_with_padding() -> None:
    # Both route every row, padding marked; the loop routes the tokens alone, so with padding
    # before tokens its draws land on other tokens.
    torch.manual_seed(1)
    layers = _layers(_experts(), input_jitter_eps=0.5)
    x = torch.randn(2, 9, 16)
    pad_mask = torch.zeros(2, 9, dtype=torch.bool)
    pad_mask[0, :3] = True
    outputs = {}
    for dispatch in DISPATCH_NAMES:
        layer_model = layers[dispatch].model
        assert layer_model is not None
        layer_model.train()
        torch.manual_seed(2)
        outputs[dispatch] = layers[dispatch](x, pad_mask)[0]
    torch.testing.assert_close(outputs["fixed"], outputs["grouped"])
    assert not torch.allclose(outputs["fixed"], outputs["loop"])


def test_a_fully_padded_input_gives_zero_output_and_statistics() -> None:
    # The fixed dispatch keeps the padded rows, so it routes them and then masks them all.
    layer = _layers(_experts(num_experts=3, d_model=8, d_ff=16))["fixed"]
    x = torch.randn(2, 4, 8, requires_grad=True)
    result = layer(x, torch.ones(2, 4, dtype=torch.bool), return_router_stats=True)

    assert result[0].shape == x.shape
    for value in result:
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value) == 0
    sum(value.sum() for value in result).backward()


@pytest.mark.parametrize("context", [contextlib.nullcontext, _bf16_autocast], ids=["float32", "bf16-autocast"])
def test_fixed_dispatch_compiles_to_one_graph_that_is_not_compiled_again(context: Callable[[], Any]) -> None:
    torch.manual_seed(8)
    layers = _layers(_experts(), capacity_factor=1.0)
    fixed = layers["fixed"]
    x, pad_mask = _inputs(2, 8, 16)
    # fullgraph=True raises on any graph break
    compiled = torch.compile(fixed, backend="aot_eager", fullgraph=True)

    def compiled_call(x: torch.Tensor, pad_mask: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        return compiled(x, pad_mask, return_router_stats=True)

    upstream = torch.randn(2, 8, 16)
    _assert_same_gradients(
        _gradients(fixed, x, pad_mask, upstream, context, compiled_call),
        _gradients(layers["loop"], x, pad_mask, upstream, context),
        rtol=5e-2,
        atol=5e-2,
    )
    # Batches of the same shape reuse the graph, whatever their routing and padding.
    other_padding = torch.zeros_like(pad_mask)
    other_padding[0, 3:] = True
    for padding in (pad_mask, other_padding):
        other_x = torch.randn_like(x).requires_grad_(True)
        with torch.compiler.set_stance("fail_on_recompile"), context():
            compiled_result = compiled_call(other_x, padding)
        with context():
            eager_result = fixed(other_x, padding, return_router_stats=True)
        for actual, expected in zip(compiled_result, eager_result, strict=True):
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def test_dispatch_accepts_fixed() -> None:
    layer = _layers(_experts(num_experts=2, d_model=8, d_ff=16))["grouped"]
    layer.dispatch = "fixed"
    assert layer.dispatch == "fixed"
    assert "dispatch" not in layer.to_persisted_config()
    with pytest.raises(ValueError, match="dispatch must be 'grouped', 'loop' or 'fixed', got 'static'"):
        layer.dispatch = "static"  # type: ignore[assignment]
