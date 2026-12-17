"""Stacked expert weights: one stack for each class of experts and forward pass."""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import contextvars
import weakref
from typing import Any
from unittest import mock

import torch

from neubau import Network
from neubau.factories import ModelFactorySpec, PopulationFactorySpec, build_population_lm
from neubau.node_types import Node, SparseTopKMoELayerNode
from neubau.node_types import moe as moe_module
from neubau.node_types.base_node import _FORWARD_PASS
from neubau.utils import make_causal_mask, walk_child_nodes

NUM_LAYERS = 2
SEQ_LEN = 8
VOCAB_SIZE = 32


def _lm() -> Network:
    """Return a population LM whose layers share one mixture of four experts."""

    torch.manual_seed(0)
    base = ModelFactorySpec(
        vocab_size=VOCAB_SIZE, d_model=16, num_heads=2, d_ff=32, num_encoder_layers=NUM_LAYERS, max_seq_len=SEQ_LEN
    )
    return build_population_lm(PopulationFactorySpec(base=base, capacity_factor=0.0))


def _mixture(network: Network) -> SparseTopKMoELayerNode:
    mixtures = {
        id(visit.node): visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    }
    assert len(mixtures) == 1
    return next(iter(mixtures.values()))


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    pad_mask = torch.zeros(2, SEQ_LEN, dtype=torch.bool)
    pad_mask[1, 6:] = True
    return {
        "input_ids": torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), generator=generator),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SEQ_LEN),
    }


def _autocast() -> Any:
    return torch.autocast("cpu", dtype=torch.bfloat16)


def _gradients(network: Network, upstream: torch.Tensor) -> dict[str, torch.Tensor | None]:
    """Run one training step's forward and backward pass under bfloat16 autocast."""

    network.zero_grad(set_to_none=True)
    with _autocast():
        logits = network(**_inputs())["logits"]
    (logits.float() * upstream).sum().backward()
    return {name: None if p.grad is None else p.grad.clone() for name, p in network.named_parameters()}


def _upstream() -> torch.Tensor:
    return torch.randn(2, SEQ_LEN, VOCAB_SIZE, generator=torch.Generator().manual_seed(2))


def _assert_same_gradients(
    actual: dict[str, torch.Tensor | None], expected: dict[str, torch.Tensor | None], relative: float
) -> None:
    """Check that the same parameters have gradients, within ``relative`` of each one's largest value."""

    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        reference = expected[name]
        assert (value is None) == (reference is None), name
        if value is not None and reference is not None:
            difference = float((value - reference).abs().max())
            assert difference <= relative * float(reference.abs().max()), (name, difference)


@contextlib.contextmanager
def _stacks_per_call() -> Iterator[None]:
    """Build the stacks in every call, as a mixture called outside a network does."""

    with mock.patch.object(moe_module, "_FORWARD_PASS", contextvars.ContextVar("unused_pass", default=None)):
        yield


@contextlib.contextmanager
def _count_stacks() -> Iterator[list[int]]:
    """Record the number of experts of every stack built."""

    built: list[int] = []
    stack_forward = moe_module._StackExpertWeights.forward

    class CountingStack(moe_module._StackExpertWeights):
        @staticmethod
        def forward(ctx: Any, dtype: torch.dtype, used: list[bool], *weights: torch.Tensor) -> torch.Tensor:
            built.append(len(weights))
            return stack_forward(ctx, dtype, used, *weights)

    with mock.patch.object(moe_module, "_StackExpertWeights", CountingStack):
        yield built


def test_a_mixture_shared_by_layers_stacks_its_weights_once_per_forward_pass() -> None:
    network = _lm()
    upstream = _upstream()
    with _count_stacks() as built:
        grouped = _gradients(network, upstream)
    # One stack of the first and one of the second weights, for every layer
    assert built == [4, 4]
    with _stacks_per_call(), _count_stacks() as built:
        per_call = _gradients(network, upstream)
    assert built == [4, 4] * NUM_LAYERS
    # A shared stack sums the layers' gradients in bfloat16 before casting them to the weights'
    # dtype, as autocast's cast cache does for the loop
    _assert_same_gradients(grouped, per_call, relative=1e-2)
    network.set_run_settings(dispatch="loop")
    _assert_same_gradients(grouped, _gradients(network, upstream), relative=3e-2)

    # Called on its own, outside a network, a mixture stacks the weights in every call
    mixture = _mixture(network)
    network.set_run_settings(dispatch="grouped")
    x = torch.randn(2, SEQ_LEN, 16)
    with _autocast(), _count_stacks() as built:
        mixture(x)
        mixture(x)
    assert built == [4, 4, 4, 4]


def test_experts_that_no_layer_routes_tokens_to_get_no_gradient() -> None:
    network = _lm()
    mixture = _mixture(network)
    gate_model = mixture.gating_node.model
    assert isinstance(gate_model, torch.nn.Linear)
    with torch.no_grad():
        gate_model.bias[3] = -1e4
    upstream = _upstream()

    grouped = _gradients(network, upstream)
    for index, expert in enumerate(mixture.expert_nodes):
        assert expert.model is not None
        assert all((parameter.grad is None) == (index == 3) for parameter in expert.model.parameters())
    with _stacks_per_call():
        _assert_same_gradients(grouped, _gradients(network, upstream), relative=1e-2)


def test_checkpointed_layers_rebuild_the_stacks_in_backward() -> None:
    network = _lm()
    upstream = _upstream()
    expected = _gradients(network, upstream)

    network.set_run_settings(activation_checkpointing=True)
    with _count_stacks() as built:
        checkpointed = _gradients(network, upstream)
    # The forward pass shares its stacks; each layer's recomputation in backward builds its own
    assert built == [4, 4] * (1 + NUM_LAYERS)
    _assert_same_gradients(checkpointed, expected, relative=1e-4)


def test_a_forward_pass_without_gradients_shares_its_stacks_from_the_second_call_on() -> None:
    network = _lm()
    network.eval()
    with torch.no_grad(), _autocast():
        with _stacks_per_call():
            expected = network(**_inputs())["logits"]
        with _count_stacks() as built:
            logits = network(**_inputs())["logits"]
    # The first layer's stacks are freed after it; the second layer builds them again and keeps them
    assert built == [4, 4, 4, 4]
    assert logits.grad_fn is None
    torch.testing.assert_close(logits, expected)


def test_a_forward_pass_without_gradients_keeps_a_stack_only_once_a_second_call_needs_it() -> None:
    weights = [torch.randn(4, 8) for _ in range(2)]
    stack_weights = moe_module._stacked_expert_weights
    token = _FORWARD_PASS.set({})
    try:
        with torch.no_grad():
            (first,) = stack_weights([weights], [2, 0], torch.bfloat16)
            first_reference = weakref.ref(first)
            del first
            assert first_reference() is None
            (second,) = stack_weights([weights], [2, 0], torch.bfloat16)
            (third,) = stack_weights([weights], [1, 1], torch.bfloat16)
            assert third is second
    finally:
        _FORWARD_PASS.reset(token)


def test_experts_whose_weights_are_inference_tensors_run_in_a_network() -> None:
    with torch.inference_mode():
        network = _lm()
        with _autocast(), _count_stacks() as built:
            logits = network(**_inputs())["logits"]
    assert logits.shape == (2, SEQ_LEN, VOCAB_SIZE)
    # Inference tensors have no version, so the layers do not share their stacks
    assert built == [4, 4] * NUM_LAYERS


def test_a_second_backward_pass_through_shared_stacks_reaches_only_its_own_experts() -> None:
    torch.manual_seed(3)
    weights = [torch.randn(4, 8, requires_grad=True) for _ in range(2)]
    stack_weights = moe_module._stacked_expert_weights
    token = _FORWARD_PASS.set({})
    try:
        (first,) = stack_weights([weights], [2, 0], torch.bfloat16)
        (second,) = stack_weights([weights], [0, 3], torch.bfloat16)
    finally:
        _FORWARD_PASS.reset(token)
    first_gradients = torch.autograd.grad(first.float().sum(), weights, retain_graph=True, allow_unused=True)
    assert first_gradients[0] is not None and first_gradients[1] is None
    second_gradients = torch.autograd.grad(second.float().sum(), weights, allow_unused=True)
    assert second_gradients[0] is None and second_gradients[1] is not None


def test_stacks_can_be_differentiated_twice() -> None:
    torch.manual_seed(4)
    weights = [torch.randn(4, 8, requires_grad=True) for _ in range(2)]
    token = _FORWARD_PASS.set({})
    try:
        (stack,) = moe_module._stacked_expert_weights([weights], [2, 1], torch.float32)
    finally:
        _FORWARD_PASS.reset(token)
    (gradient,) = torch.autograd.grad(stack.square().sum(), weights[0], create_graph=True)
    gradient.sum().backward()
    torch.testing.assert_close(weights[0].grad, torch.full((4, 8), 2.0))


def test_stacks_are_shared_only_for_the_same_weights_dtype_and_gradient_mode() -> None:
    torch.manual_seed(3)
    weights = [torch.randn(4, 8, requires_grad=True) for _ in range(2)]
    stack_weights = moe_module._stacked_expert_weights
    token = _FORWARD_PASS.set({})
    try:
        (first,) = stack_weights([weights], [2, 0], torch.bfloat16)
        (again,) = stack_weights([weights], [0, 3], torch.bfloat16)
        assert again._base is first._base
        (in_float32,) = stack_weights([weights], [2, 0], torch.float32)
        assert in_float32 is not first
        with torch.no_grad():
            (without_gradients,) = stack_weights([weights], [2, 0], torch.bfloat16)
            assert without_gradients is not first and without_gradients.grad_fn is None
            weights[1].mul_(2.0)
        (changed,) = stack_weights([weights], [2, 0], torch.bfloat16)
        assert changed is not first
        torch.testing.assert_close(changed[1], weights[1].detach().to(torch.bfloat16))
    finally:
        _FORWARD_PASS.reset(token)
    assert first.dtype == torch.bfloat16 and first.shape == (2, 4, 8)

    # The loss depends on the first call only, which routed tokens to expert 0 alone; expert 1
    # had tokens only in the second call, so it gets no gradient, as in the loop
    first.float().sum().backward()
    assert weights[0].grad is not None and weights[1].grad is None
    torch.testing.assert_close(weights[0].grad, torch.ones(4, 8))

    # Outside a forward pass every call builds its own stack
    (outside,) = stack_weights([weights], [1, 1], torch.bfloat16)
    (outside_again,) = stack_weights([weights], [1, 1], torch.bfloat16)
    assert outside is not outside_again


def test_a_class_split_across_devices_trains_like_one_class() -> None:
    # Experts placed on several devices split each class by device, and each device's experts run
    # through _run_expert_class in the same way; two halves of each class stand in for two devices.
    original = SparseTopKMoELayerNode._run_expert_class

    def run_in_halves(
        self: SparseTopKMoELayerNode,
        experts: list[Node],
        expert_input: torch.Tensor,
        counts: torch.Tensor,
        counts_list: list[int],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        outputs = []
        start = row = 0
        for stop in (len(experts) // 2, len(experts)):
            rows = sum(counts_list[start:stop])
            if rows:
                block = expert_input.narrow(0, row, rows)
                outputs.append(
                    original(self, experts[start:stop], block, counts[start:stop], counts_list[start:stop], dtype)
                )
            start, row = stop, row + rows
        return torch.cat(outputs)

    network = _lm()
    upstream = _upstream()
    expected = _gradients(network, upstream)
    with mock.patch.object(SparseTopKMoELayerNode, "_run_expert_class", run_in_halves), _count_stacks() as built:
        split = _gradients(network, upstream)
    assert built == [2, 2, 2, 2]
    _assert_same_gradients(split, expected, relative=1e-2)


def test_a_network_compiled_in_place_shares_its_stacks() -> None:
    network = _lm()
    upstream = _upstream()
    expected = _gradients(network, upstream)
    torch.compiler.reset()
    try:
        network.compile(backend="aot_eager")
        _gradients(network, upstream)
        with _count_stacks() as built:
            compiled = _gradients(network, upstream)
        assert built == [4, 4]
        _assert_same_gradients(compiled, expected, relative=1e-2)
    finally:
        torch.compiler.reset()
