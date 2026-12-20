from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any
from unittest import mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from neubau import KVCache, Network, generate
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.node_types.base_node import validate_causal_mask, validate_right_padded
from neubau.utils import make_causal_mask, walk_child_nodes

SPEC = ModelFactorySpec(num_encoder_layers=2)
Grads = dict[str, torch.Tensor | None]


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _inputs(padded_tokens: tuple[int, int]) -> dict[str, torch.Tensor]:
    # Right-padded batch; each row ends in the given number of padding tokens.
    torch.manual_seed(sum(padded_tokens))
    pad_mask = torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool)
    for row, count in enumerate(padded_tokens):
        if count:
            pad_mask[row, -count:] = True
    return {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len)),
        "pad_mask": pad_mask,
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }


def _seeded(build: Callable[[], Network]) -> Network:
    # The same seed gives the eager and the compiled network the same weights.
    torch.manual_seed(0)
    network = build()
    network.train()
    return network


def _train_step(
    network: Network, call: Callable[..., Any], inputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, Grads]:
    network.zero_grad(set_to_none=True)
    # The same seed gives the eager and the compiled run the same dropout masks.
    torch.manual_seed(1)
    logits = call(**inputs)["logits"]
    logits[~inputs["pad_mask"]].square().mean().backward()
    return logits.detach(), {name: parameter.grad for name, parameter in network.named_parameters()}


def _assert_same_step(
    actual: tuple[torch.Tensor, Grads], expected: tuple[torch.Tensor, Grads], *, missing_as_zero: bool = False
) -> None:
    # With missing_as_zero, a missing expected gradient must be a zero one, as the fixed dispatch
    # gives experts without tokens.
    (actual_logits, actual_grads), (expected_logits, expected_grads) = actual, expected
    torch.testing.assert_close(actual_logits, expected_logits)
    assert actual_grads.keys() == expected_grads.keys()
    for name, expected_grad in expected_grads.items():
        actual_grad = actual_grads[name]
        if expected_grad is None and not missing_as_zero:
            assert actual_grad is None, name
        else:
            assert actual_grad is not None, name
            if expected_grad is None:
                expected_grad = torch.zeros_like(actual_grad)
            torch.testing.assert_close(actual_grad, expected_grad, msg=name)


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_default_lm_compiles_to_one_graph_that_trains_like_eager(backend: str, padding_side: str) -> None:
    def build() -> Network:
        return build_default_lm(ModelFactorySpec(num_encoder_layers=2, padding_side=padding_side))

    eager_lm, compiled_lm = _seeded(build), _seeded(build)
    # fullgraph=True raises on any graph break, so the whole forward pass is one graph.
    compiled = torch.compile(compiled_lm, backend=backend, fullgraph=True)

    first, second = _inputs((0, 3)), _inputs((2, 5))
    _assert_same_step(_train_step(compiled_lm, compiled, first), _train_step(eager_lm, eager_lm, first))
    # A batch with other padding reuses the graph.
    with torch.compiler.set_stance("fail_on_recompile"):
        compiled_step = _train_step(compiled_lm, compiled, second)
    _assert_same_step(compiled_step, _train_step(eager_lm, eager_lm, second))


@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_checkpointed_default_lm_compiles_to_one_graph_that_trains_like_eager(padding_side: str) -> None:
    eager_lm = _seeded(lambda: build_default_lm(ModelFactorySpec(num_encoder_layers=2, padding_side=padding_side)))
    compiled_lm = _seeded(
        lambda: build_default_lm(
            ModelFactorySpec(num_encoder_layers=2, padding_side=padding_side, activation_checkpointing=True)
        )
    )
    compiled = torch.compile(compiled_lm, backend="aot_eager", fullgraph=True)

    inputs = _inputs((0, 3))
    _assert_same_step(_train_step(compiled_lm, compiled, inputs), _train_step(eager_lm, eager_lm, inputs))


@pytest.mark.parametrize("padding_side", ["any", "right"])
def test_moe_lm_compiles_with_graph_breaks_and_trains_like_eager(padding_side: str) -> None:
    # The default grouped dispatch gathers a data-dependent number of tokens per expert, so the
    # MoE layers break the graph; the rest of the network still compiles.
    def build() -> Network:
        return build_moe_lm(MoeFactorySpec(base=ModelFactorySpec(padding_side=padding_side)))

    eager_lm, compiled_lm = _seeded(build), _seeded(build)
    compiled = torch.compile(compiled_lm, backend="aot_eager")

    inputs = _inputs((0, 3))
    _assert_same_step(_train_step(compiled_lm, compiled, inputs), _train_step(eager_lm, eager_lm, inputs))


def _mixture_lm(family: str, base: ModelFactorySpec, dispatch: Any) -> Network:
    if family == "moe":
        return build_moe_lm(MoeFactorySpec(base=base, dispatch=dispatch))
    return build_population_lm(PopulationFactorySpec(base=base, dispatch=dispatch))


@pytest.mark.parametrize(
    ("family", "padding_side", "activation_checkpointing"),
    [("moe", "any", False), ("moe", "right", True), ("population", "right", False)],
)
def test_mixture_lm_with_fixed_dispatch_compiles_to_one_graph_that_trains_like_grouped(
    family: str, padding_side: str, activation_checkpointing: bool
) -> None:
    # The fixed dispatch gives every expert a block of a fixed size, so the whole network,
    # forward and backward, is one graph that batches of the same shape reuse.
    base = ModelFactorySpec(padding_side=padding_side, activation_checkpointing=activation_checkpointing)
    eager_lm = _seeded(lambda: _mixture_lm(family, base, "grouped"))
    compiled_lm = _seeded(lambda: _mixture_lm(family, base, "fixed"))
    compiled = torch.compile(compiled_lm, backend="aot_eager", fullgraph=True)

    first, second = _inputs((0, 3)), _inputs((2, 5))
    _assert_same_step(
        _train_step(compiled_lm, compiled, first), _train_step(eager_lm, eager_lm, first), missing_as_zero=True
    )
    with torch.compiler.set_stance("fail_on_recompile"):
        compiled_step = _train_step(compiled_lm, compiled, second)
    _assert_same_step(compiled_step, _train_step(eager_lm, eager_lm, second), missing_as_zero=True)


def test_mask_content_checks_are_skipped_while_compiling() -> None:
    left_padded = torch.tensor([[True, False, False]])
    blocks_past = make_causal_mask(3)
    blocks_past[2, 0] = True
    allows_future = torch.zeros(3, 3, dtype=torch.bool)

    with mock.patch.object(torch.compiler, "is_dynamo_compiling", return_value=True):
        validate_right_padded(left_padded)
        validate_causal_mask(blocks_past, tgt_len=3, exact=True)
        validate_causal_mask(allows_future, tgt_len=3)
        # The structural checks need no host sync and still run.
        with pytest.raises(ValueError, match="pad_mask must be dtype=bool"):
            validate_right_padded(left_padded.float())
        with pytest.raises(ValueError, match=r"causal_mask must have shape \(4, 4\)"):
            validate_causal_mask(blocks_past, tgt_len=4)

    # Skipped checks are not cached as passed, so eager calls still refuse the masks.
    with pytest.raises(ValueError, match="pad_mask must be right-padded"):
        validate_right_padded(left_padded)
    with pytest.raises(ValueError, match="must block only future sequence positions"):
        validate_causal_mask(blocks_past, tgt_len=3, exact=True)
    with pytest.raises(ValueError, match="must block every future sequence position"):
        validate_causal_mask(allows_future, tgt_len=3)


def test_a_network_runs_under_a_fake_tensor_mode_of_its_callers_own() -> None:
    # As while torch.compile traces it, the content checks of its masks, which read values on the
    # host that fake tensors do not hold, are skipped
    lm = build_default_lm(SPEC).eval()
    inputs = _inputs((0, 3))
    with FakeTensorMode(allow_non_fake_inputs=True) as mode, torch.no_grad():
        fake_outputs = lm(**{name: mode.from_tensor(value) for name, value in inputs.items()})
    with torch.no_grad():
        outputs = lm(**inputs)

    assert all(isinstance(value, FakeTensor) for value in fake_outputs.values())
    assert {name: value.shape for name, value in fake_outputs.items()} == {
        name: value.shape for name, value in outputs.items()
    }


@pytest.mark.parametrize("compiling", [False, True])
def test_network_checks_input_devices_only_in_eager_mode(compiling: bool) -> None:
    lm = build_default_lm(SPEC)
    lm.eval()
    with (
        mock.patch.object(Network, "device", new_callable=mock.PropertyMock, return_value=None) as device,
        mock.patch.object(torch.compiler, "is_dynamo_compiling", return_value=compiling),
        torch.no_grad(),
    ):
        lm(**_inputs((0, 3)))

    assert device.called is not compiling


def _generation_lm(family: str, spec: ModelFactorySpec, dispatch: Any) -> Network:
    """A language model of ``family`` whose mixtures use ``dispatch``."""

    torch.manual_seed(0)
    if family == "moe":
        return build_moe_lm(MoeFactorySpec(base=spec, num_experts=4, capacity_factor=0.5, dispatch=dispatch)).eval()
    if family == "population":
        spec_population = PopulationFactorySpec(
            base=spec, num_experts=4, top_k=2, capacity_factor=0.5, dispatch=dispatch
        )
        return build_population_lm(spec_population).eval()
    return build_default_lm(spec).eval()


@pytest.mark.parametrize(
    ("family", "dispatch", "backend"),
    [
        ("dense", "grouped", "counting"),
        ("dense", "grouped", "aot_eager"),
        ("moe", "grouped", "counting"),
        ("moe", "fixed", "counting"),
        ("population", "grouped", "counting"),
        ("population", "fixed", "counting"),
    ],
)
def test_cached_generation_compiles_one_step_for_every_token(family: str, dispatch: str, backend: str) -> None:
    spec = ModelFactorySpec(num_encoder_layers=2, max_seq_len=16)
    lm = _generation_lm(family, spec, dispatch)
    mixtures = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if "dispatch" in visit.node.RUN_SETTINGS]
    graphs: list[torch.fx.GraphModule] = []

    def counting(graph_module: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
        graphs.append(graph_module)
        return graph_module.forward

    prompts = torch.randint(0, spec.vocab_size, (2, 5))
    pad_mask = torch.tensor([[False] * 5, [False, False, True, True, True]])
    cache = KVCache(lm, batch_size=2, max_len=spec.max_seq_len)
    # fullgraph=True raises on any graph break, so the step is one graph, also with the default
    # grouped dispatch: a compiled cache steps with the fixed one.
    torch._dynamo.reset()
    cache.compile(backend=counting if backend == "counting" else backend, fullgraph=True)

    tokens, _ = generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6, cache=cache)
    assert torch.equal(tokens, generate(lm, prompts, pad_mask=pad_mask, max_new_tokens=6)[0])
    # The prompts run eagerly, so prompts of another length reuse the compiled step too.
    shorter, shorter_pad_mask = prompts[:, :3], pad_mask[:, :3]
    with torch.compiler.set_stance("fail_on_recompile"):
        tokens, _ = generate(lm, shorter, pad_mask=shorter_pad_mask, max_new_tokens=8, cache=cache)
    assert torch.equal(tokens, generate(lm, shorter, pad_mask=shorter_pad_mask, max_new_tokens=8)[0])
    if backend == "counting":
        assert len(graphs) == 1
    assert all(mixture.dispatch == dispatch for mixture in mixtures)


def test_a_new_cache_of_a_compiled_shape_reuses_its_graph() -> None:
    spec = ModelFactorySpec(num_encoder_layers=2, max_seq_len=16)
    lm = _generation_lm("moe", spec, "grouped")
    graphs: list[torch.fx.GraphModule] = []

    def counting(graph_module: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
        graphs.append(graph_module)
        return graph_module.forward

    prompts = torch.randint(0, spec.vocab_size, (2, 5))
    torch._dynamo.reset()
    counts = []
    for max_len in (16, 16, 12):
        cache = KVCache(lm, batch_size=2, max_len=max_len)
        cache.compile(backend=counting, fullgraph=True)
        tokens, _ = generate(lm, prompts, max_new_tokens=4, cache=cache)
        assert torch.equal(tokens, generate(lm, prompts, max_new_tokens=4)[0])
        counts.append(len(graphs))
    # The second cache has the first one's shape and compiles nothing; the third has another
    assert counts == [1, 1, 2]
