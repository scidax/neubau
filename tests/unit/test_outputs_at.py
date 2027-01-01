"""A network's outputs at chosen positions: what a call gives there, computed without the other positions' logits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from neubau import KVCache, Network, Node, generate
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import FullyConnectedNode, InputNode, LayerNormNode, LogSoftmaxNode, OutputNode, ReLUNode
from neubau.utils import make_causal_mask

SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=16,
    num_heads=4,
    d_ff=32,
    max_seq_len=12,
    num_encoder_layers=2,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
LENGTH = SPEC.max_seq_len


def _lm() -> Network:
    torch.manual_seed(0)
    return build_default_lm(SPEC).eval()


def _inputs(lengths: tuple[int, ...] = (LENGTH, 5, 9)) -> tuple[dict[str, Tensor], Tensor]:
    """Return right-padded sequences of the given lengths as the model's inputs, and each one's last position."""

    tokens = torch.randint(0, SPEC.vocab_size, (len(lengths), LENGTH), generator=torch.Generator().manual_seed(1))
    last = torch.tensor(lengths) - 1
    inputs = {
        "input_ids": tokens,
        "pad_mask": torch.arange(LENGTH)[None, :] > last[:, None],
        "causal_mask": make_causal_mask(LENGTH),
    }
    return inputs, last


def _node_inputs(network: Network, key: str = "lm_head") -> list[list[int]]:
    """Record the shapes that the node ``key`` of ``network`` is called with from now on."""

    shapes: list[list[int]] = []
    node = network.nodes[key]
    call = type(node).__call__

    def recorded(x: Tensor) -> tuple[Tensor, ...]:
        shapes.append(list(x.shape))
        return call(node, x)

    network._node_runners = {**network._node_runners, key: recorded}
    return shapes


def test_one_position_per_sequence_gives_the_call_s_outputs_there() -> None:
    lm = _lm()
    inputs, last = _inputs()

    with torch.no_grad():
        whole = lm(**inputs)["logits"]
        picked = lm.outputs_at(last, **inputs)

    assert list(picked) == ["logits"]
    assert picked["logits"].shape == (3, SPEC.vocab_size)
    torch.testing.assert_close(picked["logits"], whole[torch.arange(3), last], rtol=1e-5, atol=1e-6)


def test_several_positions_per_sequence_take_the_place_of_the_sequence() -> None:
    lm = _lm()
    inputs, _ = _inputs()
    positions = torch.tensor([[0, 11, 3], [4, 4, 0], [8, 1, 2]])

    with torch.no_grad():
        whole = lm(**inputs)["logits"]
        picked = lm.outputs_at(positions, ["logits"], **inputs)["logits"]

    assert picked.shape == (3, 3, SPEC.vocab_size)
    torch.testing.assert_close(picked, whole[torch.arange(3)[:, None], positions], rtol=1e-5, atol=1e-6)


def test_the_nodes_after_the_last_layer_compute_the_positions_alone() -> None:
    lm = _lm()
    inputs, last = _inputs()
    shapes = _node_inputs(lm)

    with torch.no_grad():
        lm(**inputs)
        lm.outputs_at(last, **inputs)
        lm.outputs_at(torch.stack([last, last], dim=1), **inputs)

    # A call projects every position onto the vocabulary; a call for positions only those
    assert shapes == [[3, LENGTH, SPEC.d_model], [3, 1, SPEC.d_model], [3, 2, SPEC.d_model]]
    picked, narrowed = lm._position_plan()
    assert picked == {"text_encoder_ln": ((0, 2),)} and narrowed == {"logits"}


def _branched() -> Network:
    """A network whose first output passes nodes that work position by position, and whose second does not."""

    torch.manual_seed(0)
    nodes = {
        "x": InputNode(name="x", schema=[6, 4]),
        "linear": FullyConnectedNode(name="linear", in_features=4, out_features=5),
        "norm": LayerNormNode(name="norm", normalized_shape=5),
        "relu": ReLUNode(name="relu"),
        "per_position": OutputNode(name="per_position"),
        # Over the positions, so each position's entry depends on all of them
        "over_positions": LogSoftmaxNode(name="over_positions", dim=1),
        "mixed": OutputNode(name="mixed"),
    }
    network = Network(name="branched", nodes=nodes)
    for source, target in (
        ("x", "linear"),
        ("linear", "norm"),
        ("norm", "relu"),
        ("relu", "per_position"),
        ("linear", "over_positions"),
        ("over_positions", "mixed"),
    ):
        network.link(source, target)
    return network.eval()


def test_positions_are_picked_where_only_per_position_nodes_follow() -> None:
    network = _branched()
    x = torch.randn(2, 6, 4, generator=torch.Generator().manual_seed(2))
    positions = torch.tensor([5, 0])

    picked, narrowed = network._position_plan()
    with torch.no_grad():
        whole = network(x=x)
        chosen = network.outputs_at(positions, x=x)

    # The linear layer also feeds the softmax over the positions, so both compute them all, and
    # the softmax's output is picked after the call. The norm starts the nodes that compute the
    # chosen positions alone
    assert picked == {"norm": ((0, 2),)} and narrowed == {"per_position"}
    assert chosen["per_position"].shape == (2, 5) and chosen["mixed"].shape == (2, 5)
    for name in ("per_position", "mixed"):
        torch.testing.assert_close(chosen[name], whole[name][torch.arange(2), positions], rtol=1e-5, atol=1e-6)


def test_the_plan_follows_the_graph() -> None:
    network = _branched()
    assert sorted(network._position_plan()[0]) == ["norm"]

    # A softmax within each position works position by position, and then so does the linear layer before it
    softmax = network.nodes["over_positions"]
    assert isinstance(softmax, LogSoftmaxNode)
    softmax.dim = -1
    # A change of the graph works the plan out again
    network.unlink("over_positions", "mixed")
    network.link("over_positions", "mixed")

    picked, narrowed = network._position_plan()
    assert picked == {"linear": ((0, 2),)} and narrowed == {"per_position", "mixed"}


class _WithWeightNode(Node):
    """Return the input beside a matrix that has neither a batch dimension nor positions."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self.weight = torch.arange(12.0).reshape(3, 4)

    def __call__(self, value: Tensor) -> tuple[Tensor, ...]:
        return value, self.weight

    def configure_from_schemas(self, input_schemas: list[list[int]]) -> list[list[int]]:
        return [list(input_schemas[0]), [3, 4]]


def test_an_output_without_a_batch_dimension_is_left_alone_unless_asked_for() -> None:
    network = Network(
        name="beside",
        nodes={
            "x": InputNode(name="x", schema=[6, 4]),
            "both": _WithWeightNode(name="both"),
            "y": OutputNode(name="y"),
            "weight": OutputNode(name="weight"),
        },
    )
    network.link("x", "both")
    network.link("both", "y")
    network.link("both", "weight", output_index=1)
    x = torch.randn(2, 6, 4)
    positions = torch.tensor([5, 0])

    chosen = network.outputs_at(positions, ["y"], x=x)

    assert network._position_plan() == ({}, frozenset())
    assert list(chosen) == ["y"] and torch.equal(chosen["y"], x[torch.arange(2), positions])
    with pytest.raises(ValueError, match="positions are given for 2 sequences, and output 'weight' holds 3"):
        network.outputs_at(positions, x=x)


class _ShiftNode(Node):
    """Add a vector, its second input, to every position of its first."""

    def __call__(self, value: Tensor, shift: Tensor) -> tuple[Tensor, ...]:
        return (value + shift[:, None, :],)

    def configure_from_schemas(self, input_schemas: list[list[int]]) -> list[list[int]]:
        return [list(input_schemas[0])]

    def per_position_inputs(self) -> tuple[int, ...]:
        # The vector is declared too: it has no dimension before its last, so it is passed whole
        return (0, 1)


def test_a_node_s_other_inputs_pass_whole() -> None:
    network = Network(
        name="shifted",
        nodes={
            "x": InputNode(name="x", schema=[6, 4]),
            "shift": InputNode(name="shift", schema=[4]),
            "shifted": _ShiftNode(name="shifted"),
            "y": OutputNode(name="y"),
        },
    )
    network.link("x", "shifted")
    network.link("shift", "shifted", input_index=1)
    network.link("shifted", "y")
    x, shift = torch.randn(2, 6, 4), torch.randn(2, 4)
    positions = torch.tensor([[5, 0], [2, 2]])

    chosen = network.outputs_at(positions, x=x, shift=shift)["y"]

    assert network._position_plan() == ({"shifted": ((0, 2),)}, frozenset({"y"}))
    torch.testing.assert_close(chosen, network(x=x, shift=shift)["y"][torch.arange(2)[:, None], positions])


def test_an_output_with_a_schema_is_picked_after_the_call() -> None:
    torch.manual_seed(0)
    network = Network(
        name="fixed",
        nodes={
            "x": InputNode(name="x", schema=[6, 4]),
            "linear": FullyConnectedNode(name="linear", in_features=4, out_features=5),
            "y": OutputNode(name="y", schema=[6, 5]),
        },
    )
    network.link("x", "linear")
    network.link("linear", "y")
    x = torch.randn(2, 6, 4)

    with torch.no_grad():
        chosen = network.outputs_at(torch.tensor([1, 4]), x=x)["y"]
        whole = network(x=x)["y"]

    # The schema fixes the output's length, so the call computes it whole
    assert network._position_plan() == ({}, frozenset())
    torch.testing.assert_close(chosen, whole[torch.arange(2), torch.tensor([1, 4])])


@pytest.mark.parametrize(
    ("positions", "message"),
    [
        (torch.tensor([0.0, 1.0, 2.0]), "must be integers of shape"),
        (torch.zeros(3, 2, 2, dtype=torch.long), "must be integers of shape"),
        (torch.tensor([True, False, True]), "got a boolean mask"),
        (torch.tensor([0, 1]), "positions are given for 2 sequences"),
        (torch.tensor([0, LENGTH, 1]), rf"must lie in \[0, {LENGTH}\)"),
        (torch.tensor([0, -1, 1]), rf"must lie in \[0, {LENGTH}\)"),
    ],
)
def test_positions_that_do_not_fit_are_refused(positions: Tensor, message: str) -> None:
    lm = _lm()
    inputs, _ = _inputs()

    with pytest.raises(ValueError, match=message), torch.no_grad():
        lm.outputs_at(positions, **inputs)


def test_an_unknown_output_and_an_output_without_positions_are_refused() -> None:
    lm = _lm()
    inputs, last = _inputs()
    with pytest.raises(ValueError, match=r"has no outputs \['scores'\]; it has \['logits'\]"), torch.no_grad():
        lm.outputs_at(last, ["scores"], **inputs)

    torch.manual_seed(0)
    vectors = Network(
        name="vectors",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "linear": FullyConnectedNode(name="linear", in_features=4, out_features=1),
            "y": OutputNode(name="y"),
        },
    )
    vectors.link("x", "linear")
    vectors.link("linear", "y")
    with pytest.raises(ValueError, match=r"positions must lie in \[0, 1\) for output 'y'"), torch.no_grad():
        vectors.outputs_at(torch.tensor([0, 1]), x=torch.randn(2, 4))


def test_inputs_without_a_batch_dimension_are_refused() -> None:
    network = _branched()

    with pytest.raises(ValueError, match="must have a batch dimension before the 2 of its schema"), torch.no_grad():
        network.outputs_at(torch.tensor([0, 1, 2, 3, 4, 5]), x=torch.randn(6, 4))


def test_a_call_for_positions_leaves_the_next_call_whole() -> None:
    lm = _lm()
    inputs, last = _inputs()

    with torch.no_grad():
        before = lm(**inputs)["logits"]
        lm.outputs_at(last, **inputs)
        with pytest.raises(ValueError):
            lm.outputs_at(torch.tensor([0, LENGTH, 0]), **inputs)
        after = lm(**inputs)["logits"]

    assert after.shape == (3, LENGTH, SPEC.vocab_size)
    assert torch.equal(after, before)


def test_the_keyword_of_the_positions_names_no_input() -> None:
    lm = _lm()
    inputs, last = _inputs()
    with pytest.raises(ValueError, match="carries the positions and names no input"), torch.no_grad():
        lm.outputs_at(last, **inputs, outputs_at_positions=last)

    network = Network(
        name="named",
        nodes={
            "outputs_at_positions": InputNode(name="outputs_at_positions", schema=[6, 4]),
            "y": OutputNode(name="y"),
        },
    )
    network.link("outputs_at_positions", "y")
    with pytest.raises(ValueError, match="give the input another name"):
        network.outputs_at(torch.tensor([0, 1]), outputs_at_positions=torch.randn(2, 6, 4))


def _recording_backend(shapes: list[list[list[int]]]) -> Callable[..., object]:
    """Return a ``torch.compile`` backend that records, for each graph, the shapes of the tensors it computes."""

    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func

    def record(graph: torch.fx.GraphModule, example_inputs: list[Tensor]) -> Callable[..., object]:
        shapes.append(
            [
                list(node.meta["val"].shape)
                for node in graph.graph.nodes
                if node.op == "call_function" and isinstance(node.meta.get("val"), Tensor)
            ]
        )
        return make_boxed_func(graph.forward)

    return aot_autograd(fw_compiler=record)


def test_a_compiled_network_compiles_the_call_for_positions_apart() -> None:
    lm = _lm()
    inputs, last = _inputs()
    with torch.no_grad():
        whole = lm(**inputs)["logits"]
    graphs: list[list[list[int]]] = []
    torch._dynamo.reset()
    lm.compile(backend=_recording_backend(graphs), fullgraph=True)

    with torch.no_grad():
        compiled = lm(**inputs)["logits"]
        picked = lm.outputs_at(last, **inputs)["logits"]
        again = lm.outputs_at(last.flip(0), **inputs)["logits"]
    torch._dynamo.reset()

    # The call's graph projects every position onto the vocabulary, the graph for positions one per sequence
    assert len(graphs) == 2
    assert [3, LENGTH, SPEC.vocab_size] in graphs[0]
    assert [3, 1, SPEC.vocab_size] in graphs[1]
    assert not any(shape[-1:] == [SPEC.vocab_size] and LENGTH in shape[:-1] for shape in graphs[1])
    torch.testing.assert_close(compiled, whole, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(picked, whole[torch.arange(3), last], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(again, whole[torch.arange(3), last.flip(0)], rtol=1e-4, atol=1e-5)


def test_compiled_prompts_project_the_chosen_positions() -> None:
    lm = _lm()
    prompts = torch.randint(0, SPEC.vocab_size, (3, 4), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = _greedy(lm, prompts, 3)
    graphs: list[list[list[int]]] = []
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=3, max_len=8)
    cache.compile(backend=_recording_backend(graphs), fullgraph=True, prompts=True)

    tokens, _ = generate(lm, prompts, max_new_tokens=3, cache=cache)
    torch._dynamo.reset()

    assert tokens.tolist() == expected
    # The prompts' graph and the step's: neither holds logits of more than one position per sequence
    assert len(graphs) == 2
    logits = [shape for graph in graphs for shape in graph if len(shape) == 3 and shape[-1] == SPEC.vocab_size]
    assert logits == [[3, 1, SPEC.vocab_size]] * 2


def test_a_cache_s_prompts_write_every_position_and_project_the_chosen_ones() -> None:
    lm = _lm()
    inputs, last = _inputs()
    with torch.no_grad():
        whole = lm(**inputs)["logits"]
    cache = KVCache(lm, batch_size=3, max_len=LENGTH)
    shapes = _node_inputs(cache.network)
    # The cached network runs the source's nodes through the source's runners
    lm._node_runners = cache.network._node_runners

    with torch.no_grad():
        picked = cache.network.outputs_at(last, **inputs)["logits"]

    assert shapes == [[3, 1, SPEC.d_model]]
    assert cache.lengths.tolist() == [LENGTH, 5, 9]
    torch.testing.assert_close(picked, whole[torch.arange(3), last], rtol=1e-4, atol=1e-5)


def test_prompts_of_one_token_run_as_the_compiled_step() -> None:
    lm = _lm()
    prompts = torch.randint(0, SPEC.vocab_size, (3, 1), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = _greedy(lm, prompts, 3)
    graphs: list[list[list[int]]] = []
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=3, max_len=4)
    cache.compile(backend=_recording_backend(graphs), fullgraph=True)

    tokens, _ = generate(lm, prompts, max_new_tokens=3, cache=cache)
    torch._dynamo.reset()

    # One graph: a prompt of one token leaves nothing to pick, and compiles no call for positions
    assert tokens.tolist() == expected
    assert len(graphs) == 1


def _greedy(lm: Network, prompts: Tensor, new_tokens: int) -> list[list[int]]:
    """Extend each prompt by the most likely tokens, from the logits of whole calls."""

    rows = []
    for prompt in prompts.tolist():
        tokens = list(prompt)
        for _ in range(new_tokens):
            width = len(tokens)
            padded = torch.tensor([tokens + [0] * (LENGTH - width)])
            logits = lm(
                input_ids=padded,
                pad_mask=torch.arange(LENGTH)[None, :] >= width,
                causal_mask=make_causal_mask(LENGTH),
            )["logits"]
            tokens.append(int(logits[0, width - 1].argmax()))
        rows.append(tokens[len(prompt) :])
    return rows


@pytest.mark.parametrize(
    "options",
    [{}, {"max_batch_size": 2}, {"use_cache": False}],
    ids=["batched", "continuous", "recomputing"],
)
def test_generate_projects_one_position_per_sequence_in_every_call(options: dict[str, Any]) -> None:
    lm = _lm()
    prompts = torch.randint(0, SPEC.vocab_size, (3, 4), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        expected = _greedy(lm, prompts, 4)
    embedded = _node_inputs(lm, "text_embed")
    projected = _node_inputs(lm, "lm_head")

    tokens, padding = generate(lm, prompts, max_new_tokens=4, **options)

    assert not padding.any() and tokens.tolist() == expected
    # The prompts run as calls of several tokens per sequence, and without a cache every call
    # runs the whole context, padded to the model's length
    widths = [shape[1] for shape in embedded]
    assert widths[0] == 4 if options.get("use_cache", True) else widths == [LENGTH] * 4
    # No call projects more than one position per sequence onto the vocabulary
    assert len(projected) == len(embedded)
    assert [shape[1:] for shape in projected] == [[1, SPEC.d_model]] * len(projected)
    assert [shape[0] for shape in projected] == [shape[0] for shape in embedded]
