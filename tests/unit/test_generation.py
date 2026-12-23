"""Key-value cache and generation: cached calls compute what the whole sequence computes."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
import contextlib
import copy
import threading
from typing import Any
from unittest import mock

import pytest
import torch

from neubau import KVCache, Network, generate, load_network
from neubau.factories import (
    FactoryState,
    ModelFactorySpec,
    MoeFactorySpec,
    PopulationFactorySpec,
    build_default_image_classifier,
    build_default_lm,
    build_default_multi_token_lm,
    build_moe_lm,
    build_population_lm,
)
from neubau.generation import _output
from neubau.growing import deepen_network
from neubau.node_types import (
    CausalEncoderLayer,
    CompositeNode,
    EncoderLayer,
    InputNode,
    Node,
    OutputNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.node_types.base_node import validate_right_padded
from neubau.persistence.nodes import compute_node_state_id
from neubau.quantization import quantize
from neubau.run_settings import RUN_SETTING_NAMES, UNSAVED_RUN_SETTINGS, validate_run_setting, validate_run_settings
from neubau.transformations import replace_node
from neubau.utils import deepcopy_network, make_causal_mask, walk_child_nodes
from neubau.visualization import render_network_summary, summarize_network

VOCAB = 40
SPEC = ModelFactorySpec(vocab_size=VOCAB, d_model=16, num_heads=4, d_ff=32, max_seq_len=12, num_encoder_layers=2)
MAX_SEQ_LEN = SPEC.max_seq_len

LAYOUTS: dict[str, Callable[[], Network]] = {
    "dense_post_norm_sinusoidal": lambda: build_default_lm(SPEC),
    "dense_pre_norm_learned_unscaled": lambda: build_default_lm(
        replace(SPEC, norm_first=True, positional_encoding="learned", embedding_scale=False)
    ),
    "dense_right_padding_gelu_tanh": lambda: build_default_lm(
        replace(SPEC, padding_side="right", activation="gelu_tanh")
    ),
    "moe_post_norm_sinusoidal": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, num_experts=4, capacity_factor=0.5)),
    "moe_post_norm_sinusoidal_fixed": lambda: build_moe_lm(
        MoeFactorySpec(base=SPEC, num_experts=4, capacity_factor=0.5, dispatch="fixed")
    ),
    "moe_pre_norm_learned_unscaled": lambda: build_moe_lm(
        MoeFactorySpec(
            base=replace(SPEC, norm_first=True, positional_encoding="learned", embedding_scale=False), num_experts=4
        )
    ),
    "population_post_norm_sinusoidal": lambda: build_population_lm(
        PopulationFactorySpec(base=SPEC, num_experts=4, top_k=2, capacity_factor=0.5)
    ),
    "population_post_norm_sinusoidal_fixed": lambda: build_population_lm(
        PopulationFactorySpec(base=SPEC, num_experts=4, top_k=2, capacity_factor=0.5, dispatch="fixed")
    ),
    "population_pre_norm_learned_unscaled": lambda: build_population_lm(
        PopulationFactorySpec(
            base=replace(SPEC, norm_first=True, positional_encoding="learned", embedding_scale=False),
            num_experts=4,
            top_k=2,
        )
    ),
}


def _lm(layout: str = "dense_post_norm_sinusoidal") -> Network:
    torch.manual_seed(0)
    return LAYOUTS[layout]().eval()


def _mixtures(network: Network) -> list[SparseTopKMoELayerNode]:
    return [
        visit.node
        for visit in walk_child_nodes(network.nodes.values())
        if isinstance(visit.node, SparseTopKMoELayerNode)
    ]


@contextlib.contextmanager
def _capacity_factor(network: Network, value: float) -> Iterator[None]:
    mixtures = _mixtures(network)
    previous = [mixture.capacity_factor for mixture in mixtures]
    for mixture in mixtures:
        mixture.capacity_factor = value
    try:
        yield
    finally:
        for mixture, factor in zip(mixtures, previous, strict=True):
            mixture.capacity_factor = factor


def _full_logits(lm: Network, sequences: torch.Tensor) -> torch.Tensor:
    """Logits of whole sequences, right-padded to the network's length, without a capacity limit."""

    batch_size, length = sequences.shape
    device = sequences.device
    input_ids = torch.zeros(batch_size, MAX_SEQ_LEN, dtype=torch.long, device=device)
    input_ids[:, :length] = sequences
    pad_mask = torch.ones(batch_size, MAX_SEQ_LEN, dtype=torch.bool, device=device)
    pad_mask[:, :length] = False
    causal_mask = make_causal_mask(MAX_SEQ_LEN, device=device)
    with torch.no_grad(), _capacity_factor(lm, 0.0):
        logits = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=causal_mask)["logits"]
    return logits[:, :length]


@contextlib.contextmanager
def _recorded_dispatches() -> Iterator[list[str]]:
    """Record the dispatch of every mixture call while the context is open, in order."""

    dispatches: list[str] = []

    def spy(name: str) -> Callable[..., torch.Tensor]:
        original = getattr(SparseTopKMoELayerNode, f"_dispatch_{name}")

        def dispatch(self: SparseTopKMoELayerNode, *args: object) -> torch.Tensor:
            dispatches.append(name)
            return original(self, *args)

        return dispatch

    with (
        mock.patch.object(SparseTopKMoELayerNode, "_dispatch_grouped", spy("grouped")),
        mock.patch.object(SparseTopKMoELayerNode, "_dispatch_fixed", spy("fixed")),
    ):
        yield dispatches


def _cached_logits(cache: KVCache, sequences: torch.Tensor, prompt_lengths: list[int]) -> torch.Tensor:
    """Logits of every position: the prompts in one right-padded call, then one token per call."""

    batch_size, length = sequences.shape
    logits = torch.full((batch_size, length, VOCAB), float("nan"))
    prompt_len = max(prompt_lengths)
    prompts = torch.zeros(batch_size, prompt_len, dtype=torch.long)
    prompt_pad_mask = torch.ones(batch_size, prompt_len, dtype=torch.bool)
    for row, count in enumerate(prompt_lengths):
        prompts[row, :count] = sequences[row, :count]
        prompt_pad_mask[row, :count] = False
    with torch.no_grad():
        output = cache.network(input_ids=prompts, pad_mask=prompt_pad_mask, causal_mask=make_causal_mask(prompt_len))[
            "logits"
        ]
        for row, count in enumerate(prompt_lengths):
            logits[row, :count] = output[row, :count]
        for step in range(length - min(prompt_lengths)):
            # A sequence that is complete feeds padding, which its length does not count
            tokens = torch.zeros(batch_size, 1, dtype=torch.long)
            pad_mask = torch.ones(batch_size, 1, dtype=torch.bool)
            for row, count in enumerate(prompt_lengths):
                if count + step < length:
                    tokens[row, 0] = sequences[row, count + step]
                    pad_mask[row, 0] = False
            output = cache.network(input_ids=tokens, pad_mask=pad_mask, causal_mask=make_causal_mask(1))["logits"]
            for row, count in enumerate(prompt_lengths):
                if count + step < length:
                    logits[row, count + step] = output[row, 0]
    return logits


def _chain(name: str, layers: dict[str, Node], seq_len: int = 4) -> Network:
    """Chain encoder layers or composites of them on hidden states of 8 features."""

    network = Network(
        name=name,
        nodes={
            "x": InputNode(name="x", schema=[seq_len, 8]),
            "pad_mask": InputNode(name="pad_mask", schema=[seq_len]),
            "causal_mask": InputNode(name="causal_mask", schema=[seq_len, seq_len]),
            **layers,
            "out": OutputNode(name="out"),
        },
    )
    previous = "x"
    for key, layer in layers.items():
        network.link(previous, key)
        network.link("pad_mask", key, input_index=1)
        if not isinstance(layer, EncoderLayer) or isinstance(layer, CausalEncoderLayer):
            network.link("causal_mask", key, input_index=2)
        previous = key
    network.link(previous, "out")
    return network


def _cached_outputs(cache: KVCache, x: torch.Tensor, bounds: tuple[int, ...]) -> torch.Tensor:
    """Outputs of a network of hidden states, called with ``x`` in chunks between ``bounds``, unpadded."""

    no_padding = torch.zeros(x.shape[:2], dtype=torch.bool)
    with torch.no_grad():
        outputs = [
            cache.network(
                x=x[:, start:stop], pad_mask=no_padding[:, start:stop], causal_mask=make_causal_mask(stop - start)
            )["out"]
            for start, stop in zip(bounds, bounds[1:])
        ]
    return torch.cat(outputs, dim=1)


class _CallsFunction(Node):
    """Call a function inside a network's forward pass and pass the input on."""

    def __init__(self, function: Callable[[], object]) -> None:
        super().__init__(name="calls")
        self.function = function

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        self.function()
        return (x,)


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_cached_calls_compute_what_the_whole_sequence_computes(layout: str) -> None:
    lm = _lm(layout)
    sequences = torch.randint(0, VOCAB, (3, 9))
    # Prompts of three lengths in one batch; the cache holds one more position than the longest
    # sequence, where a complete sequence writes the padding of the later calls.
    cache = KVCache(lm, batch_size=3, max_len=10)

    cached = _cached_logits(cache, sequences, prompt_lengths=[5, 2, 7])

    torch.testing.assert_close(cached, _full_logits(lm, sequences), rtol=1e-4, atol=1e-5)
    assert cache.lengths.tolist() == [9, 9, 9]


def test_calls_of_any_length_continue_the_sequence() -> None:
    lm = _lm("dense_pre_norm_learned_unscaled")
    sequence = torch.randint(0, VOCAB, (1, 8))
    cache = KVCache(lm, batch_size=1, max_len=8)
    logits = []
    with torch.no_grad():
        for start, stop in ((0, 3), (3, 4), (4, 8)):
            chunk = sequence[:, start:stop]
            output = cache.network(
                input_ids=chunk,
                pad_mask=torch.zeros_like(chunk, dtype=torch.bool),
                causal_mask=make_causal_mask(stop - start),
            )
            logits.append(output["logits"])

    torch.testing.assert_close(torch.cat(logits, dim=1), _full_logits(lm, sequence), rtol=1e-4, atol=1e-5)


def test_networks_with_inputs_of_hidden_states_run_with_a_cache() -> None:
    torch.manual_seed(0)
    network = _chain(
        "hidden",
        {
            "causal": CausalEncoderLayer(name="causal", d_model=8, num_heads=2, d_ff=16, norm_first=True),
            "population": SparseTopKCausalEncoderPopulationLayerNode(
                name="population", d_model=8, num_heads=2, d_ff=16, num_experts=3
            ),
        },
    ).eval()
    x = torch.randn(2, 4, 8)
    no_padding = torch.zeros(2, 4, dtype=torch.bool)
    with torch.no_grad(), _capacity_factor(network, 0.0):
        expected = network(x=x, pad_mask=no_padding, causal_mask=make_causal_mask(4))["out"]
    cache = KVCache(network, batch_size=2, max_len=4)
    # Only the sequence dimension takes any length
    assert [node.schema for node in cache.network.nodes.values() if isinstance(node, InputNode)] == [
        [-1, 8],
        [-1],
        [-1, -1],
    ]

    torch.testing.assert_close(_cached_outputs(cache, x, (0, 2, 3, 4)), expected, rtol=1e-4, atol=1e-5)


def test_feature_dimensions_keep_their_size_when_it_equals_the_sequence_length() -> None:
    torch.manual_seed(0)
    layer = CausalEncoderLayer(name="causal", d_model=8, num_heads=2, d_ff=16)
    network = _chain("square", {"causal": layer}, seq_len=8).eval()
    x = torch.randn(1, 8, 8)
    with torch.no_grad():
        expected = network(x=x, pad_mask=torch.zeros(1, 8, dtype=torch.bool), causal_mask=make_causal_mask(8))["out"]
    cache = KVCache(network, batch_size=1, max_len=8)

    assert [node.schema for node in cache.network.nodes.values() if isinstance(node, InputNode)] == [
        [-1, 8],
        [-1],
        [-1, -1],
    ]
    torch.testing.assert_close(_cached_outputs(cache, x, (0, 5, 6, 8)), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_cache_follows_the_run_order_of_a_loaded_composite(compiled: bool, tmp_path: Path) -> None:
    torch.manual_seed(0)
    layers: dict[str, Node] = {
        key: CausalEncoderLayer(name=key, d_model=8, num_heads=2, d_ff=16) for key in ("layer_2", "layer_10")
    }
    block = CompositeNode(
        name="block",
        network=_chain("inner", layers, seq_len=-1),
        input_node_names=["x", "pad_mask", "causal_mask"],
        output_node_names=["out"],
    )
    saved = _chain("outer", {"block": block}, seq_len=6)
    saved.save(parts_dir=tmp_path)
    network = load_network(saved.object_id, parts_dir=tmp_path).eval()
    # A loaded network lists its nodes sorted by key: layer_10 before layer_2, which runs first
    loaded_block = network.nodes["block"]
    assert isinstance(loaded_block, CompositeNode)
    assert [key for key in loaded_block.network.nodes if key.startswith("layer")] == ["layer_10", "layer_2"]
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        expected = network(x=x, pad_mask=torch.zeros(1, 6, dtype=torch.bool), causal_mask=make_causal_mask(6))["out"]
    cache = KVCache(network, batch_size=1, max_len=6)
    if compiled:
        # Compiled calls do not check the order in which the layers append
        torch._dynamo.reset()
        cache.compile(backend="eager")

    torch.testing.assert_close(_cached_outputs(cache, x, (0, 3, 4, 5, 6)), expected, rtol=1e-4, atol=1e-5)
    assert cache.lengths.tolist() == [6]


def test_cache_network_raises_where_it_would_run_without_the_cache() -> None:
    lm = _lm()
    prompts = torch.randint(0, VOCAB, (2, 3))
    inputs = {"input_ids": prompts, "pad_mask": torch.zeros(2, 3, dtype=torch.bool), "causal_mask": make_causal_mask(3)}
    cache = KVCache(lm, batch_size=2, max_len=6)
    layers = [visit.node for visit in walk_child_nodes(lm.nodes.values()) if isinstance(visit.node, CausalEncoderLayer)]

    # Inside another network's forward pass the outer network's run settings apply
    host = Network(
        name="host",
        nodes={
            "x": InputNode(name="x", schema=[2]),
            "calls": _CallsFunction(lambda: generate(lm, prompts, max_new_tokens=2, cache=cache)),
            "out": OutputNode(name="out"),
        },
    )
    host.link("x", "calls")
    host.link("calls", "out")
    with pytest.raises(ValueError, match="would run without its cache, as it does inside another network"):
        host(x=torch.zeros(1, 2))
    # A torch.compile wrapper would compile prompts and steps alike; fullgraph=True reports the error
    torch._dynamo.reset()
    wrapped = torch.compile(cache.network, backend="eager", fullgraph=True)
    with pytest.raises(Exception) as raised, torch.no_grad():
        wrapped(**inputs)
    messages = []
    error: BaseException | None = raised.value
    while error is not None:
        messages.append(str(error))
        error = error.__cause__ or error.__context__
    assert any("compile it with cache.compile()" in message for message in messages)
    torch._dynamo.reset()
    # A copy holds the cache, which has no buffers for its layers
    with pytest.raises(ValueError, match="is a copy of the cache's network"), torch.no_grad():
        deepcopy_network(cache.network)(**inputs)

    # Called directly, forward runs as a call does
    cache.reset()
    with torch.no_grad():
        logits = cache.network.forward(**inputs)["logits"]
    torch.testing.assert_close(logits, _full_logits(lm, prompts), rtol=1e-4, atol=1e-5)
    assert cache.lengths.tolist() == [3, 3]
    assert all(layer.kv_cache is None for layer in layers)


@pytest.mark.parametrize(
    "layout",
    [
        "moe_post_norm_sinusoidal",
        "moe_post_norm_sinusoidal_fixed",
        "population_post_norm_sinusoidal",
        "population_post_norm_sinusoidal_fixed",
    ],
)
def test_mixtures_apply_no_capacity_limit_with_a_cache(layout: str) -> None:
    lm = _lm(layout)
    assert {mixture.capacity_factor for mixture in _mixtures(lm)} == {0.5}
    sequences = torch.randint(0, VOCAB, (3, 9))
    cached = _cached_logits(KVCache(lm, batch_size=3, max_len=10), sequences, prompt_lengths=[5, 2, 7])
    alone = _cached_logits(KVCache(lm, batch_size=1, max_len=9), sequences[:1], prompt_lengths=[5])

    # The whole sequence without a limit: what the cache computes, whatever the batch
    torch.testing.assert_close(cached, _full_logits(lm, sequences), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(alone, cached[:1], rtol=1e-4, atol=1e-5)
    # The limit of 0.5 drops tokens in the whole sequence, so the rule changes the outputs
    input_ids = torch.zeros(3, MAX_SEQ_LEN, dtype=torch.long)
    input_ids[:, :9] = sequences
    pad_mask = torch.ones(3, MAX_SEQ_LEN, dtype=torch.bool)
    pad_mask[:, :9] = False
    with torch.no_grad():
        limited = lm(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(MAX_SEQ_LEN))["logits"]
    assert not torch.allclose(limited[:, :9], cached, rtol=1e-4, atol=1e-5)


def test_cache_raises_when_full_and_keeps_its_contents() -> None:
    lm = _lm()
    cache = KVCache(lm, batch_size=1, max_len=4)
    tokens = torch.randint(0, VOCAB, (1, 5))

    def call(chunk: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return cache.network(
                input_ids=chunk,
                pad_mask=torch.zeros_like(chunk, dtype=torch.bool),
                causal_mask=make_causal_mask(chunk.shape[1]),
            )["logits"]

    with pytest.raises(ValueError, match=r"KVCache is full: a sequence holds 0 of max_len=4 positions, so 5 new"):
        call(tokens)
    call(tokens[:, :3])
    last = call(tokens[:, 3:4])
    with pytest.raises(ValueError, match="KVCache is full: a sequence holds 4 of max_len=4 positions, so 1 new"):
        call(tokens[:, 4:5])
    assert cache.lengths.tolist() == [4]
    torch.testing.assert_close(last, _full_logits(lm, tokens[:, :4])[:, 3:], rtol=1e-4, atol=1e-5)

    cache.reset()
    assert cache.lengths.tolist() == [0]
    torch.testing.assert_close(call(tokens[:, :4]), _full_logits(lm, tokens[:, :4]), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("rolling", [False, True], ids=["full", "rolling"])
def test_append_without_a_pad_mask_gives_what_a_mask_without_padding_gives(rolling: bool) -> None:
    torch.manual_seed(0)
    lm = build_default_lm(replace(SPEC, sliding_window=3)).eval()
    without_mask, with_mask = (
        KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN, rolling_windows=rolling) for _ in range(2)
    )
    assert all(without_mask.rolls(layer) == rolling for layer in without_mask._layers)
    generator = torch.Generator().manual_seed(1)

    for seq_len in (4, 1, 1, 2, 1):
        for layer in without_mask._layers:
            key, value = (
                torch.randn(2, layer.num_kv_heads, seq_len, layer.head_dim, generator=generator) for _ in range(2)
            )
            attended = without_mask.append(layer, key, value, None, window=layer.sliding_window)
            expected = with_mask.append(
                layer, key, value, torch.zeros(2, seq_len, dtype=torch.bool), window=layer.sliding_window
            )
            assert all(torch.equal(actual, wanted) for actual, wanted in zip(attended, expected, strict=True))
    assert without_mask.lengths.tolist() == with_mask.lengths.tolist() == [9, 9]


def test_cache_refuses_calls_it_cannot_run() -> None:
    lm = _lm()
    cache = KVCache(lm, batch_size=2, max_len=6)
    tokens = torch.randint(0, VOCAB, (2, 3))
    no_padding = torch.zeros(2, 3, dtype=torch.bool)

    with torch.no_grad(), pytest.raises(ValueError, match="KVCache holds batch_size=2 sequences, got a batch of 1"):
        cache.network(input_ids=tokens[:1], pad_mask=no_padding[:1], causal_mask=make_causal_mask(3))
    left_padded = torch.tensor([[False, False, False], [True, False, False]])
    with torch.no_grad(), pytest.raises(ValueError, match="pad_mask must be right-padded"):
        cache.network(input_ids=tokens, pad_mask=left_padded, causal_mask=make_causal_mask(3))
    with pytest.raises(ValueError, match="computes gradients; run cached calls under torch.no_grad"):
        cache.network(input_ids=tokens, pad_mask=no_padding, causal_mask=make_causal_mask(3))
    # A cache attends to every earlier position, so it needs the plain causal mask
    window = make_causal_mask(3)
    window[2, 0] = True
    with torch.no_grad(), pytest.raises(ValueError, match="must block only future sequence positions"):
        cache.network(input_ids=tokens, pad_mask=no_padding, causal_mask=window)
    assert cache.lengths.tolist() == [0, 0]


def test_cache_refuses_networks_it_cannot_run() -> None:
    lm = _lm()
    positions = lm.nodes["text_pos"]
    with pytest.raises(ValueError, match=f"encodes at most max_len={positions.max_len} positions"):
        KVCache(lm, batch_size=1, max_len=positions.max_len + 1)
    with pytest.raises(ValueError, match="batch_size must be an integer >= 1"):
        KVCache(lm, batch_size=0, max_len=4)
    with pytest.raises(ValueError, match="KVCache needs a Network, got str"):
        KVCache("lm", batch_size=1, max_len=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="KVCache dtype must be a torch.dtype or None, got 'float16'"):
        KVCache(lm, batch_size=1, max_len=4, dtype="float16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\(EncoderLayer\) of network 'image_cls' combines positions"):
        KVCache(build_default_image_classifier(SPEC), batch_size=1, max_len=4)

    causal = CausalEncoderLayer(name="causal", d_model=8, num_heads=2, d_ff=16)
    encoder = EncoderLayer(name="encoder", d_model=8, num_heads=2, d_ff=16)
    with pytest.raises(ValueError, match=r"node 'encoder' \(EncoderLayer\) .* combines positions without a cache"):
        KVCache(_chain("mixed", {"causal": causal, "encoder": encoder}), batch_size=1, max_len=4)
    with pytest.raises(ValueError, match="network 'plain' has no causal encoder layer"):
        KVCache(_chain("plain", {}), batch_size=1, max_len=4)
    # Names are unique in a network, so a layer runs twice only inside a composite as well
    block = CompositeNode(
        name="block",
        network=_chain("inner", {"causal": causal}, seq_len=-1),
        input_node_names=["x", "pad_mask", "causal_mask"],
        output_node_names=["out"],
    )
    with pytest.raises(ValueError, match="runs the causal layer 'causal' more than once"):
        KVCache(_chain("twice", {"causal": causal, "block": block}), batch_size=1, max_len=4)
    # Once, the composite's layer runs with the cache
    cache = KVCache(_chain("once", {"block": block}), batch_size=1, max_len=4)
    with torch.no_grad():
        cache.network(
            x=torch.randn(1, 3, 8), pad_mask=torch.zeros(1, 3, dtype=torch.bool), causal_mask=make_causal_mask(3)
        )
    assert cache.lengths.tolist() == [3]


@pytest.mark.parametrize("layout", ["dense_right_padding_gelu_tanh", "population_post_norm_sinusoidal"])
def test_cache_leaves_its_network_and_saved_state_unchanged(layout: str) -> None:
    lm = _lm(layout)
    nodes = [visit.node for visit in walk_child_nodes(lm.nodes.values())]

    def snapshot() -> tuple[object, ...]:
        return (
            lm.state_id,
            [compute_node_state_id(node) for node in nodes],
            [dict(node._run_setting_values) for node in nodes],
            [node._capture_schema_state() for node in nodes],
            render_network_summary(summarize_network(lm)),
        )

    before = snapshot()
    cache = KVCache(lm, batch_size=2, max_len=7)
    _cached_logits(cache, torch.randint(0, VOCAB, (2, 6)), prompt_lengths=[3, 2])

    assert snapshot() == before
    assert all(node.kv_cache is None for node in nodes if "kv_cache" in type(node).RUN_SETTINGS)
    # The cache network runs with the source's run settings and the cache, and saves no cache
    assert cache.network.run_settings == {**lm.run_settings, "kv_cache": cache}
    run_settings, node_run_settings = cache.network._run_settings_to_save()
    assert run_settings == lm._run_settings_to_save()[0]
    assert not any("kv_cache" in values for values in node_run_settings.values())
    # Copies share the cache instead of copying its buffers
    assert copy.deepcopy(cache) is cache


@pytest.mark.parametrize(
    "layout",
    [
        "moe_post_norm_sinusoidal",
        "population_post_norm_sinusoidal",
        "moe_post_norm_sinusoidal_fixed",
        "population_post_norm_sinusoidal_fixed",
    ],
)
def test_a_compiled_cache_runs_one_token_steps_with_the_fixed_dispatch(layout: str) -> None:
    lm = _lm(layout)
    nodes = [visit.node for visit in walk_child_nodes(lm.nodes.values())]
    mixtures = [node for node in nodes if "dispatch" in type(node).RUN_SETTINGS]
    own = "fixed" if layout.endswith("_fixed") else "grouped"
    assert mixtures and all(mixture.dispatch == own for mixture in mixtures)

    def snapshot() -> tuple[object, ...]:
        return (lm.state_id, [compute_node_state_id(node) for node in nodes], lm._run_settings_to_save())

    before = snapshot()
    sequences = torch.randint(0, VOCAB, (2, 6))
    with _recorded_dispatches() as dispatches:
        # An uncompiled cache on the CPU runs all four calls with the mixtures' own dispatch
        expected = _cached_logits(KVCache(lm, batch_size=2, max_len=6), sequences, prompt_lengths=[3, 3])
        assert set(dispatches) == {own} and len(dispatches) % 4 == 0
        # A mixture that several layers share dispatches once per layer
        per_call = len(dispatches) // 4
        dispatches.clear()
        cache = KVCache(lm, batch_size=2, max_len=6)
        cache.compile(backend="eager")
        # force_eager runs the compiled network eagerly, so the spies see each dispatch
        with torch.compiler.set_stance("force_eager"):
            cached = _cached_logits(cache, sequences, prompt_lengths=[3, 3])

    # The prompt with the own dispatch, then three steps with the fixed one
    assert dispatches == [own] * per_call + ["fixed"] * (3 * per_call)
    torch.testing.assert_close(cached, expected, rtol=1e-4, atol=1e-5)
    assert all(mixture.dispatch == own and mixture.kv_cache is None for mixture in mixtures)
    assert snapshot() == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("layout", ["moe_post_norm_sinusoidal", "population_post_norm_sinusoidal"])
def test_an_uncompiled_cache_on_cuda_steps_with_the_fixed_dispatch_for_up_to_128_sequences(layout: str) -> None:
    device = torch.device("cuda")
    lm = _lm(layout).to(device)
    for batch_size, step_dispatch in ((2, "fixed"), (128, "fixed"), (129, "grouped")):
        sequences = torch.randint(0, VOCAB, (batch_size, 6), device=device)
        cache = KVCache(lm, batch_size=batch_size, max_len=6)
        with torch.no_grad(), _recorded_dispatches() as dispatches:
            logits = [
                cache.network(
                    input_ids=sequences[:, :3],
                    pad_mask=torch.zeros(batch_size, 3, dtype=torch.bool, device=device),
                    causal_mask=make_causal_mask(3, device=device),
                )["logits"]
            ]
            for position in range(3, 6):
                step = cache.network(
                    input_ids=sequences[:, position : position + 1],
                    pad_mask=torch.zeros(batch_size, 1, dtype=torch.bool, device=device),
                    causal_mask=make_causal_mask(1, device=device),
                )
                logits.append(step["logits"])

        # The prompt with the grouped dispatch, the steps with the fixed one up to 128 sequences
        per_call = len(dispatches) // 4
        assert per_call > 0
        assert dispatches == ["grouped"] * per_call + [step_dispatch] * (3 * per_call)
        torch.testing.assert_close(torch.cat(logits, dim=1), _full_logits(lm, sequences), rtol=1e-4, atol=1e-4)
    assert all(mixture.dispatch == "grouped" and mixture.kv_cache is None for mixture in _mixtures(lm))


def test_a_compiled_cache_writes_its_buffers_with_index_put() -> None:
    # torch.compile writes an index_put into the buffer itself, while it computes a scatter into
    # a copy of the whole buffer, in every call
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func

    targets: list[list[str]] = []

    def record(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., object]:
        targets.append([str(node.target) for node in graph.graph.nodes if node.op == "call_function"])
        return make_boxed_func(graph.forward)

    lm = _lm()
    sequences = torch.randint(0, VOCAB, (2, 6))
    expected = _cached_logits(KVCache(lm, batch_size=2, max_len=6), sequences, prompt_lengths=[3, 3])
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=2, max_len=6)
    cache.compile(backend=aot_autograd(fw_compiler=record), fullgraph=True, prompts=True)
    cached = _cached_logits(cache, sequences, prompt_lengths=[3, 3])
    torch._dynamo.reset()

    # The prompt's graph and the step's, each writing keys and values in both layers
    assert len(targets) == 2
    assert all(graph.count("aten.index_put.default") == 4 for graph in targets)
    assert not any("scatter" in target for graph in targets for target in graph)
    torch.testing.assert_close(cached, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_compiled_cache_steps_as_a_cuda_graph() -> None:
    from torch._dynamo.utils import counters

    device = torch.device("cuda")
    lm = _lm().to(device)
    prompts = torch.randint(0, VOCAB, (2, 3), device=device)
    expected, _ = generate(lm, prompts, max_new_tokens=6, cache=KVCache(lm, batch_size=2, max_len=9))
    torch._dynamo.reset()
    counters.clear()
    cache = KVCache(lm, batch_size=2, max_len=9)
    cache.compile(mode="reduce-overhead")
    tokens, _ = generate(lm, prompts, max_new_tokens=6, cache=cache)
    # A second generation reuses the recorded graph with the same buffers
    again, _ = generate(lm, prompts, max_new_tokens=6, cache=cache)
    torch._dynamo.reset()

    # Marked as static, the buffers the step writes into let the step run as a CUDA graph
    assert counters["inductor"]["cudagraph_skips"] == 0
    assert torch.equal(tokens, expected) and torch.equal(again, expected)


def _counting_backend(graphs: list[str], name: str) -> Callable[..., object]:
    def backend(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., object]:
        graphs.append(name)
        return graph.forward

    return backend


def test_a_cache_compiles_prompts_of_every_length_into_one_graph() -> None:
    lm = _lm().eval()
    graphs: list[str] = []
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)
    cache.compile(backend=_counting_backend(graphs, "step"), prompts={"backend": _counting_backend(graphs, "prompt")})
    assert cache.compiles_prompts
    for length in (3, 5, 2, 4):
        prompts = torch.randint(0, VOCAB, (2, length))
        expected, _ = generate(lm, prompts, max_new_tokens=4)
        tokens, _ = generate(lm, prompts, max_new_tokens=4, cache=cache)
        assert torch.equal(tokens, expected)
    torch._dynamo.reset()

    # The steps compile once, and so do the prompts, with dynamic shapes, whatever their length
    assert sorted(graphs) == ["prompt", "step"]


def test_a_cache_runs_prompts_eagerly_unless_it_compiles_them() -> None:
    lm = _lm().eval()
    graphs: list[str] = []
    prompts = torch.randint(0, VOCAB, (2, 4))
    torch._dynamo.reset()
    cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)
    with pytest.raises(ValueError, match="prompts must be a bool or a mapping of torch.compile options"):
        cache.compile(prompts="yes")
    assert not cache.compiles_prompts
    # Options that torch.compile refuses, for the prompts or the steps, leave the cache as it was
    for options in ({"prompts": {"mode": "unknown"}}, {"prompts": True, "mode": "unknown"}):
        with pytest.raises(RuntimeError, match="Unrecognized mode=unknown"):
            cache.compile(decode_attention="sdpa", **options)  # type: ignore[arg-type]
        assert cache.decode_attention == "flex" and not cache.compiles_prompts
        assert cache.network._compiled_call_impl is None
    # The prompts take the steps' backend
    cache.compile(backend=_counting_backend(graphs, "first"), prompts=True)
    generate(lm, prompts, max_new_tokens=3, cache=cache)
    assert graphs == ["first", "first"]
    # Compiled again without them, the cache runs prompts eagerly once more
    cache.compile(backend=_counting_backend(graphs, "again"))
    assert not cache.compiles_prompts
    tokens, _ = generate(lm, prompts, max_new_tokens=3, cache=cache)
    # Called directly as well, a call of several tokens per sequence runs eagerly
    cache.reset()
    with torch.no_grad():
        logits = cache.network(
            input_ids=prompts, pad_mask=torch.zeros(2, 4, dtype=torch.bool), causal_mask=make_causal_mask(4)
        )["logits"]
    torch._dynamo.reset()

    assert graphs == ["first", "first", "again"]
    assert torch.equal(tokens, generate(lm, prompts, max_new_tokens=3)[0])
    torch.testing.assert_close(logits, _full_logits(lm, prompts), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("layout", ["moe_post_norm_sinusoidal", "population_post_norm_sinusoidal"])
def test_compiled_prompts_of_mixtures_give_the_tokens_of_eager_ones(layout: str) -> None:
    # The mixtures' dispatch breaks the prompts' graph into pieces, which compile one by one.
    # A piece that reaches the recompile limit runs eagerly, in the middle of a layer
    lm = _lm(layout).eval()
    torch._dynamo.reset()
    with torch._dynamo.config.patch(recompile_limit=1):
        for batch_size in (2, 1):
            prompts = torch.randint(0, VOCAB, (batch_size, 4))
            expected, _ = generate(lm, prompts, max_new_tokens=4)
            cache = KVCache(lm, batch_size=batch_size, max_len=MAX_SEQ_LEN)
            cache.compile(backend="eager", prompts=True)
            tokens, _ = generate(lm, prompts, max_new_tokens=4, cache=cache)
            assert torch.equal(tokens, expected)
    torch._dynamo.reset()


def test_eager_prompts_of_compiled_caches_leave_compiled_code_in_other_threads_compiled() -> None:
    # Two threads generate with compiled caches, whose prompts run eagerly and overlap: the
    # first ends while the second still runs. A process-wide stance such as force_eager would
    # run other compiled code eagerly meanwhile, and could stay behind once both have ended
    lm = _lm().eval()
    prompts = torch.randint(0, VOCAB, (2, 4))
    expected, _ = generate(lm, prompts, max_new_tokens=3)
    graphs: list[str] = []
    compiled_runs: list[str] = []

    def recording_backend(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., object]:
        def run(*args: torch.Tensor) -> object:
            compiled_runs.append("elsewhere")
            return graph.forward(*args)

        return run

    torch._dynamo.reset()
    # Compiled before the threads start, so that it runs compiled code while both prompts run
    elsewhere = torch.compile(lambda x: x * 2 + 1, backend=recording_backend)
    elsewhere(torch.randn(3))
    both_in_prompts = threading.Barrier(3, timeout=60)
    checked, first_done = threading.Event(), threading.Event()
    layer = next(node for node in lm.nodes.values() if isinstance(node, CausalEncoderLayer))

    def pause_in_prompt(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        if int(args[0].shape[1]) > 1:
            both_in_prompts.wait()
            (checked if threading.current_thread().name == "first" else first_done).wait(timeout=60)

    tokens: dict[str, torch.Tensor] = {}

    def run() -> None:
        cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)
        cache.compile(backend=_counting_backend(graphs, "step"))
        tokens[threading.current_thread().name] = generate(lm, prompts, max_new_tokens=3, cache=cache)[0]

    threads = [threading.Thread(target=run, name=name) for name in ("first", "second")]
    handle = layer.ffn.register_forward_pre_hook(pause_in_prompt)
    try:
        for thread in threads:
            thread.start()
        both_in_prompts.wait()
        elsewhere(torch.randn(3))
        checked.set()
        threads[0].join(timeout=60)
    finally:
        checked.set()
        first_done.set()
        for thread in threads:
            thread.join(timeout=60)
        handle.remove()
    elsewhere(torch.randn(3))
    torch._dynamo.reset()

    # Compiled before, while both prompts ran, and after both generations
    assert compiled_runs == ["elsewhere"] * 3
    assert "step" in graphs
    assert all(torch.equal(tokens[name], expected) for name in ("first", "second"))


@pytest.mark.parametrize("tracer", ["compile", "export"])
def test_eager_calls_keep_their_checks_while_another_thread_traces(tracer: str) -> None:
    # torch.compiler.is_compiling() reads a process-wide flag, which torch.export and newer releases
    # of torch.compile set while they trace in any thread; eager calls in other threads still check
    lm = _lm()
    prompts = torch.randint(0, VOCAB, (2, 4))
    expected, _ = generate(lm, prompts, max_new_tokens=5)
    tracing, release = threading.Event(), threading.Event()

    def hold(x: torch.Tensor) -> torch.Tensor:
        tracing.set()
        release.wait(timeout=60)
        return x

    def held_backend(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., object]:
        hold(example_inputs[0])
        return graph.forward

    class Held(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return hold(x) + 1

    def trace() -> None:
        if tracer == "compile":
            torch.compile(lambda x: x + 1, backend=held_backend)(torch.randn(3))
        else:
            torch.export.export(Held(), (torch.randn(3),), strict=False)

    torch._dynamo.reset()
    thread = threading.Thread(target=trace)
    thread.start()
    try:
        assert tracing.wait(timeout=60)
        if tracer == "export":
            assert torch.compiler.is_compiling()
        tokens, _ = generate(lm, prompts, max_new_tokens=5, cache=KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN))
        assert torch.equal(tokens, expected)
        with pytest.raises(ValueError, match="KVCache is full"):
            KVCache(lm, batch_size=2, max_len=4).network(
                input_ids=torch.randint(0, VOCAB, (2, 6)),
                pad_mask=torch.zeros(2, 6, dtype=torch.bool),
                causal_mask=make_causal_mask(6),
            )
        with pytest.raises(ValueError, match="pad_mask must be right-padded"):
            validate_right_padded(torch.tensor([[True, False, False]]))
    finally:
        release.set()
        thread.join(timeout=60)
    torch._dynamo.reset()
    assert not thread.is_alive()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_cache_compiles_prompts_on_cuda_once_for_every_length() -> None:
    from torch._dynamo.utils import counters

    device = torch.device("cuda")
    lm = _lm().to(device).eval()
    torch._dynamo.reset()
    counters.clear()
    cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)
    cache.compile(mode="reduce-overhead", prompts=True)
    for length in (3, 5, 4):
        prompts = torch.randint(0, VOCAB, (2, length), device=device)
        expected, _ = generate(lm, prompts, max_new_tokens=5)
        tokens, _ = generate(lm, prompts, max_new_tokens=5, cache=cache)
        assert torch.equal(tokens, expected)
    graphs = counters["stats"]["unique_graphs"]
    skips = counters["inductor"]["cudagraph_skips"]
    torch._dynamo.reset()

    # One graph for the steps, which run as a CUDA graph, and one for prompts of every length
    assert graphs == 2
    assert skips == 0


def test_networks_that_share_nodes_run_as_before_after_cached_calls() -> None:
    state = FactoryState()
    lm = build_default_lm(SPEC, state).eval()
    multi_token_lm = build_default_multi_token_lm(SPEC, state).eval()
    inputs = {
        "input_ids": torch.randint(0, VOCAB, (2, MAX_SEQ_LEN)),
        "pad_mask": torch.zeros(2, MAX_SEQ_LEN, dtype=torch.bool),
        "causal_mask": make_causal_mask(MAX_SEQ_LEN),
    }
    with torch.no_grad():
        before = (lm(**inputs), multi_token_lm(**inputs))
        _cached_logits(KVCache(lm, batch_size=2, max_len=6), inputs["input_ids"][:, :6], prompt_lengths=[4, 4])
        after = (lm(**inputs), multi_token_lm(**inputs))
    for expected, actual in zip(before, after, strict=True):
        torch.testing.assert_close(actual, expected)


def test_kv_cache_is_a_run_setting_that_is_never_saved() -> None:
    lm = _lm()
    cache = KVCache(lm, batch_size=1, max_len=4)
    assert "kv_cache" in RUN_SETTING_NAMES and UNSAVED_RUN_SETTINGS == ("kv_cache",)
    assert validate_run_setting("kv_cache", cache) is cache
    assert validate_run_setting("kv_cache", None) is None
    with pytest.raises(ValueError, match="kv_cache must be None or a KVCache, got dict"):
        validate_run_setting("kv_cache", {})
    with pytest.raises(ValueError, match="network 'lm': the run setting 'kv_cache' is never saved"):
        validate_run_settings({"kv_cache": None}, context="network 'lm'")
    state_id = lm.state_id
    lm.set_run_settings(kv_cache=cache)
    assert lm.state_id == state_id
    lm.set_run_settings(kv_cache=None)


def _greedy_by_recomputation(lm: Network, prompts: list[list[int]], max_new_tokens: int) -> torch.Tensor:
    generated = []
    for prompt in prompts:
        sequence = list(prompt)
        for _ in range(max_new_tokens):
            logits = _full_logits(lm, torch.tensor([sequence]))
            sequence.append(int(logits[0, -1].argmax()))
        generated.append(sequence[len(prompt) :])
    return torch.tensor(generated)


@pytest.mark.parametrize("layout", ["dense_pre_norm_learned_unscaled", "moe_post_norm_sinusoidal"])
def test_generate_greedily_extends_prompts_of_different_lengths(layout: str) -> None:
    lm = _lm(layout)
    prompts = [[3, 14, 15, 9, 2], [6, 5], [35, 8, 9]]
    input_ids = torch.zeros(3, 5, dtype=torch.long)
    pad_mask = torch.ones(3, 5, dtype=torch.bool)
    for row, prompt in enumerate(prompts):
        input_ids[row, : len(prompt)] = torch.tensor(prompt)
        pad_mask[row, : len(prompt)] = False

    tokens, stopped = generate(lm, input_ids, pad_mask=pad_mask, max_new_tokens=6)

    assert torch.equal(tokens, _greedy_by_recomputation(lm, prompts, 6))
    assert not stopped.any()


def test_generate_stops_each_sequence_at_the_stop_token() -> None:
    lm = _lm()
    input_ids = torch.randint(0, VOCAB, (2, 3))
    free, _ = generate(lm, input_ids, max_new_tokens=6)
    stop_token = int(free[0, 1])
    stop_at = [int((row == stop_token).nonzero()[0]) if (row == stop_token).any() else None for row in free]

    tokens, stopped = generate(lm, input_ids, max_new_tokens=6, stop_token=stop_token)

    for row, position in enumerate(stop_at):
        if position is None:
            assert torch.equal(tokens[row], free[row, : tokens.shape[1]]) and not stopped[row].any()
        else:
            assert torch.equal(tokens[row, : position + 1], free[row, : position + 1])
            assert not stopped[row, : position + 1].any() and stopped[row, position + 1 :].all()
            assert (tokens[row, position + 1 :] == stop_token).all()
    # Generation ends once every sequence has stopped
    alone, alone_stopped = generate(lm, input_ids[:1], max_new_tokens=6, stop_token=stop_token)
    assert torch.equal(alone, free[:1, : stop_at[0] + 1]) and not alone_stopped.any()


def test_generate_samples_with_temperature_and_top_k() -> None:
    lm = _lm()
    input_ids = torch.randint(0, VOCAB, (2, 3))
    greedy, _ = generate(lm, input_ids, max_new_tokens=5)

    def sample(seed: int, **options: float) -> torch.Tensor:
        return generate(lm, input_ids, max_new_tokens=5, generator=torch.Generator().manual_seed(seed), **options)[0]

    assert torch.equal(sample(0, temperature=1.0, top_k=1), greedy)
    assert torch.equal(sample(1, temperature=2.0, top_k=5), sample(1, temperature=2.0, top_k=5))
    many = torch.cat([sample(seed, temperature=5.0) for seed in range(8)])
    assert len(many.unique()) > 5 and int(many.min()) >= 0 and int(many.max()) < VOCAB
    # Top-k sampling picks the first token from the k most likely ones
    first_logits = _full_logits(lm, input_ids)[:, -1]
    top3 = first_logits.topk(3, dim=-1).indices
    for seed in range(8):
        first = sample(seed, temperature=5.0, top_k=3)[:, 0]
        assert (top3 == first[:, None]).any(dim=1).all()


def test_generate_refuses_a_cache_made_before_the_network_changed_its_nodes() -> None:
    lm, draft = _lm(), _lm()
    input_ids = torch.randint(0, VOCAB, (2, 4))
    cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)
    draft_cache = KVCache(draft, batch_size=2, max_len=MAX_SEQ_LEN)
    # Weights and modules may change: the cache runs the same nodes
    quantize(lm)
    expected, _ = generate(lm, input_ids, max_new_tokens=3)
    assert torch.equal(generate(lm, input_ids, max_new_tokens=3, cache=cache)[0], expected)

    deepen_network(lm, init="copy")
    with pytest.raises(ValueError, match="generate got a cache made before network 'lm' changed its nodes"):
        generate(lm, input_ids, max_new_tokens=3, cache=cache)
    replace_node(draft, "text_encoder_0", draft.nodes["text_encoder_0"].clone())
    with pytest.raises(ValueError, match="generate got a draft_cache made before network 'lm' changed its nodes"):
        generate(lm, input_ids, max_new_tokens=3, draft=draft, draft_cache=draft_cache)
    # New caches run the network as it is now
    expected, _ = generate(lm, input_ids, max_new_tokens=3, use_cache=False)
    assert torch.equal(
        generate(lm, input_ids, max_new_tokens=3, cache=KVCache(lm, batch_size=2, max_len=12))[0], expected
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")
@pytest.mark.parametrize("options", [{}, {"max_batch_size": 1}, {"use_cache": False}])
def test_generate_takes_prompts_on_the_cpu_for_a_network_on_another_device(options: dict[str, Any]) -> None:
    lm = _lm().to("mps")
    input_ids = torch.randint(0, VOCAB, (2, 4))
    expected, _ = generate(lm, input_ids.to("mps"), max_new_tokens=3, **options)

    tokens, _ = generate(lm, input_ids, max_new_tokens=3, **options)

    assert tokens.device.type == "mps" and torch.equal(tokens, expected)


def test_a_cache_refuses_a_network_with_a_layer_and_its_deep_copy() -> None:
    lm = _lm()
    twin = copy.deepcopy(lm.nodes["text_encoder_0"])
    twin.name = "text_encoder_1"
    replace_node(lm, "text_encoder_1", twin)

    with pytest.raises(ValueError, match="'text_encoder_0' and 'text_encoder_1' of network 'lm' have one object ID"):
        KVCache(lm, batch_size=1, max_len=MAX_SEQ_LEN)
    # A clone has an ID of its own
    clone = lm.nodes["text_encoder_0"].clone()
    clone.name = "text_encoder_1"
    replace_node(lm, "text_encoder_1", clone)
    assert len(KVCache(lm, batch_size=1, max_len=MAX_SEQ_LEN)._keys) == 2


def test_generate_reuses_a_given_cache() -> None:
    lm = _lm()
    input_ids = torch.randint(0, VOCAB, (2, 4))
    expected, _ = generate(lm, input_ids, max_new_tokens=5)
    cache = KVCache(lm, batch_size=2, max_len=MAX_SEQ_LEN)

    for _ in range(2):
        assert torch.equal(generate(lm, input_ids, max_new_tokens=5, cache=cache)[0], expected)
    assert cache.lengths.tolist() == [8, 8]
    with pytest.raises(ValueError, match="generate needs a KVCache of at least 13 positions"):
        generate(lm, input_ids, max_new_tokens=10, cache=cache)
    with pytest.raises(ValueError, match="generate got a KVCache made from another network"):
        generate(_lm(), input_ids, max_new_tokens=2, cache=cache)
    with pytest.raises(ValueError, match="encodes at most max_len=12 positions"):
        generate(lm, input_ids, max_new_tokens=10)
    empty, empty_stopped = generate(lm, input_ids, max_new_tokens=0)
    assert empty.shape == empty_stopped.shape == (2, 0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_new_tokens": -1}, "max_new_tokens must be an integer >= 0"),
        ({"max_new_tokens": 2, "temperature": -0.5}, "temperature must be a finite number >= 0"),
        ({"max_new_tokens": 2, "temperature": float("nan")}, "temperature must be a finite number >= 0"),
        ({"max_new_tokens": 2, "top_k": 0}, "top_k must be an integer >= 1"),
        ({"max_new_tokens": 2, "stop_token": -1}, "stop_token must be an integer >= 0"),
        ({"max_new_tokens": 2, "output_name": "scores"}, "the network has no output 'scores'"),
        (
            {"max_new_tokens": 2, "pad_mask": torch.tensor([[False, False], [True, True]])},
            r"at least one token in every prompt, but pad_mask marks every position of rows \[1\] as padding",
        ),
        (
            {"max_new_tokens": 2, "pad_mask": torch.tensor([[False, False], [True, False]])},
            "pad_mask must be right-padded",
        ),
        ({"max_new_tokens": 2, "pad_mask": torch.zeros(2, 2)}, "needs pad_mask as a boolean tensor"),
    ],
)
def test_generate_validates_its_arguments(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        generate(_lm(), torch.randint(0, VOCAB, (2, 2)), **options)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError, match=r"needs input_ids as a .* \(torch.long\), got a torch.float32 tensor of shape \[2, 2\]"
    ):
        generate(_lm(), torch.zeros(2, 2), max_new_tokens=2)
    with pytest.raises(ValueError, match=r"at least one token in every prompt, got input_ids of shape \[2, 0\]"):
        generate(_lm(), torch.zeros(2, 0, dtype=torch.long), max_new_tokens=2)
    with pytest.raises(
        ValueError, match=r"logits shaped \(batch, seq_len, vocab\) under 'logits', got shape \[2, 40\]"
    ):
        _output({"logits": torch.zeros(2, VOCAB)}, "logits")
