"""Run settings in threads and in compiled wrappers: each forward pass runs with its own network's."""

from __future__ import annotations

from typing import Any, ClassVar
import functools
import threading

import pytest
import torch
import torch._dynamo.testing

from neubau import Network
from neubau.node_types import CausalEncoderLayer, InputNode, Node, OutputNode
from neubau.node_types.base_node import run_setting
from neubau.run_settings import validate_run_setting

from helpers import causal_mask, pad_mask

D_MODEL = 8
SEQ_LEN = 5


class _PaddingSideProbe(Node):
    """Record the ``padding_side`` it runs with, around an optional barrier, and compute with it."""

    RUN_SETTINGS: ClassVar[dict[str, Any]] = {"padding_side": "any"}
    padding_side = run_setting(
        "padding_side", functools.partial(validate_run_setting, "padding_side"), "Where sequences may be padded."
    )

    def __init__(self, name: str = "probe", **options: Any) -> None:
        super().__init__(name=name, **options)
        self.barrier: threading.Barrier | None = None
        self.seen: dict[str, list[str]] = {}

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        if not torch.compiler.is_compiling():
            seen = self.seen.setdefault(threading.current_thread().name, [])
            seen.append(self.padding_side)
            if self.barrier is not None:
                # Both threads are inside their forward passes before either reads again
                self.barrier.wait()
                seen.append(self.padding_side)
        return (x * 2,) if self.padding_side == "right" else (x + 1,)


def _network(name: str, probe: Node, layer: Node | None = None, **run_settings: Any) -> Network:
    """Run ``x`` through ``probe`` and, if given, a causal layer that ``pad_mask`` masks."""

    nodes: dict[str, Node] = {"x": InputNode(name="x", schema=[SEQ_LEN, D_MODEL]), "probe": probe}
    if layer is not None:
        nodes["pad_mask"] = InputNode(name="pad_mask", schema=[SEQ_LEN])
        nodes["causal_mask"] = InputNode(name="causal_mask", schema=[SEQ_LEN, SEQ_LEN])
        nodes["layer"] = layer
    nodes["out"] = OutputNode(name="out")
    network = Network(name=name, nodes=nodes, run_settings=run_settings)
    network.link("x", "probe")
    last = "probe"
    if layer is not None:
        network.link("probe", "layer", input_index=0)
        network.link("pad_mask", "layer", input_index=1)
        network.link("causal_mask", "layer", input_index=2)
        last = "layer"
    network.link(last, "out")
    return network


def _left_padded_batch() -> torch.Tensor:
    mask = pad_mask(2, SEQ_LEN)
    mask[0, 0] = True
    return mask


def _run_in_threads(calls: dict[str, Any]) -> dict[str, Any]:
    """Run each call in a thread of its name, and return its result or the exception it raised."""

    results: dict[str, Any] = {}

    def run(name: str) -> None:
        try:
            results[name] = calls[name]()
        except Exception as error:
            # Handed to the test, which reports it
            results[name] = error

    threads = [threading.Thread(target=run, args=(name,), name=name) for name in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads)
    return results


def test_networks_sharing_nodes_run_with_their_own_settings_in_two_threads_at_once() -> None:
    probe = _PaddingSideProbe()
    layer = CausalEncoderLayer(name="layer", d_model=D_MODEL, num_heads=2, d_ff=16)
    right = _network("right", probe, layer, padding_side="right", right_padding_check="always")
    anywhere = _network("anywhere", probe, layer, padding_side="any")
    probe.barrier = threading.Barrier(2, timeout=30)
    x = torch.randn(2, SEQ_LEN, D_MODEL)

    results = _run_in_threads(
        {
            "right": lambda: right(x=x, pad_mask=pad_mask(2, SEQ_LEN), causal_mask=causal_mask(SEQ_LEN))["out"],
            # Left padding, which the layer would refuse with the other network's settings
            "anywhere": lambda: anywhere(x=x, pad_mask=_left_padded_batch(), causal_mask=causal_mask(SEQ_LEN))["out"],
        }
    )

    for name, result in results.items():
        assert isinstance(result, torch.Tensor), f"{name}: {result!r}"
    assert probe.seen == {"right": ["right", "right"], "anywhere": ["any", "any"]}


def test_a_node_runs_in_each_thread_with_the_settings_of_the_network_that_runs_it_there() -> None:
    probe = _PaddingSideProbe()
    right = _network("right", probe, padding_side="right")
    anywhere = _network("anywhere", probe, padding_side="any")
    probe.barrier = threading.Barrier(2, timeout=30)
    x = torch.randn(2, SEQ_LEN, D_MODEL)

    results = _run_in_threads({"right": lambda: right(x=x)["out"], "anywhere": lambda: anywhere(x=x)["out"]})

    torch.testing.assert_close(results["right"], x * 2)
    torch.testing.assert_close(results["anywhere"], x + 1)
    assert probe.seen == {"right": ["right", "right"], "anywhere": ["any", "any"]}


def test_a_node_the_running_network_does_not_hold_runs_with_the_values_it_holds() -> None:
    held = _PaddingSideProbe(name="held")
    held.padding_side = "right"

    class _CallsHeld(Node):
        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            return held(x)

    network = _network("anywhere", _CallsHeld(name="calls"), padding_side="any")
    x = torch.randn(2, SEQ_LEN, D_MODEL)

    torch.testing.assert_close(network(x=x)["out"], x * 2)
    assert held.seen == {threading.current_thread().name: ["right"]}


@pytest.mark.parametrize("nodes", [None, "probe"])
def test_a_forward_pass_keeps_its_settings_when_another_thread_changes_them_meanwhile(nodes: str | None) -> None:
    probe = _PaddingSideProbe()
    network = _network("network", probe, padding_side="any")
    changes: dict[str, Any] = {}

    def change() -> None:
        changes.update(_run_in_threads({"changer": lambda: network.set_run_settings(nodes, padding_side="right")}))

    # The probe's thread runs the change, in another thread, between its two reads of the setting
    probe.barrier = threading.Barrier(1, action=change)
    x = torch.randn(2, SEQ_LEN, D_MODEL)

    torch.testing.assert_close(network(x=x)["out"], x + 1)
    assert changes == {"changer": None}
    assert probe.seen == {threading.current_thread().name: ["any", "any"]}
    # The next forward pass runs with the new value
    probe.barrier = None
    torch.testing.assert_close(network(x=x)["out"], x * 2)


@pytest.mark.parametrize("mode", ["wrapped", "in_place"])
def test_a_compiled_network_runs_with_its_own_settings_and_compiles_again_when_they_change(mode: str) -> None:
    probe = _PaddingSideProbe()
    compiled_network = _network("compiled", probe, padding_side="right")
    other = _network("other", probe, padding_side="any")
    counter = torch._dynamo.testing.CompileCounter()
    if mode == "wrapped":
        compiled: Any = torch.compile(compiled_network, backend=counter, fullgraph=True)
    else:
        compiled_network.compile(backend=counter, fullgraph=True)
        compiled = compiled_network
    x = torch.randn(2, SEQ_LEN, D_MODEL)
    torch._dynamo.reset()

    torch.testing.assert_close(compiled(x=x)["out"], x * 2)
    # Another network that shares the node runs it with its own settings, in eager mode
    torch.testing.assert_close(other(x=x)["out"], x + 1)
    torch.testing.assert_close(compiled(x=x)["out"], x * 2)
    assert counter.frame_count == 1

    compiled_network.set_run_settings(padding_side="any")
    torch.testing.assert_close(compiled(x=x)["out"], x + 1)
    assert counter.frame_count == 2
    compiled_network.set_run_settings(padding_side="right")
    torch.testing.assert_close(compiled(x=x)["out"], x * 2)
    assert counter.frame_count == 2

    def in_other_thread() -> torch.Tensor:
        with torch.compiler.set_stance("fail_on_recompile"):
            return compiled(x=x)["out"]

    result = _run_in_threads({"other thread": in_other_thread})["other thread"]
    assert isinstance(result, torch.Tensor), result
    torch.testing.assert_close(result, x * 2)
    assert counter.frame_count == 2


def test_a_wrapped_network_leaves_the_values_its_nodes_hold() -> None:
    probe = _PaddingSideProbe()
    compiled_network = _network("compiled", probe, padding_side="right")
    _network("other", probe, padding_side="any")
    compiled = torch.compile(compiled_network, backend="eager", fullgraph=True)
    torch._dynamo.reset()

    compiled(x=torch.randn(2, SEQ_LEN, D_MODEL))

    # The network that set its values last gave them, as before the call
    assert probe.padding_side == "any"
