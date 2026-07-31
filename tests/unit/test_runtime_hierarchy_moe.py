from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.node_types import (
    CompositeNode,
    FullyConnectedNode,
    InputNode,
    OutputNode,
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
