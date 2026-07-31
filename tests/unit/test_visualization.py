from __future__ import annotations

import pytest

from baukasten_core import Network
from baukasten_core.factories import MoeFactorySpec, build_moe_image_classifier
from baukasten_core.node_types import FullyConnectedNode, InputNode, OutputNode
from baukasten_core.visualization import render_network_summary, summarize_network


def test_render_network_summary_formats_readable_sections() -> None:
    network = Network(
        name="summary_test",
        nodes={
            "features": InputNode(name="features", schema=[3]),
            "projection": FullyConnectedNode(
                name="projection",
                in_features=3,
                out_features=2,
            ),
            "output": OutputNode(name="output"),
        },
    )
    network.link("features", "projection")
    network.link("projection", "output")

    summary = summarize_network(network)
    rendered = render_network_summary(summary)

    assert summary["total_parameters"] == 8
    assert summary["trainable_parameters"] == 8
    assert summary["nodes"][1]["has_module"] is True
    assert summary["nodes"][1]["module_architecture"] is not None
    assert "Network Architecture: summary_test" in rendered
    assert "Parameters: 8 total, 8 trainable" in rendered
    assert "Inputs:" in rendered
    assert "Outputs:" in rendered
    assert "Nodes:" in rendered
    assert "Execution order:" in rendered
    assert "projection" in rendered


def test_summarize_network_counts_nested_moe_parameters() -> None:
    network = build_moe_image_classifier(MoeFactorySpec())
    summary = summarize_network(network)
    expected_total = sum(int(parameter.numel()) for parameter in network.parameters())
    encoder = next(
        node for node in network.nodes.values() if getattr(node, "ffn_node", None) is not None
    )
    encoder_summary = next(
        node_summary
        for node_summary in summary["nodes"]
        if node_summary["name"] == encoder.name
    )
    assert encoder.model is not None
    encoder_model_parameters = sum(
        int(parameter.numel()) for parameter in encoder.model.parameters()
    )

    assert summary["total_parameters"] == expected_total
    assert encoder_summary["parameters"] > encoder_model_parameters


def test_summarize_network_rejects_null_network() -> None:
    with pytest.raises(ValueError, match="non-null Network"):
        summarize_network(None)
