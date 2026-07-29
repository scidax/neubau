from __future__ import annotations

import pytest
import torch

from baukasten_core import MaskedTokenMeanPoolNode
from baukasten_core.node_types import MaskedTokenMeanPoolNode as NodeTypesMaskedPool
from baukasten_core.persistence import load_node, save_node


def test_masked_token_mean_pool_exports_and_schema() -> None:
    node = MaskedTokenMeanPoolNode(name="pool")

    assert MaskedTokenMeanPoolNode is NodeTypesMaskedPool
    assert node.type == "masked_token_mean_pool"
    assert node.to_persisted_config() == {}
    assert node.configure_from_schemas([[3, 4], [3]]) == [[4]]
    assert node.input_schemas == [[3, 4], [3]]
    assert node.output_schema == [4]
    assert node.output_schemas == [[4]]


@pytest.mark.parametrize(
    ("schemas", "message"),
    [
        ([[3, 4]], "expected 2 input schemas"),
        ([[3, 4, 5], [3]], "expected tokens schema"),
        ([[3, 4], [4]], "expected pad_mask schema"),
    ],
)
def test_masked_token_mean_pool_rejects_invalid_schemas(
    schemas: list[list[int]],
    message: str,
) -> None:
    node = MaskedTokenMeanPoolNode(name="pool")

    with pytest.raises(ValueError, match=message):
        node.configure_from_schemas(schemas)


def test_masked_token_mean_pool_excludes_padding_and_non_finite_values() -> None:
    node = MaskedTokenMeanPoolNode(name="pool")
    tokens = torch.tensor(
        [
            [[1.0, 3.0], [float("nan"), float("inf")], [5.0, 7.0]],
            [[float("nan"), float("-inf")], [float("inf"), float("nan")], [2.0, 4.0]],
        ]
    )
    pad_mask = torch.tensor(
        [
            [False, True, False],
            [True, True, True],
        ]
    )

    pooled = node(tokens, pad_mask)[0]

    assert torch.equal(pooled[0], torch.tensor([3.0, 5.0]))
    assert torch.equal(pooled[1], torch.zeros(2))
    assert torch.isfinite(pooled).all()


@pytest.mark.parametrize(
    ("tokens", "pad_mask", "message"),
    [
        (torch.zeros(2, 3), torch.zeros(2, 3, dtype=torch.bool), "tokens must have shape"),
        (torch.zeros(2, 3, 4), torch.zeros(2, 3), "pad_mask must be dtype=bool"),
        (
            torch.zeros(2, 3, 4),
            torch.zeros(2, 4, dtype=torch.bool),
            "pad_mask must have shape",
        ),
    ],
)
def test_masked_token_mean_pool_validates_runtime_shapes_and_dtype(
    tokens: torch.Tensor,
    pad_mask: torch.Tensor,
    message: str,
) -> None:
    node = MaskedTokenMeanPoolNode(name="pool")

    with pytest.raises(ValueError, match=message):
        node(tokens, pad_mask)


def test_masked_token_mean_pool_validates_device() -> None:
    node = MaskedTokenMeanPoolNode(name="pool")
    tokens = torch.zeros(2, 3, 4)
    pad_mask = torch.zeros(2, 3, dtype=torch.bool, device="meta")

    with pytest.raises(ValueError, match="pad_mask is on meta, expected cpu"):
        node(tokens, pad_mask)


def test_masked_token_mean_pool_persistence_round_trip(tmp_path) -> None:
    node = MaskedTokenMeanPoolNode(name="pool")
    node.configure_from_schemas([[3, 4], [3]])

    save_node(node, parts_dir=tmp_path)
    loaded = load_node(node.object_id, parts_dir=tmp_path)

    assert isinstance(loaded, MaskedTokenMeanPoolNode)
    assert loaded.name == "pool"
    assert loaded.type == "masked_token_mean_pool"
    assert loaded.input_schemas == [[3, 4], [3]]
    assert loaded.output_schemas == [[4]]
