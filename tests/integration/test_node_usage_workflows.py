from __future__ import annotations

import pytest
import torch

from neubau import Network
from neubau.builders import build_causal_encoder_nodes, build_vision_input_nodes
from neubau.node_types import (
    Conv2dNode,
    FlattenNode,
    FullyConnectedNode,
    InputNode,
    LogSoftmaxNode,
    MaskedTokenMeanPoolNode,
    MaxPool2dNode,
    Node,
    OutputNode,
    ReLUNode,
)


def test_masked_token_mean_pool_excludes_padded_tokens() -> None:
    pool = MaskedTokenMeanPoolNode(name="pool")
    tokens = torch.tensor([[[1.0, 3.0], [100.0, 100.0]]])
    pad_mask = torch.tensor([[False, True]])

    assert torch.equal(pool(tokens, pad_mask)[0], tokens[:, 0])


def test_cnn_node_stack_image_classification_forward() -> None:
    nodes = {
        "image": InputNode(name="image", schema=[1, 8, 8]),
        "conv": Conv2dNode(name="conv", in_channels=1, out_channels=2, kernel_size=3),
        "relu": ReLUNode(name="relu"),
        "pool": MaxPool2dNode(name="pool", kernel_size=2),
        "flat": FlattenNode(name="flat"),
        "head": FullyConnectedNode(name="head", in_features=18, out_features=4),
        "output": OutputNode(name="output"),
    }
    network = Network(name="cnn", nodes=nodes)
    for source, target in [
        ("image", "conv"),
        ("conv", "relu"),
        ("relu", "pool"),
        ("pool", "flat"),
        ("flat", "head"),
        ("head", "output"),
    ]:
        network.link(source, target)
    assert network(image=torch.randn(2, 1, 8, 8))["output"].shape == (2, 4)


@pytest.mark.parametrize(
    ("schema", "input_shape", "expected_shape"),
    [
        ([6], (6,), (6,)),
        ([6], (3, 6), (3, 6)),
        ([2, 3, 4], (2, 3, 4), (24,)),
        ([2, 3, 4], (5, 2, 3, 4), (5, 24)),
    ],
)
def test_flatten_runtime_matches_batched_and_unbatched_schema(
    schema: list[int],
    input_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    node = FlattenNode(name="flat")
    assert node.configure_from_schema(schema) == [int(torch.tensor(schema).prod())]

    assert node(torch.randn(input_shape))[0].shape == expected_shape


@pytest.mark.parametrize(
    ("height", "width", "kernel", "stride", "padding", "dilation"),
    [
        (5, 5, 2, 2, 1, 1),
        (7, 9, 3, 2, 1, 1),
        (9, 11, 3, 3, 1, 2),
    ],
)
def test_maxpool_ceil_schema_matches_pytorch_runtime(
    height: int,
    width: int,
    kernel: int,
    stride: int,
    padding: int,
    dilation: int,
) -> None:
    node = MaxPool2dNode(
        name="pool",
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        ceil_mode=True,
    )
    inferred = node.configure_from_schema([2, height, width])
    output = node(torch.randn(3, 2, height, width))[0]

    assert inferred == list(output.shape[1:])


def test_log_softmax_head_outputs_log_probabilities() -> None:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "head": FullyConnectedNode(name="head", in_features=4, out_features=3),
        "log_probs": LogSoftmaxNode(name="log_probs", dim=1),
        "output": OutputNode(name="output"),
    }
    network = Network(name="log_softmax", nodes=nodes)
    network.link("x", "head")
    network.link("head", "log_probs")
    network.link("log_probs", "output")
    output = network(x=torch.randn(5, 4))["output"]
    assert torch.allclose(output.exp().sum(dim=1), torch.ones(5))


def test_patch_embedding_vision_network_forward() -> None:
    nodes = {
        "image": InputNode(name="image", schema=[3, 8, 8]),
        **build_vision_input_nodes(
            in_channels=3,
            image_size=(8, 8),
            patch_size=4,
            d_model=8,
        ),
        "output": OutputNode(name="output"),
    }
    network = Network(name="patches", nodes=nodes)
    network.link("image", "vision_patch_embed")
    network.link("vision_patch_embed", "vision_pos_enc")
    network.link("vision_pos_enc", "output")
    assert network(image=torch.randn(2, 3, 8, 8))["output"].shape == (2, 4, 8)


def test_transformer_encoder_network_forward_with_masks() -> None:
    body = build_causal_encoder_nodes(d_model=8, num_heads=2, d_ff=16, num_encoder_layers=1, prefix="")
    nodes = {
        "x": InputNode(name="x", schema=[5, 8]),
        "pad_mask": InputNode(name="pad_mask", schema=[5]),
        "causal_mask": InputNode(name="causal_mask", schema=[5, 5]),
        **body,
        "output": OutputNode(name="output"),
    }
    network = Network(name="encoder", nodes=nodes)
    network.link("x", "encoder_0", input_index=0)
    network.link("pad_mask", "encoder_0", input_index=1)
    network.link("causal_mask", "encoder_0", input_index=2)
    network.link("encoder_0", "encoder_ln")
    network.link("encoder_ln", "output")
    out = network(
        x=torch.randn(2, 5, 8),
        pad_mask=torch.zeros(2, 5, dtype=torch.bool),
        causal_mask=torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1),
    )["output"]
    assert out.shape == (2, 5, 8)


def test_callable_node_forward_and_persistence(tmp_path) -> None:
    from neubau.callables import register_callable
    from neubau.persistence import load_network, save_network

    def double(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (x * 2,)

    register_callable("tests.double.v1", double)
    nodes = {
        "x": InputNode(name="x", schema=[2]),
        "double": Node(name="double", func=double),
        "output": OutputNode(name="output"),
    }
    network = Network(name="callable", nodes=nodes)
    network.link("x", "double")
    network.link("double", "output")
    save_network(network, parts_dir=tmp_path)
    loaded = load_network(network.object_id, parts_dir=tmp_path)
    assert torch.equal(loaded(x=torch.ones(1, 2))["output"], torch.full((1, 2), 2.0))
