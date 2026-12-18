"""Gated and bias-free experts: SwiGLU mixtures, their dispatches, transformations and files."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest
import torch

from neubau import load_network, load_node, save_network, save_node
from neubau.factories import ModelFactorySpec, MoeFactorySpec, build_moe_lm
from neubau.node_types import CausalEncoderLayer, FFNExpertNode, SoftmaxGatingNode, SparseTopKMoELayerNode
from neubau.node_types.layer_modules import GatedFeedForward
from neubau.node_types.moe import DISPATCH_NAMES
from neubau.persistence.backend import DEFAULT_BACKEND
from neubau.persistence.nodes import node_state_part_dir
from neubau.transformations import dense_to_moe, output_drift, prune_feed_forward, widen_feed_forward
from neubau.utils import make_causal_mask

D_MODEL, D_FF, NUM_EXPERTS = 16, 32, 4
# Outputs of exact transformations agree up to float32 rounding
EXACT = 1e-5
# The gating, biases and activation of the experts of each kind
KINDS: dict[str, tuple[bool, bool, str]] = {
    "swiglu": (True, False, "silu"),
    "gated_gelu_with_biases": (True, True, "gelu"),
    "gated_silu_with_biases": (True, True, "silu"),
    "dense_without_biases": (False, False, "relu"),
    "dense_silu": (False, True, "silu"),
}
Grads = dict[str, torch.Tensor | None]


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _expert(name: str, kind: str, dropout_p: float = 0.0) -> FFNExpertNode:
    gated, bias, activation = KINDS[kind]
    return FFNExpertNode(
        name=name,
        d_model=D_MODEL,
        d_ff=D_FF,
        dropout_p=dropout_p,
        activation=cast(Any, activation),
        gated_ffn=gated,
        ffn_bias=bias,
    )


def _layers(kinds: list[str], dropout_p: float = 0.0, **options: Any) -> dict[str, SparseTopKMoELayerNode]:
    """Return a layer for each dispatch, all over the same router and experts of the given kinds."""

    experts = [_expert(f"expert_{index}", kind, dropout_p) for index, kind in enumerate(kinds)]
    gate = SoftmaxGatingNode(name="gate", d_model=D_MODEL, num_experts=len(experts))
    return {
        dispatch: SparseTopKMoELayerNode(
            name=f"moe_{dispatch}",
            d_model=D_MODEL,
            num_experts=len(experts),
            gating_node=gate,
            expert_nodes=list(experts),
            dispatch=dispatch,
            **options,
        )
        for dispatch in DISPATCH_NAMES
    }


def _inputs(batch: int = 3, seq_len: int = 14) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(batch, seq_len, D_MODEL)
    pad_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    pad_mask[-1, seq_len // 2 :] = True
    return x, pad_mask


def _run(
    layer: SparseTopKMoELayerNode,
    x: torch.Tensor,
    pad_mask: torch.Tensor,
    upstream: torch.Tensor,
    context: Callable[[], Any] = contextlib.nullcontext,
    call: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> tuple[torch.Tensor, Grads]:
    """Return the output of ``layer``, or of ``call`` in its place, and the gradients of its input and parameters."""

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
    return output.detach().float(), grads


def _assert_same_gradients(actual: Grads, expected: Grads, **tolerance: float) -> None:
    """Assert equal gradients, where a missing gradient equals one of zeros."""

    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        other = actual[name]
        if value is None or other is None:
            given = value if other is None else other
            assert given is None or not given.any(), name
        else:
            torch.testing.assert_close(other, value, msg=name, **tolerance)


@contextlib.contextmanager
def _count_kernels() -> Iterator[dict[str, Any]]:
    grouped_mm = torch.nn.functional.grouped_mm
    with (
        mock.patch.object(torch, "bmm", side_effect=torch.bmm) as bmm,
        mock.patch.object(torch, "baddbmm", side_effect=torch.baddbmm) as baddbmm,
        mock.patch.object(torch.nn.functional, "grouped_mm", side_effect=grouped_mm) as counted,
    ):
        yield {"bmm": bmm, "baddbmm": baddbmm, "grouped_mm": counted}


def _bf16_autocast() -> Any:
    return torch.autocast("cpu", dtype=torch.bfloat16)


def test_experts_are_gated_or_bias_free_and_save_only_what_they_set(tmp_path: Path) -> None:
    plain = FFNExpertNode("plain", d_model=D_MODEL, d_ff=D_FF)
    assert set(plain.to_persisted_config()) == {"d_model", "d_ff", "dropout_p", "activation"}
    torch.manual_seed(0)
    expert = _expert("expert", "swiglu")
    module = expert.model
    assert isinstance(module, GatedFeedForward) and module.gate_up_proj.bias is None and module.down_proj.bias is None
    assert expert.to_persisted_config() == {
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "dropout_p": 0.0,
        "activation": "silu",
        "gated_ffn": True,
        "ffn_bias": False,
    }
    dense = _expert("dense", "dense_without_biases")
    assert isinstance(dense.model, torch.nn.Sequential)
    assert all(not isinstance(layer, torch.nn.Linear) or layer.bias is None for layer in dense.model)

    state_id = save_node(expert, parts_dir=tmp_path)
    manifest = DEFAULT_BACKEND.read_manifest(
        path=node_state_part_dir(tmp_path, expert.object_id, state_id) / "node.json"
    )
    # NEUBAU 0.2.0 would load the expert as a dense one with biases, so it must refuse it
    assert manifest["requires"] == ["activation:silu", "layer_option:ffn_bias", "layer_option:gated_ffn"]
    loaded = cast(FFNExpertNode, load_node(expert.object_id, parts_dir=tmp_path))
    assert isinstance(loaded.model, GatedFeedForward) and loaded.to_persisted_config() == expert.to_persisted_config()
    x = torch.randn(2, 5, D_MODEL)
    torch.testing.assert_close(loaded.model(x), module(x))

    for option in ("gated_ffn", "ffn_bias"):
        with pytest.raises(ValueError, match=f"{option} must be True or False"):
            FFNExpertNode("bad", d_model=D_MODEL, d_ff=D_FF, **{option: "yes"})


@pytest.mark.parametrize("capacity_factor", [0.0, 0.5])
@pytest.mark.parametrize("kind", list(KINDS))
def test_the_dispatches_agree_on_gated_and_bias_free_experts(kind: str, capacity_factor: float) -> None:
    torch.manual_seed(0)
    layers = _layers([kind] * NUM_EXPERTS, capacity_factor=capacity_factor)
    x, pad_mask = _inputs()
    upstream = torch.randn(3, 14, D_MODEL)

    expected, expected_grads = _run(layers["loop"], x, pad_mask, upstream)
    with _count_kernels() as kernels:
        fixed, fixed_grads = _run(layers["fixed"], x, pad_mask, upstream)
    # The fixed dispatch runs the class in batched matrix multiplications, adding biases only where the experts have them
    with_biases = KINDS[kind][1]
    assert (kernels["baddbmm"].call_count, kernels["bmm"].call_count) == ((2, 0) if with_biases else (0, 2))
    grouped, grouped_grads = _run(layers["grouped"], x, pad_mask, upstream)
    for output, grads in ((fixed, fixed_grads), (grouped, grouped_grads)):
        torch.testing.assert_close(output, expected)
        _assert_same_gradients(grads, expected_grads)


@pytest.mark.parametrize("kind", list(KINDS))
def test_gated_and_bias_free_experts_run_in_grouped_kernels_under_autocast(kind: str) -> None:
    torch.manual_seed(1)
    layers = _layers([kind] * NUM_EXPERTS, capacity_factor=1.25)
    x, pad_mask = _inputs()
    upstream = torch.randn(3, 14, D_MODEL)

    expected, expected_grads = _run(layers["loop"], x, pad_mask, upstream, _bf16_autocast)
    for dispatch in ("grouped", "fixed"):
        with _count_kernels() as kernels:
            output, grads = _run(layers[dispatch], x, pad_mask, upstream, _bf16_autocast)
        assert kernels["grouped_mm"].call_count == 2, dispatch
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
        _assert_same_gradients(grads, expected_grads, rtol=5e-2, atol=5e-2)


def test_the_dispatches_drop_the_product_of_gate_and_up_projection_in_training() -> None:
    # Dropout with p=1 zeroes the product in every expert, which leaves the output projection's
    # bias, the same in every dispatch
    torch.manual_seed(6)
    layers = _layers(["gated_silu_with_biases"] * NUM_EXPERTS, dropout_p=1.0, capacity_factor=0.0)
    x, pad_mask = _inputs()
    for layer in layers.values():
        for node in (layer, *layer.child_nodes()):
            assert node.model is not None
            node.model.train()
    expected = layers["loop"](x, pad_mask)[0]
    assert bool((expected[~pad_mask] != 0).any(dim=-1).all())
    for dispatch in ("grouped", "fixed"):
        layer = layers[dispatch]
        torch.testing.assert_close(layer(x, pad_mask)[0], expected)
        with _bf16_autocast():
            torch.testing.assert_close(layer(x, pad_mask)[0].float(), expected, rtol=2e-2, atol=2e-2)


def test_experts_that_differ_in_gating_or_biases_form_classes_of_their_own() -> None:
    torch.manual_seed(2)
    # Each class differs from another only in its gating or only in its biases
    kinds = ["swiglu", "dense_silu", "swiglu", "dense_silu", "gated_silu_with_biases", "gated_silu_with_biases"]
    layers = _layers(kinds, top_k=2)
    x, pad_mask = _inputs()
    upstream = torch.randn(3, 14, D_MODEL)

    expected, expected_grads = _run(layers["loop"], x, pad_mask, upstream)
    with _count_kernels() as kernels:
        fixed, fixed_grads = _run(layers["fixed"], x, pad_mask, upstream)
    # The SwiGLU class has no biases; the two others have
    assert (kernels["bmm"].call_count, kernels["baddbmm"].call_count) == (2, 4)
    torch.testing.assert_close(fixed, expected)
    _assert_same_gradients(fixed_grads, expected_grads)
    with _count_kernels() as kernels:
        grouped, _ = _run(layers["grouped"], x, pad_mask, upstream, _bf16_autocast)
    assert kernels["grouped_mm"].call_count == 6
    torch.testing.assert_close(
        grouped, _run(layers["loop"], x, pad_mask, upstream, _bf16_autocast)[0], rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("context", [contextlib.nullcontext, _bf16_autocast], ids=["float32", "bf16-autocast"])
def test_the_fixed_dispatch_of_swiglu_experts_compiles_to_one_graph(context: Callable[[], Any]) -> None:
    torch.manual_seed(7)
    layers = _layers(["swiglu"] * NUM_EXPERTS, capacity_factor=1.0)
    x, pad_mask = _inputs(2, 8)
    upstream = torch.randn(2, 8, D_MODEL)
    # fullgraph=True raises on any graph break
    compiled = torch.compile(layers["fixed"], backend="aot_eager", fullgraph=True)

    expected, expected_grads = _run(layers["loop"], x, pad_mask, upstream, context)
    output, grads = _run(layers["fixed"], x, pad_mask, upstream, context, compiled)
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
    _assert_same_gradients(grads, expected_grads, rtol=5e-2, atol=5e-2)
    # Batches of the same shape reuse the graph, whatever their routing and padding
    with torch.compiler.set_stance("fail_on_recompile"), context():
        compiled(torch.randn_like(x).requires_grad_(True), torch.zeros_like(pad_mask))


@pytest.mark.parametrize("ffn_bias", [False, True])
def test_dense_to_moe_turns_gated_layers_into_gated_experts_exactly(ffn_bias: bool) -> None:
    torch.manual_seed(3)
    layer = CausalEncoderLayer(
        "layer",
        d_model=D_MODEL,
        num_heads=2,
        d_ff=D_FF,
        norm_first=True,
        norm="rms",
        activation="silu",
        gated_ffn=True,
        ffn_bias=ffn_bias,
    )

    result = dense_to_moe(layer, num_experts=3)

    converted = cast(CausalEncoderLayer, result.node)
    mixture = cast(SparseTopKMoELayerNode, converted.ffn_node)
    assert result.exact and isinstance(mixture, SparseTopKMoELayerNode)
    dense = cast(GatedFeedForward, layer.ffn)
    for expert in mixture.expert_nodes:
        module = expert.model
        assert isinstance(module, GatedFeedForward)
        assert torch.equal(module.gate_up_proj.weight, dense.gate_up_proj.weight)
        assert torch.equal(module.down_proj.weight, dense.down_proj.weight)
        assert (module.gate_up_proj.bias is None, module.down_proj.bias is None) == (not ffn_bias, not ffn_bias)
    x = torch.randn(2, 6, D_MODEL)
    assert output_drift(layer, converted, x, None, make_causal_mask(6)) < EXACT


def test_widening_and_pruning_gated_experts_keeps_their_function_and_their_grouped_kernels() -> None:
    torch.manual_seed(4)
    mixture = _layers(["swiglu"] * NUM_EXPERTS, capacity_factor=0.0)["grouped"]
    x, _ = _inputs()

    widened = widen_feed_forward(mixture, d_ff=48).node
    experts = widened.expert_nodes
    assert all(cast(GatedFeedForward, expert.model).d_ff == expert.d_ff == 48 for expert in experts)
    assert output_drift(mixture, widened, x) < EXACT
    with torch.no_grad():
        for expert in experts:
            cast(GatedFeedForward, expert.model).down_proj.weight[:, D_FF:].normal_()
    pruned = prune_feed_forward(widened, units=list(range(D_FF, 48)))
    assert not pruned.exact and all(expert.d_ff == D_FF for expert in pruned.node.expert_nodes)
    assert output_drift(mixture, pruned.node, x) < EXACT

    with _count_kernels() as kernels, _bf16_autocast(), torch.no_grad():
        output = widened(x)[0]
    assert kernels["grouped_mm"].call_count == 2
    with torch.no_grad():
        torch.testing.assert_close(output.float(), widened(x)[0], rtol=5e-2, atol=5e-2)


def test_the_moe_family_builds_swiglu_experts_that_save_and_load(tmp_path: Path) -> None:
    base = ModelFactorySpec(
        vocab_size=40,
        d_model=D_MODEL,
        num_heads=4,
        d_ff=D_FF,
        num_encoder_layers=2,
        max_seq_len=12,
        norm_first=True,
        attention_dropout_p=0.0,
        ffn_dropout_p=0.0,
        activation="silu",
        positional_encoding="rotary",
        embedding_scale=False,
        norm="rms",
        gated_ffn=True,
        ffn_bias=False,
    )
    torch.manual_seed(5)
    lm = build_moe_lm(MoeFactorySpec(base=base, num_experts=NUM_EXPERTS, capacity_factor=0.0)).eval()

    layers = [node for node in lm.nodes.values() if isinstance(node, CausalEncoderLayer)]
    assert layers
    for layer in layers:
        # The experts take the gating and the biases; the layers, which do not use their own feed-forward layers, do not
        assert not layer.gated_ffn and layer.ffn_bias
        mixture = cast(SparseTopKMoELayerNode, layer.ffn_node)
        assert all(
            isinstance(expert.model, GatedFeedForward) and expert.model.down_proj.bias is None
            for expert in mixture.expert_nodes
        )
    inputs = {
        "input_ids": torch.randint(0, 40, (2, 12)),
        "pad_mask": torch.zeros(2, 12, dtype=torch.bool),
        "causal_mask": make_causal_mask(12),
    }
    save_network(lm, parts_dir=tmp_path)
    loaded = load_network(lm.object_id, parts_dir=tmp_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs)["logits"], lm(**inputs)["logits"])
