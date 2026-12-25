from __future__ import annotations

from collections.abc import Callable, Iterator
import copy
from pathlib import Path
import pickle
import threading
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from neubau import (
    LoRANode,
    LoRAWeight,
    Network,
    adapter_parameter_count,
    adapters_disabled,
    add_lora_adapters,
    attach_lora_adapters,
    deepen_network,
    generate,
    lora_nodes,
    lora_slots,
    merge_lora_adapters,
    quantize,
    remove_lora_adapters,
    replace_node,
    shard_network,
    widen_feed_forward,
    widen_network,
)
from neubau.factories import (
    ModelFactorySpec,
    MoeFactorySpec,
    build_default_lm,
    build_gpt2_lm,
    build_llama_lm,
    build_moe_lm,
    build_phi3_lm,
    gpt2_state_dict,
    llama_state_dict,
    phi3_state_dict,
)
from neubau.node_types import EncoderLayer, SparseTopKEncoderPopulationLayerNode
from neubau.utils import make_causal_mask

VOCAB = 37
SEQ_LEN = 7
D_MODEL = 16
D_FF = 24
LAYERS = 2
RANK = 2
ALPHA = 4.0
# Four query heads of four features over two key and value heads: the key and value
# projections have half the rows of the query projection
LLAMA = {
    "vocab_size": VOCAB,
    "hidden_size": D_MODEL,
    "intermediate_size": D_FF,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 16,
}
SPEC = ModelFactorySpec(
    vocab_size=VOCAB,
    d_model=D_MODEL,
    num_heads=2,
    d_ff=D_FF,
    num_encoder_layers=LAYERS,
    max_seq_len=SEQ_LEN,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
GPT2 = {
    "n_layer": LAYERS,
    "n_head": 2,
    "n_embd": D_MODEL,
    "n_inner": D_FF,
    "n_positions": 16,
    "vocab_size": VOCAB,
    "embd_pdrop": 0.0,
    "attn_pdrop": 0.0,
    "resid_pdrop": 0.0,
}
BUILDERS: dict[str, Callable[[], Network]] = {
    "default": lambda: build_default_lm(SPEC),
    "llama": lambda: build_llama_lm(**LLAMA),
    "phi3": lambda: build_phi3_lm(
        vocab_size=VOCAB,
        hidden_size=D_MODEL,
        intermediate_size=D_FF,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        original_max_position_embeddings=16,
    ),
    "gpt2": lambda: build_gpt2_lm(**GPT2),
    "moe": lambda: build_moe_lm(MoeFactorySpec(base=SPEC, capacity_factor=0.0)),
}
DENSE_SLOTS = {
    "attention_query": (D_MODEL, D_MODEL),
    "attention_key": (D_MODEL, D_MODEL),
    "attention_value": (D_MODEL, D_MODEL),
    "attention_out": (D_MODEL, D_MODEL),
    "ffn_in": (D_FF, D_MODEL),
    "ffn_out": (D_MODEL, D_FF),
}
GROUPED_SLOTS = {
    "attention_query": (D_MODEL, D_MODEL),
    "attention_key": (D_MODEL // 2, D_MODEL),
    "attention_value": (D_MODEL // 2, D_MODEL),
    "attention_out": (D_MODEL, D_MODEL),
    "ffn_gate": (D_FF, D_MODEL),
    "ffn_up": (D_FF, D_MODEL),
    "ffn_down": (D_MODEL, D_FF),
}


@pytest.fixture(autouse=True)
def _fresh_compiler_caches() -> Iterator[None]:
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _build(kind: str, seed: int = 0) -> Network:
    torch.manual_seed(seed)
    return BUILDERS[kind]().eval()


def _input_ids(seed: int = 1, batch: int = 2) -> Tensor:
    return torch.randint(0, VOCAB, (batch, SEQ_LEN), generator=torch.Generator().manual_seed(seed))


def _logits(network: Network | Callable[..., dict[str, Tensor]], input_ids: Tensor | None = None) -> Tensor:
    input_ids = _input_ids() if input_ids is None else input_ids
    return network(
        input_ids=input_ids,
        pad_mask=torch.zeros_like(input_ids, dtype=torch.bool),
        causal_mask=make_causal_mask(input_ids.shape[1]),
    )["logits"]


def _layers(network: Network) -> list[EncoderLayer]:
    return [node for _, node in sorted(network.nodes.items()) if isinstance(node, EncoderLayer)]


def _trained(nodes: list[LoRANode], seed: int = 2, std: float = 0.1) -> None:
    """Give every adapter a ``lora_b`` that is not zero, as training does."""

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for node in nodes:
            for weight in node.weights().values():
                weight.lora_b.copy_(torch.randn(weight.lora_b.shape, generator=generator) * std)


def _adapted(kind: str, **options: object) -> tuple[Network, list[LoRANode]]:
    """Return a network of ``kind`` with adapters whose updates are not zero."""

    network = _build(kind)
    nodes = add_lora_adapters(
        network,
        rank=RANK,
        alpha=ALPHA,
        generator=torch.Generator().manual_seed(3),
        **options,  # type: ignore[arg-type]
    )
    _trained(nodes)
    return network, nodes


# ---------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "slots"),
    [("default", DENSE_SLOTS), ("gpt2", DENSE_SLOTS), ("llama", GROUPED_SLOTS), ("phi3", GROUPED_SLOTS)],
)
def test_slots_follow_the_layout_of_the_layer(kind: str, slots: dict[str, tuple[int, int]]) -> None:
    for layer in _layers(_build(kind)):
        assert lora_slots(layer) == slots
        assert list(lora_slots(layer)) == list(slots)


def test_a_layer_with_a_mixture_has_the_slots_of_its_attention() -> None:
    network = _build("moe")
    for layer in _layers(network):
        assert list(lora_slots(layer)) == ["attention_query", "attention_key", "attention_value", "attention_out"]
    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    assert all(list(node.shapes) == list(lora_slots(_layers(network)[0])) for node in nodes)
    with pytest.raises(ValueError, match="has no 'ffn' slots.*its feed-forward part is the child node"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots="ffn", adapter="ffn")
    with pytest.raises(ValueError, match="has no slot 'ffn_in'.*whose weights the layer does not hold"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots=["ffn_in"], adapter="ffn")


def test_slots_are_chosen_by_name_or_group() -> None:
    network = _build("llama")
    attention = add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots="attention", adapter="attention")
    assert all(list(node.shapes) == list(GROUPED_SLOTS)[:4] for node in attention)
    mixed = add_lora_adapters(
        network, rank=RANK, alpha=ALPHA, slots=["ffn", "attention_value", "attention_query"], adapter="mixed"
    )
    assert all(
        list(node.shapes) == ["attention_query", "attention_value", "ffn_gate", "ffn_up", "ffn_down"] for node in mixed
    )
    one_layer = add_lora_adapters(network, rank=RANK, alpha=ALPHA, layers="text_encoder_1", adapter="last")
    assert [node.target for node in one_layer] == ["text_encoder_1"]
    assert [node.name for node in one_layer] == ["text_encoder_1_last"]


def test_each_projection_of_a_fused_weight_gets_an_update_of_its_own() -> None:
    network, _ = _adapted("llama", slots=["attention_query", "attention_value", "ffn_up"])
    for layer in _layers(network):
        attention, gate_up = layer.self_attn, layer.ffn.gate_up_proj
        update = attention.in_proj_weight - attention._parameters["in_proj_weight"]
        query, key, value = update.split([D_MODEL, D_MODEL // 2, D_MODEL // 2])
        assert torch.linalg.matrix_rank(query) == RANK
        assert torch.equal(key, torch.zeros_like(key))
        assert torch.linalg.matrix_rank(value) == RANK
        gate, up = (gate_up.weight - gate_up._parameters["weight"]).split(D_FF)
        assert torch.equal(gate, torch.zeros_like(gate))
        assert torch.linalg.matrix_rank(up) == RANK


# ---------------------------------------------------------------------------
# Adding adapters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_new_adapters_leave_outputs_weight_names_and_saved_states_unchanged(kind: str) -> None:
    network = _build(kind)
    before = _logits(network)
    names = list(network.state_dict())
    layer_names = [[name for name, _ in layer.model.named_parameters()] for layer in _layers(network)]
    state_ids = {key: node.state_id for key, node in network.nodes.items()}

    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)

    assert torch.equal(_logits(network), before)
    assert [name for name in network.state_dict() if "_lora" not in name] == names
    assert [[name for name, _ in layer.model.named_parameters()] for layer in _layers(network)] == layer_names
    assert {key: network.nodes[key].state_id for key in state_ids} == state_ids
    assert [node.name for node in nodes] == [f"{layer.name}_lora" for layer in _layers(network)]
    assert lora_nodes(network) == nodes
    assert all(network.nodes[node.name] is node and node.enabled for node in nodes)
    assert all(node.attached_to(network.nodes[node.target]) for node in nodes)
    # Each slot has rank * (in_features + out_features) parameters
    slots = lora_slots(_layers(network)[0])
    per_layer = sum(RANK * (out_features + in_features) for out_features, in_features in slots.values())
    assert adapter_parameter_count(network) == len(_layers(network)) * per_layer
    assert adapter_parameter_count(network) == sum(
        parameter.numel() for name, parameter in network.named_parameters() if "lora_" in name
    )
    assert all(parameter.requires_grad for node in nodes for parameter in node.model.parameters())

    # A frozen network too. Its MultiheadAttention takes PyTorch's fast path in evaluation mode
    # while no tensor requires gradients, which the new factors do, so compare without gradients.
    frozen = _build(kind).requires_grad_(False)
    with torch.no_grad():
        frozen_before = _logits(frozen)
    add_lora_adapters(frozen, rank=RANK, alpha=ALPHA)
    with torch.no_grad():
        assert torch.equal(_logits(frozen), frozen_before)


def test_the_first_factors_come_from_the_generator() -> None:
    first = add_lora_adapters(_build("llama"), rank=RANK, alpha=ALPHA, generator=torch.Generator().manual_seed(5))
    again = add_lora_adapters(_build("llama"), rank=RANK, alpha=ALPHA, generator=torch.Generator().manual_seed(5))
    other = add_lora_adapters(_build("llama"), rank=RANK, alpha=ALPHA, generator=torch.Generator().manual_seed(6))
    for node, same, different in zip(first, again, other, strict=True):
        for slot, weight in node.weights().items():
            assert torch.equal(weight.lora_a, same.weights()[slot].lora_a)
            assert not torch.equal(weight.lora_a, different.weights()[slot].lora_a)
            assert weight.lora_a.abs().max() <= 1 / weight.in_features**0.5
            assert torch.equal(weight.lora_b, torch.zeros_like(weight.lora_b))
    # Every projection draws its own values, and so does every layer
    drawn = [weight.lora_a for node in first for weight in node.weights().values()]
    assert all(
        not torch.equal(left, right)
        for index, left in enumerate(drawn)
        for right in drawn[index + 1 :]
        if left.shape == right.shape
    )
    # Without a generator the values come from PyTorch's global one
    networks = [_build("llama"), _build("llama"), _build("llama")]
    seeded = []
    for network, seed in zip(networks, [7, 7, 8], strict=True):
        torch.manual_seed(seed)
        seeded.append(add_lora_adapters(network, rank=RANK, alpha=ALPHA)[0].weights()["attention_out"].lora_a)
    assert torch.equal(seeded[0], seeded[1]) and not torch.equal(seeded[0], seeded[2])

    first[0].reset_parameters(torch.Generator().manual_seed(8))
    restarted = first[0].weights()["attention_query"].lora_a.clone()
    first[0].reset_parameters(torch.Generator().manual_seed(8))
    assert torch.equal(first[0].weights()["attention_query"].lora_a, restarted)
    assert not torch.equal(restarted, again[0].weights()["attention_query"].lora_a)


def test_adapted_modules_keep_their_parameters_and_get_their_classes_back() -> None:
    network = _build("default")
    layer = _layers(network)[0]
    classes = {name: type(module) for name, module in layer.model.named_modules()}
    stored = {name: parameter for name, parameter in layer.model.named_parameters()}

    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    _trained(nodes)

    assert type(layer.self_attn).__name__ == "AdaptedMultiheadAttention"
    assert isinstance(layer.self_attn, torch.nn.MultiheadAttention)
    assert type(layer.ffn[0]).__name__ == "AdaptedLinear" and isinstance(layer.ffn[0], torch.nn.Linear)
    assert all(parameter is stored[name] for name, parameter in layer.model.named_parameters())
    assert not any(isinstance(module, LoRAWeight) for module in layer.model.modules())
    assert layer.ffn[0].weight is not stored["ffn.0.weight"]
    with adapters_disabled(network):
        assert layer.ffn[0].weight is stored["ffn.0.weight"]
    # Like a module changed by torch.nn.utils.parametrize, one with adapters is not pickled
    with pytest.raises(pickle.PicklingError, match="AdaptedMultiheadAttention"):
        pickle.dumps(layer.model)
    # A new parameter under the old name is adapted as the old one was
    replacement = torch.nn.Parameter(torch.zeros_like(stored["ffn.0.weight"]))
    layer.ffn[0].weight = replacement
    assert layer.ffn[0]._parameters["weight"] is replacement
    assert torch.equal(layer.ffn[0].weight, nodes[0].weights()["ffn_in"].delta())

    removed = remove_lora_adapters(network)

    assert removed == nodes and lora_nodes(network) == []
    assert {name: type(module) for name, module in layer.model.named_modules()} == classes
    assert layer.ffn[0].weight is replacement
    assert all("_lora" not in name for name in network.state_dict())


def test_adapter_nodes_are_not_linked() -> None:
    network = _build("default")
    node = add_lora_adapters(network, rank=RANK, alpha=ALPHA)[0]
    assert node.name not in (network.execution_order or [])
    network.link("text_embed", node.name)
    with pytest.raises(ValueError, match="holds the low-rank adapters of 'text_encoder_0' and computes nothing"):
        _logits(network)


# ---------------------------------------------------------------------------
# Folding, switching and removing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", list(BUILDERS))
def test_folding_gives_the_adapted_network_from_its_stored_weights(kind: str) -> None:
    network, nodes = _adapted(kind)
    base = _logits(_build(kind))
    adapted = _logits(network)
    assert not torch.allclose(adapted, base, atol=1e-3)

    assert merge_lora_adapters(network) == len(_layers(network))

    assert torch.allclose(_logits(network), adapted, atol=1e-5)
    assert not any(node.enabled for node in nodes)
    assert all(not weight.lora_b.any() for node in nodes for weight in node.weights().values())
    # The stored weights hold the updates now, without the adapters too
    folded = {name: weight.clone() for name, weight in network.state_dict().items()}
    assert merge_lora_adapters(network) == 0
    assert all(torch.equal(weight, folded[name]) for name, weight in network.state_dict().items())
    remove_lora_adapters(network)
    assert torch.allclose(_logits(network), adapted, atol=1e-5)
    assert merge_lora_adapters(network) == 0
    assert merge_lora_adapters(_build(kind)) == 0


def test_adapters_switch_off_and_on() -> None:
    network, nodes = _adapted("llama")
    base = _logits(_build("llama"))
    adapted = _logits(network)

    with adapters_disabled(network):
        assert not any(node.enabled for node in nodes)
        assert torch.equal(_logits(network), base)
    assert all(node.enabled for node in nodes)
    assert torch.equal(_logits(network), adapted)

    # A node that was off stays off afterwards, and an error inside restores the switches too
    nodes[0].set_enabled(False)
    one_off = _logits(network)
    with pytest.raises(RuntimeError, match="inside"), adapters_disabled(network):
        raise RuntimeError("inside")
    assert [node.enabled for node in nodes] == [False, True]
    assert torch.equal(_logits(network), one_off)
    # Folding leaves the adapters that are off as they are
    kept = {slot: weight.lora_b.clone() for slot, weight in nodes[0].weights().items()}
    assert merge_lora_adapters(network) == 1
    assert all(torch.equal(weight.lora_b, kept[slot]) for slot, weight in nodes[0].weights().items())
    assert torch.allclose(_logits(network), one_off, atol=1e-5)


def test_adapter_sets_add_up_and_are_handled_one_by_one() -> None:
    network = _build("llama")
    base = _logits(network)
    first = add_lora_adapters(network, rank=RANK, alpha=ALPHA, adapter="first")
    second = add_lora_adapters(network, rank=3, alpha=1.5, slots=["attention_value", "ffn_down"], adapter="second")
    _trained(first, seed=4)
    _trained(second, seed=5)
    both = _logits(network)

    assert lora_nodes(network) == sorted(first + second, key=lambda node: node.name)
    assert lora_nodes(network, "second") == second
    assert adapter_parameter_count(network) == adapter_parameter_count(network, "first") + adapter_parameter_count(
        network, "second"
    )
    with adapters_disabled(network, "second"):
        only_first = _logits(network)
    with adapters_disabled(network, "first"):
        only_second = _logits(network)
    with adapters_disabled(network):
        assert torch.equal(_logits(network), base)
    assert not torch.allclose(only_first, both, atol=1e-3) and not torch.allclose(only_second, both, atol=1e-3)
    # The updates of both sets add up in each weight
    layer = _layers(network)[0]
    down = layer.ffn.down_proj
    expected = (
        down._parameters["weight"] + first[0].weights()["ffn_down"].delta() + second[0].weights()["ffn_down"].delta()
    )
    assert torch.allclose(down.weight, expected, atol=1e-7)

    assert merge_lora_adapters(network, "first") == LAYERS
    assert torch.allclose(_logits(network), both, atol=1e-5)
    assert remove_lora_adapters(network, "first") == first
    assert lora_nodes(network) == second and all(node.enabled for node in second)
    assert torch.allclose(_logits(network), both, atol=1e-5)
    # Taking a set out without folding it in gives the network without it
    assert remove_lora_adapters(network) == second
    assert torch.allclose(_logits(network), only_first, atol=1e-5)
    assert remove_lora_adapters(network) == []


def test_removed_adapters_attach_again() -> None:
    network, nodes = _adapted("default")
    adapted = _logits(network)
    base = _logits(_build("default"))

    removed = remove_lora_adapters(network)
    assert torch.equal(_logits(network), base)
    assert attach_lora_adapters(network, removed) == nodes
    assert torch.equal(_logits(network), adapted)
    # Attaching again, with or without the nodes, changes nothing
    assert attach_lora_adapters(network, nodes) == nodes
    assert attach_lora_adapters(network) == nodes
    assert torch.equal(_logits(network), adapted)
    assert len(network.nodes) == len(_build("default").nodes) + LAYERS

    # A network put together by hand: the nodes are in it, and attaching makes the layers use them
    by_hand = _build("default")
    by_hand.add_nodes({node.name: node for node in remove_lora_adapters(network)})
    assert torch.equal(_logits(by_hand), base)
    attach_lora_adapters(by_hand)
    assert torch.equal(_logits(by_hand), adapted)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["default", "llama"])
def test_gradients_reach_the_factors_and_frozen_weights_stay_as_they_are(kind: str) -> None:
    network = _build(kind)
    network.requires_grad_(False)
    stored = {name: weight.clone() for name, weight in network.state_dict().items()}
    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    trainable = [parameter for parameter in network.parameters() if parameter.requires_grad]
    assert sum(parameter.numel() for parameter in trainable) == adapter_parameter_count(network)
    optimiser = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=0.1)
    input_ids = _input_ids()
    with torch.no_grad():
        before = _logits(network, input_ids)

    network.train()
    losses = []
    for _ in range(4):
        logits = _logits(network, input_ids)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), input_ids[:, 1:].reshape(-1))
        optimiser.zero_grad()
        loss.backward()
        assert all(parameter.grad is not None for parameter in trainable)
        optimiser.step()
        losses.append(loss.item())
    network.eval()

    assert losses[-1] < losses[0]
    assert all(torch.equal(weight, stored[name]) for name, weight in network.state_dict().items() if name in stored)
    assert all(weight.lora_b.any() for node in nodes for weight in node.weights().values())
    with torch.no_grad():
        assert not torch.allclose(_logits(network, input_ids), before, atol=1e-4)
        with adapters_disabled(network):
            assert torch.equal(_logits(network, input_ids), before)


def test_adapters_work_under_bfloat16_autocast() -> None:
    network = _build("llama")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        before = _logits(network)
    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(_logits(network), before)
    _trained(nodes)

    input_ids = _input_ids()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = _logits(network, input_ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, VOCAB).float(), input_ids[:, 1:].reshape(-1)
        )
    loss.backward()

    assert logits.dtype == torch.bfloat16 and not torch.equal(logits, before)
    for node in nodes:
        for weight in node.weights().values():
            assert weight.lora_a.grad is not None and torch.isfinite(weight.lora_a.grad).all()
            assert weight.lora_b.grad is not None and weight.lora_b.grad.any()
    # The folded network computes the same in bfloat16, up to its rounding
    merge_lora_adapters(network)
    with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad():
        folded = _logits(network, input_ids)
    assert torch.allclose(folded.float(), logits.float(), atol=0.05)


def test_adapters_follow_the_dtype_and_copies_of_their_network() -> None:
    network, nodes = _adapted("default")
    adapted = _logits(network)

    double = copy.deepcopy(network).double()
    assert all(parameter.dtype == torch.float64 for parameter in double.parameters())
    assert torch.allclose(_logits(double).float(), adapted, atol=1e-5)

    # A copy of the network has adapters of its own, attached to its own layers
    copied = copy.deepcopy(network)
    copies = lora_nodes(copied)
    assert all(copy_node is not node for copy_node, node in zip(copies, nodes, strict=True))
    assert all(node.attached_to(copied.nodes[node.target]) for node in copies)
    assert not any(node.attached_to(network.nodes[node.target]) for node in copies)
    assert torch.equal(_logits(copied), adapted)
    _trained(copies, seed=9)
    assert not torch.equal(_logits(copied), adapted)
    assert torch.equal(_logits(network), adapted)


@pytest.mark.parametrize("kind", ["default", "llama"])
def test_adapted_networks_compile_and_train_compiled(kind: str) -> None:
    network, nodes = _adapted(kind)
    input_ids = _input_ids()
    expected = _logits(network, input_ids)
    loss = expected.square().mean()
    loss.backward()
    gradients = [parameter.grad.clone() for node in nodes for parameter in node.model.parameters()]
    network.zero_grad()

    compiled = torch.compile(network, backend="aot_eager", fullgraph=True)
    logits = _logits(compiled, input_ids)
    assert torch.allclose(logits, expected, atol=1e-6)
    logits.square().mean().backward()
    # The same graph serves another batch
    other = _logits(network, _input_ids(4))
    with torch.compiler.set_stance("fail_on_recompile"):
        assert torch.allclose(_logits(compiled, _input_ids(4)), other, atol=1e-6)
    for parameter, gradient in zip(
        [parameter for node in nodes for parameter in node.model.parameters()], gradients, strict=True
    ):
        assert torch.allclose(parameter.grad, gradient, atol=1e-6)

    # Switched off, the network compiles once more and computes from its stored weights
    with adapters_disabled(network):
        assert torch.allclose(_logits(compiled, input_ids), _logits(_build(kind), input_ids), atol=1e-6)
    assert torch.allclose(_logits(compiled, input_ids), expected, atol=1e-6)


@pytest.mark.parametrize("training", [False, True])
def test_a_forward_computes_each_adapted_weight_once(training: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    network, nodes = _adapted("default", slots="attention")
    network.train(training)
    input_ids = _input_ids()
    expected = _logits(network, input_ids).detach()
    computed: list[int] = []
    delta = LoRAWeight.delta

    def counted(weight: LoRAWeight) -> Tensor:
        computed.append(id(weight))
        return delta(weight)

    monkeypatch.setattr(LoRAWeight, "delta", counted)

    # PyTorch's attention reads its fused weight and that of its output projection several times
    # in a call: every projection's update is computed once all the same
    logits = _logits(network, input_ids)
    assert sorted(computed) == sorted(id(weight) for node in nodes for weight in node.weights().values())
    assert torch.equal(logits.detach(), expected)
    logits.square().mean().backward()
    assert all(weight.lora_b.grad is not None for node in nodes for weight in node.weights().values())

    # The next call computes the weights anew, from the factors as they are then
    _trained(nodes, seed=5)
    computed.clear()
    changed = _logits(network, input_ids)
    assert len(computed) == len(set(computed)) == 4 * LAYERS
    assert not torch.allclose(changed, expected, atol=1e-6)

    # A read outside a forward computes the weight each time, and nothing is kept after a call
    attention = cast(torch.nn.Module, _layers(network)[0].model).self_attn
    computed.clear()
    assert torch.equal(attention.in_proj_weight, attention.in_proj_weight)
    assert len(computed) == 2 * 3


def test_a_failed_forward_and_other_threads_keep_no_adapted_weights() -> None:
    network, nodes = _adapted("default", slots="attention")
    input_ids = _input_ids()
    expected = _logits(network, input_ids)
    attention = cast(torch.nn.Module, _layers(network)[0].model).self_attn

    # A call that fails leaves nothing behind for the next one
    with pytest.raises((RuntimeError, AssertionError)):
        attention(torch.zeros(2, 3, D_MODEL + 1), torch.zeros(2, 3, D_MODEL + 1), torch.zeros(2, 3, D_MODEL + 1))
    _trained(nodes, seed=6)
    changed = _logits(network, input_ids)
    assert not torch.allclose(changed, expected, atol=1e-6)

    # Threads that run the network at once each compute their own weights, with graphs of their own
    results: dict[int, Tensor] = {}

    def run(index: int) -> None:
        logits = _logits(network, input_ids)
        logits.square().mean().backward()
        results[index] = logits.detach()

    threads = [threading.Thread(target=run, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4
    assert all(torch.equal(result, changed) for result in results.values())


def _numbers(value: Any) -> list[float]:
    """Return the numbers in nested dicts and lists of statistics, in order."""

    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    return [float(value)]


@pytest.mark.parametrize("kind", ["default", "llama"])
def test_right_padded_attention_and_statistics_compute_with_the_adapters(kind: str) -> None:
    network, _ = _adapted(kind)
    folded = copy.deepcopy(network)
    merge_lora_adapters(folded)
    base = _build(kind)

    # The layers project with the weights themselves here, not through the attention's forward
    for model in (network, folded, base):
        model.set_run_settings(padding_side="right")
    assert torch.allclose(_logits(network), _logits(folded), atol=1e-5)
    assert not torch.allclose(_logits(network), _logits(base), atol=1e-3)

    statistics = []
    for model in (network, folded, base):
        model.train()
        model.enable_statistics()
        _logits(model)
        statistics.append(_numbers(model.statistics()))
    assert statistics[0] == pytest.approx(statistics[1], rel=1e-4, abs=1e-6)
    assert statistics[0] != pytest.approx(statistics[2], rel=1e-4, abs=1e-6)


def test_a_network_with_adapters_grows_deeper_by_zero_layers() -> None:
    network, nodes = _adapted("llama")
    adapted = _logits(network)
    deepen_network(network)
    assert len(_layers(network)) == 2 * LAYERS
    assert torch.allclose(_logits(network), adapted, atol=1e-6)
    assert lora_nodes(network) == nodes and all(node.attached_to(network.nodes[node.target]) for node in nodes)
    # The new layers take adapters of their own
    grown = add_lora_adapters(network, rank=RANK, alpha=ALPHA, layers=["text_encoder_0_grown"], adapter="grown")
    assert [node.name for node in grown] == ["text_encoder_0_grown_grown"]


@pytest.mark.parametrize("kind", ["default", "llama"])
def test_generation_with_a_cache_uses_the_adapters(kind: str) -> None:
    network, _ = _adapted(kind)
    prompts = _input_ids(batch=2)[:, :3]
    base_tokens, _ = generate(_build(kind), prompts, max_new_tokens=4)

    cached, _, cached_log_probs = generate(network, prompts, max_new_tokens=4, return_log_probs=True)
    uncached, _, uncached_log_probs = generate(
        network, prompts, max_new_tokens=4, use_cache=False, return_log_probs=True
    )
    assert torch.equal(cached, uncached)
    assert torch.allclose(cached_log_probs, uncached_log_probs, atol=1e-5)
    with adapters_disabled(network):
        off, _, off_log_probs = generate(network, prompts, max_new_tokens=4, return_log_probs=True)
    assert torch.equal(off, base_tokens)
    assert not torch.allclose(off_log_probs, cached_log_probs, atol=1e-3)

    merge_lora_adapters(network)
    folded, _, folded_log_probs = generate(network, prompts, max_new_tokens=4, return_log_probs=True)
    assert torch.equal(folded, cached)
    assert torch.allclose(folded_log_probs, cached_log_probs, atol=1e-5)


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["default", "llama", "moe"])
def test_a_network_saves_and_loads_with_its_adapters(kind: str, tmp_path: Path) -> None:
    network = _build(kind)
    network.save(parts_dir=tmp_path)
    plain_states = {key: node.last_saved_state_id for key, node in network.nodes.items()}

    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    _trained(nodes)
    adapted = _logits(network)
    network.save(parts_dir=tmp_path)

    # The layers are saved as they are without adapters: the same states, written once
    assert {key: network.nodes[key].last_saved_state_id for key in plain_states} == plain_states
    for layer in _layers(network):
        states = tmp_path / ".nodes" / layer.object_id / "states"
        assert [path.name for path in states.iterdir()] == [layer.last_saved_state_id]
    loaded = Network.load(network.object_id, parts_dir=tmp_path).eval()
    loaded_nodes = lora_nodes(loaded)
    assert [node.name for node in loaded_nodes] == [node.name for node in nodes]
    assert all(node.attached_to(loaded.nodes[node.target]) and node.enabled for node in loaded_nodes)
    assert [node.to_persisted_config() for node in loaded_nodes] == [node.to_persisted_config() for node in nodes]
    assert torch.equal(_logits(loaded), adapted)
    assert loaded.state_id == network.state_id
    assert list(loaded.state_dict()) == list(network.state_dict())

    # Adapters that are switched off are saved so, and load so
    nodes[0].set_enabled(False)
    one_off = _logits(network)
    assert nodes[0].to_persisted_config()["enabled"] is False
    network.save(parts_dir=tmp_path)
    reloaded = Network.load(network.object_id, parts_dir=tmp_path).eval()
    assert [node.enabled for node in lora_nodes(reloaded)] == [False, *[True] * (len(nodes) - 1)]
    assert torch.equal(_logits(reloaded), one_off)


def test_adapter_sets_are_saved_beside_one_copy_of_the_model(tmp_path: Path) -> None:
    base = _build("llama")
    base_logits = _logits(base)
    base_id = base.save(parts_dir=tmp_path)
    weight_files = sorted(path for path in (tmp_path / ".nodes").rglob("*") if path.is_file())

    # Two adapter sets, each trained on the model and saved as a network of its nodes alone
    set_ids: dict[str, str] = {}
    outputs: dict[str, Tensor] = {}
    for seed, name in enumerate(["chat", "code"]):
        model = Network.load(base_id, parts_dir=tmp_path).eval()
        nodes = add_lora_adapters(model, rank=RANK, alpha=ALPHA, adapter=name)
        _trained(nodes, seed=10 + seed)
        outputs[name] = _logits(model)
        adapter_set = Network(name, nodes={node.name: node for node in lora_nodes(model, name)})
        set_ids[name] = adapter_set.save(parts_dir=tmp_path)
    assert not torch.allclose(outputs["chat"], outputs["code"], atol=1e-3)
    # The model's files are as they were: the sets added files of their own
    assert all(path.is_file() for path in weight_files)
    layer_ids = {layer.object_id for layer in _layers(base)}
    assert all(len(list((tmp_path / ".nodes" / object_id / "states").iterdir())) == 1 for object_id in layer_ids)

    # One copy of the model takes one set after the other
    model = Network.load(base_id, parts_dir=tmp_path).eval()
    for name in ["chat", "code", "chat"]:
        adapter_set = Network.load(set_ids[name], parts_dir=tmp_path)
        assert all(isinstance(node, LoRANode) and node.adapter == name for node in adapter_set.nodes.values())
        attached = attach_lora_adapters(model, adapter_set.nodes.values())
        assert [node.name for node in attached] == [f"text_encoder_{index}_{name}" for index in range(LAYERS)]
        assert torch.equal(_logits(model), outputs[name])
        remove_lora_adapters(model)
        assert torch.equal(_logits(model), base_logits)
    # Both at once add up
    for name in ["chat", "code"]:
        attach_lora_adapters(model, Network.load(set_ids[name], parts_dir=tmp_path).nodes.values())
    assert not torch.allclose(_logits(model), outputs["chat"], atol=1e-3)
    with adapters_disabled(model, "code"):
        assert torch.equal(_logits(model), outputs["chat"])


def test_a_network_without_links_saves_and_loads_as_its_nodes(tmp_path: Path) -> None:
    network, nodes = _adapted("default")
    adapter_set = Network("adapters", nodes={node.name: node for node in nodes})
    object_id = adapter_set.save(parts_dir=tmp_path)
    loaded = Network.load(object_id, parts_dir=tmp_path)
    assert list(loaded.nodes) == [node.name for node in nodes]
    for node in nodes:
        for slot, weight in node.weights().items():
            assert torch.equal(loaded.nodes[node.name].weights()[slot].lora_b, weight.lora_b)
    with pytest.raises(ValueError, match="Network 'empty' is not initialised"):
        Network("empty").save(parts_dir=tmp_path)


def test_adapters_that_do_not_fit_are_refused_before_the_network_changes() -> None:
    network, nodes = _adapted("llama")
    removed = remove_lora_adapters(network)
    wider = build_llama_lm(**{**LLAMA, "intermediate_size": D_FF + 8}).eval()
    keys = list(wider.nodes)
    with pytest.raises(ValueError, match=r"adapts a weight of shape \(24, 16\) in the slot 'ffn_gate'.*\(32, 16\)"):
        attach_lora_adapters(wider, removed)
    dense = _build("default")
    with pytest.raises(ValueError, match="adapts a weight of shape \\(8, 16\\) in the slot 'attention_key'"):
        attach_lora_adapters(dense, removed)
    gate = LoRANode.for_layer(network.nodes["text_encoder_0"], name="gate", rank=RANK, alpha=ALPHA, slots="ffn_gate")
    with pytest.raises(ValueError, match="adapts the slot 'ffn_gate', which layer 'text_encoder_0' lacks"):
        attach_lora_adapters(dense, [gate])
    shallow = build_llama_lm(**{**LLAMA, "num_hidden_layers": 1}).eval()
    with pytest.raises(ValueError, match="adapts 'text_encoder_1', which network 'llama' does not have"):
        attach_lora_adapters(shallow, removed)
    for refused in (wider, dense, shallow):
        assert lora_nodes(refused) == [] and not any("Adapted" in type(m).__name__ for m in refused.modules())
    assert list(wider.nodes) == keys
    with pytest.raises(ValueError, match="takes LoRANode nodes, got \\['CausalEncoderLayer'\\]"):
        attach_lora_adapters(network, [network.nodes["text_encoder_0"]])  # type: ignore[list-item]
    attach_lora_adapters(network, removed)
    with pytest.raises(ValueError, match="cannot take adapter nodes named \\['text_encoder_0_lora'"):
        attach_lora_adapters(network, [copy.deepcopy(nodes[0])])
    with pytest.raises(ValueError, match="adapts 'text_encoder_0', not 'text_encoder_1'"):
        nodes[0].attach(network.nodes["text_encoder_1"])


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


def test_what_cannot_be_adapted_is_refused_with_the_reason() -> None:
    network = _build("default")
    keys = list(network.nodes)
    with pytest.raises(
        ValueError, match="Node 'text_embed' is a EmbeddingNode, and low-rank adapters go on the layers"
    ):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, layers=["text_embed"])
    with pytest.raises(ValueError, match=r"has no nodes \['missing'\] to adapt"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, layers=["text_encoder_0", "missing"])
    with pytest.raises(ValueError, match="Unknown slot 'attention_in'"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots=["attention_in"])
    with pytest.raises(ValueError, match="has no slot 'ffn_gate' for low-rank adapters.*its slots are"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots=["ffn_gate"])
    with pytest.raises(ValueError, match="slots must name at least one slot or group"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, slots=[])
    with pytest.raises(ValueError, match="rank must be an integer >= 1, got 0"):
        add_lora_adapters(network, rank=0, alpha=ALPHA)
    with pytest.raises(ValueError, match="alpha must be a finite number > 0, got -1.0"):
        add_lora_adapters(network, rank=RANK, alpha=-1.0)
    with pytest.raises(ValueError, match="adapter must be a non-empty name"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA, adapter="")
    # Nothing changed
    assert list(network.nodes) == keys
    assert not any("Adapted" in type(module).__name__ for module in network.modules())

    add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    with pytest.raises(ValueError, match="already has a node 'text_encoder_0_lora': give the adapter set another"):
        add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    assert len(lora_nodes(network)) == LAYERS

    population = SparseTopKEncoderPopulationLayerNode(
        "population", d_model=D_MODEL, num_heads=2, d_ff=D_FF, num_experts=2
    )
    with pytest.raises(
        ValueError, match="Layer 'population' takes no low-rank adapters: it has no attention of its own"
    ):
        lora_slots(population)
    with pytest.raises(ValueError, match="has no layers built with EncoderLayer or CausalEncoderLayer"):
        add_lora_adapters(Network("empty"), rank=RANK, alpha=ALPHA)


@pytest.mark.parametrize("kind", ["default", "llama"])
def test_quantised_layers_take_no_adapters_and_adapted_layers_are_not_quantised(kind: str) -> None:
    quantised = _build(kind)
    quantize(quantised, bits=8)
    with pytest.raises(ValueError, match="Layer 'text_encoder_0' takes no low-rank adapters.*quantised"):
        add_lora_adapters(quantised, rank=RANK, alpha=ALPHA)
    assert lora_nodes(quantised) == []

    network, _ = _adapted(kind)
    adapted = _logits(network)
    with pytest.raises(ValueError, match=r"quantize cannot change \['text_encoder_0', 'text_encoder_1'\].*adapters"):
        quantize(network, bits=8)
    with pytest.raises(ValueError, match="quantize cannot change"):
        quantize(network, bits=8, copy=True)
    assert torch.equal(_logits(network), adapted)
    # Folded in and taken out, the network quantises
    merge_lora_adapters(network)
    remove_lora_adapters(network)
    quantize(network, bits=8)
    assert torch.allclose(_logits(network), adapted, atol=0.2)


def test_a_layer_is_not_copied_or_moved_apart_from_its_adapters() -> None:
    network, nodes = _adapted("default")
    adapted = _logits(network)
    layer = network.nodes["text_encoder_0"]
    with pytest.raises(ValueError, match="Node 'text_encoder_0' cannot be copied apart from the nodes of its low-rank"):
        layer.clone()
    with pytest.raises(ValueError, match="cannot be copied apart from the nodes of its low-rank adapters"):
        widen_feed_forward(layer, d_ff=D_FF + 8)
    with pytest.raises(ValueError, match="cannot be copied apart from the nodes of its low-rank adapters"):
        widen_network(network, d_ff=D_FF + 8)
    with pytest.raises(ValueError, match="cannot be copied apart from the nodes of its low-rank adapters"):
        deepen_network(network, init="copy")
    # An adapter node copies alone, attached to nothing
    lone = nodes[0].clone()
    assert not lone.attached_to(layer) and nodes[0].attached_to(layer)
    assert torch.equal(lone.weights()["ffn_in"].lora_b, nodes[0].weights()["ffn_in"].lora_b)

    fresh = _build("default", seed=5).nodes["text_encoder_0"]
    with pytest.raises(ValueError, match="would part layer 'text_encoder_0' from its low-rank adapters in"):
        replace_node(network, "text_encoder_0", fresh)
    with pytest.raises(ValueError, match="would part layer 'text_encoder_0' from its low-rank adapters in"):
        network.lock("block", ["text_encoder_0", "text_encoder_1"])
    with pytest.raises(ValueError, match="would part layer 'text_encoder_0' from its low-rank adapters in"):
        network.lock("block", ["text_encoder_0_lora"])
    assert torch.equal(_logits(network), adapted)
    assert lora_nodes(network) == nodes and all(node.attached_to(network.nodes[node.target]) for node in nodes)


def test_layers_lock_into_a_composite_together_with_their_adapters(tmp_path: Path) -> None:
    network, nodes = _adapted("default")
    adapted = _logits(network)

    composite = network.lock("block", ["text_encoder_0", "text_encoder_1", *(node.name for node in nodes)])

    assert lora_nodes(network) == [] and lora_nodes(composite.network) == nodes
    assert torch.equal(_logits(network), adapted)
    network.save(parts_dir=tmp_path)
    loaded = Network.load(network.object_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(loaded), adapted)
    inner = loaded.nodes["block"].network
    assert merge_lora_adapters(inner) == LAYERS
    assert torch.allclose(_logits(loaded), adapted, atol=1e-5)


def test_the_inner_network_of_a_composite_takes_adapters(tmp_path: Path) -> None:
    network = _build("llama")
    base = _logits(network)
    composite = network.lock("block", ["text_encoder_0", "text_encoder_1"])
    nodes = add_lora_adapters(composite.network, rank=RANK, alpha=ALPHA)
    _trained(nodes)
    adapted = _logits(network)
    assert not torch.allclose(adapted, base, atol=1e-3)

    # A copy of the composite holds the layers and the nodes of their adapters
    assert [node.name for node in lora_nodes(composite.clone().network)] == [node.name for node in nodes]
    with pytest.raises(ValueError, match=r"quantize cannot change \['block'\], whose weights have low-rank adapters"):
        quantize(network)
    network.save(parts_dir=tmp_path)
    loaded = Network.load(network.object_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(loaded), adapted)
    with adapters_disabled(loaded.nodes["block"].network):
        assert torch.equal(_logits(loaded), base)


@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="needs torch.distributed with gloo")
def test_sharding_and_adapters_refuse_each_other(tmp_path: Path) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    adapted, _ = _adapted("default")
    plain = _build("default")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        with pytest.raises(ValueError, match="hold or use low-rank adapters, which cannot be sharded"):
            shard_network(adapted, mesh)
        merge_lora_adapters(adapted)
        # Folded in, the adapters are still attached: only without them the network is sharded
        with pytest.raises(ValueError, match=r"'text_encoder_0', 'text_encoder_0_lora', .* hold or use low-rank"):
            shard_network(adapted, mesh)
        remove_lora_adapters(adapted)
        shard_network(adapted, mesh)

        shard_network(plain, mesh)
        with pytest.raises(ValueError, match="Network 'lm' is sharded, and add_lora_adapters changes nodes or weights"):
            add_lora_adapters(plain, rank=RANK, alpha=ALPHA)
        for change in (merge_lora_adapters, remove_lora_adapters, attach_lora_adapters):
            with pytest.raises(ValueError, match=f"is sharded, and {change.__name__} changes nodes or weights"):
                change(plain)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not (dist.is_available() and dist.is_gloo_available()), reason="needs torch.distributed with gloo")
def test_adapters_train_under_distributed_data_parallel(tmp_path: Path) -> None:
    network = _build("llama")
    network.requires_grad_(False)
    stored = {name: weight.clone() for name, weight in network.state_dict().items()}
    nodes = add_lora_adapters(network, rank=RANK, alpha=ALPHA)
    input_ids = _input_ids()
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        # Every weight that trains is a factor, and the layers read them all in the forward pass
        parallel = torch.nn.parallel.DistributedDataParallel(network.train())
        optimiser = torch.optim.SGD([weight for weight in network.parameters() if weight.requires_grad], lr=0.5)
        for _ in range(2):
            logits = parallel(
                input_ids=input_ids,
                pad_mask=torch.zeros_like(input_ids, dtype=torch.bool),
                causal_mask=make_causal_mask(SEQ_LEN),
            )["logits"]
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), input_ids[:, 1:].reshape(-1))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    finally:
        dist.destroy_process_group()
    assert all(weight.lora_b.abs().sum() > 0 for node in nodes for weight in node.weights().values())
    assert all(torch.equal(weight, stored[name]) for name, weight in network.state_dict().items() if name in stored)


# ---------------------------------------------------------------------------
# State dicts of other formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "state_dict", "layout"),
    [("llama", llama_state_dict, "Llama"), ("phi3", phi3_state_dict, "Phi-3"), ("gpt2", gpt2_state_dict, "GPT-2")],
)
def test_state_dicts_hold_stored_weights_and_refuse_adapters_that_are_not_folded_in(
    kind: str, state_dict: Callable[[Network], dict[str, Tensor]], layout: str
) -> None:
    plain = state_dict(_build(kind))
    network, nodes = _adapted(kind)
    adapted = _logits(network)

    with pytest.raises(
        ValueError,
        match=f"is not in {layout}'s layout: 'text_encoder_0' computes with low-rank adapters.*merge_lora_adapters",
    ):
        state_dict(network)
    # Switched off, the network gives its stored weights: those of the model without the adapters
    with adapters_disabled(network):
        stored = state_dict(network)
    assert stored.keys() == plain.keys()
    assert all(torch.equal(weight, plain[name]) for name, weight in stored.items())

    merge_lora_adapters(network)
    folded = state_dict(network)
    assert folded.keys() == plain.keys()
    changed = [name for name, weight in folded.items() if not torch.equal(weight, plain[name])]
    assert changed and all(
        any(part in name for part in ("attn", "mlp", "self_attn", "c_attn", "c_proj", "c_fc")) for name in changed
    )
    # A model built from the folded weights is the adapted one
    builders = {"llama": build_llama_lm, "phi3": BUILDERS["phi3"], "gpt2": build_gpt2_lm}
    if kind == "phi3":
        rebuilt = build_phi3_lm(
            {name: weight.clone() for name, weight in folded.items()},
            vocab_size=VOCAB,
            hidden_size=D_MODEL,
            intermediate_size=D_FF,
            num_hidden_layers=LAYERS,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=16,
            original_max_position_embeddings=16,
        )
    else:
        config = LLAMA if kind == "llama" else GPT2
        rebuilt = builders[kind]({name: weight.clone() for name, weight in folded.items()}, **config)  # type: ignore[operator]
    assert torch.allclose(_logits(rebuilt.eval()), adapted, atol=1e-5)
    assert all(not node.enabled for node in nodes)
