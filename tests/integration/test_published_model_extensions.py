"""A published model extended, saved beside one copy of its own nodes, loaded again, trained and exported.

The tests walk what a user does with a model in Llama's layout: freeze it and save it, load it,
give two extensions of it new layers or mixtures of experts, save those into the same directory,
load them with the model's nodes shared, train what is new, generate and export. The layers around
the mixtures hold copies of the model's attention and norms, or share the model's own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from neubau import (
    CausalEncoderLayer,
    FFNExpertNode,
    Network,
    SparseTopKMoELayerNode,
    adapters_disabled,
    add_lora_adapters,
    dense_to_moe,
    generate,
    insert_node,
    load_checkpoint,
    load_network,
    load_node_history,
    node_lineage,
    replace_node,
    save_checkpoint,
    zero_output_layer,
)
from neubau.factories import build_llama_lm, llama_state_dict
from neubau.persistence import network_part_dir, node_weights_file
from neubau.utils import freeze_network, make_causal_mask, walk_child_nodes
from neubau.visualization import list_saved_nodes

from test_llama_weights import LLAMA, _logits, _random_weights, _reference_logits

SEQ_LEN = 9
# The mixtures keep the outputs up to float32 rounding
ROUNDING = 1e-5
STACK = ("text_encoder_0", "text_encoder_1")
# The second sequence ends in padding
PAD_MASK = torch.tensor([[False] * SEQ_LEN, [False] * 6 + [True] * 3])


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _published_model(parts_dir: Path, **options: Any) -> tuple[Network, dict[str, Tensor], dict[str, Any]]:
    """A model in Llama's layout built from a state dict, frozen, saved and loaded again as a user would get it.

    Returns it with the weights under Llama's names and its configuration.
    """

    config = {**LLAMA, **options}
    weights = _random_weights(config)
    if config.get("tie_word_embeddings"):
        del weights["lm_head.weight"]
    built = freeze_network(build_llama_lm(weights, **config))
    return Network.load(built.save(parts_dir=parts_dir), parts_dir=parts_dir).eval(), weights, config


def _extension(base: Network, name: str) -> Network:
    """A network of its own over the node objects of ``base``, linked as they are there."""

    return Network(name, nodes=base.nodes, connections=base.connections, run_settings=base.run_settings).eval()


def _deepened(base: Network, name: str, *, after: str, key: str = "extra") -> Network:
    """An extension of ``base`` with a new layer under ``key`` that starts at zero output."""

    network = _extension(base, name)
    result = zero_output_layer(cast(CausalEncoderLayer, network.nodes[after]), name=key)
    assert result.exact
    insert_node(network, key, result.node, after=after)
    return network


def _with_mixtures(base: Network, name: str, *, num_experts: int = 3, share_layer: bool = False) -> Network:
    """An extension of ``base`` whose layers route to mixtures of copies of their feed-forward layers.

    With ``share_layer`` its layers compute with the attention and norms of the layers of ``base``;
    otherwise they hold copies of them.
    """

    network = _extension(base, name)
    for key in STACK:
        result = dense_to_moe(network.nodes[key], num_experts=num_experts, top_k=2, share_layer=share_layer)
        assert result.exact
        replace_node(network, key, result.node)
    return network


def _unfreeze_mixture(network: Network, key: str) -> None:
    """Let the router and the experts of the mixture in the layer under ``key`` train."""

    mixture = cast(CausalEncoderLayer, network.nodes[key]).ffn_node
    assert isinstance(mixture, SparseTopKMoELayerNode)
    cast(torch.nn.Module, mixture.model).requires_grad_(True)


def _saved_states(parts_dir: Path) -> dict[str, set[str]]:
    """The IDs of the states saved in ``parts_dir`` for each node, by the node's object ID."""

    states: dict[str, set[str]] = {}
    for saved in list_saved_nodes(parts_dir=parts_dir):
        states.setdefault(saved.object_id, set()).add(saved.state_id)
    return states


def _weight_files(parts_dir: Path) -> list[Path]:
    return sorted(parts_dir.glob(".weights/*.pt"))


def _manifest(parts_dir: Path, network: Network) -> dict[str, Any]:
    """The manifest of the state ``network`` was last saved as or loaded from."""

    assert network.last_saved_state_id is not None
    state_path = network_part_dir(parts_dir, network.object_id) / "states" / network.last_saved_state_id
    return cast(dict[str, Any], json.loads((state_path / "network.json").read_text(encoding="utf-8")))


def _node_refs(parts_dir: Path, network: Network) -> dict[str, tuple[str, str]]:
    """The object and state ID of the node state that the saved ``network`` refers to under each node key."""

    return {key: (ref["object_id"], ref["state_id"]) for key, ref in _manifest(parts_dir, network)["nodes"].items()}


def _train(network: Network, steps: int = 3) -> int:
    """Train ``network`` on next-token prediction for a few optimiser steps and record them; return the token count."""

    input_ids = torch.randint(0, LLAMA["vocab_size"], (4, SEQ_LEN))
    pad_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    # Every parameter goes to the optimiser, which leaves those without gradients alone
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-2, weight_decay=0.1)
    network.train()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = network(input_ids=input_ids, pad_mask=pad_mask, causal_mask=make_causal_mask(SEQ_LEN))["logits"]
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), input_ids[:, 1:].flatten())
        loss.backward()
        optimizer.step()
    network.eval()
    network.record_training(steps * input_ids.numel(), sources="synthetic", tasks="next_token", steps=steps)
    return steps * input_ids.numel()


def _weights(network: Network) -> dict[str, Tensor]:
    return {name: tensor.clone() for name, tensor in network.state_dict().items()}


def _trainable(network: Network) -> set[int]:
    return {id(parameter) for parameter in network.parameters() if parameter.requires_grad}


@pytest.mark.parametrize("tied", [False, True])
def test_two_deepened_extensions_keep_the_logits_and_save_beside_one_copy_of_the_model(
    tied: bool, tmp_path: Path
) -> None:
    base, weights, config = _published_model(tmp_path, tie_word_embeddings=tied)
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    expected = _logits(base, input_ids)
    torch.testing.assert_close(expected, _reference_logits(weights, config, input_ids))
    base_states = _saved_states(tmp_path)
    base_refs = _node_refs(tmp_path, base)
    base_files = _weight_files(tmp_path)
    assert all(len(states) == 1 for states in base_states.values())

    # Two extensions of the same nodes, whose new layers have the same key and name
    early = _deepened(base, "llama_early", after="text_encoder_0")
    late = _deepened(base, "llama_late", after="text_encoder_1")

    # A pre-norm layer at zero output passes its input on, so the logits are the same numbers
    assert torch.equal(_logits(early, input_ids), expected)
    assert torch.equal(_logits(late, input_ids), expected)
    assert torch.equal(_logits(early, input_ids, PAD_MASK), _logits(base, input_ids, PAD_MASK))
    assert early.execution_order is not None and late.execution_order is not None
    assert [key for key in early.execution_order if key in (*STACK, "extra")] == [STACK[0], "extra", STACK[1]]
    assert [key for key in late.execution_order if key in (*STACK, "extra")] == [*STACK, "extra"]
    # The model is as it was, frozen, and only the new layers train
    assert set(base.nodes) == set(base_refs) and torch.equal(_logits(base, input_ids), expected)
    assert not _trainable(base)
    for network in (early, late):
        assert all(network.nodes[key] is node for key, node in base.nodes.items())
        layer = cast(CausalEncoderLayer, network.nodes["extra"])
        assert _trainable(network) == {id(parameter) for parameter in cast(torch.nn.Module, layer.model).parameters()}
    assert early.nodes["extra"] is not late.nodes["extra"]

    early.save(parts_dir=tmp_path)
    late.save(parts_dir=tmp_path)

    # On disk: the model's nodes once, in the states it was saved in, and one new node per extension
    states = _saved_states(tmp_path)
    new_layers = {early.nodes["extra"].object_id, late.nodes["extra"].object_id}
    assert {object_id: states[object_id] for object_id in base_states} == base_states
    assert set(states) - set(base_states) == new_layers
    assert len(_weight_files(tmp_path)) == len(base_files) + 2 and set(base_files) <= set(_weight_files(tmp_path))
    for network in (early, late):
        refs = _node_refs(tmp_path, network)
        assert {key: refs[key] for key in base_refs} == base_refs
        assert set(refs) - set(base_refs) == {"extra"}
    assert _node_refs(tmp_path, early)["extra"] != _node_refs(tmp_path, late)["extra"]

    # Loaded with one node cache, the extensions and the model hold the model's nodes once in memory
    node_cache: dict[str, Any] = {}
    loaded_early = load_network(early.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    loaded_late = load_network(late.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    loaded_base = load_network(base.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    for key, node in loaded_base.nodes.items():
        assert loaded_early.nodes[key] is node and loaded_late.nodes[key] is node
    assert loaded_early.nodes["extra"] is not loaded_late.nodes["extra"]
    for loaded in (loaded_early, loaded_late, loaded_base):
        assert torch.equal(_logits(loaded, input_ids), expected)
    # The model loads unchanged: its states, its frozen weights and its export
    assert loaded_base.state_id == base.last_saved_state_id and _node_refs(tmp_path, loaded_base) == base_refs
    assert not _trainable(loaded_base)
    exported = llama_state_dict(loaded_base)
    assert set(exported) == set(weights) | {"lm_head.weight"}
    assert all(torch.equal(exported[name], tensor) for name, tensor in weights.items())
    for loaded in (loaded_early, loaded_late):
        layer = cast(CausalEncoderLayer, loaded.nodes["extra"])
        assert _trainable(loaded) == {id(parameter) for parameter in cast(torch.nn.Module, layer.model).parameters()}
    # Saving what was loaded writes nothing new
    loaded_early.save(parts_dir=tmp_path)
    assert _saved_states(tmp_path) == states

    # One checkpoint of all three adds no node state either, and loads them sharing the nodes
    checkpoint_id = save_checkpoint(
        name="llama_extensions", networks={"base": base, "early": early, "late": late}, parts_dir=tmp_path
    )
    assert _saved_states(tmp_path) == states
    networks = load_checkpoint(checkpoint_id, parts_dir=tmp_path).networks
    assert all(networks["early"].nodes[key] is networks["late"].nodes[key] for key in networks["base"].nodes)


def test_only_the_new_layer_trains_and_saving_writes_its_new_state_alone(tmp_path: Path) -> None:
    base, _, config = _published_model(tmp_path)
    early_id = _deepened(base, "llama_early", after="text_encoder_0").save(parts_dir=tmp_path)
    late_id = _deepened(base, "llama_late", after="text_encoder_1").save(parts_dir=tmp_path)
    node_cache: dict[str, Any] = {}
    early = load_network(early_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    late = load_network(late_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    loaded_base = load_network(base.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    expected = _logits(loaded_base, input_ids)
    base_weights = _weights(loaded_base)
    states = _saved_states(tmp_path)
    late_state, base_state = late.state_id, loaded_base.state_id
    new_layer = early.nodes["extra"]
    first_state = new_layer.last_saved_state_id

    tokens = _train(early)

    # The new layer moved the logits of its own network; the model's weights are the same bits
    assert not torch.allclose(_logits(early, input_ids), expected)
    assert all(torch.equal(tensor, base_weights[name]) for name, tensor in loaded_base.state_dict().items())
    assert all(parameter.grad is None for parameter in loaded_base.parameters())
    assert torch.equal(_logits(loaded_base, input_ids), expected)
    assert torch.equal(_logits(late, input_ids), expected)

    early.save(parts_dir=tmp_path)

    # One new node state, the trained layer's, beside the states that were there
    saved = _saved_states(tmp_path)
    assert {object_id for object_id in saved if saved[object_id] != states.get(object_id)} == {new_layer.object_id}
    assert new_layer.last_saved_state_id != first_state
    assert saved[new_layer.object_id] == {first_state, new_layer.last_saved_state_id}
    assert late.state_id == late_state and loaded_base.state_id == base_state
    # The histories say which node trained, on what and from which state; frozen nodes record nothing
    history = load_node_history(new_layer.object_id, parts_dir=tmp_path)
    assert history.parent is not None and history.parent.state_id == first_state
    assert (history.total_tokens, history.training[0].sources, history.training[0].steps) == (tokens, ("synthetic",), 3)
    assert [state.state_id for state, _ in node_lineage(new_layer.object_id, parts_dir=tmp_path)] == [
        new_layer.last_saved_state_id,
        first_state,
    ]
    for key, node in loaded_base.nodes.items():
        assert load_node_history(node.object_id, parts_dir=tmp_path).total == (), key

    # Each network loads again with its own outputs
    trained = load_network(early_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(trained, input_ids), _logits(early, input_ids))
    assert torch.equal(_logits(load_network(late_id, parts_dir=tmp_path).eval(), input_ids), expected)
    assert torch.equal(_logits(load_network(base.object_id, parts_dir=tmp_path).eval(), input_ids), expected)


@pytest.mark.parametrize("extension", ["deepened", "mixtures", "sharing_mixtures"])
def test_an_extended_model_generates_with_a_key_value_cache_as_without(extension: str, tmp_path: Path) -> None:
    base, _, config = _published_model(tmp_path)
    prompts = torch.randint(0, config["vocab_size"], (2, 4), generator=torch.Generator().manual_seed(3))
    pad_mask = torch.tensor([[False] * 4, [False, False, True, True]])
    base_tokens, _ = generate(base, prompts, pad_mask=pad_mask, max_new_tokens=5)
    if extension == "deepened":
        network = _deepened(base, "llama_early", after="text_encoder_0")
    else:
        network = _with_mixtures(base, "llama_mixtures", share_layer=extension == "sharing_mixtures")
        for key in STACK:
            _unfreeze_mixture(network, key)
    # Trained, so that the new nodes add to the outputs
    _train(network)
    network = load_network(network.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()

    tokens, _ = generate(network, prompts, pad_mask=pad_mask, max_new_tokens=5)
    uncached, _ = generate(network, prompts, pad_mask=pad_mask, max_new_tokens=5, use_cache=False)

    assert torch.equal(tokens, uncached)
    # The tokens are those of the whole sequence run again for each of them
    for row, length in enumerate([4, 2]):
        sequence = prompts[row : row + 1, :length]
        for _ in range(5):
            best = _logits(network, sequence)[0, -1].topk(2)
            # Greedy tokens compare only where more than rounding decides between the best two
            assert best.values[0] - best.values[1] > 1e-3
            sequence = torch.cat((sequence, best.indices[:1, None]), dim=1)
        assert tokens[row].tolist() == sequence[0, length:].tolist()
    # The extension generates something else by now, and the model what it generated before
    assert not torch.equal(tokens, base_tokens)
    assert torch.equal(generate(base, prompts, pad_mask=pad_mask, max_new_tokens=5)[0], base_tokens)


def test_a_deepened_extension_exports_a_state_dict_that_a_deeper_llama_loads(tmp_path: Path) -> None:
    base, weights, config = _published_model(tmp_path)
    early = _deepened(base, "llama_early", after="text_encoder_0")
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    deeper_config = {**config, "num_hidden_layers": 3}

    # At zero output: the layers in the order they run, the new one between the model's two
    exported = llama_state_dict(early)
    assert set(exported) == set(_random_weights(deeper_config))
    assert not exported["model.layers.1.self_attn.o_proj.weight"].any()
    assert not exported["model.layers.1.mlp.down_proj.weight"].any()
    for name in ("self_attn.q_proj.weight", "mlp.up_proj.weight", "input_layernorm.weight"):
        assert torch.equal(exported[f"model.layers.0.{name}"], weights[f"model.layers.0.{name}"])
        assert torch.equal(exported[f"model.layers.2.{name}"], weights[f"model.layers.1.{name}"])
    assert not any(tensor.requires_grad for tensor in exported.values())
    torch.testing.assert_close(_reference_logits(exported, deeper_config, input_ids), _logits(base, input_ids))

    # Trained, saved and loaded: a plain Llama of three layers computes what the extension computes
    _train(early)
    loaded = load_network(early.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()
    exported = llama_state_dict(loaded)
    deeper = build_llama_lm(exported, **deeper_config).eval()
    assert torch.equal(_logits(deeper, input_ids), _logits(loaded, input_ids))
    torch.testing.assert_close(_reference_logits(exported, deeper_config, input_ids), _logits(loaded, input_ids))
    assert not torch.allclose(_logits(loaded, input_ids), _logits(base, input_ids))


def test_mixtures_of_the_feed_forward_layers_keep_the_logits_and_save_beside_the_model(tmp_path: Path) -> None:
    base, weights, config = _published_model(tmp_path)
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    expected = _logits(base, input_ids)
    base_states = _saved_states(tmp_path)
    base_refs = _node_refs(tmp_path, base)

    mixtures = _with_mixtures(base, "llama_mixtures")
    deepened = _deepened(base, "llama_early", after="text_encoder_0")

    # The experts are copies of the feed-forward layers, and the weights they are mixed with add up to one
    torch.testing.assert_close(_logits(mixtures, input_ids), expected, rtol=0, atol=ROUNDING)
    assert torch.equal(_logits(base, input_ids), expected)
    # At every position that is not padding: a mixture gives padding zero output, where a dense layer computes one
    padded, padded_expected = _logits(mixtures, input_ids, PAD_MASK), _logits(base, input_ids, PAD_MASK)
    torch.testing.assert_close(padded[~PAD_MASK], padded_expected[~PAD_MASK], rtol=0, atol=ROUNDING)
    assert not torch.allclose(padded[PAD_MASK], padded_expected[PAD_MASK], atol=ROUNDING)
    layers = [cast(CausalEncoderLayer, mixtures.nodes[key]) for key in STACK]
    for layer, key in zip(layers, STACK, strict=True):
        mixture = layer.ffn_node
        assert isinstance(mixture, SparseTopKMoELayerNode) and layer is not base.nodes[key]
        gate_up = (
            weights[f"model.layers.{key[-1]}.mlp.gate_proj.weight"],
            weights[f"model.layers.{key[-1]}.mlp.up_proj.weight"],
        )
        for expert in mixture.expert_nodes:
            assert isinstance(expert, FFNExpertNode)
            assert torch.equal(cast(Any, expert.model).gate_up_proj.weight, torch.cat(gate_up))
    # What is copied from the frozen model stays frozen; the routers are new and train
    routers = {
        id(parameter)
        for layer in layers
        for parameter in cast(
            torch.nn.Module, cast(SparseTopKMoELayerNode, layer.ffn_node).gating_node.model
        ).parameters()
    }
    assert _trainable(mixtures) == routers and not _trainable(base)
    # The layout is no longer Llama's, and the export says which layer stands in the way
    with pytest.raises(
        ValueError,
        match="Network 'llama_mixtures' is not in Llama's layout: 'text_encoder_0' must be a pre-norm "
        "CausalEncoderLayer with RMS norms, rotary positions and a gated feed-forward layer of its own",
    ):
        llama_state_dict(mixtures)

    mixtures.save(parts_dir=tmp_path)
    deepened.save(parts_dir=tmp_path)

    # On disk: the nodes the extension took over once, and its layers, mixtures, routers and experts as new nodes
    states = _saved_states(tmp_path)
    assert {object_id: states[object_id] for object_id in base_states} == base_states
    refs = _node_refs(tmp_path, mixtures)
    kept = [key for key in base_refs if key not in STACK]
    assert {key: refs[key] for key in kept} == {key: base_refs[key] for key in kept}
    assert all(refs[key][0] != base_refs[key][0] for key in STACK)
    new_nodes = {visit.node.object_id for visit in walk_child_nodes(layers)}
    assert len(new_nodes) == len(STACK) * (2 + 1 + 3)
    assert set(states) - set(base_states) == new_nodes | {deepened.nodes["extra"].object_id}

    # Loaded with the other extension, both hold the nodes they took over from the model once
    node_cache: dict[str, Any] = {}
    loaded = load_network(mixtures.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    loaded_deepened = load_network(deepened.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    assert all(loaded.nodes[key] is loaded_deepened.nodes[key] for key in kept)
    assert all(loaded.nodes[key] is not loaded_deepened.nodes[key] for key in STACK)
    assert torch.equal(_logits(loaded, input_ids), _logits(mixtures, input_ids))
    assert torch.equal(_logits(loaded_deepened, input_ids), expected)
    assert len(_trainable(loaded)) == len(routers)

    # The experts train once they are unfrozen, and the model's weights stay the same bits
    loaded_base = load_network(base.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    base_weights = _weights(loaded_base)
    for key in STACK:
        _unfreeze_mixture(loaded, key)
    _train(loaded)
    assert not torch.allclose(_logits(loaded, input_ids), expected, atol=ROUNDING)
    assert all(torch.equal(tensor, base_weights[name]) for name, tensor in loaded_base.state_dict().items())
    assert torch.equal(_logits(loaded_deepened, input_ids), expected)
    loaded.save(parts_dir=tmp_path)
    saved = _saved_states(tmp_path)
    assert {object_id for object_id in saved if saved[object_id] != states[object_id]} == new_nodes
    reloaded = load_network(mixtures.object_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(reloaded, input_ids), _logits(loaded, input_ids))


def test_mixtures_that_share_their_layers_save_nothing_of_the_model_twice(tmp_path: Path) -> None:
    base, _, config = _published_model(tmp_path)
    input_ids = torch.randint(0, config["vocab_size"], (2, SEQ_LEN))
    expected = _logits(base, input_ids)
    base_states = _saved_states(tmp_path)
    base_refs = _node_refs(tmp_path, base)
    base_files = _weight_files(tmp_path)

    sharing = _with_mixtures(base, "llama_sharing", share_layer=True)

    # The layers compute with the model's attention and norms, so the logits are those of copies
    torch.testing.assert_close(_logits(sharing, input_ids), expected, rtol=0, atol=ROUNDING)
    assert torch.equal(_logits(base, input_ids), expected)
    layers = [cast(CausalEncoderLayer, sharing.nodes[key]) for key in STACK]
    for layer, key in zip(layers, STACK, strict=True):
        shared = cast(CausalEncoderLayer, base.nodes[key])
        assert layer is not shared and layer.shared_layer is shared and layer.self_attn is shared.self_attn
        assert layer.child_nodes() == [layer.ffn_node, shared]
        assert not cast(torch.nn.Module, layer.model).state_dict()
    # Only the routers train; every weight of the network is there once
    routers = {
        id(parameter)
        for layer in layers
        for parameter in cast(
            torch.nn.Module, cast(SparseTopKMoELayerNode, layer.ffn_node).gating_node.model
        ).parameters()
    }
    assert _trainable(sharing) == routers and not _trainable(base)
    parameters = list(sharing.parameters())
    assert len({id(parameter) for parameter in parameters}) == len(parameters)

    sharing.save(parts_dir=tmp_path)

    # On disk: the model's nodes in the states they were saved in, the routers' and experts' weights,
    # and for each layer a state without weights that refers to its mixture and to the model's layer
    states = _saved_states(tmp_path)
    assert {object_id: states[object_id] for object_id in base_states} == base_states
    new_nodes = {visit.node.object_id for visit in walk_child_nodes(layers)} - set(base_states)
    assert len(new_nodes) == len(STACK) * (2 + 1 + 3) and set(states) - set(base_states) == new_nodes
    # Weights lie under the digest of their contents: a router's, and once for the three experts
    # of a mixture the feed-forward weights they were copied from
    sharing_files = set(_weight_files(tmp_path)) - set(base_files)
    assert len(sharing_files) == len(STACK) * (1 + 1)
    for layer in layers:
        experts = cast(SparseTopKMoELayerNode, layer.ffn_node).expert_nodes
        assert len({node_weights_file(expert.object_id, parts_dir=tmp_path) for expert in experts}) == 1
    refs = _node_refs(tmp_path, sharing)
    kept = [key for key in base_refs if key not in STACK]
    assert {key: refs[key] for key in kept} == {key: base_refs[key] for key in kept}
    for layer, key in zip(layers, STACK, strict=True):
        state_path = tmp_path / ".nodes" / layer.object_id / "states" / cast(str, layer.last_saved_state_id)
        assert refs[key] == (layer.object_id, layer.last_saved_state_id)
        assert [path.name for path in state_path.iterdir()] == ["node.json"]
        manifest = json.loads((state_path / "node.json").read_text(encoding="utf-8"))
        assert "shared_layer" in manifest["requires"] and manifest["config"]["shares_layer"] is True
        child_refs = [(ref["object_id"], ref["state_id"]) for ref in manifest["config"]["child_node_refs"]]
        assert child_refs[-1] == base_refs[key] and len(child_refs) == 2

    # The same extension with copies of the layers writes their attention and norms a second time
    copied = _with_mixtures(base, "llama_copied")
    copied.save(parts_dir=tmp_path)
    # beside its routers' weights; its experts hold what the sharing extension's do, and add no file
    copied_files = set(_weight_files(tmp_path)) - set(base_files) - sharing_files
    copied_layers = [cast(CausalEncoderLayer, copied.nodes[key]) for key in STACK]
    layer_files = {cast(Path, node_weights_file(layer.object_id, parts_dir=tmp_path)) for layer in copied_layers}
    assert len(layer_files) == len(STACK) and layer_files < copied_files
    assert len(copied_files - layer_files) == len(STACK)
    assert all(path.stat().st_size > 0 for path in layer_files)

    # Loaded with the model in one cache, the layers share the model's own layers, held once in memory
    node_cache: dict[str, Any] = {}
    loaded = load_network(sharing.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    loaded_base = load_network(base.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
    assert all(loaded.nodes[key] is loaded_base.nodes[key] for key in kept)
    for key in STACK:
        assert cast(CausalEncoderLayer, loaded.nodes[key]).shared_layer is loaded_base.nodes[key]
    assert torch.equal(_logits(loaded, input_ids), _logits(sharing, input_ids))
    assert torch.equal(_logits(loaded_base, input_ids), expected)
    assert len(_trainable(loaded)) == len(routers) and not _trainable(loaded_base)
    # Loaded alone, it brings the model's layers with it
    assert torch.equal(
        _logits(load_network(sharing.object_id, parts_dir=tmp_path).eval(), input_ids), _logits(sharing, input_ids)
    )
    # One checkpoint of the model and the extension adds no node state
    states = _saved_states(tmp_path)
    checkpoint_id = save_checkpoint(
        name="llama_sharing", networks={"base": base, "sharing": sharing}, parts_dir=tmp_path
    )
    assert _saved_states(tmp_path) == states
    networks = load_checkpoint(checkpoint_id, parts_dir=tmp_path).networks
    for key in STACK:
        assert cast(CausalEncoderLayer, networks["sharing"].nodes[key]).shared_layer is networks["base"].nodes[key]

    # Only the mixtures train: the model's weights stay the same bits and its states the same states
    base_weights = _weights(loaded_base)
    for key in STACK:
        _unfreeze_mixture(loaded, key)
    mixtures = [cast(SparseTopKMoELayerNode, cast(CausalEncoderLayer, loaded.nodes[key]).ffn_node) for key in STACK]
    mixture_weights = {
        id(parameter) for mixture in mixtures for parameter in cast(torch.nn.Module, mixture.model).parameters()
    }
    assert _trainable(loaded) == mixture_weights
    _train(loaded)
    assert not torch.allclose(_logits(loaded, input_ids), expected, atol=ROUNDING)
    assert all(torch.equal(tensor, base_weights[name]) for name, tensor in loaded_base.state_dict().items())
    assert all(parameter.grad is None for parameter in loaded_base.parameters())
    assert torch.equal(_logits(loaded_base, input_ids), expected)
    loaded.save(parts_dir=tmp_path)
    saved = _saved_states(tmp_path)
    assert {object_id for object_id in saved if saved[object_id] != states[object_id]} == new_nodes
    assert _node_refs(tmp_path, loaded_base) == base_refs
    for key, node in loaded_base.nodes.items():
        assert load_node_history(node.object_id, parts_dir=tmp_path).total == (), key
    reloaded = load_network(sharing.object_id, parts_dir=tmp_path).eval()
    assert torch.equal(_logits(reloaded, input_ids), _logits(loaded, input_ids))
    assert torch.equal(_logits(load_network(base.object_id, parts_dir=tmp_path).eval(), input_ids), expected)


def test_low_rank_adapters_and_a_new_layer_extend_one_saved_copy_of_the_model(tmp_path: Path) -> None:
    base, _, _ = _published_model(tmp_path)
    input_ids = torch.randint(0, LLAMA["vocab_size"], (2, SEQ_LEN))
    expected = _logits(base, input_ids, PAD_MASK)
    base_states = _saved_states(tmp_path)
    base_weights = _weights(base)

    # Two extensions of the model: low-rank adapters on its layers, and a new layer
    adapted = _extension(base, "adapted")
    adapters = add_lora_adapters(adapted, rank=2, alpha=4.0, generator=torch.Generator().manual_seed(0))
    deepened = _deepened(base, "deepened", after="text_encoder_0")
    assert torch.equal(_logits(adapted, input_ids, PAD_MASK), expected)
    assert set(adapted.nodes) - set(base.nodes) == {node.name for node in adapters}

    # Only the factors train. The layers are the model's own, so every network over them computes
    # with the adapters while they are switched on, and without them the model is as it was.
    _train(adapted)
    trained = _logits(adapted, input_ids, PAD_MASK)
    assert not torch.allclose(trained, expected, atol=ROUNDING)
    assert all(torch.equal(tensor, base_weights[name]) for name, tensor in base.state_dict().items())
    assert torch.equal(_logits(base, input_ids, PAD_MASK), trained)
    with adapters_disabled(adapted):
        assert torch.equal(_logits(base, input_ids, PAD_MASK), expected)
        assert torch.equal(_logits(deepened, input_ids, PAD_MASK), expected)

    # Saved into the model's directory, each extension adds its own nodes and no state of the model's
    adapted.save(parts_dir=tmp_path)
    deepened.save(parts_dir=tmp_path)
    states = _saved_states(tmp_path)
    assert all(states[object_id] == base_states[object_id] for object_id in base_states)
    new_nodes = {node.object_id for node in adapters} | {deepened.nodes["extra"].object_id}
    assert set(states) - set(base_states) == new_nodes
    base_refs = _node_refs(tmp_path, base)
    assert {key: ref for key, ref in _node_refs(tmp_path, adapted).items() if key in base_refs} == base_refs

    # Loaded with one cache, the three hold the model's nodes once, and the adapters are attached again
    node_cache: dict[str, Any] = {}
    loaded_base, loaded_adapted, loaded_deepened = (
        load_network(network.object_id, parts_dir=tmp_path, node_cache=node_cache).eval()
        for network in (base, adapted, deepened)
    )
    assert all(loaded_adapted.nodes[key] is node for key, node in loaded_base.nodes.items())
    assert torch.equal(_logits(loaded_adapted, input_ids, PAD_MASK), trained)
    with adapters_disabled(loaded_adapted):
        assert torch.equal(_logits(loaded_base, input_ids, PAD_MASK), expected)
        assert torch.equal(_logits(loaded_deepened, input_ids, PAD_MASK), expected)
