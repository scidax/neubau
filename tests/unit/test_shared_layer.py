"""A layer that computes with the attention and norms of another layer, which it holds as a child node."""

from __future__ import annotations

import copy
from pathlib import Path
import pickle
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from neubau import (
    Network,
    add_attention_heads,
    add_lora_adapters,
    dense_to_moe,
    generate,
    insert_node,
    learned_to_rotary,
    load_network,
    load_node,
    post_norm_to_pre_norm,
    remove_lora_adapters,
    replace_ffn_node,
    replace_node,
    save_node,
    split_expert,
    widen_feed_forward,
    zero_output_layer,
)
from neubau.builders import build_sparse_top2_moe_ffn_node
from neubau.constants import NODE_PART_FORMAT_WITH_REQUIREMENTS
from neubau.factories import ModelFactorySpec, build_default_lm
from neubau.node_types import (
    CausalEncoderLayer,
    EncoderLayer,
    FeedForwardBlock,
    GroupedQueryAttention,
    PositionalEncodingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
)
from neubau.persistence.backend import DEFAULT_BACKEND
from neubau.persistence.gc import collect_unreachable_states
from neubau.persistence.nodes import compute_node_state_id, node_state_part_dir
from neubau.persistence.requirements import KNOWN_REQUIREMENTS
from neubau.quantization import quantize
from neubau.utils import collect_parameter_sources, deepcopy_network, make_causal_mask, walk_child_nodes

D_MODEL, HEADS, D_FF, SEQ = 8, 2, 16, 5
# Outputs of exact transformations agree up to float32 rounding
EXACT = 1e-5
SHARED = ("self_attn", "norm1", "norm2")
OPTIONS: dict[str, Any] = {"d_model": D_MODEL, "num_heads": HEADS, "d_ff": D_FF, "norm_first": True}
# The layer options of open models
OPEN_OPTIONS: dict[str, Any] = {
    "num_kv_heads": 1,
    "qk_norm": True,
    "rotary": True,
    "attention_bias": False,
    "norm": "rms",
    "gated_ffn": True,
    "ffn_bias": False,
    "activation": "silu",
}
SPEC = ModelFactorySpec(
    vocab_size=40,
    d_model=D_MODEL,
    num_heads=HEADS,
    d_ff=D_FF,
    num_encoder_layers=2,
    max_seq_len=12,
    norm_first=True,
    attention_dropout_p=0.0,
    ffn_dropout_p=0.0,
)
STACK = ("text_encoder_0", "text_encoder_1")


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def _eval(layer: EncoderLayer) -> EncoderLayer:
    for visit in walk_child_nodes([layer]):
        if visit.node.model is not None:
            visit.node.model.eval()
    return layer


def _base(layer_type: type[EncoderLayer] = CausalEncoderLayer, name: str = "base", **options: Any) -> EncoderLayer:
    layer = layer_type(name, **{**OPTIONS, **options})
    # The uneven norm weights of a trained layer
    with torch.no_grad():
        for norm in (layer.norm1, layer.norm2):
            cast(Tensor, norm.weight).copy_(1 + 0.3 * torch.randn(D_MODEL))
    return _eval(layer)


def _sharing(base: EncoderLayer, name: str = "sharing", **options: Any) -> EncoderLayer:
    """A layer that shares ``base`` and has copies of its feed-forward weights, so both compute the same."""

    layer = type(base)(
        name, shared_layer=base, **{**type(base)._options_from_payload(base.to_persisted_config()), **options}
    )
    if layer.ffn_node is None:
        layer.ffn.load_state_dict(base.ffn.state_dict())
    return _eval(layer)


def _run(layer: EncoderLayer, x: Tensor | None = None) -> Tensor:
    x = torch.randn(3, SEQ, D_MODEL, generator=torch.Generator().manual_seed(1)) if x is None else x
    pad_mask = torch.zeros(3, SEQ, dtype=torch.bool)
    pad_mask[-1, -2:] = True
    arguments = (x, pad_mask, make_causal_mask(SEQ)) if isinstance(layer, CausalEncoderLayer) else (x, pad_mask)
    with torch.no_grad():
        return cast(Tensor, layer(*arguments)[0])


def _unpadded(outputs: Tensor) -> Tensor:
    # A mixture gives padding zero output, where feed-forward layers compute one
    return torch.cat((outputs[:-1].flatten(0, 1), outputs[-1, :-2]))


def _own_weights(layer: EncoderLayer) -> set[str]:
    return set(cast(torch.nn.Module, layer.model).state_dict())


def _lm() -> Network:
    return build_default_lm(SPEC).eval()


def _extension(base: Network, *, share_layer: bool = True) -> Network:
    """A network over the nodes of ``base`` whose layers route to mixtures of their feed-forward layers."""

    network = Network("extension", nodes=base.nodes, connections=base.connections, run_settings=base.run_settings)
    for key in STACK:
        result = dense_to_moe(network.nodes[key], num_experts=3, share_layer=share_layer)
        assert result.exact
        replace_node(network, key, result.node)
    return network.eval()


def _with_twin(base: Network) -> Network:
    """A network that runs the last layer of ``base`` and, after it, a layer that shares it."""

    network = Network("twins", nodes=base.nodes, connections=base.connections, run_settings=base.run_settings)
    twin = dense_to_moe(network.nodes[STACK[1]], num_experts=3, share_layer=True).node
    twin.name = "twin"
    insert_node(network, "twin", twin, after=STACK[1])
    return network.eval()


def _logits(network: Network, seed: int = 1) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    inputs = {
        "input_ids": torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len), generator=generator),
        "pad_mask": torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool),
        "causal_mask": make_causal_mask(SPEC.max_seq_len),
    }
    with torch.no_grad():
        return cast(Tensor, network(**inputs)["logits"])


def _manifest(parts_dir: Path, node: Any) -> dict[str, Any]:
    state_path = node_state_part_dir(parts_dir, node.object_id, node.last_saved_state_id)
    return cast(dict[str, Any], DEFAULT_BACKEND.read_manifest(path=state_path / "node.json"))


# The layer


@pytest.mark.parametrize(
    ("layer_type", "options"),
    [(EncoderLayer, {}), (CausalEncoderLayer, {}), (CausalEncoderLayer, OPEN_OPTIONS)],
    ids=["encoder", "causal", "open"],
)
def test_a_sharing_layer_computes_with_the_shared_layers_attention_and_norms(
    layer_type: type[EncoderLayer], options: dict[str, Any]
) -> None:
    base = _base(layer_type, **options)
    sharing = _sharing(base)

    # The modules are the shared layer's, and the layer's own module holds only what is left
    assert sharing.shared_layer is base and base.shared_layer is None
    assert all(getattr(sharing, name) is getattr(base, name) for name in SHARED)
    assert not any(name in vars(sharing) for name in SHARED)
    assert not any(name.startswith(SHARED) for name in _own_weights(sharing))
    assert _own_weights(sharing) == {name for name in _own_weights(base) if name.startswith("ffn.")}
    assert sharing.child_nodes() == [base] and sharing.shared_node_attribute_names() == ["ffn_node", "shared_layer"]
    assert sharing.device == base.device
    assert torch.equal(_run(sharing), _run(base))

    # The weights are shared, not copied: what changes them changes them for both layers
    with torch.no_grad():
        cast(Tensor, base.norm1.weight).mul_(1.5)
        base.self_attn.out_proj.weight.add_(0.1)
    assert torch.equal(_run(sharing), _run(base))


def test_a_sharing_layer_holds_its_feed_forward_node_before_the_shared_layer() -> None:
    base = _base()
    mixture = build_sparse_top2_moe_ffn_node(name="mixture", d_model=D_MODEL, d_ff=D_FF, num_experts=3)
    sharing = CausalEncoderLayer("sharing", ffn_node=mixture, shared_layer=base, **OPTIONS)

    assert sharing.child_nodes() == [mixture, base]
    assert _own_weights(sharing) == set()
    assert [visit.node.name for visit in walk_child_nodes([sharing])][-1] == "base"
    # Its own options that the modules do not hold stay its own
    post_norm = CausalEncoderLayer("post_norm", shared_layer=base, **{**OPTIONS, "norm_first": False, "d_ff": 4})
    assert not post_norm.norm_first and post_norm.d_ff == 4 and base.norm_first


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_heads": 4}, r"built with other options: num_heads=4 \(shared layer: 2\)"),
        ({"norm": "rms"}, r"norm='rms' \(shared layer: 'layer'\)"),
        ({"attention_dropout_p": 0.1}, r"attention_dropout_p=0.1 \(shared layer: 0.0\)"),
        ({"rotary": True}, r"rotary=True \(shared layer: False\)"),
    ],
)
def test_a_layer_shares_only_a_layer_built_with_its_attention_and_norm_options(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CausalEncoderLayer("sharing", shared_layer=_base(), **{**OPTIONS, **options})


def test_a_layer_shares_a_layer_that_has_its_own_attention_and_norms() -> None:
    base = _base()
    sharing = _sharing(base)

    with pytest.raises(ValueError, match="shared_layer must be an encoder layer, got FeedForwardBlock"):
        CausalEncoderLayer(
            "other", shared_layer=cast(Any, FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=D_FF)), **OPTIONS
        )
    for own in (base, sharing):
        with pytest.raises(
            ValueError, match=f"cannot share the attention and norms of '{own.name}', which are its own"
        ):
            base.share_layer(own)
    assert base.shared_layer is None and "self_attn" in vars(base)
    # A layer that shares one that shares another computes with the same modules
    behind = CausalEncoderLayer("behind", shared_layer=sharing, **OPTIONS)
    assert behind.self_attn is base.self_attn and behind.child_nodes() == [sharing]
    assert [visit.node.name for visit in walk_child_nodes([behind])] == ["behind", "sharing", "base"]
    # Population layers keep their own
    population = SparseTopKCausalEncoderPopulationLayerNode("population", num_experts=4, **OPTIONS)
    with pytest.raises(ValueError, match="cannot share another layer's attention and norms: its type keeps its own"):
        population.share_layer(base)
    assert not SparseTopKEncoderPopulationLayerNode._can_share_layer
    # A layer of another type can be shared, since the modules are the same
    mixed = EncoderLayer("mixed", shared_layer=base, **OPTIONS)
    assert mixed.self_attn is base.self_attn


def test_shared_attention_and_norms_cannot_be_assigned_and_unsharing_gives_the_layer_its_own() -> None:
    base = _base()
    sharing = _sharing(base)
    base.self_attn.in_proj_weight.requires_grad_(False)
    expected = _run(base)

    for name in SHARED:
        with pytest.raises(ValueError, match=f"shares its {name} with layer 'base'.*call unshare_layer\\(\\) first"):
            setattr(sharing, name, getattr(base, name))
    assert sharing.shared_layer is base

    sharing.unshare_layer()

    # Copies with the shared layer's weights, flags and modes, which the layer holds, trains and saves itself
    assert sharing.shared_layer is None and sharing.child_nodes() == []
    assert all(getattr(sharing, name) is not getattr(base, name) for name in SHARED)
    assert _own_weights(sharing) == _own_weights(base)
    assert not sharing.self_attn.in_proj_weight.requires_grad and sharing.self_attn.out_proj.weight.requires_grad
    assert not cast(torch.nn.Module, sharing.model).training and not sharing.self_attn.training
    assert torch.equal(_run(sharing), expected)
    with torch.no_grad():
        cast(Tensor, sharing.norm1.weight).mul_(2.0)
    assert torch.equal(_run(base), expected) and not torch.equal(_run(sharing), expected)
    sharing.norm1 = base.norm1
    # A layer with its own is left as it is
    modules = [getattr(base, name) for name in SHARED]
    base.unshare_layer()
    assert all(getattr(base, name) is module for name, module in zip(SHARED, modules, strict=True))


def test_share_layer_drops_a_layers_own_attention_and_norms() -> None:
    base = _base()
    layer = _base(name="layer")
    layer.ffn.load_state_dict(base.ffn.state_dict())
    assert not torch.equal(_run(layer), _run(base))

    layer.share_layer(base)

    assert layer.shared_layer is base and layer.child_nodes() == [base]
    assert not any(name.startswith(SHARED) for name in _own_weights(layer))
    assert not cast(torch.nn.Module, layer.model).training
    assert torch.equal(_run(layer), _run(base))
    with pytest.raises(ValueError, match="built with other options: num_heads=2"):
        layer.share_layer(_base(name="wider", num_heads=4))
    assert layer.shared_layer is base


def test_copies_of_a_sharing_layer_share_the_same_layer_and_deep_copies_copy_it() -> None:
    base = _base()
    sharing = _sharing(base)

    clone = cast(EncoderLayer, sharing.clone())
    assert clone.shared_layer is base and clone.self_attn is base.self_attn
    assert clone.object_id != sharing.object_id and clone.ffn is not sharing.ffn

    for copied in (copy.deepcopy(sharing), pickle.loads(pickle.dumps(sharing))):
        assert copied.shared_layer is not base and copied.shared_layer.name == "base"
        assert all(getattr(copied, name) is getattr(copied.shared_layer, name) for name in SHARED)
        assert torch.equal(_run(copied), _run(base))

    network = _extension(_lm())
    copied_network = deepcopy_network(network)
    for key in STACK:
        layer, copied_layer = (cast(EncoderLayer, each.nodes[key]) for each in (network, copied_network))
        assert copied_layer.shared_layer is not layer.shared_layer and copied_layer.shared_layer is not None
        assert copied_layer.self_attn is copied_layer.shared_layer.self_attn
    assert torch.equal(_logits(copied_network), _logits(network))


@pytest.mark.parametrize("build", [_extension, _with_twin], ids=["as_a_child_only", "run_by_the_network_too"])
def test_every_weight_of_a_network_with_sharing_layers_trains_once(build: Any) -> None:
    base = _lm()
    network = build(base)

    parameters = list(network.parameters())
    assert len({id(parameter) for parameter in parameters}) == len(parameters)
    assert len(network.state_dict()) == len(parameters)
    collected = [
        parameter for source in collect_parameter_sources(list(network.nodes.values())) for parameter in source.params
    ]
    assert len({id(parameter) for parameter in collected}) == len(collected) == len(parameters)
    # The shared layers' weights are among them, their unused feed-forward weights included
    for key in STACK:
        shared = cast(EncoderLayer, base.nodes[key])
        assert all(any(parameter is own for parameter in parameters) for own in cast(Any, shared.model).parameters())

    # Trained through the sharing layers, the attention of the shared ones gets the gradients
    network.train()
    logits = network(
        input_ids=torch.randint(0, SPEC.vocab_size, (2, SPEC.max_seq_len)),
        pad_mask=torch.zeros(2, SPEC.max_seq_len, dtype=torch.bool),
        causal_mask=make_causal_mask(SPEC.max_seq_len),
    )["logits"]
    logits.square().mean().backward()
    attention = cast(EncoderLayer, base.nodes[STACK[1]]).self_attn
    assert attention.out_proj.weight.grad is not None and float(attention.out_proj.weight.grad.abs().sum()) > 0


# Saving and loading


def test_a_sharing_layer_saves_no_attention_or_norm_weights_and_refers_to_the_shared_layers_state(
    tmp_path: Path,
) -> None:
    base = _base()
    base_state = save_node(base, parts_dir=tmp_path)
    mixture = build_sparse_top2_moe_ffn_node(name="mixture", d_model=D_MODEL, d_ff=D_FF, num_experts=3)
    sharing = _eval(CausalEncoderLayer("sharing", ffn_node=mixture, shared_layer=base, **OPTIONS))
    dense = _sharing(base, name="dense")
    plain_config = base.to_persisted_config()

    state_id = save_node(sharing, parts_dir=tmp_path)
    save_node(dense, parts_dir=tmp_path)

    # The shared layer keeps the state it was saved in, and the sharing layers refer to it
    assert base.last_saved_state_id == base_state == compute_node_state_id(base)
    assert "shares_layer" not in plain_config and sharing.to_persisted_config() == {
        **plain_config,
        "shares_layer": True,
    }
    manifest = _manifest(tmp_path, sharing)
    assert manifest["format"] == NODE_PART_FORMAT_WITH_REQUIREMENTS
    assert manifest["requires"] == ["shared_layer"] and "shared_layer" in KNOWN_REQUIREMENTS
    assert [(ref["object_id"], ref["state_id"]) for ref in manifest["config"]["child_node_refs"]] == [
        (mixture.object_id, mixture.last_saved_state_id),
        (base.object_id, base_state),
    ]
    # A layer around a mixture has no weights left to save, one with feed-forward layers only those
    state_path = node_state_part_dir(tmp_path, sharing.object_id, state_id)
    assert not (state_path / "weights.pt").exists()
    dense_path = node_state_part_dir(tmp_path, dense.object_id, cast(str, dense.last_saved_state_id))
    saved = torch.load(dense_path / "weights.pt", weights_only=True)
    assert set(saved) == _own_weights(dense) and all(name.startswith("ffn.") for name in saved)
    assert len(list((tmp_path / ".nodes" / base.object_id / "states").iterdir())) == 1

    # Loaded with one cache, the sharing layers hold one shared layer, the one that loads on its own
    node_cache: dict[str, Any] = {}
    loaded = _eval(cast(EncoderLayer, load_node(sharing.object_id, parts_dir=tmp_path, node_cache=node_cache)))
    loaded_dense = _eval(cast(EncoderLayer, load_node(dense.object_id, parts_dir=tmp_path, node_cache=node_cache)))
    loaded_base = load_node(base.object_id, parts_dir=tmp_path, node_cache=node_cache)
    assert loaded.shared_layer is loaded_base and loaded_dense.shared_layer is loaded_base
    assert loaded.self_attn is cast(EncoderLayer, loaded_base).self_attn
    assert isinstance(loaded.ffn_node, SparseTopKMoELayerNode) and loaded.child_nodes() == [
        loaded.ffn_node,
        loaded_base,
    ]
    assert loaded.state_id == state_id and loaded_base.state_id == base_state
    assert torch.equal(_run(loaded), _run(sharing)) and torch.equal(_run(loaded_dense), _run(base))
    # Saved again, nothing is written
    files = sorted(tmp_path.rglob("*.pt"))
    assert save_node(loaded, parts_dir=tmp_path) == state_id and sorted(tmp_path.rglob("*.pt")) == files


def test_a_shared_layers_state_is_kept_while_a_sharing_layers_state_refers_to_it(tmp_path: Path) -> None:
    base = _base()
    first = save_node(base, parts_dir=tmp_path)
    sharing = _sharing(base)
    sharing_state = save_node(sharing, parts_dir=tmp_path)
    expected = _run(sharing)

    # The shared layer changes and is saved without its earlier states
    with torch.no_grad():
        cast(Tensor, base.norm1.weight).mul_(1.5)
    second = save_node(base, parts_dir=tmp_path, keep_n_previous_states=0)
    collect_unreachable_states(tmp_path)

    states = {path.name for path in (tmp_path / ".nodes" / base.object_id / "states").iterdir()}
    assert states == {first, second}
    loaded = _eval(cast(EncoderLayer, load_node(sharing.object_id, parts_dir=tmp_path)))
    assert loaded.state_id == sharing_state and cast(EncoderLayer, loaded.shared_layer).state_id == first
    assert torch.equal(_run(loaded), expected)
    # In memory the sharing layer computes with the changed weights, and saved again it refers to their state
    assert not torch.equal(_run(sharing), expected)
    assert save_node(sharing, parts_dir=tmp_path) != sharing_state
    assert _manifest(tmp_path, sharing)["config"]["child_node_refs"][-1]["state_id"] == second


def test_a_saved_sharing_layer_needs_its_shared_layer() -> None:
    payload = _sharing(_base()).to_persisted_config()
    mixture = build_sparse_top2_moe_ffn_node(name="mixture", d_model=D_MODEL, d_ff=D_FF, num_experts=3)

    for children in ([], [mixture]):
        with pytest.raises(ValueError, match="was saved sharing a layer's attention and norms, but its saved children"):
            CausalEncoderLayer.from_persisted_storage(
                name="sharing", payload=payload, parts_dir=None, child_nodes=cast(Any, children)
            )


def test_a_network_of_sharing_layers_saves_loads_and_generates(tmp_path: Path) -> None:
    base = _lm()
    base.save(parts_dir=tmp_path)
    prompts = torch.randint(0, SPEC.vocab_size, (2, 4))
    for build in (_extension, _with_twin):
        network = build(base)
        # Trained, so that the mixtures add to the outputs
        for visit in walk_child_nodes(network.nodes.values()):
            if isinstance(visit.node, SparseTopKMoELayerNode):
                with torch.no_grad():
                    for parameter in cast(torch.nn.Module, visit.node.model).parameters():
                        parameter.add_(0.05 * torch.randn_like(parameter))

        loaded = load_network(network.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()
        assert torch.equal(_logits(loaded), _logits(network))

        # The cache holds keys and values for the layers that run, not for the shared layers behind them
        tokens, _ = generate(loaded, prompts, max_new_tokens=5)
        uncached, _ = generate(loaded, prompts, max_new_tokens=5, use_cache=False)
        assert torch.equal(tokens, uncached)


# What works on a sharing layer


def test_low_rank_adapters_on_a_sharing_layer_adapt_the_shared_attention(tmp_path: Path) -> None:
    base = _lm()
    network = _extension(base)
    expected, base_expected = _logits(network), _logits(base)
    layer = cast(EncoderLayer, network.nodes[STACK[0]])

    adapters = add_lora_adapters(network, rank=2, alpha=4.0, generator=torch.Generator().manual_seed(0))
    assert torch.equal(_logits(network), expected)
    for node in adapters:
        for weight in node.weights().values():
            torch.nn.init.normal_(weight.lora_b, std=0.1)

    # The attention is the shared layer's, so every layer that computes with it runs the adapters
    adapted = _logits(network)
    assert not torch.allclose(adapted, expected, atol=EXACT)
    assert not torch.allclose(_logits(base), base_expected, atol=EXACT)
    with pytest.raises(ValueError, match="cannot take copies of the shared layer's attention and norms while"):
        layer.unshare_layer()
    assert layer.shared_layer is base.nodes[STACK[0]]
    loaded = load_network(network.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()
    assert torch.equal(_logits(loaded), adapted)

    remove_lora_adapters(network)
    assert torch.equal(_logits(network), expected) and torch.equal(_logits(base), base_expected)
    layer.unshare_layer()
    assert torch.equal(_logits(network), expected)


def test_quantising_a_network_of_sharing_layers_quantises_the_shared_attention_once(tmp_path: Path) -> None:
    network = _extension(_lm())
    expected = _logits(network)

    quantised = quantize(network, bits=8)

    for key in STACK:
        layer = cast(EncoderLayer, quantised.nodes[key])
        shared = cast(EncoderLayer, layer.shared_layer)
        # MultiheadAttention gives way to attention that calls its quantised projections, in the shared layer
        assert isinstance(shared.self_attn, GroupedQueryAttention) and layer.self_attn is shared.self_attn
        assert "self_attn" not in vars(layer) and _own_weights(layer) == set()
        assert "quantization" in shared.to_persisted_config() or "quantization" in _saved_config(tmp_path, shared)
    torch.testing.assert_close(_logits(quantised), expected, rtol=0, atol=0.5)
    loaded = load_network(quantised.save(parts_dir=tmp_path), parts_dir=tmp_path).eval()
    assert torch.equal(_logits(loaded), _logits(quantised))


def _saved_config(parts_dir: Path, node: Any) -> dict[str, Any]:
    save_node(node, parts_dir=parts_dir)
    return cast(dict[str, Any], _manifest(parts_dir, node)["config"])


def test_a_network_counts_statistics_in_the_layers_it_runs_not_in_the_layers_they_share() -> None:
    base = _lm()
    network = _extension(base)
    layers = [cast(EncoderLayer, network.nodes[key]) for key in STACK]

    # A sharing layer has the name of the layer it shares, which the network does not run
    network.enable_statistics()
    network.train()
    _logits(network)
    statistics = network.statistics()

    assert set(statistics) == {name for key in STACK for name in (key, f"{key}_moe")}
    for layer in layers:
        shared = cast(EncoderLayer, layer.shared_layer)
        assert layer.statistics_enabled and not shared.statistics_enabled
        assert statistics[layer.name] == layer.statistics() and statistics[layer.name]["tokens"] == 2 * SPEC.max_seq_len

    # A network that runs the shared layer as well counts in both
    twins = _with_twin(_lm())
    twins.enable_statistics()
    twins.train()
    _logits(twins)
    assert {"twin", STACK[1]} <= set(twins.statistics())


# Transformations


def test_dense_to_moe_gives_the_mixture_to_a_layer_that_shares_the_layer() -> None:
    layer = _base()
    expected = _run(layer)

    # The same generator gives both mixtures the same router
    copied = dense_to_moe(layer, num_experts=3, generator=torch.Generator().manual_seed(1))
    shared = dense_to_moe(layer, num_experts=3, share_layer=True, generator=torch.Generator().manual_seed(1))

    assert shared.exact and copied.exact and shared.note == copied.note
    node, copy_node = cast(EncoderLayer, shared.node), cast(EncoderLayer, copied.node)
    # The copy holds the attention and the norms a second time; the sharing layer holds the mixture alone
    assert copy_node.shared_layer is None and copy_node.self_attn is not layer.self_attn
    assert _own_weights(copy_node) == {name for name in _own_weights(layer) if not name.startswith("ffn.")}
    assert node.shared_layer is layer and node.child_nodes() == [node.ffn_node, layer]
    assert _own_weights(node) == set() and isinstance(node.ffn_node, SparseTopKMoELayerNode)
    assert not cast(torch.nn.Module, node.model).training
    torch.testing.assert_close(_unpadded(_run(node)), _unpadded(expected), rtol=0, atol=EXACT)
    assert torch.equal(_run(node), _run(copy_node))
    # The layer is as it was
    assert layer.shared_layer is None and layer.ffn_node is None and torch.equal(_run(layer), expected)

    with pytest.raises(ValueError, match="share_layer=True needs an encoder layer.*got FeedForwardBlock 'ffn'"):
        dense_to_moe(FeedForwardBlock("ffn", d_model=D_MODEL, d_ff=D_FF), num_experts=3, share_layer=True)
    with pytest.raises(ValueError, match="share_layer must be"):
        dense_to_moe(layer, num_experts=3, share_layer=cast(Any, "yes"))


def test_transformations_of_the_feed_forward_part_keep_a_layer_sharing() -> None:
    base = _base()
    sharing = _sharing(base)

    # A sharing layer with feed-forward layers of its own: its copies share the same layer
    mixed = cast(EncoderLayer, dense_to_moe(sharing, num_experts=3, share_layer=True).node)
    assert mixed.shared_layer is base
    assert cast(EncoderLayer, dense_to_moe(sharing, num_experts=3).node).shared_layer is base
    wider = cast(EncoderLayer, widen_feed_forward(sharing, d_ff=2 * D_FF).node)
    assert wider.shared_layer is base and torch.allclose(_run(wider), _run(base), atol=EXACT)

    split = cast(EncoderLayer, split_expert(mixed, expert=0).node)
    assert split.shared_layer is base and len(cast(SparseTopKMoELayerNode, split.ffn_node).expert_nodes) == 4
    torch.testing.assert_close(_unpadded(_run(split)), _unpadded(_run(base)), rtol=0, atol=EXACT)

    network = Network("layers", nodes={"layer": mixed}, connections={})
    other = build_sparse_top2_moe_ffn_node(name="other", d_model=D_MODEL, d_ff=D_FF, num_experts=2)
    assert replace_ffn_node(network, cast(Any, mixed.ffn_node), other) == ["layer"]
    replaced = cast(EncoderLayer, network.nodes["layer"])
    assert replaced.ffn_node is other and replaced.shared_layer is base and replaced.child_nodes() == [other, base]


def test_transformations_of_attention_and_norms_give_a_sharing_layer_its_own() -> None:
    base = _base(norm_first=False)
    sharing = _sharing(base)
    weights = {name: tensor.clone() for name, tensor in cast(torch.nn.Module, base.model).state_dict().items()}
    expected = _run(base)

    grown = cast(EncoderLayer, add_attention_heads(sharing, num_heads=4).node)
    pre_norm = cast(EncoderLayer, post_norm_to_pre_norm([sharing])[0].node)
    positions = PositionalEncodingNode("positions", d_model=D_MODEL, max_len=SEQ, encoding="learned")
    rotary = cast(EncoderLayer, learned_to_rotary(positions, [sharing])[1][0].node)
    fresh = cast(EncoderLayer, zero_output_layer(_sharing(_base(), name="pre_norm"), name="fresh").node)

    for changed in (grown, pre_norm, rotary, fresh):
        assert changed.shared_layer is None and changed.child_nodes() == []
        assert all(name in vars(changed) and getattr(changed, name) is not getattr(base, name) for name in SHARED)
        assert {name.split(".")[0] for name in _own_weights(changed)} >= set(SHARED)
    assert grown.num_heads == 4 and torch.allclose(_run(grown), expected, atol=EXACT)
    assert pre_norm.norm_first and torch.equal(cast(Tensor, pre_norm.norm2.weight), cast(Tensor, base.norm1.weight))
    assert rotary.rotary and isinstance(rotary.self_attn, GroupedQueryAttention)
    # The layers that share go on as they were, with the shared layer's weights untouched
    assert sharing.shared_layer is base and torch.equal(_run(sharing), expected)
    assert all(torch.equal(tensor, weights[name]) for name, tensor in cast(Any, base.model).state_dict().items())
