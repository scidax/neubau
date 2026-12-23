from __future__ import annotations

import threading

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from neubau import Network
from neubau.builders import (
    build_causal_body,
    build_encoder_body,
    build_sparse_top2_moe_ffn_node,
    build_sparse_topk_causal_encoder_population_nodes,
    build_sparse_topk_encoder_population_nodes,
)
from neubau.node_types import (
    DecoderLayer,
    EncoderLayer,
    FeedForwardBlock,
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    MultiTokenPredictionHeadNode,
    Node,
    OutputNode,
    ReLUNode,
    SoftmaxGatingNode,
    SparseTopKCausalEncoderPopulationLayerNode,
    SparseTopKEncoderPopulationLayerNode,
    SparseTopKMoELayerNode,
    TiedTokenProjectionNode,
)
from neubau.node_types.embeddings import EmbeddingNode
from neubau.utils import (
    _is_traced,
    clone_node_mapping,
    collect_parameter_sources,
    collect_unique_nodes,
    collect_unique_parameters,
    duplicate_network_object_ids,
    freeze_network,
    get_activation_module,
    make_causal_mask,
    validate_activation_name,
    walk_child_nodes,
)


def _network(name: str = "n") -> Network:
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "fc": FullyConnectedNode(name="fc", in_features=4, out_features=4),
        "relu": ReLUNode(name="relu"),
        "out": OutputNode(name="out"),
    }
    network = Network(name=name, nodes=nodes)
    network.link("x", "fc")
    network.link("fc", "relu")
    network.link("relu", "out")
    return network


def _moe_with_first_expert(name: str, expert: FFNExpertNode) -> SparseTopKMoELayerNode:
    return SparseTopKMoELayerNode(
        name=name,
        d_model=8,
        num_experts=2,
        gating_node=SoftmaxGatingNode(name=f"{name}_gate", d_model=8, num_experts=2),
        expert_nodes=[
            expert,
            FFNExpertNode(name=f"{name}_expert_1", d_model=8, d_ff=16),
        ],
    )


def test_causal_mask_shape_dtype_device() -> None:
    mask = make_causal_mask(4, device=torch.device("cpu"))
    assert mask.shape == (4, 4)
    assert mask.dtype == torch.bool
    assert mask.device.type == "cpu"
    assert mask[0, 1]
    assert not mask[1, 0]


def test_standalone_node_to_moves_child_modules() -> None:
    mtp_embedding = EmbeddingNode(name="mtp_embedding", vocab_size=16, d_model=8)
    mtp_head = MultiTokenPredictionHeadNode(
        name="mtp_head",
        embedding_node=mtp_embedding,
        d_model=8,
        adapter_hidden_dim=16,
    )
    tied_embedding = EmbeddingNode(name="tied_embedding", vocab_size=16, d_model=8)
    tied_head = TiedTokenProjectionNode(name="tied_head", embedding_node=tied_embedding, d_model=8)

    mtp_head.to(torch.device("meta"))
    tied_head.to(torch.device("meta"))

    assert mtp_head.model is not None
    assert next(mtp_head.model.parameters()).device.type == "meta"
    assert mtp_embedding.model is not None
    assert next(mtp_embedding.model.parameters()).device.type == "meta"
    assert tied_embedding.model is not None
    assert next(tied_embedding.model.parameters()).device.type == "meta"


def test_collect_unique_nodes_preserves_first_seen_order() -> None:
    network = _network()
    nodes = collect_unique_nodes([network])
    assert [node.name for node in nodes] == ["x", "fc", "relu", "out"]


def test_collect_unique_nodes_requires_execution_order() -> None:
    network = Network(name="unlinked", nodes={"x": InputNode(name="x", schema=[4])})
    with pytest.raises(ValueError):
        collect_unique_nodes([network])


def test_collect_parameter_sources_excludes_non_trainable() -> None:
    network = _network()
    sources = collect_parameter_sources(collect_unique_nodes([network]))
    # Only the FullyConnectedNode carries trainable parameters.
    assert [source.node.name for source in sources] == ["fc"]


def test_collect_unique_parameters_dedups_shared() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "in_a": InputNode(name="in_a", schema=[4]),
        "in_b": InputNode(name="in_b", schema=[4]),
        "shared": shared,
        "out_a": OutputNode(name="out_a"),
        "out_b": OutputNode(name="out_b"),
    }
    net_a = Network(name="a", nodes=nodes)
    net_a.link("in_a", "shared")
    net_a.link("shared", "out_a")
    net_b = Network(name="b", nodes=nodes)
    net_b.link("in_b", "shared")
    net_b.link("shared", "out_b")

    params = collect_unique_parameters([net_a, net_b])
    ids = [id(p) for p in params]
    assert len(ids) == len(set(ids))
    assert shared.model is not None
    assert len(params) == len(list(shared.model.parameters()))


def test_duplicate_network_object_ids_reuses_cache_for_shared_nodes() -> None:
    shared = FullyConnectedNode(name="shared", in_features=4, out_features=4)
    nodes = {
        "x": InputNode(name="x", schema=[4]),
        "shared": shared,
        "out": OutputNode(name="out"),
    }
    network = Network(name="dup", nodes=nodes)
    network.link("x", "shared")
    network.link("shared", "out")

    old_ids = {key: node.object_id for key, node in network.nodes.items()}
    duplicate_network_object_ids(network)
    for key, node in network.nodes.items():
        assert node.object_id != old_ids[key]


def test_duplicate_recurses_into_child_nodes() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2)
    network = Network(
        name="net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "moe": moe,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "moe")
    network.link("moe", "out")

    original_child_ids = {expert.object_id for expert in moe.expert_nodes}
    original_child_ids.add(moe.gating_node.object_id)

    duplicate_network_object_ids(network)

    new_child_ids = {expert.object_id for expert in moe.expert_nodes}
    new_child_ids.add(moe.gating_node.object_id)
    # Every child received a fresh object id and cleared its saved-state marker.
    assert original_child_ids.isdisjoint(new_child_ids)
    for expert in moe.expert_nodes:
        assert expert.last_saved_state_id is None


def test_duplicate_preserves_shared_child_identity() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = _moe_with_first_expert("moe_a", shared_expert)
    moe_b = _moe_with_first_expert("moe_b", shared_expert)

    network = Network(
        name="net",
        nodes={
            "x": InputNode(name="x", schema=[5, 8]),
            "moe_a": moe_a,
            "moe_b": moe_b,
            "out": OutputNode(name="out"),
        },
    )
    duplicate_network_object_ids(network)
    assert moe_a.expert_nodes[0] is moe_b.expert_nodes[0]
    assert moe_a.expert_nodes[0].object_id == moe_b.expert_nodes[0].object_id


def test_shared_child_single_parameter_source() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = _moe_with_first_expert("moe_a", shared_expert)
    moe_b = _moe_with_first_expert("moe_b", shared_expert)

    sources = collect_parameter_sources([moe_a, moe_b])
    shared_sources = [s for s in sources if s.node is shared_expert]
    assert len(shared_sources) == 1
    # No duplicate Parameter across the assembled per-node optimiser groups.
    all_param_ids = [id(p) for s in sources for p in s.params]
    assert len(all_param_ids) == len(set(all_param_ids))


def test_walk_child_nodes_is_cycle_safe_and_deduplicates_identity() -> None:
    class ChildNode(Node):
        def __init__(self, name: str) -> None:
            super().__init__(name=name)
            self.children: list[Node] = []

        def child_nodes(self) -> list[Node]:
            return self.children

    parent = ChildNode("parent")
    child = ChildNode("child")
    parent.children = [child, child]
    child.children = [parent]

    visits = list(walk_child_nodes([parent]))

    assert [visit.node for visit in visits] == [parent, child]
    assert visits[1].parent_node is parent
    assert visits[1].child_path == (0,)


def test_freeze_network_reaches_standalone_tied_embedding_child() -> None:
    embedding = EmbeddingNode(name="embedding", vocab_size=8, d_model=4)
    head = TiedTokenProjectionNode(name="head", embedding_node=embedding, d_model=4)
    network = Network(
        name="standalone_tie",
        nodes={
            "x": InputNode(name="x", schema=[2, 4]),
            "head": head,
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "head")
    network.link("head", "out")

    assert network.device == torch.device("cpu")
    freeze_network(network)
    assert embedding.model is not None
    assert all(not parameter.requires_grad for parameter in embedding.model.parameters())


def test_network_device_uses_model_less_node_override() -> None:
    class DeviceNode(Node):
        @property
        def device(self) -> torch.device:
            return torch.device("meta")

    network = Network(
        name="custom_device",
        nodes={
            "x": InputNode(name="x", schema=[4]),
            "custom": DeviceNode(name="custom"),
            "out": OutputNode(name="out"),
        },
    )
    network.link("x", "custom")
    network.link("custom", "out")

    assert network.device == torch.device("meta")


def test_gelu_tanh_activation_is_pytorchs_tanh_approximation() -> None:
    x = torch.linspace(-6.0, 6.0, steps=121)
    activation = get_activation_module("gelu_tanh")

    assert isinstance(activation, torch.nn.GELU)
    assert activation.approximate == "tanh"
    assert torch.equal(activation(x), torch.nn.GELU(approximate="tanh")(x))
    assert not torch.equal(activation(x), get_activation_module("gelu")(x))
    assert validate_activation_name("gelu_tanh") == "gelu_tanh"


def test_unknown_activation_names_are_rejected_with_the_supported_names() -> None:
    expected = r"activation must be one of \['relu', 'gelu', 'gelu_tanh', 'silu'\], got 'swish'"
    with pytest.raises(ValueError, match=expected):
        validate_activation_name("swish")
    with pytest.raises(ValueError, match=expected):
        get_activation_module("swish")
    with pytest.raises(ValueError, match=expected):
        build_causal_body(d_model=8, num_heads=2, d_ff=16, num_encoder_layers=1, activation="swish")


def test_silu_is_the_activation_of_gated_feed_forward_layers() -> None:
    x = torch.linspace(-4, 4, 9)
    activation = get_activation_module("silu")
    assert isinstance(activation, torch.nn.SiLU)
    torch.testing.assert_close(activation(x), x * torch.sigmoid(x))
    assert validate_activation_name("silu") == "silu"


def _is_tanh_gelu(module: torch.nn.Module) -> bool:
    return isinstance(module, torch.nn.GELU) and module.approximate == "tanh"


def test_every_activation_option_accepts_gelu_tanh() -> None:
    options = {"d_model": 8, "d_ff": 16, "activation": "gelu_tanh"}
    feed_forward = FeedForwardBlock(name="feed_forward", **options)
    encoder = EncoderLayer(name="encoder", num_heads=2, **options)
    decoder = DecoderLayer(name="decoder", num_heads=2, **options)
    expert = FFNExpertNode(name="expert", **options)
    population = SparseTopKEncoderPopulationLayerNode(name="population", num_heads=2, num_experts=2, **options)
    causal_population = SparseTopKCausalEncoderPopulationLayerNode(
        name="causal_population", num_heads=2, num_experts=2, **options
    )
    assert feed_forward.model is not None and expert.model is not None
    hidden_activations = [
        feed_forward.model[1],
        encoder.ffn[1],
        decoder.ffn[1],
        expert.model[1],
        *(population_expert.ffn[1] for population_expert in population.expert_nodes),
        *(ffn_expert.model[1] for ffn_expert in causal_population.expert_nodes if ffn_expert.model is not None),
    ]
    assert len(hidden_activations) == 8
    assert all(_is_tanh_gelu(activation) for activation in hidden_activations)

    # The activation is saved with the node and restored from its configuration.
    for node in (feed_forward, encoder, decoder, expert, causal_population):
        config = node.to_persisted_config()
        assert config["activation"] == "gelu_tanh"
        assert type(node).from_persisted_config(name=node.name, payload=config).activation == "gelu_tanh"


def test_builders_accept_gelu_tanh() -> None:
    sizes = {"d_model": 8, "num_heads": 2, "d_ff": 16}
    body_layers = [
        *build_causal_body(num_encoder_layers=2, activation="gelu_tanh", **sizes)[:-1],
        *build_encoder_body(num_encoder_layers=2, activation="gelu_tanh", **sizes)[:-1],
    ]
    assert all(isinstance(layer, EncoderLayer) and _is_tanh_gelu(layer.ffn[1]) for layer in body_layers)

    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=2, activation="gelu_tanh")
    population_options = {"prefix": "p_", "num_layers": 1, "num_experts": 2, "activation": "gelu_tanh", **sizes}
    population_layers, _ = build_sparse_topk_encoder_population_nodes(**population_options)
    causal_population_layers, _ = build_sparse_topk_causal_encoder_population_nodes(**population_options)
    activations = [expert.model[1] for expert in moe.expert_nodes if expert.model is not None]
    for layer in population_layers:
        assert isinstance(layer, SparseTopKEncoderPopulationLayerNode)
        activations.extend(expert.ffn[1] for expert in layer.expert_nodes)
    for layer in causal_population_layers:
        assert isinstance(layer, SparseTopKCausalEncoderPopulationLayerNode)
        activations.extend(expert.model[1] for expert in layer.expert_nodes if expert.model is not None)
    assert len(activations) == 6
    assert all(_is_tanh_gelu(activation) for activation in activations)


def test_is_traced_holds_under_each_tracer_in_the_tracing_thread_only() -> None:
    seen: dict[str, bool] = {}

    def read_elsewhere(name: str) -> None:
        thread = threading.Thread(target=lambda: seen.__setitem__(name, _is_traced()))
        thread.start()
        thread.join()

    class Probe(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen[self.name] = _is_traced()
            read_elsewhere(f"{self.name}, elsewhere")
            return x + 1

    class Branch(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1 if _is_traced() else x - 1

    def backend(graph: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        read_elsewhere("compile, elsewhere")
        return graph.forward

    x = torch.randn(3)
    Probe("eager")(x)
    torch.export.export(Probe("export"), (x,), strict=False)
    make_fx(Probe("make_fx"))(x)
    make_fx(Probe("make_fx fake"), tracing_mode="fake")(x)
    with FakeTensorMode() as mode:
        Probe("fake mode")(mode.from_tensor(x))
    torch._dynamo.reset()
    compiled = torch.compile(Branch(), backend=backend, fullgraph=True)(x)
    exported = torch.export.export(Branch(), (x,), strict=True).module()(x)
    torch._dynamo.reset()

    assert seen == {
        "eager": False,
        "eager, elsewhere": False,
        "export": True,
        "export, elsewhere": False,
        "make_fx": True,
        "make_fx, elsewhere": False,
        "make_fx fake": True,
        "make_fx fake, elsewhere": False,
        "fake mode": True,
        "fake mode, elsewhere": False,
        "compile, elsewhere": False,
    }
    assert torch.equal(compiled, x + 1)
    assert torch.equal(exported, x + 1)
    assert torch.equal(Branch()(x), x - 1)


class _SharedTargetProbe:
    """Records the targets of the owners' shared attributes when deepcopy reaches it."""

    def __init__(self, owners: list[tuple[Node, str]]) -> None:
        """Watch the attribute ``name`` of each ``(owner, name)``."""

        self.owners = owners
        self.seen: list[list[object]] = []

    def __deepcopy__(self, memo: dict[int, object]) -> _SharedTargetProbe:
        """Record what the owners hold now, while their copy is under way."""

        self.seen.append([getattr(owner, name) for owner, name in self.owners])
        return self


def test_cloning_leaves_the_originals_shared_attributes_as_they_are_while_it_copies() -> None:
    mixture = build_sparse_top2_moe_ffn_node(name="moe", d_model=16, d_ff=32, num_experts=3)
    layer = EncoderLayer(name="layer", d_model=16, num_heads=4, d_ff=32, ffn_node=mixture)
    embedding = EmbeddingNode(name="embedding", vocab_size=20, d_model=16)
    head = TiedTokenProjectionNode(name="head", embedding_node=embedding, d_model=16)
    probe = _SharedTargetProbe([(layer, "ffn_node"), (head, "embedding_node")])
    # Attributes set last, so that deepcopy reaches them after the attributes it shares
    layer.probe = probe  # type: ignore[attr-defined]
    head.probe = probe  # type: ignore[attr-defined]

    layer_copy = layer.clone()
    head_copy = head.clone()
    group = clone_node_mapping({"embedding": embedding, "head": head})

    assert probe.seen and all(seen == [mixture, embedding] for seen in probe.seen)
    assert layer.ffn_node is mixture and head.embedding_node is embedding
    # A target outside the group stays shared; one inside it is copied with the group
    assert layer_copy.ffn_node is mixture and head_copy.embedding_node is embedding
    assert group["head"].embedding_node is group["embedding"] and group["embedding"] is not embedding
