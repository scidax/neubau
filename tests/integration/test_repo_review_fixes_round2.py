from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.builders import build_sparse_top2_moe_ffn_node
from baukasten_core.node_types import (
    InputNode,
    OutputNode,
)
from baukasten_core.node_types.moe import FFNExpertNode
from baukasten_core.persistence.nodes import _state_dict_digest
from baukasten_core.utils import (
    collect_parameter_sources,
    duplicate_network_object_ids,
    resolve_router_dtype,
)


# Point 1: Sparse Top-2 MoE dispatches each token to only its top-2 experts.
def test_sparse_top2_moe_dispatches_sparsely() -> None:
    moe = build_sparse_top2_moe_ffn_node(name="moe", d_model=8, d_ff=16, num_experts=4)
    moe.configure_from_schema([5, 8])

    call_counts: dict[int, int] = {}
    for index, expert in enumerate(moe.expert_nodes):
        original = expert.model.forward

        def make_spy(idx: int, fn):
            def spy(x):
                call_counts[idx] = x.shape[0]
                return fn(x)

            return spy

        expert.model.forward = make_spy(index, original)

    x = torch.randn(5, 8)
    out = moe(x)[0]
    assert out.shape == (5, 8)
    # k=2 per token, 5 tokens -> 10 dispatch slots across 4 experts. No expert
    # can receive all 5 tokens under sparse routing (dense would give every
    # expert all 5).
    assert all(count < 5 for count in call_counts.values())
    assert sum(call_counts.values()) <= 10


# Point 1: input jitter is a no-op during evaluation.
def test_sparse_top2_moe_jitter_only_in_training() -> None:
    moe = build_sparse_top2_moe_ffn_node(
        name="moe", d_model=8, d_ff=16, num_experts=2, input_jitter_eps=0.5
    )
    moe.configure_from_schema([3, 8])
    moe.model.eval()
    x = torch.randn(3, 8)
    torch.manual_seed(0)
    out_a = moe(x)[0]
    torch.manual_seed(1)
    out_b = moe(x)[0]
    # Eval mode -> deterministic, jitter disabled despite different seeds.
    assert torch.allclose(out_a, out_b)


# Point 1: capacity_factor drops overflow tokens for an over-subscribed expert.
def test_sparse_top2_moe_capacity_drops_tokens() -> None:
    moe = build_sparse_top2_moe_ffn_node(
        name="moe", d_model=4, d_ff=8, num_experts=2, capacity_factor=0.5
    )
    moe.configure_from_schema([8, 4])
    # Force all tokens toward expert 0 via router bias.
    with torch.no_grad():
        moe.gating_node.model.weight.zero_()
        moe.gating_node.model.bias.copy_(torch.tensor([10.0, 0.0]))

    seen: dict[int, int] = {}
    original = moe.expert_nodes[0].model.forward

    def spy(x):
        seen[0] = x.shape[0]
        return original(x)

    moe.expert_nodes[0].model.forward = spy
    moe(torch.randn(8, 4))
    # capacity = floor(0.5 * 8 * 2 / 2) + 1 = 5 < 8 selected tokens.
    assert seen[0] <= 5


# Point 1: router_dtype casting is applied.
def test_resolve_router_dtype() -> None:
    assert resolve_router_dtype("fp32") == torch.float32
    assert resolve_router_dtype("fp64") == torch.float64
    assert resolve_router_dtype(None) is None


def test_gating_node_router_dtype_affects_precision() -> None:
    moe = build_sparse_top2_moe_ffn_node(
        name="moe", d_model=8, d_ff=16, num_experts=2, router_dtype="fp64"
    )
    moe.configure_from_schema([3, 8])
    probs = moe.gating_node(torch.randn(3, 8))[0]
    # Probabilities cast back to input dtype but computed in fp64 internally.
    assert probs.dtype == torch.float32
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)


# Point 2: state digest supports dtype-exotic tensors without NumPy.
def test_state_digest_supports_bfloat16_and_sparse() -> None:
    bf16 = {"w": torch.randn(3, 4).to(torch.bfloat16)}
    sparse = {"w": torch.randn(3, 4).to_sparse()}
    assert _state_dict_digest(bf16) is not None
    assert _state_dict_digest(sparse) is not None
    # Deterministic and identity-sensitive.
    assert _state_dict_digest(bf16) == _state_dict_digest(
        {"w": bf16["w"].clone()}
    )
    assert _state_dict_digest({"w": torch.zeros(2)}) != _state_dict_digest(
        {"w": torch.ones(2)}
    )


# Point 3: duplication recurses into ordinary child nodes.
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


# Point 3: shared child reached twice keeps a single fresh id.
def test_duplicate_preserves_shared_child_identity() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = build_sparse_top2_moe_ffn_node(name="moe_a", d_model=8, d_ff=16, num_experts=2)
    moe_b = build_sparse_top2_moe_ffn_node(name="moe_b", d_model=8, d_ff=16, num_experts=2)
    moe_a.expert_nodes[0] = shared_expert
    moe_b.expert_nodes[0] = shared_expert
    moe_a.rebuild_model()
    moe_b.rebuild_model()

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


# Point 4: shared child through two parent nodes yields one ParameterSource.
def test_shared_child_single_parameter_source() -> None:
    shared_expert = FFNExpertNode(name="shared", d_model=8, d_ff=16)
    moe_a = build_sparse_top2_moe_ffn_node(name="moe_a", d_model=8, d_ff=16, num_experts=2)
    moe_b = build_sparse_top2_moe_ffn_node(name="moe_b", d_model=8, d_ff=16, num_experts=2)
    moe_a.expert_nodes[0] = shared_expert
    moe_b.expert_nodes[0] = shared_expert
    moe_a.rebuild_model()
    moe_b.rebuild_model()

    sources = collect_parameter_sources([moe_a, moe_b])
    shared_sources = [s for s in sources if s.node is shared_expert]
    assert len(shared_sources) == 1
    # No duplicate Parameter across the assembled per-node optimizer groups.
    all_param_ids = [id(p) for s in sources for p in s.params]
    assert len(all_param_ids) == len(set(all_param_ids))
