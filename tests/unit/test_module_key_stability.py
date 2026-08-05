from __future__ import annotations

import torch

from baukasten_core import Network
from baukasten_core.node_types import (
    CompositeNode,
    FFNExpertNode,
    FullyConnectedNode,
    InputNode,
    OutputNode,
)


def _inner_network(name: str, shared_expert: FFNExpertNode) -> Network:
    """Build an inner network wrapping a shared expert child instance."""

    return Network(
        name=name,
        nodes={
            f"{name}_in": InputNode(name=f"{name}_in", schema=[5, 8]),
            f"{name}_expert": shared_expert,
            f"{name}_out": OutputNode(name=f"{name}_out"),
        },
    )


def test_refresh_modules_keys_are_insertion_order_invariant() -> None:
    node_a = FullyConnectedNode(name="alpha", in_features=3, out_features=3)
    node_b = FullyConnectedNode(name="beta", in_features=3, out_features=3)
    node_c = FullyConnectedNode(name="gamma", in_features=3, out_features=3)

    forward = Network(name="net", nodes={"a": node_a, "b": node_b, "c": node_c})
    reversed_order = Network(name="net", nodes={"c": node_c, "b": node_b, "a": node_a})

    assert set(forward.state_dict().keys()) == set(reversed_order.state_dict().keys())


def test_shared_child_module_key_is_order_independent() -> None:
    # One expert instance shared by two composite roots. The state_dict path for
    # the shared module must not depend on which root is inserted first.
    shared_expert = FFNExpertNode(name="shared_expert", d_model=8, d_ff=16)
    composite_a = CompositeNode(
        name="composite_a",
        network=_inner_network("inner_a", shared_expert),
        input_node_names=["inner_a_in"],
        output_node_names=["inner_a_out"],
    )
    composite_b = CompositeNode(
        name="composite_b",
        network=_inner_network("inner_b", shared_expert),
        input_node_names=["inner_b_in"],
        output_node_names=["inner_b_out"],
    )

    forward = Network(name="net", nodes={"a": composite_a, "b": composite_b})
    reversed_order = Network(name="net", nodes={"b": composite_b, "a": composite_a})

    assert set(forward.state_dict().keys()) == set(reversed_order.state_dict().keys())


def test_state_dict_survives_sorted_reload_order() -> None:
    # Emulate persistence reload, which reconstructs self.nodes in sorted key
    # order. A strict load of the pre-reload state_dict must still succeed.
    shared_expert = FFNExpertNode(name="shared_expert", d_model=8, d_ff=16)
    composite_z = CompositeNode(
        name="composite_z",
        network=_inner_network("inner_z", shared_expert),
        input_node_names=["inner_z_in"],
        output_node_names=["inner_z_out"],
    )
    composite_a = CompositeNode(
        name="composite_a",
        network=_inner_network("inner_a", shared_expert),
        input_node_names=["inner_a_in"],
        output_node_names=["inner_a_out"],
    )

    # Insertion order differs from sorted order.
    original = Network(name="net", nodes={"z": composite_z, "a": composite_a})
    captured_state = original.state_dict()

    reloaded = Network(name="net", nodes=dict(sorted(original.nodes.items())))
    missing, unexpected = reloaded.load_state_dict(captured_state, strict=False)

    assert not missing
    assert not unexpected
