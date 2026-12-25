"""Low-rank adapters on the layers of a network.

:func:`add_lora_adapters` gives layers of a network adapters, as nodes of their own beside the
layers (see :mod:`neubau.node_types.lora` for the nodes, the slots and how a layer's weights use
the factors). The adapter nodes of one call are an adapter set, named by ``adapter``; a network
can hold several sets, and the functions here work on one of them or on all.

Since the adapters are nodes, NEUBAU's persistence keeps them: a network saved with adapters
loads with them attached, and the layers keep the state IDs they have without adapters, so
their weights are saved once. An adapter set is saved apart from its model as a network of its
nodes alone, ``Network("task", nodes={node.name: node for node in lora_nodes(network)})``, and
goes onto a model again with :func:`attach_lora_adapters`. Several sets are so kept beside one
copy of a model.

Which weights train is left to the training code: new adapters require gradients, and freezing
the rest of a network is ``network.requires_grad_(False)`` before they are added.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
import contextlib

import torch

from neubau.distributed import _is_sharded
from neubau.network import Network
from neubau.node_types.base_node import Node
from neubau.node_types.lora import LoRANode, _attached_adapters, _layer_slots, _resolve_slots, lora_slots
from neubau.node_types.transformer_blocks import EncoderLayer


def add_lora_adapters(
    network: Network,
    *,
    rank: int,
    alpha: float,
    layers: str | Iterable[str] | None = None,
    slots: str | Iterable[str] | None = None,
    adapter: str = "lora",
    generator: torch.Generator | None = None,
) -> list[LoRANode]:
    """Give layers of ``network`` low-rank adapters of ``rank`` and return their nodes, one per layer.

    Each adapted weight ``W`` is used as ``W + (alpha / rank) B A`` from then on. ``B`` starts at
    zero, so the network computes exactly what it did, and ``A`` is drawn from ``generator``, a
    CPU generator, by default PyTorch's global one, layer by layer in the order of the layers'
    keys and slot by slot. The factors are float32 parameters that require gradients, on the
    device of the weights they adapt.

    ``layers`` holds keys of ``network.nodes``; by default every node built with ``EncoderLayer``
    or ``CausalEncoderLayer`` gets adapters. ``slots`` holds slot names (see
    :func:`~neubau.node_types.lora.lora_slots`) and the groups ``"attention"`` and ``"ffn"``; by
    default every slot a layer has is adapted, which for a layer whose feed-forward part is a
    child node, such as a mixture of experts, are those of its attention. The node of a layer is
    named ``<layer name>_<adapter>`` and joins the network unlinked under that key. ``adapter``
    names the adapter set, so sets added by several calls need several names.

    A ``ValueError`` names what cannot be adapted and why, before the network changes: a node
    that is no such layer, a layer without attention of its own, a quantised layer, a slot the
    layer lacks, a name that a node of the network has already, and a sharded network.
    """

    # Validate inputs
    _refuse_sharded(network, "add_lora_adapters")
    if not isinstance(adapter, str) or not adapter:
        raise ValueError(f"adapter must be a non-empty name, got {adapter!r}")
    if layers is None:
        layer_keys = sorted(key for key, node in network.nodes.items() if isinstance(node, EncoderLayer))
        if not layer_keys:
            raise ValueError(
                f"Network '{network.name}' has no layers built with EncoderLayer or CausalEncoderLayer to adapt"
            )
    else:
        layer_keys = sorted({str(key) for key in ([layers] if isinstance(layers, str) else layers)})
        missing = [key for key in layer_keys if key not in network.nodes]
        if missing or not layer_keys:
            raise ValueError(f"Network '{network.name}' has no nodes {missing} to adapt; layers={layers!r}")
    slot_names = None if slots is None else [slots] if isinstance(slots, str) else list(slots)
    taken = {str(key) for key in network.nodes} | {str(node.name) for node in network.nodes.values()}
    selected: dict[str, list[str]] = {}
    for key in layer_keys:
        layer = network.nodes[key]
        selected[key] = _resolve_slots(layer, slot_names)
        node_name = f"{layer.name}_{adapter}"
        if node_name in taken:
            raise ValueError(
                f"Network '{network.name}' already has a node {node_name!r}: give the adapter set another "
                f"name than {adapter!r}"
            )

    # Build the nodes, which checks the rank and alpha, then change the network
    nodes = [
        LoRANode.for_layer(
            network.nodes[key],
            name=f"{network.nodes[key].name}_{adapter}",
            rank=rank,
            alpha=alpha,
            slots=selected[key],
            adapter=adapter,
            generator=generator,
        )
        for key in layer_keys
    ]
    _add_unlinked_nodes(network, nodes)
    for key, node in zip(layer_keys, nodes, strict=True):
        _attach_on_device(node, network.nodes[key])
    return nodes


def _add_unlinked_nodes(network: Network, nodes: list[LoRANode]) -> None:
    """Add ``nodes`` to ``network`` under their names, and keep the graph state that the network had worked out.

    Nodes without links change no execution order and no schema, so a network that was ready to
    run, or to be compiled, stays so.
    """

    ready = not network._structure_dirty
    network.add_nodes({str(node.name): node for node in nodes})
    if ready:
        network._update_graph_state(strict=True)


def attach_lora_adapters(network: Network, nodes: Iterable[Node] | None = None) -> list[LoRANode]:
    """Attach adapter nodes to the layers of ``network`` they adapt and return them, sorted by name.

    Without ``nodes`` these are the adapter nodes that the network holds, which is only needed
    for a network put together by hand: loading a network attaches them. With ``nodes``, such as
    those of an adapter set that was saved on its own, the nodes also join the network, unlinked
    and under their names, and move to the device of their layers.

    Each node goes to the node of the network that is named as its ``target``. A missing target,
    weights of other shapes than the node's, a name that another node of the network has and a
    sharded network raise ``ValueError`` before the network changes. Attaching a node that is
    attached already changes nothing.
    """

    # Validate inputs
    _refuse_sharded(network, "attach_lora_adapters")
    held = {id(node) for node in network.nodes.values()}
    if nodes is None:
        attaching = lora_nodes(network)
    else:
        given = list(nodes)
        strangers = [type(node).__name__ for node in given if not isinstance(node, LoRANode)]
        if strangers:
            raise ValueError(f"attach_lora_adapters takes LoRANode nodes, got {strangers}")
        attaching = [node for node in given if isinstance(node, LoRANode)]
    attaching = list({id(node): node for node in attaching}.values())
    new = [node for node in attaching if id(node) not in held]
    new_names = [str(node.name) for node in new]
    taken = {str(key) for key in network.nodes} | {str(node.name) for node in network.nodes.values()}
    clashing = sorted({name for name in new_names if name in taken or new_names.count(name) > 1})
    if clashing:
        raise ValueError(
            f"Network '{network.name}' cannot take adapter nodes named {clashing}: a node of the network, or "
            "another of the adapter nodes, has the name already"
        )
    targets: list[Node] = []
    for node in attaching:
        layer = _target_layer(network, node)
        if layer is None:
            raise ValueError(
                f"LoRA node {node.name!r} adapts {node.target!r}, which network '{network.name}' does not have"
            )
        node._slots_of(layer)
        targets.append(layer)

    # Change the network
    if new:
        _add_unlinked_nodes(network, new)
    for node, layer in zip(attaching, targets, strict=True):
        _attach_on_device(node, layer)
    return sorted(attaching, key=lambda node: str(node.name))


def _attach_on_device(node: LoRANode, layer: Node) -> None:
    """Move ``node`` to the device of the weights of ``layer`` that it adapts, then attach it."""

    slots = _layer_slots(layer)
    device = slots[next(iter(node.shapes))].weight.device
    if node.device != device:
        node.to(device)
    node.attach(layer)


def _target_layer(network: Network, node: LoRANode) -> Node | None:
    """Return the node of ``network`` that ``node`` adapts, the one named as its target, or None."""

    for candidate in network.nodes.values():
        if candidate is not node and str(candidate.name) == node.target:
            return candidate
    return None


def lora_nodes(network: Network, adapter: str | None = None) -> list[LoRANode]:
    """Return the adapter nodes of ``network``, those of the set ``adapter`` or of every set, in the order of their keys."""

    return [
        node
        for _, node in sorted(network.nodes.items())
        if isinstance(node, LoRANode) and (adapter is None or node.adapter == adapter)
    ]


def adapter_parameter_count(network: Network, adapter: str | None = None) -> int:
    """Return the number of parameters in the adapter nodes of ``network``, of one set or of all."""

    return sum(
        int(parameter.numel())
        for node in lora_nodes(network, adapter)
        if node.model is not None
        for parameter in node.model.parameters()
    )


def merge_lora_adapters(network: Network, adapter: str | None = None) -> int:
    """Fold the adapters of ``network`` that are switched on into the weights and return how many nodes were folded.

    Each adapted weight takes its update, ``W += (alpha / rank) B A``, and then the adapter is
    reset: ``B`` is zero and the adapter switched off, so the network computes the same as
    before, up to rounding, from its stored weights alone. The nodes stay in the network, ready
    to start anew (``node.reset_parameters()`` and ``node.set_enabled(True)``) or to be taken out
    with :func:`remove_lora_adapters`. Adapters that are switched off are left as they are, so
    folding twice, or a network without adapters, changes nothing. ``adapter`` limits the call
    to one adapter set. A sharded network is refused.
    """

    _refuse_sharded(network, "merge_lora_adapters")
    nodes = [node for node in lora_nodes(network, adapter) if node.enabled]
    layers = [_attached_layer(network, node) for node in nodes]
    for node, layer in zip(nodes, layers, strict=True):
        node.merge_into(layer)
    return len(nodes)


def _attached_layer(network: Network, node: LoRANode) -> Node:
    """Return the layer of ``network`` that ``node`` is attached to, or raise ``ValueError``."""

    layer = _target_layer(network, node)
    if layer is None or not node.attached_to(layer):
        raise ValueError(
            f"LoRA node {node.name!r} is not attached to a layer {node.target!r} of network '{network.name}': "
            "attach it first (attach_lora_adapters)"
        )
    return layer


def remove_lora_adapters(network: Network, adapter: str | None = None) -> list[LoRANode]:
    """Take the adapter nodes out of ``network``, off their layers, and return them.

    The layers compute from their stored weights afterwards, as before the adapters were added:
    fold the adapters in first (:func:`merge_lora_adapters`) to keep what they learnt in the
    weights. The returned nodes keep their factors, so a set that was taken out can be saved,
    or attached again later (:func:`attach_lora_adapters`), such as after another set. ``adapter``
    limits the call to one adapter set. A sharded network is refused.
    """

    _refuse_sharded(network, "remove_lora_adapters")
    removed = lora_nodes(network, adapter)
    if not removed:
        return []
    for node in removed:
        layer = _target_layer(network, node)
        if layer is not None:
            node.detach(layer)
    removed_ids = {id(node) for node in removed}
    # The nodes had no links, so the graph stays as the network worked it out
    network.nodes = {key: node for key, node in network.nodes.items() if id(node) not in removed_ids}
    network._refresh_modules()
    return removed


@contextlib.contextmanager
def adapters_disabled(network: Network, adapter: str | None = None) -> Iterator[None]:
    """Run ``network`` without its adapters while the context lasts, then switch them as they were.

    Inside, the layers compute from their stored weights, so the network is the model that the
    adapters were added to, such as the reference a fine-tuned model is compared with.
    ``adapter`` limits this to one adapter set. The switch is the adapters' own, not the
    thread's, and a compiled network is compiled once more for the other setting.
    """

    states = [(weight, weight.enabled) for node in lora_nodes(network, adapter) for weight in node.weights().values()]
    try:
        for weight, _ in states:
            weight.enabled = False
        yield
    finally:
        for weight, enabled in states:
            weight.enabled = enabled


def _refuse_sharded(network: Network, operation: str) -> None:
    """Raise ``ValueError`` if ``network`` is no network or is sharded, whose nodes and weights FSDP holds."""

    if not isinstance(network, Network):
        raise ValueError(f"network must be a Network, got {type(network).__name__}")
    if _is_sharded(network):
        raise ValueError(
            f"Network '{network.name}' is sharded, and {operation} changes nodes or weights that FSDP holds: "
            "call it before sharding the network (shard_network)"
        )


def _refuse_adapted(nodes: Iterable[Node], operation: str) -> None:
    """Raise ``ValueError`` if one of ``nodes`` or of their child nodes has low-rank adapters attached."""

    adapted = sorted({str(node.name) for node in nodes if _attached_adapters(node)})
    if adapted:
        raise ValueError(
            f"{operation} cannot change {adapted}, whose weights have low-rank adapters attached: fold them in "
            "(merge_lora_adapters) and take them out (remove_lora_adapters) first"
        )


def _refuse_parting_adapters(network: Network, kept: Iterable[Node]) -> None:
    """Raise ``ValueError`` if keeping only ``kept`` of the nodes of ``network`` parts a layer from its adapter nodes.

    A layer and the adapter nodes attached to it stay in a network together or leave it
    together: an adapter node without its layer would fit no node after loading, and a layer
    without its adapter nodes would lose their factors when it is saved.
    """

    kept_ids = {id(node) for node in kept}
    for node in lora_nodes(network):
        layer = _target_layer(network, node)
        if layer is None or not node.attached_to(layer):
            continue
        if (id(node) in kept_ids) != (id(layer) in kept_ids):
            raise ValueError(
                f"Network '{network.name}': the change would part layer {layer.name!r} from its low-rank "
                f"adapters in {node.name!r}; fold them in (merge_lora_adapters) and take them out "
                "(remove_lora_adapters) first, or keep the two together"
            )


__all__ = [
    "adapter_parameter_count",
    "adapters_disabled",
    "add_lora_adapters",
    "attach_lora_adapters",
    "lora_nodes",
    "lora_slots",
    "merge_lora_adapters",
    "remove_lora_adapters",
]
