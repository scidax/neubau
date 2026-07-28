from __future__ import annotations

import copy
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor


def get_value_pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalize a scalar or length-2 value to a pair."""

    if isinstance(value, (tuple, list)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def get_activation_module(name: str) -> torch.nn.Module:
    """Return a supported activation module."""

    if name == "relu":
        return torch.nn.ReLU()
    if name == "gelu":
        return torch.nn.GELU()
    raise ValueError(f"activation must be 'relu' or 'gelu', got {name!r}")


def validate_activation_name(name: Any) -> Literal["relu", "gelu"]:
    """Validate and return a supported activation name."""

    value = str(name)
    if value not in {"relu", "gelu"}:
        raise ValueError(f"activation must be 'relu' or 'gelu', got {value!r}")
    return value


def ensure_int_list(values: Sequence[int]) -> list[int]:
    """Convert a sequence of ints into a concrete list."""

    return [int(value) for value in values]


def resolve_router_dtype(name: str | None) -> torch.dtype | None:
    """Map a router-dtype name to a torch dtype, or None to keep input dtype."""

    if name is None:
        return None
    if name == "fp32":
        return torch.float32
    if name == "fp64":
        return torch.float64
    raise ValueError(f"router_dtype must be None, 'fp32', or 'fp64', got {name!r}")


def infer_schema(data_sample: Tensor) -> list[int]:
    """Infer a per-sample schema from a batch-shaped tensor."""

    return list(data_sample.shape[1:])


def model_param_count(model: torch.nn.Module | None) -> int:
    """Return the total parameter count for a module."""

    if model is None:
        return 0
    return sum(int(parameter.numel()) for parameter in model.parameters())


def snapshot_params(model: torch.nn.Module | None) -> dict[str, torch.Tensor]:
    """Return detached copies of a module's named parameters."""

    if model is None:
        return {}
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def normalize_device(device: torch.device | str | None) -> torch.device | None:
    """Normalize an optional device value."""

    if device is None:
        return None
    return device if isinstance(device, torch.device) else torch.device(device)


def make_causal_mask(tgt_len: int, *, device: torch.device | str | None = None) -> Tensor:
    """Return a boolean `(tgt_len, tgt_len)` causal attention mask."""

    length = int(tgt_len)
    if length <= 0:
        raise ValueError(f"tgt_len must be > 0, got {tgt_len}")
    return torch.triu(
        torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1
    )


@dataclass(frozen=True, slots=True)
class ParameterSource:
    """Parameters owned by one node, optionally through a parent node."""

    node: Any
    params: list[torch.nn.Parameter]
    named_params: list[tuple[str, torch.nn.Parameter]]
    parent_node: Any | None = None


def collect_unique_nodes(networks: Iterable[Any]) -> list[Any]:
    """Collect unique nodes from networks, preserving first encounter order."""

    network_list = list(networks)
    if not network_list:
        raise ValueError("No networks provided")

    seen_ids: set[int] = set()
    unique_nodes: list[Any] = []
    for network in network_list:
        if getattr(network, "execution_order", None) is None:
            raise ValueError(
                f"Network '{getattr(network, 'name', '<unnamed>')}' has no execution order"
            )
        for node_key in network.execution_order:
            node = network.nodes[node_key]
            if id(node) in seen_ids:
                continue
            seen_ids.add(id(node))
            unique_nodes.append(node)
    return unique_nodes


def collect_parameter_sources(nodes: Iterable[Any]) -> list[ParameterSource]:
    """Collect trainable parameter sources, expanding child nodes."""

    sources: list[ParameterSource] = []
    seen_sources: set[int] = set()
    visited_edges: set[tuple[int | None, int]] = set()

    def visit(node: Any, parent_node: Any | None) -> None:
        # Edge-keyed traversal still walks a shared node via every parent so all
        # descendants stay reachable, while source emission dedups per node id.
        edge_key = (id(parent_node) if parent_node is not None else None, id(node))
        if edge_key in visited_edges:
            return
        visited_edges.add(edge_key)

        child_nodes = list(node.child_nodes()) if hasattr(node, "child_nodes") else []
        include_own = (
            bool(node.include_own_parameters_with_children())
            if hasattr(node, "include_own_parameters_with_children")
            else True
        )
        collect_own = include_own or not child_nodes
        if collect_own:
            # Dedup by node identity only: a shared child reached through two
            # parents must yield a single ParameterSource so per-node optimizer
            # groups never contain duplicate parameters.
            if id(node) not in seen_sources:
                seen_sources.add(id(node))
                model = getattr(node, "model", None)
                if model is not None and bool(getattr(node, "trainable", False)):
                    params = list(model.parameters())
                    if params:
                        sources.append(
                            ParameterSource(
                                node=node,
                                params=params,
                                named_params=list(model.named_parameters()),
                                parent_node=parent_node,
                            )
                        )

        if child_nodes and not bool(getattr(node, "trainable", False)):
            return
        for child_node in child_nodes:
            visit(child_node, node)

    for node in nodes:
        visit(node, None)
    return sources


def collect_unique_trainable_nodes(networks: Iterable[Any]) -> list[Any]:
    """Collect unique trainable nodes with parameters across networks."""

    nodes: list[Any] = []
    seen_ids: set[int] = set()
    for source in collect_parameter_sources(collect_unique_nodes(networks)):
        if id(source.node) in seen_ids:
            continue
        seen_ids.add(id(source.node))
        nodes.append(source.node)
    return nodes


def collect_unique_parameters(networks: Iterable[Any]) -> list[torch.nn.Parameter]:
    """Collect unique trainable parameters across networks."""

    params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for source in collect_parameter_sources(collect_unique_nodes(networks)):
        for parameter in source.params:
            if id(parameter) in seen_ids:
                continue
            seen_ids.add(id(parameter))
            params.append(parameter)
    return params


def set_modules_training_mode(nodes: Iterable[Any], *, train: bool) -> None:
    """Set every model-bearing node to train or eval mode."""

    seen_modules: set[int] = set()
    for node in nodes:
        model = getattr(node, "model", None)
        if model is None or id(model) in seen_modules:
            continue
        seen_modules.add(id(model))
        model.train(mode=bool(train))


def prepare_for_training(nodes: Iterable[Any]) -> None:
    """Switch node modules to training mode."""

    set_modules_training_mode(nodes, train=True)


def prepare_for_inference(nodes: Iterable[Any]) -> None:
    """Switch node modules to evaluation mode."""

    set_modules_training_mode(nodes, train=False)


def freeze_network(network: Any) -> Any:
    """Set all model-bearing nodes to eval mode and freeze parameters."""

    for node in network.nodes.values():
        model = getattr(node, "model", None)
        if model is None:
            continue
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return network


def snapshot_network_model_state(network: Any) -> dict[str, dict[str, Tensor]]:
    """Clone model state tensors for each model-bearing node in a network."""

    state: dict[str, dict[str, Tensor]] = {}
    for node_key, node in network.nodes.items():
        model = getattr(node, "model", None)
        if model is None:
            continue
        state[str(node_key)] = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
    return state


def load_network_model_state(network: Any, state: dict[str, dict[str, Tensor]]) -> None:
    """Load model state tensors into matching network nodes."""

    for node_key, node_state in state.items():
        node = network.nodes.get(node_key)
        model = None if node is None else getattr(node, "model", None)
        if model is None:
            raise ValueError(f"Unknown model-bearing node {node_key!r}")
        model.load_state_dict(node_state)


def duplicate_node_object_ids(node: Any, node_cache: dict[str, Any]) -> Any:
    """Assign a fresh object id to a node graph while preserving sharing."""

    original_object_id = str(node.object_id)
    cached = node_cache.get(original_object_id)
    if cached is not None:
        return cached
    node.object_id = uuid.uuid4().hex
    node.last_saved_state_id = None
    node_cache[original_object_id] = node
    # Recurse into every child node (experts, gating, tied deps), not only
    # composite networks, so duplicated hierarchies never keep stale child
    # object ids that would overwrite the original's persisted children.
    child_nodes = list(node.child_nodes()) if hasattr(node, "child_nodes") else []
    for child_node in child_nodes:
        duplicate_node_object_ids(child_node, node_cache)
    if child_nodes and callable(getattr(node, "rebuild_model", None)):
        node.rebuild_model()
    if getattr(node, "type", None) == "composite_node" and hasattr(node, "network"):
        duplicate_network_object_ids(node.network, node_cache)
    return node


def duplicate_network_object_ids(network: Any, node_cache: dict[str, Any] | None = None) -> Any:
    """Assign fresh object ids to a network and all nodes while preserving sharing."""

    node_cache = {} if node_cache is None else node_cache
    network.object_id = uuid.uuid4().hex
    network.last_saved_state_id = None
    for node_key, node in list(network.nodes.items()):
        network.nodes[node_key] = duplicate_node_object_ids(node, node_cache)
    if hasattr(network, "_refresh_modules"):
        network._refresh_modules()
    return network


def duplicate_loaded_checkpoint_objects(networks: Iterable[Any]) -> None:
    """Duplicate object ids for a collection of loaded networks."""

    node_cache: dict[str, Any] = {}
    for network in networks:
        duplicate_network_object_ids(network, node_cache)


def deepcopy_network(network: Any) -> Any:
    """Return a deepcopy of a network with fresh object ids."""

    copied = copy.deepcopy(network)
    return duplicate_network_object_ids(copied)
