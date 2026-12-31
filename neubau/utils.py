from __future__ import annotations

import contextlib
import copy
import uuid
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal, cast, get_args

import torch
from torch import Tensor

# Feed-forward activations: "gelu" is exact GELU, "gelu_tanh" its tanh approximation (GPT-2),
# "silu" the sigmoid-weighted linear unit (SwiGLU's gate in Llama).
ActivationName = Literal["relu", "gelu", "gelu_tanh", "silu"]
ACTIVATION_NAMES: tuple[ActivationName, ...] = get_args(ActivationName)


def get_value_pair(value: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalise a scalar or length-2 value to a pair."""

    if isinstance(value, (tuple, list)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def get_activation_module(name: str) -> torch.nn.Module:
    """Return the activation module for a name in :data:`ACTIVATION_NAMES`."""

    if name == "relu":
        return torch.nn.ReLU()
    if name == "gelu":
        return torch.nn.GELU()
    if name == "gelu_tanh":
        return torch.nn.GELU(approximate="tanh")
    if name == "silu":
        return torch.nn.SiLU()
    raise ValueError(f"activation must be one of {list(ACTIVATION_NAMES)}, got {name!r}")


def validate_activation_name(name: Any) -> ActivationName:
    """Validate and return a supported activation name."""

    value = str(name)
    if value not in ACTIVATION_NAMES:
        raise ValueError(f"activation must be one of {list(ACTIVATION_NAMES)}, got {value!r}")
    return cast(ActivationName, value)


def validate_flag(name: str, value: Any) -> bool:
    """Return ``value`` if it is a bool.

    Options are not passed through ``bool()``, which would read the string ``"false"`` or
    the number 2 as True.
    """

    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return value


def validate_optional_probability(name: str, value: Any) -> float | None:
    """Return ``value`` as a float if it is None or a number in [0, 1]; a bool is refused."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be None or a number in [0, 1], got {value!r}")
    return float(value)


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
    """Normalise an optional device value."""

    if device is None:
        return None
    return device if isinstance(device, torch.device) else torch.device(device)


def make_causal_mask(tgt_len: int, *, device: torch.device | str | None = None) -> Tensor:
    """Return a boolean `(tgt_len, tgt_len)` causal attention mask."""

    length = int(tgt_len)
    if length < 0:
        raise ValueError(f"tgt_len must be >= 0, got {tgt_len}")
    return torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)


def document_positions(documents: Tensor, continuations: Tensor | None = None) -> Tensor:
    """Return each token's position in its document, ``(B, T)``, for the document index ``documents``, ``(B, T)``.

    ``documents`` holds the index of the document each token belongs to, with each document's
    tokens consecutive in their row, as several documents packed into one row are. Positions
    count from 0 at each token whose index differs from the token's before it.

    With ``continuations``, ``(B, T)``, a document holds tokens that several continuations share,
    such as a prompt, and the continuations themselves, such as its replies, one after another:
    0 marks a shared token and any other number the continuation a token belongs to, whose
    tokens are consecutive. A token's position is then the number of tokens before it in its
    document that it sees (see :func:`document_mask`): the shared ones and, for a token of a
    continuation, those of its continuation. Each continuation so counts on from the shared
    tokens before it, as it would in a row of its own.
    """

    steps, starts = _document_starts(documents)
    # The position of the latest start at or before each token
    latest_start = torch.cummax(torch.where(starts, steps, 0), dim=-1).values
    if continuations is None:
        return steps - latest_start
    shared = continuations == 0
    # The shared tokens before each token in its row, and of those the ones before its document
    shared_before = torch.cumsum(shared, dim=-1) - shared.to(torch.long)
    shared_before_document = torch.gather(shared_before, -1, latest_start)
    # Where a run of one continuation starts: at a document's start and where the number changes
    run_starts = starts | (continuations != torch.roll(continuations, shifts=1, dims=-1))
    in_run = steps - torch.cummax(torch.where(run_starts, steps, 0), dim=-1).values
    return shared_before - shared_before_document + torch.where(shared, 0, in_run)


def _document_starts(documents: Tensor) -> tuple[Tensor, Tensor]:
    """Return each token's position in its row and whether a document starts there, both ``(B, T)``."""

    seq_len = documents.shape[-1]  # symbolic when exported for any length
    steps = torch.arange(seq_len, device=documents.device).expand_as(documents)
    # Each token against the one before it, rolled rather than sliced: slices of length T - 1
    # would fix the length when exported for any length
    return steps, (documents != torch.roll(documents, shifts=1, dims=-1)) | (steps == 0)


def document_boundaries(documents: Tensor) -> Tensor:
    """Return where each document starts among the tokens of all rows, ``(N + 1,)`` in int32, for ``documents``, ``(B, T)``.

    The rows one after another hold ``B * T`` tokens, in which each of the ``N`` documents is
    one run. Entry ``i`` is the first token of document ``i`` and the last entry is ``B * T``:
    the cumulative lengths that a variable-length attention kernel takes (see
    :func:`~neubau.sequence_attention.varlen_document_attention`). A document starts at each
    row's first token and wherever the index changes, as :func:`document_positions` counts.
    ``N`` depends on the contents of ``documents``, so the call reads them on the host.
    """

    _, starts = _document_starts(documents)
    first_tokens = torch.nonzero(starts.reshape(-1)).squeeze(-1)
    # The number of tokens as the shape gives it, symbolic when traced for any batch or length
    end = first_tokens.new_full((1,), documents.shape[0] * documents.shape[1])
    return torch.cat((first_tokens, end)).to(torch.int32)


def document_mask(documents: Tensor, continuations: Tensor | None = None) -> Tensor:
    """Return a boolean ``(B, T, T)`` mask that blocks each token's keys in other documents (True blocks).

    ``documents``, ``(B, T)``, holds the index of the document each token belongs to (see
    :func:`document_positions`). With ``continuations``, ``(B, T)``, the mask also blocks the
    keys of other continuations: a token sees the shared tokens of its document, those marked 0,
    and the tokens of its own continuation, so a shared token sees shared tokens only.
    """

    blocked = documents.unsqueeze(-1) != documents.unsqueeze(-2)
    if continuations is None:
        return blocked
    keys = continuations.unsqueeze(-2)
    return blocked | ((keys != 0) & (keys != continuations.unsqueeze(-1)))


def _is_traced() -> bool:
    """Return whether the calling thread's code is being traced, as by ``torch.compile`` or ``torch.export``.

    ``torch.compiler.is_compiling()`` and ``is_exporting()`` read process-wide flags, which
    ``torch.export`` and, in newer releases such as PyTorch 2.13, ``torch.compile`` set while
    they trace in any thread, so they would skip the checks of eager code in every other thread.
    The signals read here belong to the calling thread: ``is_dynamo_compiling()``, which Dynamo
    folds to True in the frames it traces (``torch.compile``, strict ``torch.export``) and is
    False elsewhere; the fake tensor mode, under which non-strict ``torch.export``, AOTAutograd
    and ``make_fx`` with fake tensors run Python code; and the proxy mode of ``make_fx`` with
    real tensors. Eager code run under a ``FakeTensorMode`` of the caller's own counts as traced
    as well.
    """

    return (
        torch.compiler.is_dynamo_compiling()
        or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
        or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY) is not None
    )


@dataclass(frozen=True, slots=True)
class ParameterSource:
    """Parameters owned by one node, optionally through a parent node."""

    node: Any
    params: list[torch.nn.Parameter]
    named_params: list[tuple[str, torch.nn.Parameter]]
    parent_node: Any | None = None


@dataclass(frozen=True, slots=True)
class NodeVisit:
    """One identity-deduplicated visit in a child-node hierarchy."""

    node: Any
    parent_node: Any | None
    root_index: int
    child_path: tuple[int, ...]


def walk_child_nodes(nodes: Iterable[Any], *, run_only: bool = False) -> Iterator[NodeVisit]:
    """Yield roots and descendants once in deterministic preorder.

    Traversal follows the current ``child_nodes`` contract and terminates safely
    when hierarchies contain sharing or cycles. With ``run_only`` it leaves out the
    child nodes that their node holds without running them (``Node.idle_child_nodes``),
    such as the layer whose attention an encoder layer shares, and what only they hold;
    such a node is still visited where it is a root or a child that another node runs.
    """

    roots = list(nodes)
    stack: list[tuple[Any, Any | None, int, tuple[int, ...]]] = [
        (node, None, root_index, ()) for root_index, node in reversed(list(enumerate(roots)))
    ]
    seen_node_ids: set[int] = set()
    while stack:
        node, parent_node, root_index, child_path = stack.pop()
        if id(node) in seen_node_ids:
            continue
        seen_node_ids.add(id(node))
        yield NodeVisit(
            node=node,
            parent_node=parent_node,
            root_index=root_index,
            child_path=child_path,
        )
        child_nodes = list(node.child_nodes()) if hasattr(node, "child_nodes") else []
        idle = (
            [id(child) for child in node.idle_child_nodes()] if run_only and hasattr(node, "idle_child_nodes") else []
        )
        for child_index, child_node in reversed(list(enumerate(child_nodes))):
            if id(child_node) in idle:
                continue
            stack.append(
                (
                    child_node,
                    node,
                    root_index,
                    (*child_path, child_index),
                )
            )


def collect_unique_nodes(networks: Iterable[Any]) -> list[Any]:
    """Collect unique nodes from networks, preserving first encounter order."""

    network_list = list(networks)
    if not network_list:
        raise ValueError("No networks provided")

    seen_ids: set[int] = set()
    unique_nodes: list[Any] = []
    for network in network_list:
        if getattr(network, "execution_order", None) is None:
            raise ValueError(f"Network '{getattr(network, 'name', '<unnamed>')}' has no execution order")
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
    for visit in walk_child_nodes(nodes):
        node = visit.node
        child_nodes = list(node.child_nodes()) if hasattr(node, "child_nodes") else []
        include_own = (
            bool(node.include_own_parameters_with_children())
            if hasattr(node, "include_own_parameters_with_children")
            else True
        )
        collect_own = include_own or not child_nodes
        if collect_own:
            model = getattr(node, "model", None)
            if model is not None and bool(getattr(node, "trainable", False)):
                params = list(model.parameters())
                if params:
                    sources.append(
                        ParameterSource(
                            node=node,
                            params=params,
                            named_params=list(model.named_parameters()),
                            parent_node=visit.parent_node,
                        )
                    )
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
    for visit in walk_child_nodes(nodes):
        node = visit.node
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


@contextlib.contextmanager
def keeping_training_modes(network: Any) -> Iterator[None]:
    """Give every module that ``network.train()`` switches its training mode back after the block.

    That is every module of the network, and of its nodes' models and nested networks, child
    nodes included, also those the network does not register, such as a mixture's own module.
    """

    roots: list[torch.nn.Module] = [network]
    for visit in walk_child_nodes(network.nodes.values()):
        for root in (getattr(visit.node, "model", None), getattr(visit.node, "network", None)):
            if isinstance(root, torch.nn.Module):
                roots.append(root)
    modes = {id(module): (module, module.training) for root in roots for module in root.modules()}
    try:
        yield
    finally:
        for module, training in modes.values():
            module.training = training


def freeze_network(network: Any) -> Any:
    """Set all model-bearing nodes to eval mode and freeze parameters."""

    for visit in walk_child_nodes(network.nodes.values()):
        node = visit.node
        model = getattr(node, "model", None)
        if model is None:
            continue
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    return network


def snapshot_network_model_state(network: Any) -> dict[str, Tensor]:
    """Clone the complete registered PyTorch state of a network."""

    return {key: value.detach().clone() for key, value in network.state_dict().items()}


def load_network_model_state(network: Any, state: dict[str, Tensor]) -> None:
    """Strictly restore a complete registered PyTorch network state."""

    network.load_state_dict(state, strict=True)


def duplicate_node_object_ids(node: Any, node_cache: dict[str, Any]) -> Any:
    """Assign a fresh object id to a node graph while preserving sharing."""

    for cached_node in node_cache.values():
        if cached_node is node:
            return node
    original_object_id = str(node.object_id)
    cached = node_cache.get(original_object_id)
    if cached is not None:
        return cached

    visits = list(walk_child_nodes([node]))
    for visit in visits:
        current_node = visit.node
        if any(cached_node is current_node for cached_node in node_cache.values()):
            continue
        current_object_id = str(current_node.object_id)
        existing = node_cache.get(current_object_id)
        if existing is not None and existing is not current_node:
            continue
        current_node.object_id = uuid.uuid4().hex
        current_node.last_saved_state_id = None
        node_cache[current_object_id] = current_node

    for visit in reversed(visits):
        current_node = visit.node
        if callable(getattr(current_node, "rebuild_model", None)):
            current_node.rebuild_model()
        if getattr(current_node, "type", None) == "composite_node" and hasattr(current_node, "network"):
            duplicate_network_object_ids(current_node.network, node_cache)
    return node


def duplicate_network_object_ids(network: Any, node_cache: dict[str, Any] | None = None) -> Any:
    """Assign fresh object ids to a network and all nodes while preserving sharing."""

    node_cache = {} if node_cache is None else node_cache
    network.object_id = uuid.uuid4().hex
    network.last_saved_state_id = None
    for node_key, node in list(network.nodes.items()):
        network.nodes[node_key] = duplicate_node_object_ids(node, node_cache)
    # Run settings set for single nodes follow the nodes to their new object ids
    _rename_node_run_settings(
        network, {old: str(node.object_id) for old, node in node_cache.items() if str(node.object_id) != old}
    )
    if hasattr(network, "_refresh_modules"):
        network._refresh_modules()
    return network


def _rename_node_run_settings(network: Any, new_object_ids: dict[str, str]) -> None:
    """Key a network's run settings for single nodes by the nodes' new object ids."""

    records = getattr(network, "_node_run_settings", None)
    if records:
        network._node_run_settings = {new_object_ids.get(key, key): values for key, values in records.items()}
        network._plan_run_settings()


def duplicate_loaded_checkpoint_objects(networks: Iterable[Any]) -> None:
    """Duplicate object ids for a collection of loaded networks."""

    node_cache: dict[str, Any] = {}
    for network in networks:
        duplicate_network_object_ids(network, node_cache)


def reset_node_graph_state(node: Any) -> None:
    """Clear a node's schema/graph derivation state so it can be re-placed.

    Leaves persistence identity (``object_id``) untouched; only the topology
    dependent fields are reset so a subsequent graph build re-derives them.
    """

    node.used_in_networks = set()
    node.configured_schema = None
    node.input_schemas = None
    node.output_schemas = None


def clone_node_mapping(nodes: dict[str, Any]) -> dict[str, Any]:
    """Clone a node group while preserving sharing inside and outside the group."""

    roots = list(nodes.values())
    original_node_ids = {id(visit.node) for visit in walk_child_nodes(roots)}
    # The nodes the copy reaches other than through shared attributes, which it copies, and the
    # targets of those attributes. Copying changes no original, so that other threads can run them.
    reached: set[int] = set()
    shared_targets: list[Any] = []
    pending = list(roots)
    while pending:
        node = pending.pop()
        if id(node) in reached:
            continue
        reached.add(id(node))
        names = (
            node.shared_node_attribute_names() if callable(getattr(node, "shared_node_attribute_names", None)) else []
        )
        shared = [value for name in names if (value := getattr(node, name, None)) is not None]
        shared_targets.extend(shared)
        children = node.child_nodes() if hasattr(node, "child_nodes") else []
        pending.extend(child for child in children if not any(child is value for value in shared))
    # A target the group reaches otherwise, such as a tied embedding among the roots, gets its
    # copy; one outside the group stays shared, since deepcopy finds it in the memo
    memo: dict[int, Any] = {id(target): target for target in shared_targets if id(target) not in reached}
    cloned_nodes = copy.deepcopy(nodes, memo)
    # A layer copied without the nodes of its low-rank adapters would compute with copies of
    # their factors that no node holds. Imported here, since the node types import this module.
    from neubau.node_types.lora import _refuse_unheld_adapters

    _refuse_unheld_adapters(cloned_nodes.values())

    visits = list(walk_child_nodes(cloned_nodes.values()))
    new_object_ids: dict[str, str] = {}
    composite_networks: list[Any] = []
    for visit in visits:
        node = visit.node
        if id(node) in original_node_ids:
            continue
        new_object_ids[str(node.object_id)] = node.object_id = uuid.uuid4().hex
        node.last_saved_state_id = None
        reset_node_graph_state(node)
        if getattr(node, "type", None) == "composite_node" and hasattr(node, "network"):
            node.network.object_id = uuid.uuid4().hex
            node.network.last_saved_state_id = None
            composite_networks.append(node.network)
    for network in composite_networks:
        _rename_node_run_settings(network, new_object_ids)

    for visit in reversed(visits):
        node = visit.node
        if id(node) not in original_node_ids and callable(getattr(node, "rebuild_model", None)):
            node.rebuild_model()
    return cloned_nodes


def deepcopy_network(network: Any) -> Any:
    """Return a deepcopy of a network with fresh object ids."""

    copied = copy.deepcopy(network)
    return duplicate_network_object_ids(copied)
