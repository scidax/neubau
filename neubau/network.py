from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
import contextlib
import os
import uuid
import warnings

import torch
from torch import Tensor

from neubau.constants import WILDCARD_DIM
from neubau.history import record_training
from neubau.node_types import BaseNode, InputNode, OutputNode, format_device_mismatch
from neubau.node_types.base_node import (
    _DEVICE_MARKER,
    _FORWARD_PASS,
    _HELD_RUN_SETTINGS_PLAN,
    _RUN_STATE,
    _note_device_change,
    _PassRunSettings,
    keeping_placed_nodes,
    _record_run_settings,
    _RunKey,
)
from neubau.utils import (
    _is_traced,
    reset_node_graph_state,
    set_modules_training_mode,
    validate_flag,
    walk_child_nodes,
)

if TYPE_CHECKING:
    from neubau.node_types import CompositeNode


def _saved_interface(state: dict[str, Any]) -> tuple[list[list[int]], list[list[int]]] | None:
    """Return the ``(input_schemas, output_schemas)`` a captured schema state holds, if any."""

    if state["input_schemas"] is None or state["output_schemas"] is None:
        return None
    return [list(schema) for schema in state["input_schemas"]], [list(schema) for schema in state["output_schemas"]]


def _schemas_match_with_wildcards(previous: Any, current: Any) -> bool:
    """Return whether two configured node interfaces agree up to wildcard lengths.

    Each interface is an ``(input_schemas, output_schemas)`` pair. They match when they
    have the same number of schemas of the same ranks, and every dimension is equal or
    :data:`~neubau.constants.WILDCARD_DIM` on either side.
    """

    if len(previous) != len(current):
        return False
    for previous_schemas, current_schemas in zip(previous, current, strict=True):
        if len(previous_schemas) != len(current_schemas):
            return False
        for previous_schema, current_schema in zip(previous_schemas, current_schemas, strict=True):
            if len(previous_schema) != len(current_schema):
                return False
            for previous_dim, current_dim in zip(previous_schema, current_schema, strict=True):
                if WILDCARD_DIM not in (previous_dim, current_dim) and previous_dim != current_dim:
                    return False
    return True


@dataclass(frozen=True, slots=True)
class Connection:
    """Directed edge between two named nodes and their ports."""

    source: str
    target: str
    output_index: int = 0
    input_index: int = 0


# The keyword under which a call for positions carries them to the graph (see ``Network.outputs_at``)
_POSITIONS_INPUT = "outputs_at_positions"


def _at_positions(value: Any, positions: Tensor, *, what: str) -> Tensor:
    """Return ``value``, ``(batch, length, ...)``, at each sequence's ``positions``: ``(batch, positions, ...)``."""

    if not isinstance(value, Tensor) or value.ndim < 2:
        got = f"shape {list(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
        raise ValueError(f"outputs_at: {what} has no positions after its batch dimension, got {got}")
    if int(value.shape[0]) != int(positions.shape[0]):
        raise ValueError(
            f"outputs_at: positions are given for {int(positions.shape[0])} sequences, "
            f"and {what} holds {int(value.shape[0])}"
        )
    positions = positions.to(value.device)
    if not _is_traced() and positions.numel() > 0:
        low, high = int(positions.min()), int(positions.max())
        if low < 0 or high >= int(value.shape[1]):
            raise ValueError(
                f"outputs_at: positions must lie in [0, {int(value.shape[1])}) for {what}, got {low} to {high}"
            )
    rows = torch.arange(int(value.shape[0]), device=value.device)[:, None]
    return value[rows, positions]


def _picked_input(value: Any, positions: Tensor, rank: int, what: str) -> Tensor:
    """Return a node's input ``value``, whose schema has ``rank`` dimensions, at the positions of a call for them."""

    if isinstance(value, Tensor) and value.ndim != rank + 1:
        raise ValueError(
            f"outputs_at: the {what} must have a batch dimension before the {rank} of its schema, "
            f"got shape {list(value.shape)}"
        )
    return _at_positions(value, positions, what=f"the {what}")


class Network(torch.nn.Module):
    """Explicit graph of named nodes, exposed as a PyTorch module."""

    # The input ports at which a call for positions picks them, by node key, each with the number
    # of dimensions of its schema, and the outputs that such a call computes at the positions
    # alone (see ``_position_plan``); None until worked out for the graph
    _position_plan_record: tuple[dict[str, tuple[tuple[int, int], ...]], frozenset[str]] | None = None

    # The device marker and the device that ``_input_device`` last worked out under it
    _input_device_record: tuple[object, torch.device | None] | None = None
    # Whether a call in eager mode leaves the network's run settings on its nodes (see
    # ``apply_run_settings``); a key-value cache's network leaves them as they were
    _leaves_run_settings = True
    # Modules that the forward pass calls in place of a node, by node key, each of which calls its
    # node: the units of a sharded network (see ``neubau.distributed.shard_network``), which sets
    # its own mapping; this empty one is never changed
    _node_runners: Mapping[str, Callable[..., Any]] = {}

    def _call_as_root(self, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Return ``call(*args, **kwargs)``, with the weights of a sharded network gathered around it.

        ``shard_network`` registers this method with FSDP, which then gathers the weights the
        network shards itself, such as a token embedding tied to the output head, before the
        call, as around the network's own calls, and shards them again after it. A key-value
        cache's network, which runs the same nodes, runs its calls inside it.
        """

        return call(*args, **kwargs)

    def __init__(
        self,
        name: str,
        nodes: dict[str, BaseNode] | None = None,
        *,
        connections: Mapping[str, Iterable[Connection]] | None = None,
        run_settings: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a network over a plain node mapping, with optional connections and network-wide run settings.

        ``connections`` links the nodes at once: the connections by source node key, as
        :attr:`connections` holds them, in any order. They must make a whole graph that the nodes
        fit, as after the last :meth:`link` of a network linked by hand; otherwise the constructor
        raises ``ValueError`` and leaves the nodes as they were. The network keeps copies of both
        mappings, so ``Network("second", nodes=first.nodes, connections=first.connections)`` is a
        second network over the node objects of ``first``, linked as they are there. The two share
        their nodes' parameters and saved states, and a node inserted into or replaced in one of
        them leaves the other as it was. ``run_settings=first.run_settings`` gives it the
        network-wide run settings of ``first`` as well; the run settings of single nodes, the
        metadata and the object ID are not taken over.
        """

        super().__init__()
        self.name = str(name)
        self.object_id = uuid.uuid4().hex
        self.nodes: dict[str, BaseNode] = dict(nodes or {})
        self.connections: dict[str, list[Connection]] = {}
        self.reverse_connections: defaultdict[str, list[Connection]] | None = None
        self.execution_order: list[str] | None = None
        self.last_saved_state_id: str | None = None
        self.metadata: dict[str, Any] = {}
        # Set when the node/edge topology changes so forward() can lazily rebuild.
        self._structure_dirty = True
        # Output schemas per node key as this network last configured them. A shared
        # strict node keeps the interface of its first configuration, so its own
        # schema attributes can hold another network's wildcard-compatible schemas.
        self._output_schemas_by_node: dict[str, list[list[int]]] = {}
        self._node_modules = torch.nn.ModuleDict()
        # Run settings: network-wide values, values by node object ID, the list of (node, setting,
        # value) the network sets on its nodes (see set_run_settings) and the key under which its
        # nodes keep the values it sets for them alone, both worked out anew after every change.
        self._run_settings: dict[str, Any] = {}
        self._node_run_settings: dict[str, dict[str, Any]] = {}
        self._run_settings_plan: list[tuple[Any, str, Any]] | None = None
        self._run_records_key = ""
        # Identifies this network in records that nodes keep per network; a copy gets its own
        self._run_key = _RunKey()
        self._validate_unique_node_names()
        self._refresh_modules()
        if connections is not None:
            self.connections = self._validated_connections(connections)
            self._update_graph_state(strict=True)
        if run_settings:
            self.set_run_settings(**run_settings)

    def _validated_connections(self, connections: Mapping[str, Iterable[Connection]]) -> dict[str, list[Connection]]:
        """Return a copy of ``connections``, given by source node key, after checking each against the nodes."""

        validated: dict[str, list[Connection]] = {}
        for source, outgoing in connections.items():
            for connection in outgoing:
                if not isinstance(connection, Connection):
                    raise ValueError(
                        f"Network '{self.name}': connections must hold Connection objects, "
                        f"got {type(connection).__name__} for source {source!r}"
                    )
                if connection.source != source:
                    raise ValueError(
                        f"Network '{self.name}': connection {connection} is listed under source {source!r}, "
                        f"expected {connection.source!r}"
                    )
                self._validate_connection(connection)
                if connection in validated.get(connection.source, []):
                    raise ValueError(f"Network '{self.name}': duplicate connection {connection}")
                validated.setdefault(connection.source, []).append(connection)
        return validated

    def _validate_connection(self, connection: Connection) -> None:
        """Raise ``ValueError`` if ``connection`` names a node this network lacks or a negative port."""

        for role, node_key in (("source", connection.source), ("target", connection.target)):
            if node_key not in self.nodes:
                raise ValueError(
                    f"Network '{self.name}': {role} node {node_key!r} is not available. "
                    f"Available nodes: {sorted(self.nodes)}"
                )
        if connection.output_index < 0 or connection.input_index < 0:
            raise ValueError(f"Network '{self.name}': output_index and input_index must be >= 0, got {connection}")

    def _validate_unique_node_names(self, nodes: dict[str, BaseNode] | None = None) -> None:
        """Raise if two nodes share a `name`, which would alias inputs/outputs."""

        names_by_key: dict[str, list[str]] = defaultdict(list)
        for node_key, node in (self.nodes if nodes is None else nodes).items():
            names_by_key[str(node.name)].append(str(node_key))
        duplicates = {name: keys for name, keys in names_by_key.items() if len(keys) > 1}
        if duplicates:
            detail = ", ".join(f"{name!r} -> {sorted(keys)}" for name, keys in sorted(duplicates.items()))
            raise ValueError(f"Network '{self.name}': duplicate node names alias inputs/outputs: {detail}")

    def add_node(self, key: str, node: BaseNode) -> None:
        """Add one node under `key` and refresh module registration."""

        normalized_key = str(key)
        if normalized_key in self.nodes:
            raise ValueError(f"Network '{self.name}' already has node {normalized_key!r}")
        prospective_nodes = {**self.nodes, normalized_key: node}
        self._validate_unique_node_names(prospective_nodes)
        self.nodes[normalized_key] = node
        self._structure_dirty = True
        self._refresh_modules()
        self.apply_run_settings()

    def add_nodes(self, nodes: dict[str, BaseNode]) -> None:
        """Add multiple nodes."""

        normalized_nodes: dict[str, BaseNode] = {}
        for key, node in nodes.items():
            normalized_key = str(key)
            if normalized_key in self.nodes or normalized_key in normalized_nodes:
                raise ValueError(f"Network '{self.name}' already has node {normalized_key!r}")
            normalized_nodes[normalized_key] = node
        prospective_nodes = {**self.nodes, **normalized_nodes}
        self._validate_unique_node_names(prospective_nodes)
        self.nodes.update(normalized_nodes)
        self._structure_dirty = True
        self._refresh_modules()
        self.apply_run_settings()

    @property
    def board(self) -> None:
        """Compatibility guard: the new core does not expose Board."""

        return None

    @property
    def device(self) -> torch.device | None:
        """Return the single device used by model-bearing nodes, if any.

        This is the network's main device, which its inputs must be on. Child nodes that a node
        placed on devices of their own, such as the experts of a mixture (see
        :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`), must each be on their
        own device instead; every other tensor must be on the main device. Raises ``ValueError``
        otherwise. Every read walks the parameters and buffers of all nodes. The forward pass
        checks its inputs against the result it last worked out (see :meth:`forward`).
        """

        devices: dict[str, torch.device] = {}
        # Sort roots so device labels match _refresh_modules key ordering and
        # stay stable across insertion and persistence-reload order.
        sorted_items = sorted(self.nodes.items())
        root_keys = [key for key, _ in sorted_items]
        sorted_nodes = [node for _, node in sorted_items]
        seen_tensors: set[int] = set()
        placed_nodes = self._check_placed_nodes(sorted_nodes, seen_tensors)
        for visit in walk_child_nodes(sorted_nodes):
            if id(visit.node) in placed_nodes:
                continue
            path = "".join(f".child[{index}]" for index in visit.child_path)
            label = f"{root_keys[visit.root_index]}{path}"
            reported_device = visit.node.device
            if reported_device is not None:
                devices[f"{label}:reported"] = reported_device
            model = getattr(visit.node, "model", None)
            if model is None:
                continue
            for tensor in (*model.parameters(), *model.buffers()):
                if id(tensor) in seen_tensors:
                    continue
                seen_tensors.add(id(tensor))
                devices[f"{label}:{len(devices)}"] = tensor.device
        if not devices:
            return None
        unique_devices = set(devices.values())
        if len(unique_devices) > 1:
            detail = "\n".join(f"  {key}: {device}" for key, device in sorted(devices.items()))
            raise ValueError(f"Network '{self.name}' has nodes on multiple devices:\n{detail}")
        return next(iter(unique_devices))

    def _check_placed_nodes(self, nodes: list[BaseNode], seen_tensors: set[int]) -> set[int]:
        """Raise ``ValueError`` if a child node placed on a device of its own has a tensor elsewhere.

        Adds the ids of the placed nodes' tensors to ``seen_tensors`` and returns the ids of the
        placed nodes and their descendants (see :meth:`BaseNode.placed_child_nodes`).
        """

        placed_nodes: set[int] = set()
        for visit in walk_child_nodes(nodes):
            for child, placement in visit.node.placed_child_nodes():
                for inner in walk_child_nodes([child]):
                    placed_nodes.add(id(inner.node))
                    model = getattr(inner.node, "model", None)
                    for tensor in () if model is None else (*model.parameters(), *model.buffers()):
                        seen_tensors.add(id(tensor))
                        if tensor.device != placement:
                            raise ValueError(
                                f"Network '{self.name}': node {inner.node.name!r}, placed on {placement} by "
                                f"{visit.node.name!r}, has a tensor on {tensor.device}; a placed node moved "
                                "by itself must be placed again"
                            )
        return placed_nodes

    def _input_device(self, *, refresh: bool = False) -> torch.device | None:
        """Return the device that tensor inputs must be on: :attr:`device`, as last worked out.

        Reading :attr:`device` walks every parameter and buffer, so the network keeps its result
        and works it out again only after a change that may have moved its nodes' tensors, or
        with ``refresh``. Such a change is a move of any network (``to``, ``cuda``, ``half`` and
        the like) or of any node with ``Node.to``, or a change to the nodes of any network, since
        nodes can be shared and networks nested in composite nodes.
        """

        marker = _DEVICE_MARKER[0]
        record = self._input_device_record
        if record is not None and record[0] is marker and not refresh:
            return record[1]
        device = self.device
        self._input_device_record = (marker, device)
        return device

    def _check_input_devices(self, inputs: dict[str, Any]) -> None:
        """Raise ``ValueError`` if a tensor input is not on the network's device.

        The device comes from :meth:`_input_device`. Tensors moved directly through PyTorch,
        such as with ``node.model.to(...)`` or by assigning a parameter, do not make the network
        work it out again, so it does so before it raises: it raises only where reading
        :attr:`device` would have made it raise.
        """

        device = self._input_device()
        if device is None:
            return
        for value in inputs.values():
            if isinstance(value, torch.Tensor) and value.device != device:
                break
        else:
            return
        device = self._input_device(refresh=True)
        if device is None:
            return
        for input_name, input_value in inputs.items():
            if isinstance(input_value, torch.Tensor) and input_value.device != device:
                raise ValueError(
                    format_device_mismatch(
                        context="Network.forward",
                        entity=f"input {input_name!r}",
                        actual=input_value.device,
                        expected=device,
                        network_name=self.name,
                    )
                )

    @property
    def state_id(self) -> str:
        """Return the current persisted network state id."""

        from neubau.persistence.networks import compute_network_state_id

        return compute_network_state_id(self)

    def validate_runtime_ready(self) -> None:
        """Validate that this network is ready for execution.

        Checks that nodes exist, an execution order has been computed, and that
        all model-bearing nodes share a single device. Raises ``ValueError``
        otherwise. This is runtime readiness, independent of any trainer.
        """

        if not self.nodes:
            raise ValueError(f"Network '{self.name}' has no nodes")
        if self.execution_order is None:
            raise ValueError(f"Network '{self.name}' has no execution order. Link nodes before running.")
        # Reuse the device property, which raises on multi-device networks.
        _ = self.device

    def structural_signature(self) -> dict[str, Any]:
        """Return a weight-independent structural signature of this network.

        Includes the network name, per-node class path / name / trainable flag /
        parameter shapes over the execution order, and sorted edges. Useful for
        validation, reproducibility, and compatibility checks. Excludes weights
        and any task/criteria/adapter information.
        """

        if self.execution_order is None:
            raise ValueError(
                f"Network '{self.name}' has no execution order. Link nodes before " "computing a structural signature."
            )

        node_signatures: dict[str, Any] = {}
        for node_key in self.execution_order:
            node = self.nodes[node_key]
            parameter_shapes: dict[str, list[int]] = {}
            model = getattr(node, "model", None)
            if model is not None:
                parameter_shapes = {name: list(parameter.shape) for name, parameter in model.named_parameters()}
            node_signatures[str(node_key)] = {
                "class": f"{type(node).__module__}.{type(node).__qualname__}",
                "name": str(node.name),
                "trainable": bool(getattr(node, "trainable", False)),
                "parameter_shapes": parameter_shapes,
            }

        edges: list[dict[str, Any]] = []
        for source, connections in sorted(self.connections.items()):
            for connection in connections:
                edges.append(
                    {
                        "source": source,
                        "target": connection.target,
                        "output_index": int(connection.output_index),
                        "input_index": int(connection.input_index),
                    }
                )

        return {
            "network_name": str(self.name),
            "nodes": node_signatures,
            "edges": edges,
        }

    def _refresh_modules(self) -> None:
        """Register unique node modules so PyTorch sees network parameters."""

        modules = torch.nn.ModuleDict()
        seen_model_ids: set[int] = set()
        # Sort roots so module keys stay stable across node insertion and
        # persistence-reload order. Shared child modules deduplicate against the
        # first root in sorted order, keeping state_dict paths deterministic.
        sorted_items = sorted(self.nodes.items())
        root_keys = [key for key, _ in sorted_items]
        sorted_nodes = [node for _, node in sorted_items]
        for visit in walk_child_nodes(sorted_nodes):
            node = visit.node
            child_nodes = list(node.child_nodes())
            include_own = node.include_own_parameters_with_children()
            model = getattr(node, "model", None)
            if model is not None and (include_own or not child_nodes):
                if id(model) not in seen_model_ids:
                    seen_model_ids.add(id(model))
                    path = "".join(f"__child_{index}" for index in visit.child_path)
                    safe_key = f"{root_keys[visit.root_index]}{path}".replace(".", "_")
                    if safe_key in modules:
                        safe_key = f"{safe_key}_{len(modules)}"
                    modules[safe_key] = model
        # A new container, in the network's mode, as its modules are
        modules.training = self.training
        self._node_modules = modules
        # The nodes may have changed, so the network works out anew which run settings it sets,
        # now rather than in a call that torch.compile may trace
        self._plan_run_settings()
        # Every network works out its device again: this one, and any that holds this one in a
        # composite node
        _note_device_change()

    def to(self, *args: Any, **kwargs: Any) -> "Network":
        """Move all node modules through PyTorch's module machinery.

        Experts placed on devices of their own stay there and take only the dtype and memory
        format (see :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`).
        """

        _, dtype, non_blocking, memory_format = torch._C._nn._parse_to(*args, **kwargs)

        def convert(tensor: torch.Tensor) -> torch.Tensor:
            """Return what ``Module.to`` makes of ``tensor``, without the move."""

            if dtype is not None and (tensor.is_floating_point() or tensor.is_complex()):
                tensor = tensor.to(dtype=dtype, non_blocking=non_blocking)
            if memory_format is not None and tensor.dim() in (4, 5):
                tensor = tensor.to(memory_format=memory_format)
            return tensor

        with keeping_placed_nodes(self.nodes.values(), convert):
            super().to(*args, **kwargs)
        return self

    def _apply(self, fn: Any, recurse: bool = True) -> "Network":
        """Apply ``fn`` to every registered tensor, as ``to``, ``cuda``, ``half`` and the like do.

        Experts placed on devices of their own stay there (see
        :meth:`~neubau.node_types.SparseTopKMoELayerNode.place_experts`), whatever moves the
        network, also a module that holds it, such as ``torch.compile(network)``: where ``fn``
        would move a tensor of such an expert, the tensor takes only the dtype ``fn`` gives it
        (``to`` keeps the change of memory format too). Afterwards every network works out its
        device again before it checks its inputs, since other networks may share the moved nodes
        (see :meth:`_input_device`).
        """

        def keep_placed(tensor: torch.Tensor) -> torch.Tensor:
            """Return ``fn(tensor)`` where ``fn`` keeps ``tensor`` on its device, else ``tensor`` in the dtype ``fn`` gives.

            Applied to an empty tensor on the CPU, ``fn`` shows where it puts tensors: on the CPU
            if it moves none, on their new device if it moves all, as ``to`` does. Where that is
            not the device of ``tensor``, ``fn`` would move it or change no more than its dtype.
            """

            probe = fn(torch.empty(0, dtype=tensor.dtype))
            if probe.device == tensor.device:
                return cast(torch.Tensor, fn(tensor))
            return tensor.to(dtype=probe.dtype)

        try:
            with keeping_placed_nodes(self.nodes.values(), keep_placed):
                return super()._apply(fn, recurse)
        finally:
            _note_device_change()

    def train(self, mode: bool = True) -> "Network":
        """Set all root and child node modules to train/eval mode."""

        super().train(mode)
        set_modules_training_mode(self.nodes.values(), train=mode)
        for visit in walk_child_nodes(self.nodes.values()):
            nested_network = getattr(visit.node, "network", None)
            if isinstance(nested_network, Network):
                torch.nn.Module.train(nested_network, mode)
        return self

    def link(
        self,
        source: str,
        target: str,
        *,
        output_index: int = 0,
        input_index: int = 0,
    ) -> None:
        """Create one directed graph edge and refresh graph state.

        A node's input ports are linked in order, from 0. The nodes themselves may be linked in
        any order: the network configures their schemas once every node that feeds another is
        fed itself, and until then calling or saving it raises ``ValueError``.
        """

        connection = Connection(
            source=str(source),
            target=str(target),
            output_index=int(output_index),
            input_index=int(input_index),
        )
        self._validate_connection(connection)
        source_output_schemas = self.nodes[connection.source].output_schemas
        if source_output_schemas is not None and connection.output_index >= len(source_output_schemas):
            raise ValueError(
                f"Network '{self.name}': source {source!r} does not have output port "
                f"{connection.output_index}; available ports: 0..{len(source_output_schemas) - 1}"
            )
        if connection in self.connections.get(str(source), []):
            raise ValueError(f"Network '{self.name}': duplicate connection {connection}")
        updated_connections = {source_key: list(connections) for source_key, connections in self.connections.items()}
        updated_connections.setdefault(str(source), []).append(connection)
        self._replace_connections(updated_connections)

    def unlink(
        self,
        source: str,
        target: str,
        *,
        output_index: int = 0,
        input_index: int = 0,
    ) -> None:
        """Remove one directed graph edge and refresh graph state."""

        connection = Connection(str(source), str(target), int(output_index), int(input_index))
        current = self.connections.get(str(source), [])
        if connection not in current:
            raise ValueError(f"Network '{self.name}': connection does not exist: {connection}")
        updated_connections = {source_key: list(connections) for source_key, connections in self.connections.items()}
        updated = [item for item in current if item != connection]
        if updated:
            updated_connections[str(source)] = updated
        else:
            updated_connections.pop(str(source))
        self._replace_connections(updated_connections)

    def _replace_connections(self, connections: dict[str, list[Connection]]) -> None:
        """Apply candidate connections atomically and refresh graph state."""

        previous_connections = self.connections
        previous_reverse_connections = self.reverse_connections
        previous_execution_order = self.execution_order
        previous_structure_dirty = self._structure_dirty
        previous_node_modules = self._node_modules
        schema_states = {
            id(visit.node): (visit.node, visit.node._capture_schema_state())
            for visit in walk_child_nodes(self.nodes.values())
        }

        self.connections = connections
        self._structure_dirty = True
        try:
            self._update_graph_state(strict=False)
        except BaseException:
            self.connections = previous_connections
            self.reverse_connections = previous_reverse_connections
            self.execution_order = previous_execution_order
            self._structure_dirty = previous_structure_dirty
            self._node_modules = previous_node_modules
            for schema_node, state in schema_states.values():
                schema_node._restore_schema_state(state)
            raise

    def lock(self, name: str, nodes: list[str]) -> "CompositeNode":
        """Collapse a subgraph into a single `CompositeNode`, in place.

        Boundary input/output ports are auto-derived from the current
        connections. The locked nodes are moved (not cloned) into the composite,
        so any child module shared with unlocked outer nodes keeps its identity.
        The locked nodes are replaced by one composite node named `name` wired
        into their former neighbours. Returns the new composite.

        Inputs that were optional stay optional, and the composite's inner network
        takes this network's training mode. A selection that a path leaves and
        comes back into, a node keyed or named like one of the composite's ports
        (``__in_0``, ``__out_0`` and so on), a layer without the nodes of the low-rank
        adapters attached to it, or those without the layer (see
        :func:`~neubau.lora.add_lora_adapters`), and a sharded network (see
        :func:`~neubau.distributed.shard_network`) raise ``ValueError`` before the
        network changes.
        """

        from neubau.lora import _refuse_parting_adapters
        from neubau.node_types import CompositeNode, InputNode, OutputNode
        from neubau.transformations import _refuse_sharded

        _refuse_sharded(self)
        if name in self.nodes:
            raise ValueError(f"Network '{self.name}': node name {name!r} already exists")
        locked = set(nodes)
        if not locked:
            raise ValueError(f"Network '{self.name}': cannot lock an empty node selection")
        missing = sorted(node_key for node_key in locked if node_key not in self.nodes)
        if missing:
            raise ValueError(f"Network '{self.name}': cannot lock missing nodes: {missing}")
        boundary_nodes = sorted(
            node_key for node_key in locked if isinstance(self.nodes[node_key], (InputNode, OutputNode))
        )
        if boundary_nodes:
            raise ValueError(f"Network '{self.name}': cannot lock input/output boundary nodes: " f"{boundary_nodes}")
        # A layer and the nodes of its low-rank adapters are locked together or not at all
        _refuse_parting_adapters(self, [node for node_key, node in self.nodes.items() if node_key not in locked])
        # The composite is inserted with `.name == name`; reject collisions with
        # surviving nodes' names so the rewired network stays reloadable.
        colliding = sorted(
            node_key for node_key, node in self.nodes.items() if node_key not in locked and str(node.name) == name
        )
        if colliding:
            raise ValueError(
                f"Network '{self.name}': composite name {name!r} duplicates existing " f"node name(s): {colliding}"
            )

        self._update_graph_state(strict=True)
        all_connections = [conn for conns in self.connections.values() for conn in conns]
        boundary_in = sorted(
            (c for c in all_connections if c.target in locked and c.source not in locked),
            key=lambda c: (c.target, c.input_index),
        )
        boundary_out = sorted(
            (c for c in all_connections if c.source in locked and c.target not in locked),
            key=lambda c: (c.source, c.output_index),
        )
        internal = [c for c in all_connections if c.source in locked and c.target in locked]
        # A path that leaves the selection and comes back into it would run through the composite
        # in a cycle; refuse it before anything changes
        successors: dict[str, list[str]] = {}
        for connection in all_connections:
            successors.setdefault(connection.source, []).append(connection.target)
        pending = [connection.target for connection in boundary_out]
        outside: set[str] = set()
        while pending:
            node_key = pending.pop()
            if node_key in outside:
                continue
            outside.add(node_key)
            for target in successors.get(node_key, []):
                if target in locked:
                    raise ValueError(
                        f"Network '{self.name}': cannot lock {sorted(locked)}: the path through {node_key!r} "
                        f"leaves the selection and comes back into it at {target!r}"
                    )
                pending.append(target)

        # Move (do not clone) the locked node objects into the composite's
        # internal network so any parameter/expert shared with unlocked outer
        # nodes keeps its identity across the whole graph.
        internal_nodes: dict[str, BaseNode] = {
            node_key: self.nodes[node_key] for node_key in self.nodes if node_key in locked
        }
        input_node_names = [f"__in_{index}" for index in range(len(boundary_in))]
        output_node_names = [f"__out_{index}" for index in range(len(boundary_out))]
        # The ports' nodes sit beside the locked ones in the inner network, under their own keys and names
        ports = {*input_node_names, *output_node_names}
        clashing = sorted(
            node_key for node_key in locked if node_key in ports or str(self.nodes[node_key].name) in ports
        )
        if clashing:
            raise ValueError(
                f"Network '{self.name}': cannot lock {clashing}, whose keys or names the composite's ports take: "
                f"{sorted(ports)}"
            )
        for in_name, connection in zip(input_node_names, boundary_in, strict=True):
            # This network's schemas, not the parent's attributes, which a shared strict
            # node keeps from the first network that configured it
            parent_schemas = self._output_schemas_by_node.get(connection.source, [])
            if connection.output_index >= len(parent_schemas):
                raise ValueError(
                    f"Network '{self.name}': cannot infer schema for locked input from "
                    f"{connection.source!r}[{connection.output_index}]"
                )
            # Optional where an optional input feeds it, so that a call may leave that input out
            internal_nodes[in_name] = InputNode(
                name=in_name,
                schema=list(parent_schemas[connection.output_index]),
                optional=self._is_optional_input(connection.source),
            )
        for out_name in output_node_names:
            internal_nodes[out_name] = OutputNode(name=out_name)

        # Only once every check has passed; the nodes get their schemas back if the inner network
        # cannot be built
        schema_states = [
            (visit.node, visit.node._capture_schema_state())
            for visit in walk_child_nodes([internal_nodes[node_key] for node_key in locked])
        ]
        for node_key in locked:
            reset_node_graph_state(internal_nodes[node_key])
        try:
            internal_network = Network(name=f"{self.name}::{name}", nodes=internal_nodes)
            # In this network's mode, as the nodes it takes over are
            internal_network.training = self.training
            internal_links = [
                *(
                    Connection(in_name, c.target, 0, c.input_index)
                    for in_name, c in zip(input_node_names, boundary_in, strict=True)
                ),
                *internal,
                *(
                    Connection(c.source, out_name, c.output_index, 0)
                    for out_name, c in zip(output_node_names, boundary_out, strict=True)
                ),
            ]
            # Node by node in the order they run, the outputs last, and each node's ports in order, so
            # that a node's sources are linked before it and its ports linked so far are always 0..n-1
            position = {node_key: index for index, node_key in enumerate(self.execution_order or [])}
            for connection in sorted(
                internal_links, key=lambda c: (position.get(c.target, len(position)), c.target, c.input_index)
            ):
                internal_network.link(
                    connection.source,
                    connection.target,
                    output_index=connection.output_index,
                    input_index=connection.input_index,
                )
            internal_network._update_graph_state(strict=True)

            composite = CompositeNode(
                name=name,
                network=internal_network,
                input_node_names=input_node_names,
                output_node_names=output_node_names,
            )
            cast(torch.nn.Module, composite.model).training = self.training
        except BaseException:
            for schema_node, state in schema_states:
                schema_node._restore_schema_state(state)
            raise

        # Rewire the outer graph: drop locked nodes/edges, insert the composite.
        for node_key in locked:
            self.nodes.pop(node_key)
        self.nodes[name] = composite
        self._validate_unique_node_names()
        rewired: dict[str, list[Connection]] = {}
        for source, connections in self.connections.items():
            for connection in connections:
                if connection.source in locked and connection.target in locked:
                    continue
                new_source = connection.source
                new_output = connection.output_index
                new_target = connection.target
                new_input = connection.input_index
                if connection.source in locked:
                    new_source = name
                    new_output = boundary_out.index(connection)
                if connection.target in locked:
                    new_target = name
                    new_input = boundary_in.index(connection)
                rewired.setdefault(new_source, []).append(Connection(new_source, new_target, new_output, new_input))
        self.connections = rewired
        self._structure_dirty = True
        self._update_graph_state(strict=False)
        return composite

    def export_graph_json(self, *, indent: int = 2) -> str:
        """Return the graph representation as a JSON string."""

        from neubau.visualization import network_to_json

        return network_to_json(self, indent=indent)

    def export_graph_to_file(self, path: str | Path, *, indent: int = 2) -> None:
        """Write the graph representation as JSON to `path`."""

        Path(path).write_text(self.export_graph_json(indent=indent), encoding="utf-8")

    def _create_reverse_connections(self) -> defaultdict[str, list[Connection]]:
        reverse: defaultdict[str, list[Connection]] = defaultdict(list)
        for source, connections in self.connections.items():
            for connection in connections:
                if connection.source != source:
                    raise ValueError(f"Network '{self.name}': invalid connection store for source {source!r}")
                reverse[connection.target].append(connection)
        return reverse

    def _update_graph_state(self, *, strict: bool = True, refresh_modules: bool = True) -> None:
        """Validate graph, compute execution order, configure schemas, and register modules."""

        self.reverse_connections = self._create_reverse_connections()
        self.execution_order = self._topological_order()
        self._position_plan_record = None
        self._validate_input_ports()
        schemas_configured = self._configure_schemas(strict=strict)
        if refresh_modules:
            self._refresh_modules()
        self._structure_dirty = not schemas_configured

    def _topological_order(self) -> list[str]:
        all_nodes = set(self.nodes)
        indegree = {node_key: 0 for node_key in all_nodes}
        adjacency: dict[str, list[str]] = {node_key: [] for node_key in all_nodes}
        connected_nodes: set[str] = set()
        for source, connections in self.connections.items():
            connected_nodes.add(source)
            for connection in connections:
                connected_nodes.add(connection.target)
                adjacency[source].append(connection.target)
                indegree[connection.target] += 1

        queue = deque(sorted(node for node in all_nodes if indegree[node] == 0))
        order: list[str] = []
        while queue:
            node_key = queue.popleft()
            order.append(node_key)
            for target in adjacency[node_key]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)

        if len(order) != len(all_nodes):
            raise ValueError(f"Network '{self.name}': graph contains a cycle")

        return [node_key for node_key in order if node_key in connected_nodes]

    def _validate_input_ports(self) -> None:
        if self.reverse_connections is None:
            return
        for target, incoming in self.reverse_connections.items():
            indices = [connection.input_index for connection in incoming]
            if len(indices) != len(set(indices)):
                raise ValueError(f"Network '{self.name}': duplicate input_index values for {target!r}: {indices}")
            expected = set(range(len(indices)))
            if set(indices) != expected:
                raise ValueError(
                    f"Network '{self.name}': input indices for {target!r} must be contiguous "
                    f"0..{len(indices) - 1}, got {sorted(indices)}"
                )

    def _configure_schemas(self, *, strict: bool = True) -> bool:
        if self.execution_order is None or self.reverse_connections is None:
            return False

        schema_states = {
            id(visit.node): (visit.node, visit.node._capture_schema_state())
            for visit in walk_child_nodes(self.nodes.values())
        }

        try:
            output_schemas_by_node: dict[str, list[list[int]]] = {}
            for node_key in self.execution_order:
                node = self.nodes[node_key]
                parents = self.reverse_connections.get(node_key, [])
                if isinstance(node, InputNode):
                    if node.output_schemas is None:
                        node.configure_from_schema(node.schema)
                    schemas = node.output_schemas or ([node.output_schema] if node.output_schema else [])
                    if not schemas:
                        raise ValueError(f"Input node {node_key!r} has no output schema")
                    output_schemas_by_node[node_key] = [list(schema) for schema in schemas]
                    continue
                if not parents:
                    continue
                input_schemas: list[list[int] | None] = [None] * len(parents)
                for connection in sorted(parents, key=lambda item: item.input_index):
                    parent_schemas = output_schemas_by_node.get(connection.source)
                    if parent_schemas is None:
                        # Only a node without inputs has no schemas here: one that is no input
                        # node and that no connection feeds yet, as while a graph is being linked
                        raise ValueError(
                            f"Network '{self.name}': node {connection.source!r} feeds {node_key!r}, but no "
                            "connection feeds it, so its output schemas are unknown; link its inputs"
                        )
                    if connection.output_index >= len(parent_schemas):
                        raise ValueError(
                            f"Network '{self.name}': source {connection.source!r} does not have "
                            f"output port {connection.output_index}"
                        )
                    input_schemas[connection.input_index] = parent_schemas[connection.output_index]
                concrete_input_schemas = [list(schema) for schema in input_schemas if schema is not None]
                strict_reuse = getattr(node, "schema_reuse", "strict") == "strict"
                previous = schema_states[id(node)][1]["configured_schema"]
                # A node loaded from a checkpoint has the interface it was saved with but no
                # configured_schema, which is not saved
                saved = _saved_interface(schema_states[id(node)][1]) if previous is None else None
                states_before_reuse = (
                    [(visit.node, visit.node._capture_schema_state()) for visit in walk_child_nodes([node])]
                    if strict_reuse and (previous is not None or saved is not None)
                    else []
                )
                output_schemas = node.configure_from_schemas(concrete_input_schemas)
                output_schemas_by_node[node_key] = [list(schema) for schema in output_schemas]
                configured = (
                    concrete_input_schemas,
                    [list(schema) for schema in output_schemas],
                )
                if strict_reuse:
                    if saved is not None and saved != configured and _schemas_match_with_wildcards(saved, configured):
                        # A loaded node keeps its saved interface (and so its state id) when
                        # this network matches it up to wildcard lengths, whichever of the
                        # networks that share it is configured first. A loaded node used
                        # with another interface is configured afresh, as a new node is.
                        for reused_node, state in states_before_reuse:
                            reused_node._restore_schema_state(state)
                        node.configured_schema = saved
                    elif previous is None:
                        node.configured_schema = configured
                    elif previous != configured:
                        if _schemas_match_with_wildcards(previous, configured):
                            # The schemas differ only where one side has a wildcard length. The
                            # node and its children keep the interface of their first
                            # configuration, so the node persists with one state id in every
                            # network; this network's schemas flow on in output_schemas_by_node.
                            for reused_node, state in states_before_reuse:
                                reused_node._restore_schema_state(state)
                        elif node.used_in_networks - {self.name}:
                            raise ValueError(
                                f"Node {node.name!r} was reused with incompatible schemas: "
                                f"previous={previous}, current={configured}"
                            )
                        else:
                            # Only this network uses the node, and its links changed, such as
                            # an optional port linked after the others: the node takes the
                            # interface of its current links
                            node.configured_schema = configured
                node.used_in_networks.add(self.name)
        except ValueError:
            for schema_node, state in schema_states.values():
                schema_node._restore_schema_state(state)
            if strict:
                raise
            return False
        except BaseException:
            for schema_node, state in schema_states.values():
                schema_node._restore_schema_state(state)
            raise
        self._output_schemas_by_node = output_schemas_by_node
        return True

    def _required_input_names(self) -> set[str]:
        """Return the names of the input nodes a call must give: all but the optional ones."""

        if self.execution_order is None:
            return set()
        return {
            node.name
            for node_key in self.execution_order
            if isinstance(node := self.nodes[node_key], InputNode) and not node.optional
        }

    def _is_optional_input(self, node_key: str) -> bool:
        """Return whether ``node_key`` is an optional input node, which a call may leave out."""

        node = self.nodes[node_key]
        return isinstance(node, InputNode) and node.optional

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Run the network; the outermost running network first prepares the forward pass.

        The outermost network makes its run settings the values its nodes run with in the
        running thread, for this forward pass, and records itself for nodes that keep
        per-network records. This happens before PyTorch's module call, so a network compiled
        in place with ``network.compile()`` does it on every call as well, and inside the graph
        that ``torch.compile`` traces of a network it wraps. In eager mode the network also
        leaves its run settings on its nodes (see :meth:`apply_run_settings`) and opens a
        forward pass, in which calls share data such as the stacked weights of a shared
        mixture. A network run inside another one keeps the outer network's.
        """

        if _RUN_STATE.settings is not None:
            return super().__call__(*args, **kwargs)
        with self._outermost_pass():
            return super().__call__(*args, **kwargs)

    @contextlib.contextmanager
    def _outermost_pass(self) -> Iterator[None]:
        """Run as the outermost network: set the run settings and, in eager mode, open a forward pass.

        While ``torch.compile`` traces the network, the reads and writes of the thread's state
        are traced as well: the graph runs with this network's settings and guards on them, so
        a change of them compiles the network again.
        """

        compiling = _is_traced()
        if not compiling and self._leaves_run_settings:
            if self._run_settings_plan is None or _HELD_RUN_SETTINGS_PLAN[0] is not self._run_settings_plan:
                self.apply_run_settings()
        state = _RUN_STATE
        state.network, state.settings = self, self._pass_run_settings()
        # torch.compile cannot trace a context variable, so a traced call opens no forward pass
        pass_token = None if compiling else _FORWARD_PASS.set({})
        try:
            yield
        finally:
            if pass_token is not None:
                _FORWARD_PASS.reset(pass_token)
            state.network, state.settings = None, None

    def forward(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the graph with keyword tensors keyed by input node name.

        In eager mode tensor inputs must be on the network's device. The network works out the
        device on its first call, and again after the nodes of a network change, after a network
        or node moves and before it reports an input on another device. A node whose tensors were
        moved directly through PyTorch, such as with ``node.model.to(...)``, is therefore caught
        by PyTorch's own device checks while the inputs are on the device the network last worked
        out. The check is skipped while ``torch.compile`` traces the network, which keeps the
        whole forward pass in one graph. Called directly rather than through the network's call,
        it prepares the forward pass as the call does.
        """

        if _RUN_STATE.settings is not None:
            return self._run_graph(kwargs)
        with self._outermost_pass():
            return self._run_graph(kwargs)

    def _run_graph(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Run the graph's nodes in execution order on the keyword inputs of ``forward``."""

        if self.execution_order is None or self.reverse_connections is None:
            raise ValueError(f"Network '{self.name}': link nodes before calling")
        # Rebuild graph state only when topology changed; module registration
        # stays stable across forwards so compile/DDP/hooks are not invalidated.
        if self._structure_dirty:
            self._update_graph_state(strict=True)

        required_inputs = self._required_input_names()
        missing = sorted(name for name in required_inputs if name not in kwargs)
        if missing:
            raise ValueError(f"Network '{self.name}': missing required inputs {missing}; provided={sorted(kwargs)}")

        if not _is_traced():
            self._check_input_devices(kwargs)
        # A call for positions (see outputs_at) picks them before the nodes that allow it
        positions = kwargs.get(_POSITIONS_INPUT)
        picked = self._position_plan()[0] if positions is not None else {}

        # Count remaining consumers per source so activations can be freed
        # once all downstream nodes have read them, bounding peak memory.
        remaining_consumers: defaultdict[str, int] = defaultdict(int)
        for parents in self.reverse_connections.values():
            for connection in parents:
                remaining_consumers[connection.source] += 1

        data_buffer: dict[str, tuple[Any, ...]] = {}
        outputs: dict[str, Any] = {}
        for node_key in self.execution_order:
            node = self.nodes[node_key]
            parents = self.reverse_connections.get(node_key, [])
            if isinstance(node, InputNode):
                if node.optional and kwargs.get(node.name) is None:
                    # Left out: the ports the input links to receive None
                    data_buffer[node_key] = (None,)
                    continue
                value = node(kwargs[node.name])
                data_buffer[node_key] = value if isinstance(value, tuple) else (value,)
                continue

            args: list[Any] = [None] * len(parents)
            assigned = [False] * len(parents)
            for connection in sorted(parents, key=lambda item: item.input_index):
                parent_outputs = data_buffer[connection.source]
                if connection.output_index >= len(parent_outputs):
                    raise ValueError(
                        f"Network '{self.name}': {connection.source}[{connection.output_index}] " f"is out of range"
                    )
                args[connection.input_index] = parent_outputs[connection.output_index]
                # None reaches a port only from an optional input left out of the call
                assigned[connection.input_index] = args[connection.input_index] is not None or (
                    self._is_optional_input(connection.source)
                )
            if not all(assigned):
                raise ValueError(f"Network '{self.name}': unassigned inputs for {node_key!r}")
            if positions is not None:
                for index, rank in picked.get(node_key, ()):
                    if args[index] is not None:
                        args[index] = _picked_input(
                            args[index], positions, rank, f"input {index} of node {node.name!r}"
                        )
            # Release consumed activations no longer needed by later nodes.
            for connection in parents:
                remaining_consumers[connection.source] -= 1
                if remaining_consumers[connection.source] == 0:
                    del data_buffer[connection.source]
            value = self._node_runners.get(node_key, node)(*args)
            value_tuple = value if isinstance(value, tuple) else (value,)
            data_buffer[node_key] = value_tuple
            if isinstance(node, OutputNode):
                outputs[node.name] = value_tuple[0]

        if not outputs:
            raise ValueError(f"Network '{self.name}': produced no outputs")
        return outputs

    # ------------------------------------------------------------------
    # Outputs at chosen positions
    # ------------------------------------------------------------------

    def outputs_at(self, positions: Tensor, outputs: Iterable[str] | None = None, /, **inputs: Any) -> dict[str, Any]:
        """Run the network on ``inputs`` and return its outputs at ``positions`` of each sequence only.

        ``positions`` holds indices into the first dimension after the batch: ``(batch,)`` for
        one position per sequence, which that dimension of the outputs then leaves out, or
        ``(batch, count)`` for several, which takes its place. ``outputs`` names the outputs to
        return, all of them by default; each must have that dimension. The outputs are those
        of a call of the network, picked at the positions, up to rounding.

        The network computes only what the positions need of its last nodes: it picks the
        positions from the inputs of the nodes that work position by position and feed nothing
        else (:meth:`~neubau.node_types.base_node.Node.per_position_inputs`), such as a final
        norm and a projection onto a vocabulary, rather than from their outputs. For the last
        token of 32 prompts of 128 tokens, the logits over 50,000 tokens are then 32 rows and
        not 4,096. An output whose nodes do not allow it is computed whole and picked
        afterwards. The nodes before, such as the layers that attend, compute every position
        either way.

        The positions reach the graph as one more keyword of the call, ``outputs_at_positions``,
        so a network compiled in place compiles such a call apart from its other calls, once
        for each number of positions per sequence. The check that the positions lie within the
        sequences is skipped while ``torch.compile`` traces, as every check that reads a
        tensor's contents; positions outside them then raise PyTorch's own index error.
        """

        if not isinstance(positions, Tensor) or positions.ndim not in (1, 2) or positions.is_floating_point():
            got = f"{positions.dtype} of shape {list(positions.shape)}" if isinstance(positions, Tensor) else positions
            raise ValueError(f"outputs_at: positions must be integers of shape (batch,) or (batch, count), got {got}")
        if positions.dtype == torch.bool:
            raise ValueError("outputs_at: positions must be integers, got a boolean mask")
        if self._structure_dirty:
            self._update_graph_state(strict=True)
        narrowed = self._position_plan()[1]
        if _POSITIONS_INPUT in inputs:
            raise ValueError(f"outputs_at: the keyword {_POSITIONS_INPUT!r} carries the positions and names no input")
        chosen_positions = positions.long().reshape(int(positions.shape[0]), -1)
        device = next((value.device for value in inputs.values() if isinstance(value, Tensor)), None)
        if device is not None:
            chosen_positions = chosen_positions.to(device)
        results = self(**inputs, **{_POSITIONS_INPUT: chosen_positions})
        names = list(results) if outputs is None else list(outputs)
        missing = [name for name in names if name not in results]
        if missing:
            raise ValueError(f"outputs_at: the network has no outputs {missing}; it has {sorted(results)}")
        chosen: dict[str, Any] = {}
        for name in names:
            value = results[name]
            if name not in narrowed:
                value = _at_positions(value, chosen_positions, what=f"output {name!r}")
            chosen[name] = value.squeeze(1) if positions.ndim == 1 else value
        return chosen

    def _position_plan(self) -> tuple[dict[str, tuple[tuple[int, int], ...]], frozenset[str]]:
        """Return the input ports to pick positions at, by node key, and the names of the outputs this narrows.

        Each port comes with the number of dimensions of its schema, which a tensor with a
        batch dimension exceeds by one.

        A port takes positions if its node maps it along the last dimension only
        (``Node.per_position_inputs``) and its schema has a dimension before the last, which
        the positions index. The nodes of the tail have such ports and feed only such ports of
        other nodes of the tail. Whatever enters the tail from outside it through such a port
        is picked at the positions, so the tail computes those alone. An output that no node
        of the tail feeds is left out of it: picking at the output itself saves nothing, and
        the call then leaves alone an output that is not asked for, whatever its shape.
        """

        if self._position_plan_record is not None:
            return self._position_plan_record
        if self.execution_order is None or self.reverse_connections is None:
            raise ValueError(f"Network '{self.name}': link nodes before calling")
        if any(isinstance(node, InputNode) and node.name == _POSITIONS_INPUT for node in self.nodes.values()):
            raise ValueError(
                f"Network '{self.name}': the input {_POSITIONS_INPUT!r} has the name under which outputs_at "
                "gives its positions to the graph; give the input another name"
            )
        schemas = self._output_schemas_by_node
        ports: dict[str, set[int]] = {}
        for key, node in self.nodes.items():
            declared = set(node.per_position_inputs())
            ports[key] = {
                parent.input_index
                for parent in self.reverse_connections.get(key, [])
                if parent.input_index in declared and len(schemas[parent.source][parent.output_index]) >= 2
            }
        tail: set[str] = set()
        for key in reversed(self.execution_order):
            if ports[key] and all(
                consumer.target in tail and consumer.input_index in ports[consumer.target]
                for consumer in self.connections.get(key, [])
            ):
                tail.add(key)
        for key in self.execution_order:
            if isinstance(self.nodes[key], OutputNode) and key in tail:
                if not any(parent.source in tail for parent in self.reverse_connections.get(key, [])):
                    tail.discard(key)
        picked: dict[str, tuple[tuple[int, int], ...]] = {}
        for key in tail:
            entering = sorted(
                (parent.input_index, len(schemas[parent.source][parent.output_index]))
                for parent in self.reverse_connections.get(key, [])
                if parent.input_index in ports[key] and parent.source not in tail
            )
            if entering:
                picked[key] = tuple(entering)
        narrowed = frozenset(self.nodes[key].name for key in tail if isinstance(self.nodes[key], OutputNode))
        self._position_plan_record = (picked, narrowed)
        return self._position_plan_record

    # ------------------------------------------------------------------
    # Run settings
    # ------------------------------------------------------------------

    @property
    def run_settings(self) -> dict[str, Any]:
        """Return the run settings this network sets on all of its nodes that take them."""

        return dict(self._run_settings)

    def set_run_settings(self, nodes: str | Iterable[str] | None = None, **settings: Any) -> None:
        """Set how this network runs its nodes.

        Run settings choose how a node computes, not what it computes:
        ``activation_checkpointing``, ``padding_side``, ``right_padding_check``, ``dispatch``,
        ``attention_kernel`` and ``kv_cache`` (see :mod:`neubau.run_settings`). They are no part of a node's state
        ID. The network saves them in its own manifest, so changing one gives the network a new
        state ID and leaves its nodes' state IDs as they are; ``kv_cache``, which holds a
        :class:`~neubau.generation.KVCache`, is never saved.

        Without ``nodes``, each setting applies to every node of the network that takes it,
        child nodes included, and replaces any value set for single nodes. With ``nodes``, one
        or more node keys of this network, it applies to those nodes and their child nodes, and
        each key needs at least one node there that takes it. Settings apply in the order of the
        calls, as assignments do.

        A node also has its own value of each setting it takes, from its constructor or an
        assignment, which is validated. Whenever the network runs as the outermost network, its
        nodes run with its value where it sets one, and otherwise with their own value. So a node
        that several networks share runs with the settings of the network that runs it, and a
        network that sets no value runs a node with the node's own one, whichever network ran
        the node before. A checkpointed layer recomputes in backward with the settings of its
        forward pass. The network saves the nodes' own values that differ from what it would
        otherwise set, with its own settings.

        The nodes read the values of the forward pass from state that belongs to the running
        thread, so networks that share nodes run with their own settings in several threads at
        once. A network compiled in place with ``network.compile()`` sets them on every call, and
        one wrapped with ``torch.compile(network)`` sets them in the graph it traces, which
        guards on them: a changed value compiles the network again. Outside forward passes a
        node runs with, and its properties return, the values it holds, which the network sets
        now, when nodes are added, on loading and when it runs in eager mode (see
        :meth:`apply_run_settings`).
        """

        from neubau.run_settings import validate_run_setting

        validated = {str(name): validate_run_setting(str(name), value) for name, value in settings.items()}
        if nodes is None:
            # A new mapping rather than a change of the one that forward passes running now read
            self._run_settings = {**self._run_settings, **validated}
            for name in validated:
                for record in self._node_run_settings.values():
                    record.pop(name, None)
            self._node_run_settings = {key: record for key, record in self._node_run_settings.items() if record}
        else:
            node_keys = [nodes] if isinstance(nodes, str) else [str(key) for key in nodes]
            missing = sorted(key for key in node_keys if key not in self.nodes)
            if missing:
                raise ValueError(f"Network '{self.name}' has no nodes {missing}")
            # Check every node key before recording anything, so a failing call changes nothing.
            updates: list[tuple[str, str, Any]] = []
            for node_key in node_keys:
                subtree = [visit.node for visit in walk_child_nodes([self.nodes[node_key]])]
                for name, value in validated.items():
                    takers = [node for node in subtree if name in getattr(node, "RUN_SETTINGS", {})]
                    if not takers:
                        raise ValueError(
                            f"Network '{self.name}': no node at {node_key!r} or among its child nodes "
                            f"takes the run setting {name!r}"
                        )
                    updates.extend((str(node.object_id), name, value) for node in takers)
            for object_id, name, value in updates:
                self._node_run_settings.setdefault(object_id, {})[name] = value
        self._plan_run_settings()
        self.apply_run_settings()
        messages: list[str] = []
        for visit in walk_child_nodes(self.nodes.values()):
            message = visit.node._run_settings_warning() if hasattr(visit.node, "_run_settings_warning") else None
            if message is not None and message not in messages:
                messages.append(message)
        for message in messages:
            warnings.warn(message, UserWarning, stacklevel=2)

    def apply_run_settings(self) -> None:
        """Set the values this network's nodes hold: its settings, else the nodes' own values.

        A node runs with the values it holds outside forward passes, for example when it is
        called directly, and its run-setting properties return them there; within a forward
        pass the nodes run with the settings of its outermost network, whatever they hold. The
        network sets the values when its settings are set, when nodes are added, on loading and
        when it runs as the outermost network in eager mode, unless its nodes hold its values
        already. A network wrapped with ``torch.compile(network)`` leaves them as they are.
        """

        if self._run_settings_plan is None:
            self._plan_run_settings()
        assert self._run_settings_plan is not None
        for node, name, value in self._run_settings_plan:
            node._apply_run_setting(name, value)
        _HELD_RUN_SETTINGS_PLAN[0] = self._run_settings_plan

    def _pass_run_settings(self) -> _PassRunSettings:
        """Return the run settings that this network's forward passes run with (see ``_RunState``)."""

        return self._run_settings, self._run_records_key

    def _plan_run_settings(self) -> list[tuple[Any, dict[str, Any]]]:
        """Work out which run settings this network sets on its nodes, after a change of them.

        Makes the list of ``(node, setting, value)`` for every run setting of every node of this
        network, in which the value is the network's, for the node or network-wide, or None
        where the node runs with its own value. Has the nodes keep the values set for them alone
        under the key of the network's forward passes (see ``_record_run_settings``). Returns
        each node with those values.
        """

        plan: list[tuple[Any, str, Any]] = []
        members: list[tuple[Any, dict[str, Any]]] = []
        signature: list[tuple[int, tuple[int, ...]]] = []
        for visit in walk_child_nodes(self.nodes.values()):
            node = visit.node
            names = getattr(node, "RUN_SETTINGS", {})
            if not names:
                continue
            record = self._node_run_settings.get(str(node.object_id), {})
            members.append((node, {name: value for name, value in record.items() if name in names}))
            signature.append((visit.root_index, visit.child_path))
            for name in names:
                plan.append((node, name, record.get(name, self._run_settings.get(name))))
        self._run_settings_plan = plan
        self._run_records_key = _record_run_settings((list(self.nodes), signature), members)
        return members

    def _run_settings_to_save(self) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Return the network-wide run settings and, by node object ID, the other node values.

        A node's value is saved when it differs from what the loaded network gives it: the
        network-wide value or, without one, the node type's default. Values set for single
        nodes count, and so do the nodes' own values (from their constructors or assignments,
        not values other networks set) for settings the network does not set. Settings in
        ``UNSAVED_RUN_SETTINGS``, such as ``kv_cache``, are left out.
        """

        from neubau.run_settings import UNSAVED_RUN_SETTINGS

        node_values: dict[str, dict[str, Any]] = {}
        for visit in walk_child_nodes(self.nodes.values()):
            node = visit.node
            defaults = getattr(node, "RUN_SETTINGS", {})
            if not defaults:
                continue
            own_record = self._node_run_settings.get(str(node.object_id), {})
            values: dict[str, Any] = {}
            for name, default in sorted(defaults.items()):
                if name in UNSAVED_RUN_SETTINGS:
                    continue
                if name in own_record:
                    value = own_record[name]
                elif name in self._run_settings:
                    continue
                else:
                    value = node._own_run_setting(name)
                if value != self._run_settings.get(name, default):
                    values[name] = value
            if values:
                node_values[str(node.object_id)] = values
        network_values = {name: value for name, value in self._run_settings.items() if name not in UNSAVED_RUN_SETTINGS}
        return dict(sorted(network_values.items())), dict(sorted(node_values.items()))

    def _restore_run_settings(self, run_settings: dict[str, Any], node_run_settings: dict[str, dict[str, Any]]) -> None:
        """Restore run settings a manifest holds and set them on the nodes."""

        from neubau.run_settings import validate_run_settings

        self._run_settings = validate_run_settings(run_settings, context=f"Network '{self.name}'")
        self._node_run_settings = {
            str(object_id): validate_run_settings(values, context=f"Network '{self.name}' node {object_id!r}")
            for object_id, values in node_run_settings.items()
        }
        # Every saved value must belong to a node of this network that takes the setting
        taken: dict[str, set[str]] = {}
        for visit in walk_child_nodes(self.nodes.values()):
            taken.setdefault(str(visit.node.object_id), set()).update(getattr(visit.node, "RUN_SETTINGS", {}))
        for object_id, values in self._node_run_settings.items():
            if object_id not in taken:
                raise ValueError(f"Network '{self.name}' saves run settings for node {object_id!r}, which it lacks")
            refused = sorted(set(values) - taken[object_id])
            if refused:
                raise ValueError(
                    f"Network '{self.name}' saves run settings {refused} for node {object_id!r}, which takes none of them"
                )
        self._plan_run_settings()
        self.apply_run_settings()

    # ------------------------------------------------------------------
    # Training history and statistics
    # ------------------------------------------------------------------

    def record_training(
        self,
        tokens: int,
        *,
        sources: str | Iterable[str] = (),
        tasks: str | Iterable[str] = (),
        steps: int = 1,
    ) -> None:
        """Record that this network trained on ``tokens`` tokens of the data ``sources`` for ``tasks``.

        The record goes into the history of every node of the network that trains, once each, child
        nodes and the nodes of composite nodes included: a node trains if it or one of its child
        nodes has a parameter that requires gradients. Frozen nodes and nodes without parameters
        record nothing. A node that several networks share collects the records of each network
        that records training, so record each batch once, on the network that trained on it (see
        :meth:`neubau.node_types.base_node.Node.record_training`).
        """

        record_training(self.nodes.values(), tokens=tokens, sources=sources, tasks=tasks, steps=steps)

    def enable_statistics(
        self, enabled: bool = True, *, types: type[BaseNode] | tuple[type[BaseNode], ...] | None = None
    ) -> None:
        """Make every node of the network that counts statistics count them while it trains, or stop.

        Counting is off by default; ``enable_statistics(False)`` turns it off again. The nodes include
        child nodes and the nodes of composite nodes. ``types``, a node type or a tuple of them, limits
        it to the nodes of those types, such as ``SparseTopKMoELayerNode`` for the routing of the
        mixtures alone: an encoder layer's attention statistics take a second computation of its
        attention weights. A node that several networks share counts whenever it trains, in any of
        them (see :meth:`neubau.node_types.base_node.Node.statistics`).
        """

        enabled = validate_flag("enabled", enabled)
        selected = None if types is None else types if isinstance(types, tuple) else (types,)
        for node_type in selected or ():
            if not (isinstance(node_type, type) and issubclass(node_type, BaseNode)):
                raise ValueError(f"types must be node types, got {node_type!r}")
            if not node_type.STATISTICS:
                raise ValueError(f"{node_type.__name__} counts no statistics")
        for node in self._nodes_with_statistics():
            if selected is None or isinstance(node, selected):
                node.statistics_enabled = enabled

    def statistics(self) -> dict[str, dict[str, Any]]:
        """Return the statistics of the nodes of the network that count or counted them, by node name.

        These are the nodes whose statistics are enabled, or were since they were made or loaded.
        Reading them copies the counters to the host, which waits for the device. Two such nodes with
        the same name raise a ``ValueError``; read them from the nodes then.
        """

        statistics: dict[str, dict[str, Any]] = {}
        for node in self._nodes_with_statistics():
            if not node.__dict__.get("_statistics_counters"):
                continue
            if node.name in statistics:
                raise ValueError(f"Network '{self.name}' has several nodes named {node.name!r} that count statistics")
            statistics[node.name] = node.statistics()
        return statistics

    def reset_statistics(self) -> None:
        """Set the statistics of every node of the network to zero (see ``Node.reset_statistics``)."""

        for node in self._nodes_with_statistics():
            node.reset_statistics()

    def _nodes_with_statistics(self) -> list[BaseNode]:
        """Return the nodes of the network's hierarchy whose types count statistics, each once.

        Child nodes that their node does not run, such as the layer whose attention an encoder
        layer shares, count nothing there and are left out.
        """

        return [visit.node for visit in walk_child_nodes(self.nodes.values(), run_only=True) if visit.node.STATISTICS]

    def export_graph_repr(self) -> dict[str, Any]:
        """Return a JSON-friendly graph representation."""

        from neubau.visualization import network_to_dict

        return network_to_dict(self)

    def save(
        self,
        *,
        parts_dir: str | os.PathLike[str] | None = None,
        overwrite: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Save this network and return its object id."""

        from neubau.persistence.networks import save_network

        state_id = save_network(
            self,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            overwrite=overwrite,
            metadata=metadata,
        )
        self.last_saved_state_id = state_id
        return self.object_id

    @classmethod
    def load(
        cls,
        object_id: str,
        *,
        parts_dir: str | os.PathLike[str] | None = None,
        map_location: torch.device | str | None = "cpu",
        node_cache: dict[str, Any] | None = None,
        place_experts: bool = True,
    ) -> "Network":
        """Load a saved network (see :func:`neubau.persistence.networks.load_network`).

        Networks loaded with the same ``node_cache``, a dict that starts empty, share the node
        objects of the saved node states they have in common.
        """

        from neubau.persistence.networks import load_network

        return load_network(
            object_id,
            parts_dir=Path(".parts") if parts_dir is None else parts_dir,
            map_location=map_location,
            node_cache=node_cache,
            place_experts=place_experts,
        )


__all__ = ["Connection", "Network"]
