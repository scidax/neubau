from __future__ import annotations

from typing import TYPE_CHECKING, Any
import torch

from neubau.constants import WILDCARD_DIM
from neubau.node_types.base_node import Node, Schemas

if TYPE_CHECKING:
    from neubau.network import Network


class CompositeNode(Node):
    """Wrap an internal core network as a reusable node.

    Each outer input schema must fit the schema of its internal input node: the same rank,
    and every dimension equal, or a wildcard (``WILDCARD_DIM``) in the internal schema,
    which accepts any concrete size. A wildcard in the outer schema needs a wildcard inside
    too, since an internal fixed size cannot take every size. The output schemas are those
    of the internal network, wildcards included.
    """

    def __init__(
        self,
        name: str,
        *,
        network: Network,
        input_node_names: list[str],
        output_node_names: list[str],
    ) -> None:
        """Create a composite node from an internal network."""

        super().__init__(name=name)
        self.type = "composite_node"
        self.network = network
        self.input_node_names = list(input_node_names)
        self.output_node_names = list(output_node_names)
        self.model = torch.nn.ModuleDict()
        self.refresh_model()
        self.trainable = any(parameter.requires_grad for parameter in self.model.parameters())

    def refresh_model(self) -> None:
        """Hold the current modules of the internal network's nodes again, after some of them were replaced.

        Code that gives an internal node a new ``model``, such as quantising its attention,
        calls this, or the composite would keep saving the replaced module as weights of its
        own. The ``ModuleDict`` is refilled in place, so networks and composites that hold this
        one keep holding it.
        """

        self.network._refresh_modules()
        modules = self.model
        if not isinstance(modules, torch.nn.ModuleDict):
            raise TypeError(f"Composite node '{self.name}' holds no ModuleDict of internal modules")
        modules.clear()
        modules.update(
            {
                str(key).replace(".", "_"): node.model
                for key, node in self.network.nodes.items()
                if node.model is not None
            }
        )

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted composite configuration."""

        return {
            "input_node_names": list(self.input_node_names),
            "output_node_names": list(self.output_node_names),
            "internal_network_object_id": self.network.object_id,
            "internal_network_state_id": self.network.state_id,
        }

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> CompositeNode:
        """Reject direct loading without the internal network object."""

        _ = name, payload
        raise ValueError("CompositeNode requires loading its internal network first")

    @classmethod
    def from_persisted_storage(
        cls,
        *,
        name: str,
        payload: dict[str, Any],
        parts_dir: Any,
        node_cache: dict[str, Any] | None = None,
        child_nodes: list[Node] | None = None,
        map_location: torch.device | str | None = "cpu",
    ) -> CompositeNode:
        """Rebuild a composite node by loading its referenced internal network."""

        from neubau.persistence.networks import load_network

        _ = child_nodes
        internal_object_id = payload.get("internal_network_object_id")
        internal_state_id = payload.get("internal_network_state_id")
        if not isinstance(internal_object_id, str) or not isinstance(internal_state_id, str):
            raise ValueError("CompositeNode persisted payload missing internal network refs")
        input_node_names = payload.get("input_node_names")
        output_node_names = payload.get("output_node_names")
        if not isinstance(input_node_names, list) or not isinstance(output_node_names, list):
            raise ValueError("CompositeNode persisted payload missing boundary node names")
        internal_network = load_network(
            internal_object_id,
            parts_dir=parts_dir,
            state_id=internal_state_id,
            map_location=map_location,
            node_cache=node_cache,
            # The outermost network places the experts of the nodes of composite nodes too
            place_experts=False,
            # Parent node load already owns the persistence transaction.
            _within_transaction=True,
        )
        return cls(
            name=name,
            network=internal_network,
            input_node_names=[str(node_name) for node_name in input_node_names],
            output_node_names=[str(node_name) for node_name in output_node_names],
        )

    @property
    def device(self) -> torch.device | None:
        """Return the internal network device."""

        return self.network.device

    def to(self, device: torch.device | str) -> CompositeNode:
        """Move the internal network to `device`."""

        self.network.to(device)
        return self

    def child_nodes(self) -> list[Node]:
        """Return all internal nodes, sorted by key.

        A loaded network lists its nodes by key, so the order, and with it the names of the
        parameters that a network holding the composite registers, stays the same after loading.
        """

        return [self.network.nodes[key] for key in sorted(self.network.nodes)]

    def include_own_parameters_with_children(self) -> bool:
        """Avoid double-counting the wrapper ModuleDict."""

        return False

    def configure_from_schemas(self, input_schemas: Schemas) -> Schemas:
        """Validate boundary schemas and return internal output schemas."""

        if len(input_schemas) != len(self.input_node_names):
            raise ValueError(
                f"CompositeNode {self.name!r} expected {len(self.input_node_names)} inputs, "
                f"got {len(input_schemas)}"
            )
        for schema, node_key in zip(input_schemas, self.input_node_names, strict=True):
            node = self.network.nodes.get(node_key)
            if node is None:
                raise ValueError(
                    f"CompositeNode {self.name!r} internal input key {node_key!r} "
                    f"is not available; available keys: {sorted(self.network.nodes)}"
                )
            if getattr(node, "type", None) != "input_node":
                raise ValueError(f"Internal node {node_key!r} is not an input node")
            expected_schema = list(getattr(node, "schema", []))
            if not _schema_fits(list(schema), expected_schema):
                raise ValueError(
                    f"CompositeNode {self.name!r} schema mismatch for {node_key!r}: "
                    f"expected {expected_schema} ({WILDCARD_DIM} accepts any size), got {list(schema)}"
                )
        output_schemas: Schemas = []
        for node_key in self.output_node_names:
            node = self.network.nodes.get(node_key)
            if node is None:
                raise ValueError(
                    f"CompositeNode {self.name!r} internal output key {node_key!r} "
                    f"is not available; available keys: {sorted(self.network.nodes)}"
                )
            if getattr(node, "type", None) != "output_node":
                raise ValueError(f"Internal node {node_key!r} is not an output node")
            if node.input_schema is None:
                raise ValueError(f"Internal output {node_key!r} is not configured")
            output_schemas.append(list(node.input_schema))
        self.input_schemas = [list(schema) for schema in input_schemas]
        self.output_schemas = [list(schema) for schema in output_schemas]
        self.input_schema = self.input_schemas[0] if self.input_schemas else None
        self.output_schema = self.output_schemas[0] if self.output_schemas else None
        self.initialized_in_network = True
        return [list(schema) for schema in output_schemas]

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Execute the internal network with positional inputs mapped by name."""

        kwargs = {
            self.network.nodes[input_key].name: value
            for input_key, value in zip(self.input_node_names, inputs, strict=True)
        }
        outputs = self.network(**kwargs)
        return tuple(outputs[self.network.nodes[output_key].name] for output_key in self.output_node_names)


def _schema_fits(outer: list[int], internal: list[int]) -> bool:
    """Return whether an outer schema fits an internal input schema (see ``CompositeNode``)."""

    if len(outer) != len(internal):
        return False
    return all(inner_dim in (WILDCARD_DIM, outer_dim) for outer_dim, inner_dim in zip(outer, internal, strict=True))


__all__ = ["CompositeNode"]
