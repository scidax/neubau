from __future__ import annotations

from typing import Any

from torch import Tensor

from neubau.constants import WILDCARD_DIM
from neubau.node_types.base_node import Node, Schema
from neubau.utils import ensure_int_list, infer_schema


class InputNode(Node):
    """A network input with a per-sample or full unbatched schema.

    A tensor may match the schema directly or have one leading batch axis. A
    schema entry of :data:`WILDCARD_DIM` (``-1``) matches any size on that axis.

    An ``optional`` input may be left out of a network's call, or given as None. The ports it
    links to then receive None, so only ports that take None, such as the document index of a
    :class:`~neubau.node_types.transformer_blocks.CausalEncoderLayer`, may follow it.
    """

    def __init__(
        self,
        name: str,
        schema: Schema | None = None,
        data_sample: Tensor | None = None,
        *,
        optional: bool = False,
    ) -> None:
        """Create an input node from a schema or sample tensor."""

        super().__init__(name=name)
        self.type = "input_node"
        self.optional = bool(optional)
        if schema is not None:
            self.schema = ensure_int_list(schema)
        elif data_sample is not None and data_sample.numel() > 0:
            self.schema = infer_schema(data_sample)
        else:
            raise ValueError(f"InputNode {name!r}: provide either a schema or a data sample")

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted input configuration, with ``optional`` only where set, so other inputs keep their state IDs."""

        config: dict[str, Any] = {"schema": list(self.schema)}
        if self.optional:
            config["optional"] = True
        return config

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> InputNode:
        """Create an input node from persisted configuration."""

        schema = payload.get("schema")
        if not isinstance(schema, list):
            raise ValueError(f"InputNode payload missing list 'schema': {payload}")
        return cls(name=name, schema=schema, optional=bool(payload.get("optional", False)))

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Configure this input to emit its declared schema."""

        _ = input_schema
        self.input_schema = list(self.schema)
        self.input_schemas = [list(self.schema)]
        self.output_schema = list(self.schema)
        self.output_schemas = [list(self.schema)]
        self.initialized_in_network = True
        return list(self.schema)

    def __call__(self, data: Tensor) -> tuple[Tensor, ...]:
        """Return `data` after shape validation."""

        if data.ndim == len(self.schema):
            actual = list(data.shape)
        elif data.ndim == len(self.schema) + 1:
            actual = list(data.shape[1:])
        else:
            raise ValueError(
                f"InputNode {self.name!r}: input shape {list(data.shape)} must match "
                f"schema {self.schema} with at most one leading batch axis"
            )
        for actual_dim, expected_dim in zip(actual, self.schema, strict=True):
            if int(expected_dim) != WILDCARD_DIM and int(actual_dim) != int(expected_dim):
                raise ValueError(
                    f"InputNode {self.name!r}: input shape {actual} does not match " f"schema {self.schema}"
                )
        return (data,)


class OutputNode(Node):
    """A network output with an optional expected schema."""

    def __init__(self, name: str, schema: Schema | None = None) -> None:
        """Create an output boundary node."""

        super().__init__(name=name)
        self.type = "output_node"
        self.schema = ensure_int_list(schema) if schema is not None else None

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted output configuration."""

        return {"schema": None if self.schema is None else list(self.schema)}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> OutputNode:
        """Create an output node from persisted configuration."""

        schema = payload.get("schema")
        if schema is not None and not isinstance(schema, list):
            raise ValueError(f"OutputNode payload has invalid 'schema': {payload}")
        return cls(name=name, schema=schema)

    def configure_from_schema(self, input_schema: Schema) -> Schema:
        """Configure this output from its parent schema."""

        schema = ensure_int_list(input_schema)
        if self.schema is not None and self.schema != schema:
            raise ValueError(f"OutputNode {self.name!r} expected schema {self.schema}, got {schema}")
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(schema)
        self.output_schemas = [list(schema)]
        self.initialized_in_network = True
        return list(schema)

    def per_position_inputs(self) -> tuple[int, ...]:
        """The input, which the output passes on as it is; none with a schema, which fixes the number of positions."""

        return (0,) if self.schema is None else ()

    def __call__(self, data: Tensor) -> tuple[Tensor, ...]:
        """Return `data` after optional shape validation."""

        if self.schema is not None:
            if data.ndim == len(self.schema):
                actual = list(data.shape)
            elif data.ndim == len(self.schema) + 1:
                actual = list(data.shape[1:])
            else:
                actual = list(data.shape)
            if actual != self.schema:
                raise ValueError(
                    f"OutputNode {self.name!r}: output shape {actual} does not match " f"schema {self.schema}"
                )
        return (data,)


__all__ = ["InputNode", "OutputNode", "WILDCARD_DIM"]
