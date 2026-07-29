from __future__ import annotations

from typing import Any

from torch import Tensor

from baukasten_core.node_types.base_node import Node, Schema
from baukasten_core.utils import ensure_int_list, infer_schema

# Schema dimension sentinel meaning "any size along this axis".
WILDCARD_DIM = -1


class InputNode(Node):
    """A network input with a per-sample schema.

    By default the first tensor axis is treated as the batch dimension and the
    schema describes the per-sample shape (``data.shape[1:]``). Set
    ``unbatched=True`` for inputs that carry no batch axis, such as an unbatched
    causal attention mask of shape ``(T, T)``; the schema then describes the full
    tensor shape. A schema entry of :data:`WILDCARD_DIM` (``-1``) matches any size
    along that axis.
    """

    def __init__(
        self,
        name: str,
        schema: Schema | None = None,
        data_sample: Tensor | None = None,
        unbatched: bool = False,
    ) -> None:
        """Create an input node from a schema or sample tensor."""

        super().__init__(name=name)
        self.type = "input_node"
        self.unbatched = bool(unbatched)
        if schema is not None:
            self.schema = ensure_int_list(schema)
        elif data_sample is not None and data_sample.numel() > 0:
            self.schema = (
                list(data_sample.shape)
                if self.unbatched
                else infer_schema(data_sample)
            )
        else:
            raise ValueError(
                f"InputNode {name!r}: provide either a schema or a data sample"
            )

    def to_persisted_config(self) -> dict[str, Any]:
        """Return persisted input configuration."""

        return {"schema": list(self.schema), "unbatched": self.unbatched}

    @classmethod
    def from_persisted_config(cls, *, name: str, payload: dict[str, Any]) -> InputNode:
        """Create an input node from persisted configuration."""

        schema = payload.get("schema")
        if not isinstance(schema, list):
            raise ValueError(f"InputNode payload missing list 'schema': {payload}")
        return cls(name=name, schema=schema, unbatched=bool(payload.get("unbatched", False)))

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

        # Unbatched inputs validate the full shape; batched inputs skip axis 0.
        actual = list(data.shape) if self.unbatched else list(data.shape[1:])
        if len(actual) != len(self.schema):
            axis_note = "shape" if self.unbatched else "per-sample shape"
            raise ValueError(
                f"InputNode {self.name!r}: input {axis_note} {actual} has {len(actual)} "
                f"dims but schema {self.schema} has {len(self.schema)} dims"
            )
        for actual_dim, expected_dim in zip(actual, self.schema, strict=True):
            if int(expected_dim) != WILDCARD_DIM and int(actual_dim) != int(expected_dim):
                raise ValueError(
                    f"InputNode {self.name!r}: input shape {actual} does not match "
                    f"schema {self.schema}"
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
            raise ValueError(
                f"OutputNode {self.name!r} expected schema {self.schema}, got {schema}"
            )
        self.input_schema = schema
        self.input_schemas = [list(schema)]
        self.output_schema = list(schema)
        self.output_schemas = [list(schema)]
        self.initialized_in_network = True
        return list(schema)

    def __call__(self, data: Tensor) -> tuple[Tensor, ...]:
        """Return `data` after optional shape validation."""

        if self.schema is not None and list(data.shape[1:]) != self.schema:
            raise ValueError(
                f"OutputNode {self.name!r}: output shape {list(data.shape[1:])} "
                f"does not match schema {self.schema}"
            )
        return (data,)


__all__ = ["InputNode", "OutputNode", "WILDCARD_DIM"]
