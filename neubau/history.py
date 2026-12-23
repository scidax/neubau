from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, cast

import torch

from neubau.utils import walk_child_nodes

# The key under which a training record aggregates: its sorted data sources and tasks
_RecordKey = tuple[tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class StateRef:
    """One saved node state: the node's object ID and the state's ID."""

    object_id: str
    state_id: str


@dataclass(frozen=True, slots=True)
class TrainingRecord:
    """Training on one combination of data sources and tasks: how many tokens, in how many steps.

    ``sources`` and ``tasks`` are sorted and hold each name once, so the records of one combination
    add up however their names were ordered.
    """

    sources: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()
    tokens: int = 0
    steps: int = 0

    def __post_init__(self) -> None:
        """Validate the counts and normalise the names."""

        object.__setattr__(self, "sources", _names("sources", self.sources))
        object.__setattr__(self, "tasks", _names("tasks", self.tasks))
        object.__setattr__(self, "tokens", _count("tokens", self.tokens))
        object.__setattr__(self, "steps", _count("steps", self.steps))

    @property
    def key(self) -> _RecordKey:
        """Return the combination of sources and tasks that this record counts."""

        return self.sources, self.tasks

    def to_manifest(self) -> dict[str, Any]:
        """Return the record as a JSON object."""

        return {"sources": list(self.sources), "tasks": list(self.tasks), "tokens": self.tokens, "steps": self.steps}

    @classmethod
    def from_manifest(cls, payload: Any, *, context: str) -> TrainingRecord:
        """Return the record that ``to_manifest`` wrote, or raise ``ValueError``."""

        if not isinstance(payload, dict):
            raise ValueError(f"{context} must be an object, got {type(payload).__name__}")
        unknown = sorted(set(payload) - {"sources", "tasks", "tokens", "steps"})
        if unknown:
            raise ValueError(f"{context} has unknown fields {unknown}")
        for name in ("sources", "tasks"):
            if not isinstance(payload.get(name), list):
                raise ValueError(f"{context} field {name!r} must be an array, got {payload.get(name)!r}")
        try:
            return cls(
                sources=tuple(payload["sources"]),
                tasks=tuple(payload["tasks"]),
                # A missing or invalid count raises in validation
                tokens=cast(int, payload.get("tokens")),
                steps=cast(int, payload.get("steps")),
            )
        except ValueError as error:
            raise ValueError(f"{context}: {error}") from None


@dataclass(frozen=True, slots=True)
class NodeHistory:
    """The history of one node state: the saved state it was trained from, and the training since.

    ``parent`` is the saved state whose weights this state was trained from, None for a node that
    started from its initialisation or from a file without a history. ``training`` holds the training
    since ``parent``, one record per combination of data sources and tasks; ``total`` adds it to the
    parent's own total, so it covers every recorded state of the lineage, also after old states have
    been pruned. ``statistics`` are the statistics the node counted in that training (see
    :meth:`~neubau.node_types.base_node.Node.statistics`), empty if it counted none.
    """

    parent: StateRef | None = None
    training: tuple[TrainingRecord, ...] = ()
    total: tuple[TrainingRecord, ...] = ()
    statistics: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        """Return the number of tokens trained on since the parent state."""

        return sum(record.tokens for record in self.training)

    @property
    def total_tokens(self) -> int:
        """Return the number of tokens trained on over the whole recorded lineage."""

        return sum(record.tokens for record in self.total)

    def to_manifest(self) -> dict[str, Any]:
        """Return the history as the JSON object that a node manifest holds."""

        payload: dict[str, Any] = {
            "parent": None
            if self.parent is None
            else {"object_id": self.parent.object_id, "state_id": self.parent.state_id},
            "training": [record.to_manifest() for record in self.training],
            "total": [record.to_manifest() for record in self.total],
        }
        if self.statistics:
            payload["statistics"] = self.statistics
        return payload

    @classmethod
    def from_manifest(cls, payload: Any, *, context: str) -> NodeHistory:
        """Return the history that ``to_manifest`` wrote, or raise ``ValueError``.

        A manifest without a history, as NEUBAU 0.2.0 and earlier wrote them, gives an empty one.
        """

        from neubau.persistence.backend import validate_object_id, validate_state_id

        if payload is None:
            return cls()
        context = f"{context} history"
        if not isinstance(payload, dict):
            raise ValueError(f"{context} must be an object, got {type(payload).__name__}")
        unknown = sorted(set(payload) - {"parent", "training", "total", "statistics"})
        if unknown:
            raise ValueError(f"{context} has unknown fields {unknown}")
        raw_parent = payload.get("parent")
        parent: StateRef | None = None
        if raw_parent is not None:
            if not isinstance(raw_parent, dict) or set(raw_parent) != {"object_id", "state_id"}:
                raise ValueError(f"{context} field 'parent' must be null or an object ID and a state ID")
            parent = StateRef(validate_object_id(raw_parent["object_id"]), validate_state_id(raw_parent["state_id"]))
        records: dict[str, tuple[TrainingRecord, ...]] = {}
        for name in ("training", "total"):
            raw_records = payload.get(name, [])
            if not isinstance(raw_records, list):
                raise ValueError(f"{context} field {name!r} must be an array, got {type(raw_records).__name__}")
            records[name] = tuple(
                TrainingRecord.from_manifest(record, context=f"{context} {name}[{index}]")
                for index, record in enumerate(raw_records)
            )
        statistics = payload.get("statistics", {})
        if not isinstance(statistics, dict):
            raise ValueError(f"{context} field 'statistics' must be an object, got {type(statistics).__name__}")
        return cls(parent=parent, training=records["training"], total=records["total"], statistics=statistics)


@dataclass(slots=True)
class _HistoryState:
    """What a node keeps of its history in memory.

    ``parent`` is the saved state the node's weights come from, which saving or loading sets, and
    ``parent_history`` the history saved with it, which saving that state again writes again.
    ``training`` maps each combination of sources and tasks recorded since to its tokens and steps.
    """

    parent: StateRef | None = None
    parent_history: NodeHistory = field(default_factory=NodeHistory)
    training: dict[_RecordKey, TrainingRecord] = field(default_factory=dict)

    def history(self, statistics: dict[str, Any]) -> NodeHistory:
        """Return the history that a new state saved now records."""

        training = tuple(self.training.values())
        return NodeHistory(
            parent=self.parent,
            training=training,
            total=merge_records([*self.parent_history.total, *training]),
            statistics=statistics,
        )

    def add(self, record: TrainingRecord) -> None:
        """Add one record to the training since the parent state."""

        held = self.training.get(record.key)
        if held is not None:
            record = TrainingRecord(
                sources=record.sources,
                tasks=record.tasks,
                tokens=held.tokens + record.tokens,
                steps=held.steps + record.steps,
            )
        self.training[record.key] = record

    def saved(self, state: StateRef, history: NodeHistory) -> None:
        """Make ``state``, saved or loaded with ``history``, the parent of the training to come."""

        self.parent = state
        self.parent_history = history
        self.training = {}


def merge_records(records: Iterable[TrainingRecord]) -> tuple[TrainingRecord, ...]:
    """Return ``records`` added up per combination of sources and tasks, in the order of first appearance."""

    state = _HistoryState()
    for record in records:
        state.add(record)
    return tuple(state.training.values())


def record_training(
    nodes: Iterable[Any],
    *,
    tokens: int,
    sources: str | Iterable[str] = (),
    tasks: str | Iterable[str] = (),
    steps: int = 1,
) -> None:
    """Add a training record to the history of ``nodes`` and their child nodes that train, each node once.

    A node trains if it or one of its child nodes has a parameter that requires gradients, so a
    frozen node or one without parameters records nothing, and a parent whose state includes those
    of its children, such as a mixture of experts or a composite node, records with them.
    """

    record = TrainingRecord(
        sources=_names("sources", sources), tasks=_names("tasks", tasks), tokens=tokens, steps=steps
    )
    trains: dict[int, bool] = {}
    for visit in walk_child_nodes(nodes):
        if _trains(visit.node, trains):
            visit.node._history_state.add(record)


def _trains(node: Any, memo: dict[int, bool]) -> bool:
    """Return whether ``node`` or one of its descendants has a parameter that requires gradients."""

    if id(node) not in memo:
        # Marked first, so that a cycle of child nodes ends
        memo[id(node)] = False
        model = getattr(node, "model", None)
        own = isinstance(model, torch.nn.Module) and any(parameter.requires_grad for parameter in model.parameters())
        children = node.child_nodes() if hasattr(node, "child_nodes") else []
        memo[id(node)] = own or any(_trains(child, memo) for child in children)
    return memo[id(node)]


def _names(field_name: str, names: Any) -> tuple[str, ...]:
    """Return ``names``, one string or an iterable of them, sorted and each once."""

    if isinstance(names, str):
        names = (names,)
    try:
        values = list(names)
    except TypeError:
        raise ValueError(f"{field_name} must be a string or an iterable of strings, got {names!r}") from None
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field_name} must hold non-empty strings, got {value!r}")
    return tuple(sorted(set(values)))


def _count(field_name: str, value: Any) -> int:
    """Return ``value`` if it is a non-negative integer; a bool is refused."""

    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")
    return int(value)


__all__ = ["NodeHistory", "StateRef", "TrainingRecord", "merge_records", "record_training"]
