from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from baukasten_core.persistence.nodes import nodes_dir


def network_to_dict(network: Any) -> dict[str, Any]:
    """Return a JSON-friendly graph representation for a network."""

    nodes: dict[str, Any] = {}
    for node_key, node in network.nodes.items():
        nodes[str(node_key)] = {
            "name": str(node.name),
            "class": f"{node.__class__.__module__}.{node.__class__.__qualname__}",
            "type": getattr(node, "type", None),
            "trainable": bool(getattr(node, "trainable", False)),
            "input_schemas": getattr(node, "input_schemas", None),
            "output_schemas": getattr(node, "output_schemas", None),
        }
    edges: list[dict[str, Any]] = []
    for source, connections in sorted(network.connections.items()):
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
        "format": "baukasten_core.network_graph.v1",
        "network": {"name": str(network.name)},
        "execution_order": list(network.execution_order or []),
        "nodes": nodes,
        "edges": edges,
    }


def network_to_json(network: Any, *, indent: int = 2) -> str:
    """Return a network graph representation as JSON."""

    return json.dumps(network_to_dict(network), indent=indent, sort_keys=True)


def render_graph_tree(graph: dict[str, Any]) -> str:
    """Render a network graph export as a tree-like ASCII view.

    Traverses top-down from nodes without incoming edges (typically inputs).
    Shared nodes (DAG) are printed once and later marked `(ref)`.
    """

    from collections import defaultdict

    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, dict):
        raise ValueError("Graph export missing 'nodes' dict")
    if not isinstance(edges, list):
        raise ValueError("Graph export missing 'edges' list")

    execution_order = graph.get("execution_order")
    exec_index: dict[str, int] = {}
    if isinstance(execution_order, list):
        for index, node_key in enumerate(execution_order):
            if isinstance(node_key, str):
                exec_index[node_key] = index

    outgoing: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    incoming: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = edge.get("source")
        target = edge.get("target")
        if isinstance(source, str) and isinstance(target, str):
            outgoing[source].append(edge)
            incoming[target].append(edge)

    input_nodes = [key for key in nodes if key not in incoming or not incoming[key]]
    input_nodes.sort(key=lambda key: exec_index.get(key, 10**9))

    def format_node(node_key: str, *, ref: bool) -> str:
        node = nodes.get(node_key, {})
        name = node.get("name", node_key)
        idx = exec_index.get(node_key)
        idx_fmt = f"#{idx} " if idx is not None else ""
        base = f"{node_key} ({idx_fmt}{name})"
        return f"{base} (ref)" if ref else base

    def walk(node_key: str, prefix_parts: list[bool], seen: set[str]) -> list[str]:
        if node_key not in nodes:
            raise ValueError(f"Graph export references unknown node: {node_key}")
        is_ref = node_key in seen
        connector = ""
        if prefix_parts:
            connector = "".join("│  " if cont else "   " for cont in prefix_parts[:-1])
            connector += "├─ " if prefix_parts[-1] else "└─ "
        lines = [f"{connector}node: {format_node(node_key, ref=is_ref)}"]
        if is_ref:
            return lines
        seen.add(node_key)

        by_target: dict[str, list[dict[str, Any]]] = {}
        ordered_targets: list[str] = []
        for edge in outgoing.get(node_key, []):
            target = edge.get("target")
            if not isinstance(target, str):
                continue
            if target not in by_target:
                by_target[target] = []
                ordered_targets.append(target)
            by_target[target].append(edge)

        base = "".join("│  " if cont else "   " for cont in prefix_parts)
        for group_index, target in enumerate(ordered_targets):
            is_last = group_index == len(ordered_targets) - 1
            for edge in sorted(by_target[target], key=lambda e: int(e.get("input_index", 0))):
                out_i = int(edge.get("output_index", 0))
                in_i = int(edge.get("input_index", 0))
                lines.append(f"{base}↓ edge: {node_key}.out{out_i} -> {target}.in{in_i}")
            lines.extend(walk(target, prefix_parts + [not is_last], seen))
        return lines

    out_lines = ["Network graph (inputs -> outputs):"]
    for start in input_nodes:
        out_lines.append("")
        out_lines.extend(walk(start, [], set()))
    return "\n".join(out_lines) + "\n"


def summarize_network(network: Any) -> dict[str, Any]:
    """Return a structured summary of one network."""

    node_summaries: list[dict[str, Any]] = []
    total_parameters = 0
    trainable_parameters = 0
    input_dimensions: dict[str, Any] = {}
    output_dimensions: dict[str, Any] = {}
    for node_key, node in network.nodes.items():
        model = getattr(node, "model", None)
        parameter_count = 0
        if model is not None:
            parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
        total_parameters += parameter_count
        if bool(getattr(node, "trainable", False)):
            trainable_parameters += parameter_count
        node_summaries.append(
            {
                "key": str(node_key),
                "name": str(node.name),
                "node_type": getattr(node, "type", None),
                "node_class": f"{node.__class__.__module__}.{node.__class__.__qualname__}",
                "trainable": bool(getattr(node, "trainable", False)),
                "parameters": int(parameter_count),
                "input_schemas": getattr(node, "input_schemas", None),
                "output_schemas": getattr(node, "output_schemas", None),
            }
        )
        if getattr(node, "type", None) == "input_node":
            input_dimensions[str(node.name)] = getattr(node, "output_schema", None)
        if getattr(node, "type", None) == "output_node":
            output_dimensions[str(node.name)] = getattr(node, "input_schema", None)

    return {
        "network_name": str(network.name),
        "node_count": len(network.nodes),
        "total_parameters": int(total_parameters),
        "trainable_parameters": int(trainable_parameters),
        "input_dimensions": input_dimensions,
        "output_dimensions": output_dimensions,
        "execution_order": list(network.execution_order or []),
        "edges": network_to_dict(network)["edges"],
        "nodes": node_summaries,
    }


def summarize_networks(networks: list[Any]) -> dict[str, Any]:
    """Return summaries for multiple networks."""

    return {str(network.name): summarize_network(network) for network in networks}


@dataclass(frozen=True, slots=True)
class SavedNodeInfo:
    """Small manifest-derived view of one saved node state."""

    object_id: str
    state_id: str
    is_current: bool
    name: str
    node_type: str | None
    node_class: str
    trainable: bool
    parameter_count: int
    input_schemas: list[list[int]] | None
    output_schemas: list[list[int]] | None
    saved_at: str | None


def _current_node_states(root: Path) -> dict[str, str]:
    """Return current state ids keyed by node object id."""

    current: dict[str, str] = {}
    for current_path in sorted(root.glob("*/current.json")):
        payload = json.loads(current_path.read_text(encoding="utf-8"))
        object_id = payload.get("object_id")
        state_id = payload.get("state_id")
        if isinstance(object_id, str) and isinstance(state_id, str):
            current[object_id] = state_id
    return current


def list_saved_nodes(*, parts_dir: Path = Path(".parts")) -> list[SavedNodeInfo]:
    """List saved node states with compact manifest information."""

    root = nodes_dir(parts_dir)
    if not root.exists():
        return []
    current = _current_node_states(root)
    rows: list[SavedNodeInfo] = []
    for manifest_path in sorted(root.glob("*/states/*/node.json")):
        spec = json.loads(manifest_path.read_text(encoding="utf-8"))
        object_id = str(spec.get("object_id") or manifest_path.parents[2].name)
        state_id = str(spec.get("state_id") or manifest_path.parent.name)
        interfaces = spec.get("interfaces") if isinstance(spec.get("interfaces"), dict) else {}
        weights = spec.get("weights") if isinstance(spec.get("weights"), dict) else {}
        rows.append(
            SavedNodeInfo(
                object_id=object_id,
                state_id=state_id,
                is_current=current.get(object_id) == state_id,
                name=str(spec.get("name") or ""),
                node_type=spec.get("node_type") if isinstance(spec.get("node_type"), str) else None,
                node_class=str(spec.get("node_class") or ""),
                trainable=bool(spec.get("trainable", False)),
                parameter_count=int(weights.get("num_params") or 0),
                input_schemas=interfaces.get("input_schemas"),
                output_schemas=interfaces.get("output_schemas"),
                saved_at=spec.get("written_at") if isinstance(spec.get("written_at"), str) else None,
            )
        )
    return rows


def render_saved_nodes_table(nodes: list[SavedNodeInfo]) -> str:
    """Render saved nodes as a compact table."""

    columns = ["current", "name", "type", "trainable", "params", "saved_at", "state_id"]
    values = [
        [
            "*" if node.is_current else "",
            node.name,
            node.node_type or node.node_class.rsplit(".", 1)[-1],
            str(node.trainable),
            str(node.parameter_count),
            node.saved_at or "",
            node.state_id[:12],
        ]
        for node in nodes
    ]
    widths = [len(column) for column in columns]
    for row in values:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    def render_row(row: list[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
    lines = [render_row(columns), "-+-".join("-" * width for width in widths)]
    lines.extend(render_row(row) for row in values)
    return "\n".join(lines) + "\n"
