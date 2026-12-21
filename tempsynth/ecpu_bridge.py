"""Export TEMP ModelGraph artifacts to In-Formation-Space Neural Graph IR.

The E-CPU Neural Graph Bridge can project this IR into its content-addressed
computation DAG. Projection preserves operation dependencies and provenance;
it does not execute model arithmetic or fetch parameter tensors.
"""
from __future__ import annotations

from typing import Any

from .composition import ModelGraph, Port, canonical_bytes


SCHEMA = "in-formation-space.neural-computation-graph.v0.1"


class ECPUBridgeExportError(ValueError):
    """A TEMP graph cannot be represented by the supported Neural Graph IR."""


def _port_descriptor(port: Port) -> dict[str, Any]:
    types = {
        "json": ("json", ["dynamic"]),
        "number": ("number", []),
        "number_vector": ("number", ["dynamic"]),
        "text": ("text", []),
        "boolean": ("boolean", []),
        "facts": ("facts", ["dynamic"]),
    }
    dtype, shape = types[port.value_type]
    return {"name": port.name, "dtype": dtype, "shape": shape}


def export_neural_graph(
    graph: ModelGraph,
    *,
    source_repository: str,
    source_revision: str,
    license_id: str | None = None,
) -> dict[str, Any]:
    """Create a complete, provenance-pinned IFS Neural Graph IR document.

    source_revision must be an exact lowercase 40-character Git commit SHA.
    The verification claim is deliberately scoped to TEMP's structural graph
    contract: acyclicity, known endpoints, unique ports and compatible types.
    It does not certify evaluator semantics or model accuracy.
    """
    if not isinstance(graph, ModelGraph):
        raise ECPUBridgeExportError("graph must be a ModelGraph")
    if not isinstance(source_repository, str) or not source_repository.strip():
        raise ECPUBridgeExportError("source_repository must be non-empty text")
    if (
        not isinstance(source_revision, str)
        or len(source_revision) != 40
        or any(char not in "0123456789abcdef" for char in source_revision)
    ):
        raise ECPUBridgeExportError("source_revision must be a pinned lowercase 40-character commit SHA")
    if license_id is not None and (not isinstance(license_id, str) or not license_id.strip()):
        raise ECPUBridgeExportError("license_id must be null or non-empty text")

    manifest = graph.manifest()
    graph_fingerprint = graph.fingerprint
    components = {item.component_id: item for item in graph.components}
    connections = tuple(sorted(graph.connections))
    incoming = {(edge.target_component, edge.target_port) for edge in connections}
    outgoing = {edge.source_component for edge in connections}

    graph_inputs = []
    graph_outputs = []
    operations = []
    edges = []

    for component in sorted(graph.components, key=lambda item: item.component_id):
        operation_inputs = []
        for port in sorted(component.inputs, key=lambda item: item.name):
            descriptor = _port_descriptor(port)
            operation_inputs.append(descriptor)
            if (component.component_id, port.name) not in incoming:
                input_name = f"input_{component.component_id}_{port.name}"
                graph_inputs.append({
                    "name": input_name,
                    "dtype": descriptor["dtype"],
                    "shape": descriptor["shape"],
                })
                edges.append({
                    "source": {"kind": "graph_input", "name": input_name},
                    "target": {
                        "kind": "operation_input",
                        "operation": component.component_id,
                        "port": port.name,
                    },
                })

        output_descriptor = _port_descriptor(component.output)
        output_descriptor.pop("name")
        operations.append({
            "id": component.component_id,
            "operator": component.evaluator_id,
            "inputs": operation_inputs,
            "outputs": [{
                "name": component.output.name,
                "dtype": output_descriptor["dtype"],
                "shape": output_descriptor["shape"],
            }],
            "attributes": {
                "evaluator_version": component.evaluator_version,
                "component_revision": component.revision,
                "config": dict(component.config),
            },
            "provenance": {
                "component_fingerprint": component.fingerprint,
                "graph_fingerprint": graph_fingerprint,
            },
        })

    for edge in connections:
        source = components[edge.source_component]
        edges.append({
            "source": {
                "kind": "operation_output",
                "operation": edge.source_component,
                "port": source.output.name,
            },
            "target": {
                "kind": "operation_input",
                "operation": edge.target_component,
                "port": edge.target_port,
            },
        })

    # Every terminal operation output is explicitly exposed as a graph output.
    terminal_components = sorted(set(components) - outgoing)
    for index, component_id in enumerate(terminal_components, start=1):
        component = components[component_id]
        output_name = f"output_{index:04d}_{component_id}"
        descriptor = _port_descriptor(component.output)
        graph_outputs.append({
            "name": output_name,
            "dtype": descriptor["dtype"],
            "shape": descriptor["shape"],
        })
        edges.append({
            "source": {
                "kind": "operation_output",
                "operation": component_id,
                "port": component.output.name,
            },
            "target": {"kind": "graph_output", "name": output_name},
        })

    edges.sort(key=lambda item: (
        item["target"].get("operation", item["target"].get("name", "")),
        item["target"].get("port", ""),
        item["source"].get("kind", ""),
        item["source"].get("operation", item["source"].get("name", "")),
    ))
    document = {
        "schema": SCHEMA,
        "ir_version": "0.1",
        "name": manifest["name"],
        "source_observation": {
            "repository": source_repository,
            "revision": source_revision,
            "license_id": license_id,
        },
        "verification": {
            "status": "passed",
            "scope": "structural-only",
            "method": "tempsynth.ModelGraph constructor and canonical manifest",
            "graph_fingerprint": graph_fingerprint,
        },
        "completeness": {
            "status": "complete-for-supported-family-template",
            "scope": "all declared component ports, connections and terminal outputs",
            "component_count": len(graph.components),
            "connection_count": len(connections),
        },
        "inputs": sorted(graph_inputs, key=lambda item: item["name"]),
        "outputs": sorted(graph_outputs, key=lambda item: item["name"]),
        "tensors": [],
        "operations": operations,
        "edges": edges,
        "metadata": {
            "source_schema": manifest["schema"],
            "source_graph_fingerprint": graph_fingerprint,
            "execution_performed": False,
            "tensor_payload_bytes_included": 0,
        },
    }
    try:
        canonical_bytes(document)
    except Exception as exc:
        raise ECPUBridgeExportError(f"export is not canonical JSON: {exc}") from exc
    return document


__all__ = ["SCHEMA", "ECPUBridgeExportError", "export_neural_graph"]
