"""Interchange TEMP execution checkpoints with E-CPU's content-addressed DAG.

The adapter is dependency-injected: TEMP does not import E-CPU at runtime.
It projects committed component outputs into E-CPU DAG commits and can rebuild
a TEMP ExecutionCheckpoint from a verified E-CPU DAG snapshot.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping

from .composition import (
    ComponentReceipt,
    ExecutionCheckpoint,
    ModelGraph,
    canonical_bytes,
    digest,
)


SCHEMA = "tempsynth.ecpu-execution-checkpoint-projection.v1"
NODE_PAYLOAD_SCHEMA = "tempsynth.ecpu-component-node.v1"
RESULT_SCHEMA = "tempsynth.ecpu-component-result.v1"
RESOURCE = "tempsynth.model-component"


class ECPUCheckpointBridgeError(ValueError):
    """Invalid TEMP checkpoint, E-CPU DAG projection or restored receipt."""


def _context_projection(graph_fingerprint: str, context_digest: str | None) -> str:
    return digest({
        "schema": "tempsynth.ecpu-projection-context.v1",
        "graph_fingerprint": graph_fingerprint,
        "execution_context_digest": context_digest,
    })


def _node_payload(component: Any, graph_fingerprint: str, context_digest: str | None) -> dict[str, Any]:
    return {
        "schema": NODE_PAYLOAD_SCHEMA,
        "graph_fingerprint": graph_fingerprint,
        "execution_context_digest": context_digest,
        "component_fingerprint": component.fingerprint,
        "evaluator_id": component.evaluator_id,
        "evaluator_version": component.evaluator_version,
        "component_revision": component.revision,
        "config_digest": digest(dict(component.config)),
        "output_port": component.output.to_dict(),
    }


def export_execution_checkpoint(
    graph: ModelGraph,
    checkpoint: ExecutionCheckpoint,
    *,
    computation_node_factory: Callable[..., Any],
    dag_factory: Callable[..., Any],
    max_nodes: int = 256,
) -> dict[str, Any]:
    """Project a TEMP checkpoint into a committed E-CPU NavigableComputationDAG snapshot."""
    if not isinstance(graph, ModelGraph) or not isinstance(checkpoint, ExecutionCheckpoint):
        raise ECPUCheckpointBridgeError("a ModelGraph and ExecutionCheckpoint are required")
    if graph.fingerprint != checkpoint.graph_fingerprint:
        raise ECPUCheckpointBridgeError("checkpoint belongs to another graph")
    if not callable(computation_node_factory) or not callable(dag_factory):
        raise ECPUCheckpointBridgeError("trusted E-CPU node and DAG factories are required")
    if not isinstance(max_nodes, int) or isinstance(max_nodes, bool) or not 1 <= max_nodes <= 256:
        raise ECPUCheckpointBridgeError("max_nodes must be between 1 and 256")
    if len(graph.components) > max_nodes:
        raise ECPUCheckpointBridgeError("TEMP graph exceeds the E-CPU DAG node budget")
    if len(graph.connections) > 1024:
        raise ECPUCheckpointBridgeError("TEMP graph exceeds the E-CPU DAG edge budget")

    components = {item.component_id: item for item in graph.components}
    dependencies: dict[str, tuple[str, ...]] = {
        component_id: tuple(sorted({
            edge.source_component
            for edge in graph.connections
            if edge.target_component == component_id
        }))
        for component_id in components
    }
    for component_id in checkpoint.outputs:
        if component_id not in components:
            raise ECPUCheckpointBridgeError("checkpoint contains a component outside the graph")
        if any(dep not in checkpoint.outputs for dep in dependencies[component_id]):
            raise ECPUCheckpointBridgeError("checkpoint is not dependency-closed")

    projection_context = _context_projection(graph.fingerprint, checkpoint.context_digest)
    nodes = []
    for component_id in sorted(components):
        component = components[component_id]
        try:
            node = computation_node_factory(
                node_id=component_id,
                revision=component.revision,
                operation=component.evaluator_id,
                resource=RESOURCE,
                context_digest=projection_context,
                dependencies=dependencies[component_id],
                payload=_node_payload(component, graph.fingerprint, checkpoint.context_digest),
            )
        except Exception as exc:
            raise ECPUCheckpointBridgeError(
                f"E-CPU rejected TEMP component {component_id!r}: {type(exc).__name__}: {exc}"
            ) from exc
        nodes.append(node)

    try:
        dag = dag_factory(nodes, max_nodes=max_nodes)
    except Exception as exc:
        raise ECPUCheckpointBridgeError(
            f"E-CPU rejected TEMP graph structure: {type(exc).__name__}: {exc}"
        ) from exc

    receipts = {item.component_id: item for item in checkpoint.receipts}
    pending = set(checkpoint.outputs)
    while pending:
        ready = {item.node_id for item in dag.ready_nodes()}
        eligible = sorted(pending & ready)
        if not eligible:
            raise ECPUCheckpointBridgeError("checkpoint outputs cannot be committed in DAG dependency order")
        for component_id in eligible:
            result = {
                "schema": RESULT_SCHEMA,
                "output": checkpoint.outputs[component_id],
                "receipt": receipts[component_id].to_dict(),
            }
            try:
                replayed = dag.commit(component_id, result)
            except Exception as exc:
                raise ECPUCheckpointBridgeError(
                    f"E-CPU rejected committed result for {component_id!r}: {type(exc).__name__}: {exc}"
                ) from exc
            if replayed:
                raise ECPUCheckpointBridgeError("newly constructed E-CPU DAG unexpectedly replayed a commit")
            pending.remove(component_id)

    dag_snapshot = dag.snapshot()
    body = {
        "schema": SCHEMA,
        "graph_fingerprint": graph.fingerprint,
        "execution_context_digest": checkpoint.context_digest,
        "checkpoint_fingerprint": checkpoint.fingerprint,
        "dag_digest": dag.digest,
        "dag_snapshot": dag_snapshot,
    }
    try:
        canonical_bytes(body)
    except Exception as exc:
        raise ECPUCheckpointBridgeError(f"projection is not canonical JSON: {exc}") from exc
    return {**body, "projection_digest": digest(body)}


def import_execution_checkpoint(
    graph: ModelGraph,
    envelope: Mapping[str, Any],
    *,
    dag_from_snapshot: Callable[[Mapping[str, Any]], Any],
) -> ExecutionCheckpoint:
    """Restore TEMP's checkpoint only after E-CPU DAG and every component receipt verify."""
    fields = {
        "schema", "graph_fingerprint", "execution_context_digest",
        "checkpoint_fingerprint", "dag_digest", "dag_snapshot", "projection_digest",
    }
    if not isinstance(graph, ModelGraph) or not isinstance(envelope, Mapping) or set(envelope) != fields:
        raise ECPUCheckpointBridgeError("projection envelope fields are invalid")
    if envelope.get("schema") != SCHEMA:
        raise ECPUCheckpointBridgeError("unsupported TEMP/E-CPU projection schema")
    if envelope.get("graph_fingerprint") != graph.fingerprint:
        raise ECPUCheckpointBridgeError("projection belongs to another TEMP graph")
    if not callable(dag_from_snapshot):
        raise ECPUCheckpointBridgeError("trusted E-CPU DAG restore function is required")

    body = {key: envelope[key] for key in fields if key != "projection_digest"}
    if digest(body) != envelope["projection_digest"]:
        raise ECPUCheckpointBridgeError("projection envelope digest mismatch")
    context_digest = envelope["execution_context_digest"]
    if context_digest is not None and (
        not isinstance(context_digest, str)
        or len(context_digest) != 64
        or any(char not in "0123456789abcdef" for char in context_digest)
    ):
        raise ECPUCheckpointBridgeError("execution context digest is invalid")
    projection_context = _context_projection(graph.fingerprint, context_digest)

    try:
        dag = dag_from_snapshot(envelope["dag_snapshot"])
    except Exception as exc:
        raise ECPUCheckpointBridgeError(
            f"E-CPU rejected checkpoint snapshot: {type(exc).__name__}: {exc}"
        ) from exc
    if dag.digest != envelope["dag_digest"]:
        raise ECPUCheckpointBridgeError("E-CPU DAG structural digest mismatch")

    components = {item.component_id: item for item in graph.components}
    nodes = {item.node_id: item for item in dag.nodes}
    if set(nodes) != set(components):
        raise ECPUCheckpointBridgeError("E-CPU DAG node identities differ from TEMP graph")
    dependencies: dict[str, tuple[str, ...]] = {
        component_id: tuple(sorted({
            edge.source_component
            for edge in graph.connections
            if edge.target_component == component_id
        }))
        for component_id in components
    }
    for component_id, component in components.items():
        node = nodes[component_id]
        if (
            node.revision != component.revision
            or node.operation != component.evaluator_id
            or node.resource != RESOURCE
            or node.context_digest != projection_context
            or node.dependencies != dependencies[component_id]
            or node.payload != _node_payload(component, graph.fingerprint, context_digest)
        ):
            raise ECPUCheckpointBridgeError(f"E-CPU node identity mismatch for component {component_id!r}")

    outputs: dict[str, Any] = {}
    receipts: list[ComponentReceipt] = []
    committed = set(dag.committed_nodes)
    for component_id in sorted(committed):
        if any(dep not in committed for dep in dependencies[component_id]):
            raise ECPUCheckpointBridgeError("E-CPU commit set is not dependency-closed")
        result = dag.result(component_id)
        if not isinstance(result, Mapping) or set(result) != {"schema", "output", "receipt"}:
            raise ECPUCheckpointBridgeError("E-CPU committed component result schema is invalid")
        if result["schema"] != RESULT_SCHEMA or not isinstance(result["receipt"], Mapping):
            raise ECPUCheckpointBridgeError("E-CPU committed component result is unsupported")
        receipt_fields = {
            "component_id", "component_fingerprint", "evaluator_id",
            "evaluator_version", "context_digest", "input_digest",
            "output_digest", "output",
        }
        if set(result["receipt"]) != receipt_fields:
            raise ECPUCheckpointBridgeError("TEMP component receipt fields are invalid")
        receipt = ComponentReceipt(**dict(result["receipt"]))
        output = result["output"]
        component = components[component_id]
        if (
            receipt.component_id != component_id
            or receipt.component_fingerprint != component.fingerprint
            or receipt.evaluator_id != component.evaluator_id
            or receipt.evaluator_version != component.evaluator_version
            or receipt.context_digest != context_digest
            or receipt.output_digest != digest(output)
            or canonical_bytes(receipt.output) != canonical_bytes(output)
        ):
            raise ECPUCheckpointBridgeError(f"TEMP receipt mismatch for component {component_id!r}")
        outputs[component_id] = output
        receipts.append(receipt)

    checkpoint = ExecutionCheckpoint(
        graph_fingerprint=graph.fingerprint,
        context_digest=context_digest,
        outputs=outputs,
        receipts=tuple(receipts),
    )
    if checkpoint.fingerprint != envelope["checkpoint_fingerprint"]:
        raise ECPUCheckpointBridgeError("restored TEMP checkpoint fingerprint mismatch")
    return checkpoint


__all__ = [
    "SCHEMA", "NODE_PAYLOAD_SCHEMA", "RESULT_SCHEMA", "ECPUCheckpointBridgeError",
    "export_execution_checkpoint", "import_execution_checkpoint",
]
