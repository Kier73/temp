"""Typed, deterministic composition of independently constructed model components.

The graph owns structure and evidence, not model semantics. Evaluators are
explicitly registered, versioned functions; no imports or code execution are
derived from an artifact. Runtime values are bounded canonical JSON values.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Callable, Iterable, Mapping


SCHEMA = "tempsynth.model-graph.v1"
ARTIFACT_SCHEMA = "tempsynth.model-graph-artifact.v1"
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}\Z")
_VALUE_TYPES = {"json", "number", "number_vector", "text", "boolean", "facts"}
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}\Z")


class CompositionError(ValueError):
    """Invalid graph, contract, runtime value, or evaluator registration."""


def _validate_json(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise CompositionError("JSON value exceeds maximum nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CompositionError("non-finite numbers are not valid graph values")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, depth + 1)
        return
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise CompositionError("JSON object keys must be strings")
        for item in value.values():
            _validate_json(item, depth + 1)
        return
    raise CompositionError(f"unsupported graph value type: {type(value).__name__}")


def canonical_bytes(value: Any) -> bytes:
    _validate_json(value)
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CompositionError("value is not canonical JSON") from exc


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise CompositionError(f"{label} must be a stable identifier")
    return value


def _version(value: str) -> str:
    if not isinstance(value, str) or _VERSION.fullmatch(value) is None:
        raise CompositionError("evaluator_version must be a non-empty version label")
    return value


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CompositionError(f"{label} must be non-empty text")
    return value


@dataclass(frozen=True, order=True)
class Port:
    name: str
    value_type: str

    def __post_init__(self) -> None:
        _name(self.name, "port name")
        if self.value_type not in _VALUE_TYPES:
            raise CompositionError(f"unsupported port type: {self.value_type}")

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "value_type": self.value_type}


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    evaluator_id: str
    evaluator_version: str
    inputs: tuple[Port, ...]
    output: Port
    config: Mapping[str, Any]
    revision: int = 1

    def __post_init__(self) -> None:
        _name(self.component_id, "component_id")
        _name(self.evaluator_id, "evaluator_id")
        _version(self.evaluator_version)
        if not isinstance(self.revision, int) or isinstance(self.revision, bool) or self.revision < 1:
            raise CompositionError("component revision must be a positive integer")
        if len({port.name for port in self.inputs}) != len(self.inputs):
            raise CompositionError("component input port names must be unique")
        if not isinstance(self.output, Port):
            raise CompositionError("component output must be a Port")
        if not isinstance(self.config, Mapping):
            raise CompositionError("component config must be a JSON object")
        _validate_json(dict(self.config))
        if len(canonical_bytes(dict(self.config))) > 1_000_000:
            raise CompositionError("component config exceeds the 1 MB bound")
        object.__setattr__(self, "config", json.loads(canonical_bytes(dict(self.config))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_id": self.component_id,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "revision": self.revision,
            "inputs": [port.to_dict() for port in self.inputs],
            "output": self.output.to_dict(),
            "config": dict(self.config),
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.to_dict())


@dataclass(frozen=True, order=True)
class Connection:
    source_component: str
    target_component: str
    target_port: str

    def __post_init__(self) -> None:
        _name(self.source_component, "source_component")
        _name(self.target_component, "target_component")
        _name(self.target_port, "target_port")
        if self.source_component == self.target_component:
            raise CompositionError("self-connections are not allowed")

    def to_dict(self) -> dict[str, str]:
        return {
            "source_component": self.source_component,
            "target_component": self.target_component,
            "target_port": self.target_port,
        }


@dataclass(frozen=True)
class ExecutionContext:
    """Source, Ground, Intention and resource identities for one graph run."""

    source_refs: tuple[Mapping[str, Any], ...]
    ground: Mapping[str, Any]
    intention: Mapping[str, Any]
    resource_budget: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.source_refs, (tuple, list)):
            raise CompositionError("source_refs must be a sequence")
        sources = []
        seen = set()
        for source in self.source_refs:
            if not isinstance(source, Mapping) or set(source) != {
                "source_id", "revision", "digest", "scope", "provenance"
            }:
                raise CompositionError("source reference fields do not match v1 contract")
            source_id = _nonempty_text(source["source_id"], "source_id")
            if source_id in seen:
                raise CompositionError("source reference IDs must be unique")
            seen.add(source_id)
            revision = source["revision"]
            if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
                raise CompositionError("source revision must be a non-negative integer")
            if not isinstance(source["digest"], str) or re.fullmatch(r"[0-9a-f]{64}\Z", source["digest"]) is None:
                raise CompositionError("source digest must be lowercase SHA-256 hex")
            _nonempty_text(source["scope"], "source scope")
            _nonempty_text(source["provenance"], "source provenance")
            sources.append(dict(source))
        sources.sort(key=lambda item: item["source_id"])

        if not isinstance(self.ground, Mapping) or set(self.ground) != {
            "ground_id", "revision", "digest"
        }:
            raise CompositionError("Ground fields do not match v1 contract")
        _nonempty_text(self.ground["ground_id"], "ground_id")
        if not isinstance(self.ground["revision"], int) or isinstance(self.ground["revision"], bool) or self.ground["revision"] < 0:
            raise CompositionError("Ground revision must be a non-negative integer")
        if not isinstance(self.ground["digest"], str) or re.fullmatch(r"[0-9a-f]{64}\Z", self.ground["digest"]) is None:
            raise CompositionError("Ground digest must be lowercase SHA-256 hex")

        if not isinstance(self.intention, Mapping) or set(self.intention) != {
            "intention_id", "revision", "task", "actions", "required_predicates"
        }:
            raise CompositionError("Intention fields do not match v1 contract")
        _nonempty_text(self.intention["intention_id"], "intention_id")
        if not isinstance(self.intention["revision"], int) or isinstance(self.intention["revision"], bool) or self.intention["revision"] < 0:
            raise CompositionError("Intention revision must be a non-negative integer")
        _nonempty_text(self.intention["task"], "intention task")
        for field_name in ("actions", "required_predicates"):
            values = self.intention[field_name]
            if not isinstance(values, (tuple, list)) or any(not isinstance(value, str) or not value for value in values):
                raise CompositionError(f"Intention {field_name} must be an array of non-empty strings")
            if len(values) != len(set(values)):
                raise CompositionError(f"Intention {field_name} must not contain duplicates")

        if not isinstance(self.resource_budget, Mapping) or set(self.resource_budget) != {"max_result_bytes"}:
            raise CompositionError("resource budget fields do not match v1 contract")
        limit = self.resource_budget["max_result_bytes"]
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise CompositionError("max_result_bytes must be a positive integer")

        normalized = {
            "schema": "tempsynth.execution-context.v1",
            "source_refs": sources,
            "ground": dict(self.ground),
            "intention": {
                "intention_id": self.intention["intention_id"],
                "revision": self.intention["revision"],
                "task": self.intention["task"],
                "actions": sorted(self.intention["actions"]),
                "required_predicates": sorted(self.intention["required_predicates"]),
            },
            "resource_budget": dict(self.resource_budget),
        }
        canonical_bytes(normalized)
        object.__setattr__(self, "source_refs", tuple(sources))
        object.__setattr__(self, "ground", normalized["ground"])
        object.__setattr__(self, "intention", normalized["intention"])
        object.__setattr__(self, "resource_budget", normalized["resource_budget"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.execution-context.v1",
            "source_refs": [dict(source) for source in self.source_refs],
            "ground": dict(self.ground),
            "intention": dict(self.intention),
            "resource_budget": dict(self.resource_budget),
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.to_dict())


class ModelGraph:
    """Immutable, typed DAG; graph identity excludes runtime results."""

    MAX_COMPONENTS = 256
    MAX_CONNECTIONS = 1024
    MAX_CONFIG_BYTES = 1_000_000

    def __init__(
        self,
        components: Iterable[ComponentSpec],
        connections: Iterable[Connection] = (),
        *,
        name: str = "manual-model-graph",
    ) -> None:
        _name(name, "graph name")
        self.name = name
        self.components = tuple(components)
        self.connections = tuple(connections)
        if not self.components or len(self.components) > self.MAX_COMPONENTS:
            raise CompositionError("component count is empty or exceeds its bound")
        if len(self.connections) > self.MAX_CONNECTIONS:
            raise CompositionError("connection count exceeds its bound")
        by_id = {component.component_id: component for component in self.components}
        if len(by_id) != len(self.components):
            raise CompositionError("component IDs must be unique")
        self._by_id = by_id
        incoming: dict[tuple[str, str], str] = {}
        for edge in self.connections:
            if edge.source_component not in by_id or edge.target_component not in by_id:
                raise CompositionError("connection references an unknown component")
            key = (edge.target_component, edge.target_port)
            if key in incoming:
                raise CompositionError("an input port may have only one source")
            target = by_id[edge.target_component]
            source = by_id[edge.source_component]
            ports = {port.name: port for port in target.inputs}
            if edge.target_port not in ports:
                raise CompositionError("connection targets an undeclared input port")
            if source.output.value_type != ports[edge.target_port].value_type:
                raise CompositionError(
                    f"port type mismatch: {source.output.value_type} -> {ports[edge.target_port].value_type}"
                )
            incoming[key] = edge.source_component
        self._incoming = incoming
        self._topological = self._topological_order()
        self._outgoing = {
            component_id: tuple(sorted(
                edge for edge in self.connections if edge.source_component == component_id
            ))
            for component_id in by_id
        }

    def _topological_order(self) -> tuple[str, ...]:
        indegree = {key: 0 for key in self._by_id}
        children = {key: [] for key in self._by_id}
        for edge in self.connections:
            indegree[edge.target_component] += 1
            children[edge.source_component].append(edge.target_component)
        ready = sorted(key for key, degree in indegree.items() if degree == 0)
        order = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for child in sorted(children[current]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
                    ready.sort()
        if len(order) != len(self._by_id):
            raise CompositionError("model graph must be acyclic")
        return tuple(order)

    @property
    def topological_order(self) -> tuple[str, ...]:
        return self._topological

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "components": [
                component.to_dict()
                for component in sorted(self.components, key=lambda item: item.component_id)
            ],
            "connections": [
                edge.to_dict()
                for edge in sorted(self.connections)
            ],
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.manifest())

    def serialize(self) -> bytes:
        document = {
            "artifact_schema": ARTIFACT_SCHEMA,
            "graph": self.manifest(),
            "graph_fingerprint": self.fingerprint,
        }
        return canonical_bytes(document)

    @classmethod
    def deserialize(cls, payload: bytes) -> "ModelGraph":
        try:
            document = json.loads(payload.decode("utf-8"))
            if set(document) != {"artifact_schema", "graph", "graph_fingerprint"}:
                raise CompositionError("unexpected graph artifact fields")
            if document["artifact_schema"] != ARTIFACT_SCHEMA:
                raise CompositionError("unsupported graph artifact schema")
            spec = document["graph"]
            if set(spec) != {"schema", "name", "components", "connections"} or spec["schema"] != SCHEMA:
                raise CompositionError("unsupported graph manifest")
            components = []
            for item in spec["components"]:
                if set(item) != {"component_id", "evaluator_id", "evaluator_version", "revision", "inputs", "output", "config"}:
                    raise CompositionError("unexpected component fields")
                inputs = tuple(Port(**port) for port in item["inputs"])
                output = Port(**item["output"])
                components.append(ComponentSpec(
                    component_id=item["component_id"],
                    evaluator_id=item["evaluator_id"],
                    evaluator_version=item["evaluator_version"],
                    revision=item["revision"],
                    inputs=inputs,
                    output=output,
                    config=item["config"],
                ))
            connections = tuple(Connection(**edge) for edge in spec["connections"])
            graph = cls(components, connections, name=spec["name"])
            if graph.fingerprint != document["graph_fingerprint"]:
                raise CompositionError("graph fingerprint mismatch")
            return graph
        except CompositionError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
            raise CompositionError(f"invalid graph artifact: {exc}") from exc

    def execute(
        self,
        external_inputs: Mapping[str, Mapping[str, Any]],
        evaluators: "EvaluatorRegistry",
        *,
        max_result_bytes: int = 1_000_000,
        context: ExecutionContext | None = None,
        checkpoint: "ExecutionCheckpoint | None" = None,
        checkpoint_sink: Callable[["ExecutionCheckpoint"], None] | None = None,
    ) -> "GraphExecution":
        if context is not None and not isinstance(context, ExecutionContext):
            raise CompositionError("context must be an ExecutionContext or null")
        if not isinstance(external_inputs, Mapping):
            raise CompositionError("external_inputs must be an object")
        if not isinstance(max_result_bytes, int) or isinstance(max_result_bytes, bool) or max_result_bytes < 1:
            raise CompositionError("max_result_bytes must be positive")
        if checkpoint is not None and not isinstance(checkpoint, ExecutionCheckpoint):
            raise CompositionError("checkpoint must be an ExecutionCheckpoint or null")
        if checkpoint_sink is not None and not callable(checkpoint_sink):
            raise CompositionError("checkpoint_sink must be callable or null")
        if context is not None:
            max_result_bytes = min(max_result_bytes, context.resource_budget["max_result_bytes"])
        context_digest = context.fingerprint if context is not None else None
        if checkpoint is not None:
            if checkpoint.graph_fingerprint != self.fingerprint:
                raise CompositionError("checkpoint belongs to another graph")
            if checkpoint.context_digest != context_digest:
                raise CompositionError("checkpoint execution context mismatch")
            unknown_committed = set(checkpoint.outputs) - set(self._by_id)
            if unknown_committed:
                raise CompositionError("checkpoint contains unknown components")
            receipt_by_id = {item.component_id: item for item in checkpoint.receipts}
            for component_id in checkpoint.outputs:
                component = self._by_id[component_id]
                receipt = receipt_by_id[component_id]
                if (
                    receipt.component_fingerprint != component.fingerprint
                    or receipt.evaluator_id != component.evaluator_id
                    or receipt.evaluator_version != component.evaluator_version
                    or receipt.context_digest != context_digest
                ):
                    raise CompositionError("checkpoint component/evaluator identity mismatch")
                for port in component.inputs:
                    source_id = self._incoming.get((component_id, port.name))
                    if source_id is not None and source_id not in checkpoint.outputs:
                        raise CompositionError("checkpoint is not dependency-closed")
        unknown_nodes = set(external_inputs) - set(self._by_id)
        if unknown_nodes:
            raise CompositionError("external inputs reference unknown components")
        values: dict[str, Any] = {}
        receipts = []
        total_bytes = 0
        for component_id in self._topological:
            component = self._by_id[component_id]
            supplied = dict(external_inputs.get(component_id, {}))
            if any(not isinstance(key, str) for key in supplied):
                raise CompositionError("external input port names must be strings")
            inputs = {}
            expected_names = {port.name for port in component.inputs}
            for port in component.inputs:
                key = (component_id, port.name)
                if key in self._incoming:
                    if port.name in supplied:
                        raise CompositionError("connected input cannot also be externally supplied")
                    source_id = self._incoming[key]
                    value = values[source_id]
                else:
                    if port.name not in supplied:
                        raise CompositionError(f"missing external input: {component_id}.{port.name}")
                    value = supplied.pop(port.name)
                _validate_port_value(port, value)
                inputs[port.name] = value
            if supplied:
                raise CompositionError(f"unexpected external inputs for {component_id}: {sorted(supplied)}")
            input_digest = digest(inputs)
            receipt_by_id = {item.component_id: item for item in checkpoint.receipts} if checkpoint is not None else {}
            if checkpoint is not None and component_id in checkpoint.outputs:
                receipt = receipt_by_id[component_id]
                output = checkpoint.outputs[component_id]
                if receipt.input_digest != input_digest:
                    raise CompositionError("checkpoint input digest mismatch")
                _validate_port_value(component.output, output)
                if digest(output) != receipt.output_digest:
                    raise CompositionError("checkpoint output digest mismatch")
                output_payload = canonical_bytes(output)
                values[component_id] = json.loads(output_payload)
                receipts.append(receipt)
            else:
                evaluator = evaluators.resolve(component.evaluator_id, component.evaluator_version)
                output = evaluator(dict(component.config), inputs)
                _validate_port_value(component.output, output)
                output_payload = canonical_bytes(output)
                values[component_id] = json.loads(output_payload)
                receipt = ComponentReceipt(
                    component_id=component_id,
                    component_fingerprint=component.fingerprint,
                    evaluator_id=component.evaluator_id,
                    evaluator_version=component.evaluator_version,
                    context_digest=context_digest,
                    input_digest=input_digest,
                    output_digest=digest(output),
                    output=values[component_id],
                )
                receipts.append(receipt)
            total_bytes += len(output_payload)
            if total_bytes > max_result_bytes:
                raise CompositionError("graph result budget exceeded")
            if checkpoint_sink is not None and (checkpoint is None or component_id not in checkpoint.outputs):
                checkpoint_sink(ExecutionCheckpoint(
                    graph_fingerprint=self.fingerprint,
                    context_digest=context_digest,
                    outputs=dict(values),
                    receipts=tuple(receipts),
                ))
        return GraphExecution(
            graph_fingerprint=self.fingerprint,
            context_digest=context_digest,
            context=context.to_dict() if context is not None else None,
            outputs=values,
            receipts=tuple(receipts),
            result_bytes=total_bytes,
        )


def _validate_port_value(port: Port, value: Any) -> None:
    _validate_json(value)
    kind = port.value_type
    valid = (
        kind == "json"
        or (kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool))
        or (kind == "number_vector" and isinstance(value, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
        ))
        or (kind == "text" and isinstance(value, str))
        or (kind == "boolean" and isinstance(value, bool))
        or (kind == "facts" and isinstance(value, list) and all(isinstance(item, dict) for item in value))
    )
    if not valid:
        raise CompositionError(f"value does not satisfy {kind} port {port.name}")


Evaluator = Callable[[Mapping[str, Any], Mapping[str, Any]], Any]


class EvaluatorRegistry:
    """Explicit allow-list of pure, versioned component evaluators."""

    def __init__(self) -> None:
        self._evaluators: dict[tuple[str, str], Evaluator] = {}

    def register(self, evaluator_id: str, version: str, evaluator: Evaluator) -> None:
        key = (_name(evaluator_id, "evaluator_id"), _version(version))
        if key in self._evaluators:
            raise CompositionError("evaluator version is already registered")
        if not callable(evaluator):
            raise CompositionError("evaluator must be callable")
        self._evaluators[key] = evaluator

    def resolve(self, evaluator_id: str, version: str) -> Evaluator:
        try:
            return self._evaluators[(evaluator_id, version)]
        except KeyError as exc:
            raise CompositionError(
                f"no evaluator registered for {evaluator_id}@{version}"
            ) from exc


@dataclass(frozen=True)
class ComponentReceipt:
    component_id: str
    component_fingerprint: str
    evaluator_id: str
    evaluator_version: str
    context_digest: str | None
    input_digest: str
    output_digest: str
    output: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_id": self.component_id,
            "component_fingerprint": self.component_fingerprint,
            "evaluator_id": self.evaluator_id,
            "evaluator_version": self.evaluator_version,
            "context_digest": self.context_digest,
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "output": self.output,
        }


@dataclass(frozen=True)
class ExecutionCheckpoint:
    """Content-addressed committed component outputs for replay-safe graph recovery."""

    graph_fingerprint: str
    context_digest: str | None
    outputs: Mapping[str, Any]
    receipts: tuple[ComponentReceipt, ...]

    SCHEMA = "tempsynth.execution-checkpoint.v1"
    ARTIFACT_SCHEMA = "tempsynth.execution-checkpoint-artifact.v1"

    def __post_init__(self) -> None:
        if not isinstance(self.graph_fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}\Z", self.graph_fingerprint) is None:
            raise CompositionError("checkpoint graph fingerprint must be lowercase SHA-256 hex")
        if self.context_digest is not None and (
            not isinstance(self.context_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}\Z", self.context_digest) is None
        ):
            raise CompositionError("checkpoint context digest must be lowercase SHA-256 hex or null")
        if not isinstance(self.outputs, Mapping):
            raise CompositionError("checkpoint outputs must be an object")
        outputs = dict(self.outputs)
        for component_id, output in outputs.items():
            _name(component_id, "checkpoint component ID")
            _validate_json(output)
        if not isinstance(self.receipts, (tuple, list)):
            raise CompositionError("checkpoint receipts must be a sequence")
        receipts = tuple(self.receipts)
        if any(not isinstance(receipt, ComponentReceipt) for receipt in receipts):
            raise CompositionError("checkpoint contains an invalid receipt")
        receipt_ids = [receipt.component_id for receipt in receipts]
        if len(receipt_ids) != len(set(receipt_ids)) or set(receipt_ids) != set(outputs):
            raise CompositionError("checkpoint outputs and receipt IDs must match exactly")
        for receipt in receipts:
            _name(receipt.component_id, "receipt component ID")
            _name(receipt.evaluator_id, "receipt evaluator ID")
            _version(receipt.evaluator_version)
            for field_name in ("component_fingerprint", "input_digest", "output_digest"):
                value = getattr(receipt, field_name)
                if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}\\Z", value) is None:
                    raise CompositionError(f"receipt {field_name} must be lowercase SHA-256 hex")
            if receipt.context_digest != self.context_digest:
                raise CompositionError("checkpoint receipt context mismatch")
            _validate_json(receipt.output)
            if (
                digest(outputs[receipt.component_id]) != receipt.output_digest
                or digest(receipt.output) != receipt.output_digest
                or canonical_bytes(outputs[receipt.component_id]) != canonical_bytes(receipt.output)
            ):
                raise CompositionError("checkpoint output does not match receipt digest")
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "receipts", receipts)

    def body(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "graph_fingerprint": self.graph_fingerprint,
            "context_digest": self.context_digest,
            "outputs": dict(self.outputs),
            "receipts": [receipt.to_dict() for receipt in self.receipts],
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.body())

    def serialize(self) -> bytes:
        return canonical_bytes({
            "artifact_schema": self.ARTIFACT_SCHEMA,
            "checkpoint": self.body(),
            "checkpoint_fingerprint": self.fingerprint,
        })

    @classmethod
    def deserialize(cls, payload: bytes) -> "ExecutionCheckpoint":
        try:
            document = json.loads(payload.decode("utf-8"))
            if set(document) != {"artifact_schema", "checkpoint", "checkpoint_fingerprint"}:
                raise CompositionError("unexpected checkpoint artifact fields")
            if document["artifact_schema"] != cls.ARTIFACT_SCHEMA:
                raise CompositionError("unsupported checkpoint artifact schema")
            body = document["checkpoint"]
            if set(body) != {"schema", "graph_fingerprint", "context_digest", "outputs", "receipts"} or body["schema"] != cls.SCHEMA:
                raise CompositionError("unsupported checkpoint body schema")
            receipts = []
            for item in body["receipts"]:
                if set(item) != {
                    "component_id", "component_fingerprint", "evaluator_id",
                    "evaluator_version", "context_digest", "input_digest",
                    "output_digest", "output",
                }:
                    raise CompositionError("unexpected checkpoint receipt fields")
                receipts.append(ComponentReceipt(**item))
            checkpoint = cls(
                graph_fingerprint=body["graph_fingerprint"],
                context_digest=body["context_digest"],
                outputs=body["outputs"],
                receipts=tuple(receipts),
            )
            if checkpoint.fingerprint != document["checkpoint_fingerprint"]:
                raise CompositionError("checkpoint fingerprint mismatch")
            return checkpoint
        except CompositionError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
            raise CompositionError(f"invalid execution checkpoint: {exc}") from exc


@dataclass(frozen=True)
class GraphExecution:
    graph_fingerprint: str
    context_digest: str | None
    context: Mapping[str, Any] | None
    outputs: Mapping[str, Any]
    receipts: tuple[ComponentReceipt, ...]
    result_bytes: int

    def checkpoint(self) -> ExecutionCheckpoint:
        return ExecutionCheckpoint(
            graph_fingerprint=self.graph_fingerprint,
            context_digest=self.context_digest,
            outputs=dict(self.outputs),
            receipts=self.receipts,
        )

    def manifest(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.graph-execution.v1",
            "graph_fingerprint": self.graph_fingerprint,
            "context_digest": self.context_digest,
            "context": dict(self.context) if self.context is not None else None,
            "outputs": dict(self.outputs),
            "receipts": [receipt.to_dict() for receipt in self.receipts],
            "result_bytes": self.result_bytes,
        }
