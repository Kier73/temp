"""External-data-first interpretation primitives.

Source bytes remain owned by their address space. TEMP retains only explicit
source references, interpreter identities, and content digests unless a caller
deliberately keeps the returned transient value.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence


class ExternalIOError(ValueError):
    """A source, write, or interpreter contract was not satisfied."""


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExternalIOError(f"{label} must be non-empty text")
    return value


def canonical_bytes(value: Any) -> bytes:
    """Canonical JSON bytes for supported structured interpreter values."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ExternalIOError(f"value is not canonical JSON data: {exc}") from exc


def value_digest(value: Any) -> str:
    payload = value if isinstance(value, bytes) else canonical_bytes(value)
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SourceAddress:
    """Revision-scoped address metadata available before acquiring source bytes."""

    locator: str
    revision: str
    media_type: str
    revision_strength: str
    object_size: int | None = None

    def __post_init__(self) -> None:
        _nonempty(self.locator, "locator")
        _nonempty(self.revision, "revision")
        _nonempty(self.media_type, "media_type")
        if self.revision_strength not in ("strong", "weak", "unknown"):
            raise ExternalIOError("revision_strength must be strong, weak, or unknown")
        if self.object_size is not None and (
            not isinstance(self.object_size, int) or isinstance(self.object_size, bool)
            or self.object_size < 0
        ):
            raise ExternalIOError("object_size must be a non-negative integer or null")

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.source-address.v1",
            "locator": self.locator,
            "revision": self.revision,
            "media_type": self.media_type,
            "revision_strength": self.revision_strength,
        })


def source_address_from_descriptor(locator: str, descriptor: Any) -> SourceAddress:
    """Adapt a FileVisor-compatible descriptor without importing FileVisor."""
    _nonempty(locator, "locator")
    try:
        revision = descriptor.revision_id
        media_type = descriptor.media_type or "application/octet-stream"
        revision_strength = descriptor.revision_strength
        object_size = descriptor.size
    except AttributeError as exc:
        raise ExternalIOError("descriptor does not satisfy the source-address contract") from exc
    return SourceAddress(
        locator, revision, media_type, revision_strength, object_size,
    )


@dataclass(frozen=True)
class SourceRef:
    """Identity of an externally held source revision; contains no source body."""

    locator: str
    revision: str
    sha256: str
    byte_length: int
    media_type: str
    scope: str = "complete-object"
    revision_strength: str = "unknown"
    source_size: int | None = None

    def __post_init__(self) -> None:
        _nonempty(self.locator, "locator")
        _nonempty(self.revision, "revision")
        _nonempty(self.media_type, "media_type")
        _nonempty(self.scope, "scope")
        if self.revision_strength not in ("strong", "weak", "unknown"):
            raise ExternalIOError("revision_strength must be strong, weak, or unknown")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256 or "") is None:
            raise ExternalIOError("sha256 must be lowercase SHA-256 hex")
        if not isinstance(self.byte_length, int) or isinstance(self.byte_length, bool) or self.byte_length < 0:
            raise ExternalIOError("byte_length must be a non-negative integer")
        if self.source_size is not None and (
            not isinstance(self.source_size, int) or isinstance(self.source_size, bool)
            or self.source_size < self.byte_length
        ):
            raise ExternalIOError("source_size must be at least byte_length or null")

    @property
    def content_fingerprint(self) -> str:
        """Identity of observed bytes and representation, independent of URL/revision."""
        return value_digest({
            "schema": "tempsynth.source-content.v1",
            "sha256": self.sha256,
            "byte_length": self.byte_length,
            "media_type": self.media_type,
            "scope": self.scope,
        })

    @property
    def address_fingerprint(self) -> str:
        return SourceAddress(
            self.locator, self.revision, self.media_type,
            self.revision_strength, self.source_size,
        ).fingerprint

    @property
    def fingerprint(self) -> str:
        """Identity of the source address, revision claim, and observed content."""
        return value_digest({
            "schema": "tempsynth.source-ref.v3",
            "address_fingerprint": self.address_fingerprint,
            "content_fingerprint": self.content_fingerprint,
        })


@dataclass(frozen=True)
class SourceSnapshot:
    """A bounded transient read. payload is not copied into the source reference."""

    reference: SourceRef
    payload: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes):
            raise ExternalIOError("payload must be bytes")
        if len(self.payload) != self.reference.byte_length:
            raise ExternalIOError("payload length does not match source reference")
        if hashlib.sha256(self.payload).hexdigest() != self.reference.sha256:
            raise ExternalIOError("payload digest does not match source reference")


class ByteAddressSpace(Protocol):
    def read(self, locator: str) -> SourceSnapshot:
        """Read a bounded byte representation from an externally held address."""


def snapshot_from_range_observation(
    locator: str, revision: str, media_type: str, observation: Any,
    *, revision_strength: str = "unknown",
) -> SourceSnapshot:
    """Adapt a verified range observation (for example FileVisor) into TEMP.

    The reference identifies the observed range, not an implicit full copy of
    the remote object. The source system remains responsible for transport,
    host admission, revision pinning, range validation, and resource budgets.
    """
    _nonempty(locator, "locator")
    _nonempty(revision, "revision")
    _nonempty(media_type, "media_type")
    try:
        payload = observation.data
        start, end, total = observation.start, observation.end, observation.total_length
        digest = observation.content_digest
    except AttributeError as exc:
        raise ExternalIOError("observation does not satisfy the verified-range contract") from exc
    if not isinstance(payload, bytes):
        raise ExternalIOError("verified observation data must be bytes")
    if (
        not isinstance(start, int) or isinstance(start, bool) or start < 0
        or not isinstance(end, int) or isinstance(end, bool) or end < start
        or not isinstance(total, int) or isinstance(total, bool) or total <= end
    ):
        raise ExternalIOError("verified observation has invalid range coordinates")
    actual = hashlib.sha256(payload).hexdigest()
    if not isinstance(digest, str) or not digest:
        raise ExternalIOError("verified observation must provide a content digest")
    if digest != actual:
        raise ExternalIOError("verified observation digest mismatch")
    scope = f"bytes:{start}-{end}/{total}"
    reference = SourceRef(
        locator=locator, revision=revision, sha256=actual,
        byte_length=len(payload), media_type=media_type, scope=scope,
        revision_strength=revision_strength, source_size=total,
    )
    return SourceSnapshot(reference, payload)


@dataclass(frozen=True)
class WriteCapability:
    """Explicit, source-revision-scoped authority for bounded external writes."""

    capability_id: str
    source_address_fingerprint: str
    allowed_operations: tuple[str, ...]
    max_bytes: int

    def __post_init__(self) -> None:
        _nonempty(self.capability_id, "capability_id")
        if re.fullmatch(r"[0-9a-f]{64}", self.source_address_fingerprint or "") is None:
            raise ExternalIOError("source_address_fingerprint must be SHA-256 hex")
        if not isinstance(self.allowed_operations, (tuple, list)) or not self.allowed_operations:
            raise ExternalIOError("allowed_operations must be a non-empty sequence")
        operations = tuple(_nonempty(item, "allowed operation") for item in self.allowed_operations)
        if len(set(operations)) != len(operations):
            raise ExternalIOError("allowed_operations must be unique")
        object.__setattr__(self, "allowed_operations", operations)
        if not isinstance(self.max_bytes, int) or isinstance(self.max_bytes, bool) or self.max_bytes < 1:
            raise ExternalIOError("max_bytes must be a positive integer")

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.write-capability.v1",
            "capability_id": self.capability_id,
            "source_address_fingerprint": self.source_address_fingerprint,
            "allowed_operations": list(self.allowed_operations),
            "max_bytes": self.max_bytes,
        })

    def authorize(self, source_address: SourceAddress, operation: str, byte_length: int) -> None:
        if not isinstance(source_address, SourceAddress):
            raise ExternalIOError("source_address must be a SourceAddress")
        if source_address.revision_strength == "unknown":
            raise ExternalIOError("writes require a strong or weak revision-bound source address")
        if source_address.fingerprint != self.source_address_fingerprint:
            raise ExternalIOError("write capability is scoped to a different source address")
        if operation not in self.allowed_operations:
            raise ExternalIOError(f"write capability does not authorize operation {operation!r}")
        if not isinstance(byte_length, int) or isinstance(byte_length, bool) or byte_length < 0:
            raise ExternalIOError("write byte length must be a non-negative integer")
        if byte_length > self.max_bytes:
            raise ExternalIOError("write payload exceeds capability byte limit")


@dataclass(frozen=True)
class WriteReceipt:
    locator: str
    previous_revision: str
    new_revision: str
    payload_sha256: str
    byte_length: int
    source_address_fingerprint: str
    capability_fingerprint: str
    idempotency_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.write-receipt.v1",
            "locator": self.locator,
            "previous_revision": self.previous_revision,
            "new_revision": self.new_revision,
            "payload_sha256": self.payload_sha256,
            "byte_length": self.byte_length,
            "source_address_fingerprint": self.source_address_fingerprint,
            "capability_fingerprint": self.capability_fingerprint,
            "idempotency_key": self.idempotency_key,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WriteReceipt":
        expected = {
            "schema", "locator", "previous_revision", "new_revision",
            "payload_sha256", "byte_length", "source_address_fingerprint",
            "capability_fingerprint", "idempotency_key",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ExternalIOError("write receipt schema mismatch")
        if value["schema"] != "tempsynth.write-receipt.v1":
            raise ExternalIOError("unsupported write receipt schema")
        if re.fullmatch(r"[0-9a-f]{64}", value["payload_sha256"] or "") is None:
            raise ExternalIOError("write receipt payload digest is invalid")
        for field_name in ("source_address_fingerprint", "capability_fingerprint"):
            if re.fullmatch(r"[0-9a-f]{64}", value[field_name] or "") is None:
                raise ExternalIOError(f"write receipt {field_name} is invalid")
        if not isinstance(value["byte_length"], int) or isinstance(value["byte_length"], bool) or value["byte_length"] < 0:
            raise ExternalIOError("write receipt byte_length is invalid")
        return cls(
            _nonempty(value["locator"], "locator"),
            _nonempty(value["previous_revision"], "previous_revision"),
            _nonempty(value["new_revision"], "new_revision"),
            value["payload_sha256"], value["byte_length"],
            value["source_address_fingerprint"], value["capability_fingerprint"],
            _nonempty(value["idempotency_key"], "idempotency_key"),
        )


class WritableAddressSpace(Protocol):
    def write(
        self, locator: str, payload: bytes, *,
        expected_revision: str, idempotency_key: str,
    ) -> str:
        """CAS write with sink-side deduplication by idempotency_key."""


def write_external(
    address_space: WritableAddressSpace,
    source_address: SourceAddress,
    payload: bytes,
    *,
    capability: WriteCapability,
    idempotency_key: str,
    operation: str = "write",
) -> WriteReceipt:
    """Perform a capability-authorized, revision-fenced, idempotent CAS write."""
    if not isinstance(source_address, SourceAddress):
        raise ExternalIOError("source_address must be a SourceAddress")
    if not isinstance(capability, WriteCapability):
        raise ExternalIOError("an explicit WriteCapability is required")
    if not isinstance(payload, bytes):
        raise ExternalIOError("write payload must be bytes")
    _nonempty(idempotency_key, "idempotency_key")
    _nonempty(operation, "operation")
    capability.authorize(source_address, operation, len(payload))
    new_revision = _nonempty(
        address_space.write(
            source_address.locator, payload,
            expected_revision=source_address.revision,
            idempotency_key=idempotency_key,
        ),
        "new revision",
    )
    return WriteReceipt(
        locator=source_address.locator,
        previous_revision=source_address.revision,
        new_revision=new_revision,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        byte_length=len(payload),
        source_address_fingerprint=source_address.fingerprint,
        capability_fingerprint=capability.fingerprint,
        idempotency_key=idempotency_key,
    )


@dataclass(frozen=True)
class InterpreterSpec:
    interpreter_id: str
    version: str
    input_kind: str
    output_kind: str
    config_contract: str = "empty"

    def __post_init__(self) -> None:
        for name in ("interpreter_id", "version", "input_kind", "output_kind", "config_contract"):
            _nonempty(getattr(self, name), name)

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.interpreter-spec.v1",
            "interpreter_id": self.interpreter_id,
            "version": self.version,
            "input_kind": self.input_kind,
            "output_kind": self.output_kind,
            "config_contract": self.config_contract,
        })


@dataclass(frozen=True)
class InterpreterReceipt:
    index: int
    interpreter_fingerprint: str
    source_fingerprint: str
    input_sha256: str
    output_sha256: str


@dataclass(frozen=True)
class Interpretation:
    source: SourceRef
    receipts: tuple[InterpreterReceipt, ...]
    value: Any

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.interpretation.v1",
            "source": self.source.fingerprint,
            "receipts": [
                {
                    "index": item.index,
                    "interpreter_fingerprint": item.interpreter_fingerprint,
                    "source_fingerprint": item.source_fingerprint,
                    "input_sha256": item.input_sha256,
                    "output_sha256": item.output_sha256,
                } for item in self.receipts
            ],
            "output_sha256": value_digest(self.value),
        })


class InterpreterRegistry:
    """Runtime callback registry; callbacks are injected, never loaded from artifacts."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[InterpreterSpec, Callable[[Any, Mapping[str, Any]], Any]]] = {}

    def register(
        self, spec: InterpreterSpec,
        operation: Callable[[Any, Mapping[str, Any]], Any],
    ) -> None:
        if not isinstance(spec, InterpreterSpec) or not callable(operation):
            raise ExternalIOError("registration requires a spec and callable operation")
        if spec.interpreter_id in self._items:
            raise ExternalIOError(f"duplicate interpreter: {spec.interpreter_id}")
        self._items[spec.interpreter_id] = (spec, operation)

    def specifications(self) -> tuple[InterpreterSpec, ...]:
        """Return the deterministic public specification snapshot."""
        return tuple(
            self._items[key][0] for key in sorted(self._items)
        )

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.interpreter-registry.v1",
            "specifications": [
                item.fingerprint for item in self.specifications()
            ],
        })

    def resolve(self, interpreter_id: str):
        try:
            return self._items[interpreter_id]
        except KeyError as exc:
            raise ExternalIOError(f"unknown interpreter: {interpreter_id}") from exc


def register_core_interpreters(registry: InterpreterRegistry) -> None:
    """Register small, explicit transducers; no domain corpus or learned weights."""
    registry.register(
        InterpreterSpec("utf8.decode.strict", "1", "bytes", "text"),
        lambda value, config: value.decode("utf-8", errors="strict")
        if config == {} else (_ for _ in ()).throw(ExternalIOError("decode config must be empty")),
    )
    registry.register(
        InterpreterSpec("json.parse.strict", "1", "text", "json"),
        lambda value, config: json.loads(value)
        if config == {} else (_ for _ in ()).throw(ExternalIOError("JSON parse config must be empty")),
    )


def interpret(
    snapshot: SourceSnapshot,
    chain: Sequence[tuple[str, Mapping[str, Any]]],
    registry: InterpreterRegistry,
) -> Interpretation:
    """Apply a typed interpreter chain and return source-bound receipts.

    The final value is transient. Callers decide whether to retain it; receipts
    preserve reproducibility without embedding source contents.
    """
    if not isinstance(snapshot, SourceSnapshot):
        raise ExternalIOError("snapshot must be a SourceSnapshot")
    if not chain:
        raise ExternalIOError("at least one interpreter is required")
    value: Any = snapshot.payload
    current_kind = "bytes"
    previous_digest = snapshot.reference.sha256
    receipts = []
    for index, (interpreter_id, config) in enumerate(chain):
        if not isinstance(config, Mapping):
            raise ExternalIOError("interpreter config must be a mapping")
        spec, operation = registry.resolve(interpreter_id)
        if spec.config_contract == "empty" and config != {}:
            raise ExternalIOError(f"{interpreter_id} accepts only empty configuration")
        if spec.input_kind != current_kind:
            raise ExternalIOError(
                f"{interpreter_id} expects {spec.input_kind}, received {current_kind}"
            )
        try:
            output = operation(value, config)
        except ExternalIOError:
            raise
        except Exception as exc:
            raise ExternalIOError(f"{interpreter_id} failed: {exc}") from exc
        output_digest = value_digest(output)
        receipts.append(InterpreterReceipt(
            index, spec.fingerprint, snapshot.reference.fingerprint,
            previous_digest, output_digest,
        ))
        value = output
        current_kind = spec.output_kind
        previous_digest = output_digest
    return Interpretation(snapshot.reference, tuple(receipts), value)


__all__ = [
    "ByteAddressSpace", "ExternalIOError", "Interpretation", "SourceAddress",
    "InterpreterReceipt", "InterpreterRegistry", "InterpreterSpec", "SourceRef",
    "SourceSnapshot", "WritableAddressSpace", "WriteCapability", "WriteReceipt", "interpret",
    "register_core_interpreters", "snapshot_from_range_observation", "source_address_from_descriptor", "value_digest", "write_external",
]
