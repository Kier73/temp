"""External-data-first interpretation primitives.

Source bytes remain owned by their address space. TEMP retains only explicit
source references, interpreter identities, and content digests unless a caller
deliberately keeps the returned transient value.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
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
class SourceRef:
    """Identity of an externally held source revision; contains no source body."""

    locator: str
    revision: str
    sha256: str
    byte_length: int
    media_type: str

    def __post_init__(self) -> None:
        _nonempty(self.locator, "locator")
        _nonempty(self.revision, "revision")
        _nonempty(self.media_type, "media_type")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256 or "") is None:
            raise ExternalIOError("sha256 must be lowercase SHA-256 hex")
        if not isinstance(self.byte_length, int) or isinstance(self.byte_length, bool) or self.byte_length < 0:
            raise ExternalIOError("byte_length must be a non-negative integer")

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.source-ref.v1",
            "locator": self.locator,
            "revision": self.revision,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
            "media_type": self.media_type,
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


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HTTPSAddressSpace:
    """Read-only HTTPS adapter with explicit host allowlist and strict byte limits."""

    def __init__(
        self, allowed_hosts: Sequence[str], *, max_bytes: int = 1_000_000,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not allowed_hosts:
            raise ExternalIOError("at least one allowed host is required")
        self.allowed_hosts = frozenset(_nonempty(host, "allowed host").lower() for host in allowed_hosts)
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 1:
            raise ExternalIOError("max_bytes must be a positive integer")
        if timeout_seconds <= 0:
            raise ExternalIOError("timeout_seconds must be positive")
        self.max_bytes = max_bytes
        self.timeout_seconds = timeout_seconds
        self._opener = urllib.request.build_opener(_RejectRedirects())

    def read(self, locator: str) -> SourceSnapshot:
        _nonempty(locator, "locator")
        parsed = urllib.parse.urlsplit(locator)
        if parsed.scheme != "https" or not parsed.hostname or parsed.hostname.lower() not in self.allowed_hosts:
            raise ExternalIOError("locator must be HTTPS on an explicitly allowed host")
        if parsed.username or parsed.password or parsed.fragment:
            raise ExternalIOError("credentials and fragments are not allowed in source locators")
        request = urllib.request.Request(
            locator, headers={"User-Agent": "TEMP-External-Interpreter/0.1", "Accept": "*/*"}
        )
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                final = urllib.parse.urlsplit(response.geturl())
                if final.scheme != "https" or final.hostname is None or final.hostname.lower() not in self.allowed_hosts:
                    raise ExternalIOError("response escaped the HTTPS host allowlist")
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > self.max_bytes:
                    raise ExternalIOError("source exceeds configured byte limit")
                payload = response.read(self.max_bytes + 1)
                if len(payload) > self.max_bytes:
                    raise ExternalIOError("source exceeds configured byte limit")
                media_type = response.headers.get_content_type() or "application/octet-stream"
                revision = response.headers.get("ETag") or response.headers.get("Last-Modified")
                if not revision:
                    revision = "sha256:" + hashlib.sha256(payload).hexdigest()
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if isinstance(exc, ExternalIOError):
                raise
            raise ExternalIOError(f"external read failed: {exc}") from exc
        reference = SourceRef(
            locator=locator, revision=revision,
            sha256=hashlib.sha256(payload).hexdigest(),
            byte_length=len(payload), media_type=media_type,
        )
        return SourceSnapshot(reference, payload)


@dataclass(frozen=True)
class WriteReceipt:
    locator: str
    previous_revision: str
    new_revision: str
    payload_sha256: str
    byte_length: int


class WritableAddressSpace(Protocol):
    def write(self, locator: str, payload: bytes, *, expected_revision: str) -> str:
        """Write only if the externally held revision still matches; return new revision."""


def write_external(
    address_space: WritableAddressSpace, locator: str, payload: bytes,
    *, expected_revision: str,
) -> WriteReceipt:
    """Perform an explicit compare-and-swap write; never infer write authority."""
    _nonempty(locator, "locator")
    _nonempty(expected_revision, "expected_revision")
    if not isinstance(payload, bytes):
        raise ExternalIOError("write payload must be bytes")
    new_revision = _nonempty(
        address_space.write(locator, payload, expected_revision=expected_revision),
        "new revision",
    )
    return WriteReceipt(
        locator, expected_revision, new_revision,
        hashlib.sha256(payload).hexdigest(), len(payload),
    )


@dataclass(frozen=True)
class InterpreterSpec:
    interpreter_id: str
    version: str
    input_kind: str
    output_kind: str

    def __post_init__(self) -> None:
        for name in ("interpreter_id", "version", "input_kind", "output_kind"):
            _nonempty(getattr(self, name), name)

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "schema": "tempsynth.interpreter-spec.v1",
            "interpreter_id": self.interpreter_id,
            "version": self.version,
            "input_kind": self.input_kind,
            "output_kind": self.output_kind,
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
    "ByteAddressSpace", "ExternalIOError", "HTTPSAddressSpace", "Interpretation",
    "InterpreterReceipt", "InterpreterRegistry", "InterpreterSpec", "SourceRef",
    "SourceSnapshot", "WritableAddressSpace", "WriteReceipt", "interpret",
    "register_core_interpreters", "value_digest", "write_external",
]
