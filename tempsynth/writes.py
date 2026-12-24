"""Durable orchestration for capability-scoped external CAS writes.

The external sink must deduplicate by the stable operation ID. The FileVisor
OperationLedger records prepare/commit/publish separately and never repeats an
effect during recovery; this coordinator deliberately re-delivers committed
operations with the same idempotency key until publication is acknowledged.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from .external import (
    ExternalIOError, SourceAddress, WriteCapability, WriteReceipt,
    canonical_bytes, write_external,
)


class DurableWriteError(ExternalIOError):
    """A durable write could not be prepared, delivered, or reconciled."""


def _read_receipt(ledger: Any, operation_id: str) -> WriteReceipt:
    try:
        value = json.loads(ledger.read_committed_result(operation_id).decode("utf-8"))
    except Exception as exc:
        raise DurableWriteError("committed write receipt is unavailable or invalid") from exc
    return WriteReceipt.from_dict(value)


def _matches_descriptor(receipt: WriteReceipt, descriptor: Mapping[str, Any], operation_id: str) -> bool:
    return (
        receipt.idempotency_key == operation_id
        and receipt.source_address_fingerprint == descriptor["source_address_fingerprint"]
        and receipt.capability_fingerprint == descriptor["capability_fingerprint"]
        and receipt.previous_revision == descriptor["expected_revision"]
        and receipt.payload_sha256 == descriptor["payload_sha256"]
        and receipt.byte_length == descriptor["byte_length"]
        and receipt.locator == descriptor["locator"]
    )


def write_external_durable(
    address_space: Any,
    source_address: SourceAddress,
    payload: bytes,
    capability: WriteCapability,
    ledger: Any,
    *,
    namespace: str,
    idempotency_key: str,
    logical_time: int,
    operation: str = "write",
) -> WriteReceipt:
    """Commit an authorized CAS write through a FileVisor-compatible operation ledger.

    Crash behavior:
    - after sink effect but before ledger commit: retry uses the same operation ID;
    - after ledger commit but before publish: retry re-delivers idempotently;
    - after publish: return the committed receipt without another sink call.
    """
    if not isinstance(source_address, SourceAddress):
        raise DurableWriteError("source_address must be a SourceAddress")
    if not isinstance(capability, WriteCapability):
        raise DurableWriteError("an explicit WriteCapability is required")
    if not isinstance(payload, bytes):
        raise DurableWriteError("payload must be bytes")
    if not isinstance(namespace, str) or not namespace.strip():
        raise DurableWriteError("namespace must be non-empty text")
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise DurableWriteError("idempotency_key must be non-empty text")
    if not isinstance(logical_time, int) or isinstance(logical_time, bool) or logical_time < 0:
        raise DurableWriteError("logical_time must be a non-negative integer")
    try:
        capability.authorize(source_address, operation, len(payload))
    except ExternalIOError as exc:
        raise DurableWriteError(str(exc)) from exc

    descriptor = {
        "schema": "tempsynth.external-write-operation.v1",
        "source_address_fingerprint": source_address.fingerprint,
        "locator": source_address.locator,
        "expected_revision": source_address.revision,
        "capability_fingerprint": capability.fingerprint,
        "operation": operation,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
    }
    try:
        state = ledger.prepare(
            namespace, idempotency_key, descriptor, logical_time=logical_time,
        )
        operation_id = state.operation_id
        status = state.status
    except Exception as exc:
        raise DurableWriteError(f"operation preparation failed: {exc}") from exc

    if status == "published":
        receipt = _read_receipt(ledger, operation_id)
        if not _matches_descriptor(receipt, descriptor, operation_id):
            raise DurableWriteError("published receipt does not match requested write")
        return receipt
    if status not in ("prepared", "committed"):
        raise DurableWriteError(f"unsupported operation ledger state: {status!r}")

    # The sink must deduplicate operation_id. This safely covers both prepared
    # operations whose effect may already have happened and committed operations
    # whose delivery acknowledgement may not yet be journaled.
    receipt = write_external(
        address_space, source_address, payload,
        capability=capability,
        idempotency_key=operation_id,
        operation=operation,
    )
    if not _matches_descriptor(receipt, descriptor, operation_id):
        raise DurableWriteError("sink receipt does not match prepared operation")

    if status == "prepared":
        try:
            ledger.commit(
                operation_id, canonical_bytes(receipt.to_dict()),
                logical_time=logical_time + 1,
            )
        except Exception as exc:
            raise DurableWriteError(f"operation commit failed after sink delivery: {exc}") from exc
    else:
        stored = _read_receipt(ledger, operation_id)
        if stored.to_dict() != receipt.to_dict():
            raise DurableWriteError("idempotent sink replay differs from committed receipt")

    try:
        current = ledger.get_state(operation_id)
        if current is not None and current.status == "committed":
            ledger.publish(operation_id, logical_time=logical_time + 2)
        elif current is None or current.status != "published":
            raise DurableWriteError("operation ledger did not reach committed/published state")
    except DurableWriteError:
        raise
    except Exception as exc:
        raise DurableWriteError(f"publication acknowledgement failed: {exc}") from exc
    return receipt


__all__ = ["DurableWriteError", "write_external_durable"]
