"""Bridge exact Structural Vision acquisition plans to FileVisor byte ranges.

The bridge consumes a replay-verified selection; it does not recreate the
Structural Vision optimizer. A manifest supplies the physical byte range for
each selected logical action/state acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Any, Mapping, Sequence

from .external import ExternalIOError, SourceAddress, canonical_bytes, value_digest


_HEX = re.compile(r"[0-9a-f]{64}\Z")


class StructuralAcquisitionError(ExternalIOError):
    """A structural acquisition plan cannot be safely mapped or executed."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StructuralAcquisitionError(f"{label} must be non-empty text")
    return value


def _exact_cost(value: Any) -> str:
    if isinstance(value, bool) or isinstance(value, float):
        raise StructuralAcquisitionError("structural acquisition costs must be exact")
    try:
        result = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise StructuralAcquisitionError("structural acquisition cost is not exact") from exc
    if result < 0:
        raise StructuralAcquisitionError("structural acquisition cost must be non-negative")
    return f"{result.numerator}/{result.denominator}"


@dataclass(frozen=True)
class StructuralRangeRequest:
    candidate_name: str
    action: str
    state: tuple[Any, ...]
    acquisition_cost: str
    byte_start: int
    byte_length: int

    def __post_init__(self):
        _text(self.candidate_name, "candidate_name")
        _text(self.action, "action")
        if not isinstance(self.state, (tuple, list)):
            raise StructuralAcquisitionError("state must be a coordinate sequence")
        object.__setattr__(self, "state", tuple(self.state))
        if _exact_cost(self.acquisition_cost) != self.acquisition_cost:
            raise StructuralAcquisitionError("acquisition_cost must be canonical rational text")
        if not isinstance(self.byte_start, int) or isinstance(self.byte_start, bool) or self.byte_start < 0:
            raise StructuralAcquisitionError("byte_start must be a non-negative integer")
        if not isinstance(self.byte_length, int) or isinstance(self.byte_length, bool) or self.byte_length < 1:
            raise StructuralAcquisitionError("byte_length must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "action": self.action,
            "state": list(self.state),
            "acquisition_cost": self.acquisition_cost,
            "byte_start": self.byte_start,
            "byte_length": self.byte_length,
        }


@dataclass(frozen=True)
class StructuralRangePlan:
    source_address_fingerprint: str
    source_revision_strength: str
    source_size: int | None
    selection_fingerprint: str
    selection_complete: bool
    optimality_scope: str
    entries: tuple[StructuralRangeRequest, ...]
    total_bytes: int
    max_bytes: int
    max_reads: int

    def __post_init__(self):
        if _HEX.fullmatch(self.source_address_fingerprint or "") is None:
            raise StructuralAcquisitionError("source address fingerprint must be SHA-256 hex")
        if _HEX.fullmatch(self.selection_fingerprint or "") is None:
            raise StructuralAcquisitionError("selection fingerprint must be SHA-256 hex")
        if self.source_revision_strength not in ("strong", "weak", "unknown"):
            raise StructuralAcquisitionError("invalid source revision strength")
        if self.source_size is not None and (
            not isinstance(self.source_size, int) or isinstance(self.source_size, bool)
            or self.source_size < 0
        ):
            raise StructuralAcquisitionError("source_size must be non-negative or null")
        if type(self.selection_complete) is not bool:
            raise StructuralAcquisitionError("selection_complete must be Boolean")
        _text(self.optimality_scope, "optimality_scope")
        if not isinstance(self.entries, (tuple, list)) or any(
            not isinstance(item, StructuralRangeRequest) for item in self.entries
        ):
            raise StructuralAcquisitionError("entries must be StructuralRangeRequest values")
        object.__setattr__(self, "entries", tuple(self.entries))
        for label, value in (("total_bytes", self.total_bytes), ("max_bytes", self.max_bytes), ("max_reads", self.max_reads)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StructuralAcquisitionError(f"{label} must be a non-negative integer")
        if self.max_bytes < 1 or self.max_reads < 1:
            raise StructuralAcquisitionError("max_bytes and max_reads must be positive")
        if len(self.entries) > self.max_reads:
            raise StructuralAcquisitionError("entry count exceeds read budget")
        if self.source_revision_strength == "unknown" and len(self.entries) > 1:
            raise StructuralAcquisitionError("unknown-revision source permits only one read")
        if self.total_bytes != sum(item.byte_length for item in self.entries):
            raise StructuralAcquisitionError("total_bytes does not match entries")
        if self.total_bytes > self.max_bytes:
            raise StructuralAcquisitionError("plan exceeds byte budget")
        ordered = sorted(self.entries, key=lambda item: item.byte_start)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.byte_start + previous.byte_length > current.byte_start:
                raise StructuralAcquisitionError("plan contains overlapping ranges")
        if self.source_size is not None and any(
            item.byte_start + item.byte_length > self.source_size for item in self.entries
        ):
            raise StructuralAcquisitionError("plan range exceeds source size")

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.structural-range-plan.v1",
            "source_address_fingerprint": self.source_address_fingerprint,
            "source_revision_strength": self.source_revision_strength,
            "source_size": self.source_size,
            "selection_fingerprint": self.selection_fingerprint,
            "selection_complete": self.selection_complete,
            "optimality_scope": self.optimality_scope,
            "entries": [item.to_dict() for item in self.entries],
            "total_bytes": self.total_bytes,
            "max_bytes": self.max_bytes,
            "max_reads": self.max_reads,
            "status": "planned",
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.body())

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "plan_fingerprint": self.fingerprint}

    def verify(self) -> bool:
        try:
            return (
                self.total_bytes == sum(item.byte_length for item in self.entries)
                and self.total_bytes <= self.max_bytes
                and len(self.entries) <= self.max_reads
                and len({item.candidate_name for item in self.entries}) == len(self.entries)
                and value_digest(self.body()) == self.fingerprint
            )
        except (TypeError, ValueError):
            return False


@dataclass(frozen=True)
class StructuralRangeReceipt:
    plan_fingerprint: str
    source_address_fingerprint: str
    candidate_name: str
    action: str
    state: tuple[Any, ...]
    revision_id: str
    revision_strength: str
    byte_start: int
    byte_end: int
    byte_length: int
    content_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.structural-range-receipt.v1",
            "plan_fingerprint": self.plan_fingerprint,
            "source_address_fingerprint": self.source_address_fingerprint,
            "candidate_name": self.candidate_name,
            "action": self.action,
            "state": list(self.state),
            "revision_id": self.revision_id,
            "revision_strength": self.revision_strength,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "byte_length": self.byte_length,
            "content_digest": self.content_digest,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.to_dict())


@dataclass(frozen=True)
class StructuralRangeExecution:
    plan: StructuralRangePlan
    receipts: tuple[StructuralRangeReceipt, ...]
    observations: tuple[Any, ...]

    @property
    def bytes_transferred(self) -> int:
        return sum(item.byte_length for item in self.receipts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.structural-range-execution.v1",
            "plan_fingerprint": self.plan.fingerprint,
            "receipts": [item.to_dict() for item in self.receipts],
            "receipt_fingerprints": [item.fingerprint for item in self.receipts],
            "bytes_transferred": self.bytes_transferred,
            "raw_observation_bytes_retained_in_receipt": 0,
            "status": "executed",
        }


def build_structural_range_plan(
    selection: Any,
    source_address: SourceAddress,
    range_manifest: Mapping[str, Mapping[str, int]],
    *,
    max_bytes: int,
    max_reads: int,
) -> StructuralRangePlan:
    """Map a replay-verified Structural Vision selection to exact source ranges."""
    if not isinstance(source_address, SourceAddress):
        raise StructuralAcquisitionError("source_address must be a SourceAddress")
    if not isinstance(range_manifest, Mapping):
        raise StructuralAcquisitionError("range_manifest must be a mapping")
    for label, value, maximum in (
        ("max_bytes", max_bytes, 2**63 - 1),
        ("max_reads", max_reads, 1024),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
            raise StructuralAcquisitionError(f"{label} must be a positive bounded integer")

    verify = getattr(selection, "verify", None)
    if not callable(verify) or verify() is not True:
        raise StructuralAcquisitionError("Structural Vision selection did not replay-verify")
    to_dict = getattr(selection, "to_dict", None)
    if not callable(to_dict):
        raise StructuralAcquisitionError("selection must expose a canonical to_dict contract")
    selection_body = to_dict()
    try:
        canonical_bytes(selection_body)
    except ExternalIOError as exc:
        raise StructuralAcquisitionError("selection is not canonical JSON data") from exc
    selection_fingerprint = value_digest(selection_body)

    options = getattr(selection, "selected_options", None)
    if options is None:
        options = getattr(selection, "selected_candidates", None)
    if options is None:
        raise StructuralAcquisitionError("selection must expose selected_options or selected_candidates")
    options = tuple(options)
    complete = getattr(selection, "recovery_complete", None)
    if complete is None:
        complete = getattr(selection, "complete", False)
    if type(complete) is not bool:
        raise StructuralAcquisitionError("selection completion flag must be Boolean")
    if not options and not complete:
        raise StructuralAcquisitionError("incomplete selection contains no acquisitions")
    if len(options) > max_reads:
        raise StructuralAcquisitionError("selected acquisition count exceeds read budget")
    if source_address.revision_strength == "unknown" and len(options) > 1:
        raise StructuralAcquisitionError(
            "unknown-revision sources permit only one range per FileVisor session"
        )

    optimality_scope = "declared-candidate-set-only"
    if isinstance(selection_body, Mapping):
        candidate_scope = selection_body.get("optimality_scope")
        if isinstance(candidate_scope, str) and candidate_scope.strip():
            optimality_scope = candidate_scope

    entries = []
    seen_names = set()
    for option in options:
        name = _text(getattr(option, "name", None), "selected candidate name")
        action = _text(getattr(option, "action", None), "selected candidate action")
        if name in seen_names:
            raise StructuralAcquisitionError("selected candidate names must be unique")
        seen_names.add(name)
        state = getattr(option, "state", ())
        if isinstance(state, (str, bytes)) or not isinstance(state, (tuple, list)):
            raise StructuralAcquisitionError("candidate state must be a coordinate sequence")
        state = tuple(state)
        try:
            canonical_bytes(list(state))
        except ExternalIOError as exc:
            raise StructuralAcquisitionError("candidate state is not canonical data") from exc
        if name not in range_manifest:
            raise StructuralAcquisitionError(f"range manifest is missing selected candidate {name}")
        item = range_manifest[name]
        if not isinstance(item, Mapping) or set(item) != {"byte_start", "byte_length"}:
            raise StructuralAcquisitionError("range manifest entries require byte_start and byte_length")
        start, length = item["byte_start"], item["byte_length"]
        if (
            not isinstance(start, int) or isinstance(start, bool) or start < 0
            or not isinstance(length, int) or isinstance(length, bool) or length < 1
        ):
            raise StructuralAcquisitionError("range manifest coordinates are invalid")
        if source_address.object_size is not None and start + length > source_address.object_size:
            raise StructuralAcquisitionError("selected range exceeds the described source size")
        entries.append(StructuralRangeRequest(
            name, action, state, _exact_cost(getattr(option, "cost", 0)), start, length,
        ))

    ordered = sorted(entries, key=lambda item: item.byte_start)
    for previous, current in zip(ordered, ordered[1:]):
        if previous.byte_start + previous.byte_length > current.byte_start:
            raise StructuralAcquisitionError("selected source ranges overlap")
    total_bytes = sum(item.byte_length for item in entries)
    if total_bytes > max_bytes:
        raise StructuralAcquisitionError("selected ranges exceed byte budget")

    plan = StructuralRangePlan(
        source_address.fingerprint, source_address.revision_strength,
        source_address.object_size, selection_fingerprint, complete,
        optimality_scope, tuple(entries), total_bytes, max_bytes, max_reads,
    )
    if not plan.verify():
        raise StructuralAcquisitionError("constructed structural range plan failed integrity check")
    return plan


def execute_structural_range_plan(
    plan: StructuralRangePlan,
    source_address: SourceAddress,
    descriptor: Any,
    source: Any,
) -> StructuralRangeExecution:
    """Execute planned reads through a FileVisor-compatible read_range source."""
    if not isinstance(plan, StructuralRangePlan) or not plan.verify():
        raise StructuralAcquisitionError("range plan is invalid")
    if not isinstance(source_address, SourceAddress):
        raise StructuralAcquisitionError("source_address must be a SourceAddress")
    if plan.source_address_fingerprint != source_address.fingerprint:
        raise StructuralAcquisitionError("range plan belongs to a different source address")
    try:
        revision_id = descriptor.revision_id
        revision_strength = descriptor.revision_strength
        object_size = descriptor.size
        descriptor_locator = descriptor.locator
    except AttributeError as exc:
        raise StructuralAcquisitionError("descriptor does not satisfy the source contract") from exc
    if descriptor_locator != source_address.locator:
        raise StructuralAcquisitionError("descriptor locator differs from planned source address")
    if revision_id != source_address.revision or revision_strength != source_address.revision_strength:
        raise StructuralAcquisitionError("descriptor revision differs from planned source address")
    if source_address.object_size is not None and object_size != source_address.object_size:
        raise StructuralAcquisitionError("descriptor size differs from planned source address")
    if revision_strength == "unknown" and len(plan.entries) > 1:
        raise StructuralAcquisitionError("unknown-revision source cannot execute multiple range reads")
    reader = getattr(source, "read_range", None)
    if not callable(reader):
        raise StructuralAcquisitionError("source must expose read_range(start, length)")

    observations = []
    receipts = []
    for entry in plan.entries:
        observation = reader(entry.byte_start, entry.byte_length)
        try:
            data = observation.data
            start, end = observation.start, observation.end
            total = observation.total_length
            observed_revision = observation.revision_id
            digest = observation.content_digest
        except AttributeError as exc:
            raise StructuralAcquisitionError("range observation does not satisfy the FileVisor contract") from exc
        if observed_revision != source_address.revision:
            raise StructuralAcquisitionError("range observation belongs to a different source revision")
        if start != entry.byte_start or end != start + entry.byte_length - 1:
            raise StructuralAcquisitionError("range observation coordinates differ from plan")
        if not isinstance(data, bytes) or len(data) != entry.byte_length:
            raise StructuralAcquisitionError("range observation length differs from plan")
        if value_digest(data) != digest:
            raise StructuralAcquisitionError("range observation content digest mismatch")
        if source_address.object_size is not None and total != source_address.object_size:
            raise StructuralAcquisitionError("range observation total size differs from source address")
        receipts.append(StructuralRangeReceipt(
            plan.fingerprint, source_address.fingerprint, entry.candidate_name,
            entry.action, entry.state, observed_revision, revision_strength,
            start, end, len(data), digest,
        ))
        observations.append(observation)
    return StructuralRangeExecution(plan, tuple(receipts), tuple(observations))


__all__ = [
    "StructuralAcquisitionError", "StructuralRangeRequest", "StructuralRangePlan",
    "StructuralRangeReceipt", "StructuralRangeExecution",
    "build_structural_range_plan", "execute_structural_range_plan",
]
