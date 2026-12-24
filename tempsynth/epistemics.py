"""Auditable epistemic records for source-grounded interpretation.

These records distinguish what was observed, inferred, predicted, and
independently challenged. A digest binds a record; it does not prove that the
record is true or that a named verifier is genuinely independent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from .external import ExternalIOError, canonical_bytes, value_digest


class EpistemicError(ExternalIOError):
    """An evidence link, claim, or adjudication violates its contract."""


_HEX = re.compile(r"[0-9a-f]{64}\\Z")
_STATUSES = frozenset({
    "proposed", "observed", "inferred", "predicted",
    "verified", "refuted", "unknown",
})
_OUTCOMES = frozenset({"supports", "refutes", "inconclusive"})


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EpistemicError(f"{label} must be non-empty text")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or _HEX.fullmatch(value) is None:
        raise EpistemicError(f"{label} must be lowercase SHA-256 hex")
    return value


@dataclass(frozen=True)
class EvidenceLink:
    """A precise path from a claim to a transformed observation and its source."""

    source_fingerprint: str
    interpretation_fingerprint: str
    observation_digest: str
    locator: str
    relation: str = "supports"

    def __post_init__(self) -> None:
        _digest(self.source_fingerprint, "source_fingerprint")
        _digest(self.interpretation_fingerprint, "interpretation_fingerprint")
        _digest(self.observation_digest, "observation_digest")
        _text(self.locator, "locator")
        if self.relation not in ("supports", "contradicts", "context"):
            raise EpistemicError("relation must be supports, contradicts, or context")

    def to_dict(self) -> dict[str, str]:
        return {
            "source_fingerprint": self.source_fingerprint,
            "interpretation_fingerprint": self.interpretation_fingerprint,
            "observation_digest": self.observation_digest,
            "locator": self.locator,
            "relation": self.relation,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.to_dict())


@dataclass(frozen=True)
class VerificationReceipt:
    """A verifier's challenge-bound adjudication record, not a self-proving certificate."""

    claim_identity: str
    verifier_id: str
    verifier_version: str
    challenge_set_digest: str
    outcome: str
    checked_evidence: tuple[str, ...]
    independence_basis: str

    def __post_init__(self) -> None:
        _digest(self.claim_identity, "claim_identity")
        _text(self.verifier_id, "verifier_id")
        _text(self.verifier_version, "verifier_version")
        _digest(self.challenge_set_digest, "challenge_set_digest")
        if self.outcome not in _OUTCOMES:
            raise EpistemicError("outcome must be supports, refutes, or inconclusive")
        if not isinstance(self.checked_evidence, (tuple, list)) or not self.checked_evidence:
            raise EpistemicError("verification must identify checked evidence")
        for item in self.checked_evidence:
            _digest(item, "checked evidence fingerprint")
        if len(set(self.checked_evidence)) != len(self.checked_evidence):
            raise EpistemicError("checked evidence fingerprints must be unique")
        object.__setattr__(self, "checked_evidence", tuple(self.checked_evidence))
        _text(self.independence_basis, "independence_basis")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.verification-receipt.v1",
            "claim_identity": self.claim_identity,
            "verifier_id": self.verifier_id,
            "verifier_version": self.verifier_version,
            "challenge_set_digest": self.challenge_set_digest,
            "outcome": self.outcome,
            "checked_evidence": list(self.checked_evidence),
            "independence_basis": self.independence_basis,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.to_dict())


@dataclass(frozen=True)
class StructuralClaim:
    """A proposition with explicit epistemic status and source-linked evidence."""

    proposition: Mapping[str, Any]
    status: str
    evidence: tuple[EvidenceLink, ...] = ()
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    verification: VerificationReceipt | None = None

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise EpistemicError(f"status must be one of {sorted(_STATUSES)}")
        if not isinstance(self.proposition, Mapping):
            raise EpistemicError("proposition must be a structured mapping")
        try:
            canonical_bytes(dict(self.proposition))
        except ExternalIOError as exc:
            raise EpistemicError(f"proposition is not canonical data: {exc}") from exc
        if not isinstance(self.evidence, (tuple, list)) or any(
            not isinstance(item, EvidenceLink) for item in self.evidence
        ):
            raise EpistemicError("evidence must contain EvidenceLink values")
        object.__setattr__(self, "evidence", tuple(self.evidence))
        for label in ("assumptions", "limitations"):
            values = getattr(self, label)
            if not isinstance(values, (tuple, list)) or any(
                not isinstance(item, str) or not item.strip() for item in values
            ):
                raise EpistemicError(f"{label} must contain non-empty text values")
            object.__setattr__(self, label, tuple(values))
        if self.status != "proposed" and not self.evidence:
            raise EpistemicError("non-proposed claims require source-linked evidence")
        if self.status in ("verified", "refuted"):
            if not isinstance(self.verification, VerificationReceipt):
                raise EpistemicError("verified/refuted claims require a verification receipt")
        elif self.verification is not None:
            raise EpistemicError("only adjudicated claims may carry a verification receipt")

    def identity_body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.structural-claim-identity.v1",
            "proposition": dict(self.proposition),
            "evidence": [item.to_dict() for item in self.evidence],
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }

    @property
    def identity_fingerprint(self) -> str:
        return value_digest(self.identity_body())

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.identity_body(),
            "status": self.status,
            "verification": self.verification.to_dict() if self.verification else None,
            "verification_fingerprint": (
                self.verification.fingerprint if self.verification else None
            ),
            "claim_fingerprint": self.fingerprint,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest({
            "identity": self.identity_fingerprint,
            "status": self.status,
            "verification": self.verification.fingerprint if self.verification else None,
        })


def adjudicate_claim(
    claim: StructuralClaim, receipt: VerificationReceipt,
) -> StructuralClaim:
    """Apply an externally produced adjudication after checking exact lineage."""
    if not isinstance(claim, StructuralClaim) or not isinstance(receipt, VerificationReceipt):
        raise EpistemicError("claim and VerificationReceipt are required")
    if claim.status in ("verified", "refuted"):
        raise EpistemicError("adjudicated claims are immutable; create a new claim revision")
    if receipt.claim_identity != claim.identity_fingerprint:
        raise EpistemicError("verification receipt refers to a different claim")
    known = {item.fingerprint for item in claim.evidence}
    if not set(receipt.checked_evidence).issubset(known):
        raise EpistemicError("verifier refers to evidence outside the claim")
    if receipt.outcome == "supports":
        status = "verified"
    elif receipt.outcome == "refutes":
        status = "refuted"
    else:
        status = "unknown"
    if status == "unknown":
        # An inconclusive challenge is not a successful verification.
        return replace(claim, status="unknown")
    return replace(claim, status=status, verification=receipt)


__all__ = [
    "EpistemicError", "EvidenceLink", "StructuralClaim",
    "VerificationReceipt", "adjudicate_claim",
]
