"""Conservative, non-destructive freshness checks for repository evidence."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .external import value_digest
from .run_evidence import RepositoryRunEvidence, RunEvidenceError

_SHA_RE = re.compile(r"[0-9a-f]{40}")


def _revision(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA_RE.fullmatch(value) is None:
        raise RunEvidenceError(f"{label} must be a lowercase 40-character Git SHA")
    return value


@dataclass(frozen=True)
class EvidenceFreshness:
    """Assessment against caller-selected target revisions; never mutates evidence."""

    receipt_fingerprint: str
    status: str
    stale_repositories: tuple[str, ...] = ()
    unknown_repositories: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.receipt_fingerprint, str) or len(self.receipt_fingerprint) != 64:
            raise RunEvidenceError("receipt_fingerprint must be a SHA-256 digest")
        if self.status not in {"current", "stale", "unknown"}:
            raise RunEvidenceError("status must be current, stale, or unknown")
        if len(set(self.stale_repositories)) != len(self.stale_repositories):
            raise RunEvidenceError("stale repositories must be unique")
        if len(set(self.unknown_repositories)) != len(self.unknown_repositories):
            raise RunEvidenceError("unknown repositories must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "virtual-layer.evidence-freshness.v1",
            "receipt_fingerprint": self.receipt_fingerprint,
            "status": self.status,
            "stale_repositories": list(self.stale_repositories),
            "unknown_repositories": list(self.unknown_repositories),
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.to_dict())


def assess_evidence_freshness(
    evidence: RepositoryRunEvidence,
    expected_revisions: Mapping[str, str],
) -> EvidenceFreshness:
    """Compare receipt revisions with explicitly selected target revisions.

    The caller chooses the relevant branch/ref for every repository and passes
    its exact commit SHA. Missing targets remain unknown; differing targets
    mark the receipt stale. Receipts are never deleted or rewritten.
    """
    if not isinstance(evidence, RepositoryRunEvidence):
        raise RunEvidenceError("evidence must be a RepositoryRunEvidence")
    if not isinstance(expected_revisions, Mapping):
        raise RunEvidenceError("expected_revisions must map owner/name to Git SHA")

    observed: dict[str, str] = {evidence.repository: evidence.commit_sha}
    for pin in evidence.dependencies:
        previous = observed.get(pin.repository)
        if previous is not None and previous != pin.commit_sha:
            raise RunEvidenceError(
                f"receipt contains conflicting revisions for {pin.repository}"
            )
        observed[pin.repository] = pin.commit_sha

    stale: list[str] = []
    unknown: list[str] = []
    for repository, recorded_sha in sorted(observed.items()):
        target = expected_revisions.get(repository)
        if target is None:
            unknown.append(repository)
            continue
        target_sha = _revision(target, f"expected revision for {repository}")
        if target_sha != recorded_sha:
            stale.append(repository)

    status = "stale" if stale else ("unknown" if unknown else "current")
    return EvidenceFreshness(
        receipt_fingerprint=evidence.fingerprint,
        status=status,
        stale_repositories=tuple(stale),
        unknown_repositories=tuple(unknown),
    )


__all__ = ["EvidenceFreshness", "assess_evidence_freshness"]
