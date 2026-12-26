"""Content-addressed evidence records for GitHub Actions runs.

A run receipt records what CI executed and which revisions it consumed. It is
not a proof that the repository's claims are true; independent validation and
admission remain separate operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .external import ExternalIOError, value_digest


class RunEvidenceError(ExternalIOError):
    """A cross-repository run evidence record violates its contract."""


_SHA = set("0123456789abcdef")
_CONCLUSIONS = frozenset({
    "success", "failure", "cancelled", "skipped", "timed_out",
    "action_required", "neutral",
})


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RunEvidenceError(f"{label} must be non-empty text")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RunEvidenceError(f"{label} must be a positive integer")
    return value


def _sha(value: Any, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 40
            or any(ch not in _SHA for ch in value)):
        raise RunEvidenceError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _digest(value: Any, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(ch not in _SHA for ch in value)):
        raise RunEvidenceError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _timestamp(value: Any, label: str) -> datetime:
    _text(value, label)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RunEvidenceError(f"{label} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RunEvidenceError(f"{label} must include a timezone offset")
    return parsed


@dataclass(frozen=True)
class DependencyPin:
    repository: str
    commit_sha: str
    role: str

    def __post_init__(self) -> None:
        _text(self.repository, "dependency repository")
        if "/" not in self.repository or self.repository.startswith("/") or self.repository.endswith("/"):
            raise RunEvidenceError("dependency repository must be owner/name")
        _sha(self.commit_sha, "dependency commit_sha")
        _text(self.role, "dependency role")

    def to_dict(self) -> dict[str, str]:
        return {
            "repository": self.repository,
            "commit_sha": self.commit_sha,
            "role": self.role,
        }


@dataclass(frozen=True)
class RunArtifact:
    name: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _text(self.name, "artifact name")
        _digest(self.sha256, "artifact sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise RunEvidenceError("artifact size_bytes must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "sha256": self.sha256, "size_bytes": self.size_bytes}


@dataclass(frozen=True)
class RunJob:
    job_id: int
    name: str
    conclusion: str
    runner: str

    def __post_init__(self) -> None:
        _positive_int(self.job_id, "job_id")
        _text(self.name, "job name")
        if self.conclusion not in _CONCLUSIONS:
            raise RunEvidenceError(f"unsupported job conclusion: {self.conclusion!r}")
        _text(self.runner, "runner")

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "conclusion": self.conclusion,
            "runner": self.runner,
        }


@dataclass(frozen=True)
class RepositoryRunEvidence:
    repository: str
    commit_sha: str
    workflow_path: str
    workflow_id: int
    run_id: int
    attempt: int
    event: str
    branch: str
    conclusion: str
    started_at: str
    completed_at: str
    jobs: tuple[RunJob, ...]
    dependencies: tuple[DependencyPin, ...] = ()
    artifacts: tuple[RunArtifact, ...] = ()

    def __post_init__(self) -> None:
        _text(self.repository, "repository")
        if "/" not in self.repository or self.repository.startswith("/") or self.repository.endswith("/"):
            raise RunEvidenceError("repository must be owner/name")
        _sha(self.commit_sha, "commit_sha")
        _text(self.workflow_path, "workflow_path")
        if not self.workflow_path.startswith(".github/workflows/"):
            raise RunEvidenceError("workflow_path must identify a file under .github/workflows/")
        _positive_int(self.workflow_id, "workflow_id")
        _positive_int(self.run_id, "run_id")
        _positive_int(self.attempt, "attempt")
        _text(self.event, "event")
        _text(self.branch, "branch")
        if self.conclusion not in _CONCLUSIONS:
            raise RunEvidenceError(f"unsupported workflow conclusion: {self.conclusion!r}")
        start = _timestamp(self.started_at, "started_at")
        finish = _timestamp(self.completed_at, "completed_at")
        if finish < start:
            raise RunEvidenceError("completed_at cannot precede started_at")
        for label, values, expected in (
            ("jobs", self.jobs, RunJob),
            ("dependencies", self.dependencies, DependencyPin),
            ("artifacts", self.artifacts, RunArtifact),
        ):
            if not isinstance(values, (tuple, list)) or any(not isinstance(item, expected) for item in values):
                raise RunEvidenceError(f"{label} must contain {expected.__name__} values")
            object.__setattr__(self, label, tuple(values))
        if not self.jobs:
            raise RunEvidenceError("completed workflow evidence must contain at least one job")
        if len({job.job_id for job in self.jobs}) != len(self.jobs):
            raise RunEvidenceError("job IDs must be unique")
        if len({pin.repository for pin in self.dependencies}) != len(self.dependencies):
            raise RunEvidenceError("dependency repositories must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "virtual-layer.repository-run-evidence.v1",
            "repository": self.repository,
            "commit_sha": self.commit_sha,
            "workflow_path": self.workflow_path,
            "workflow_id": self.workflow_id,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "event": self.event,
            "branch": self.branch,
            "conclusion": self.conclusion,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "jobs": [job.to_dict() for job in self.jobs],
            "dependencies": [pin.to_dict() for pin in self.dependencies],
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical record body; no self-referential field."""
        return value_digest(self.to_dict())


__all__ = [
    "DependencyPin", "RepositoryRunEvidence", "RunArtifact",
    "RunEvidenceError", "RunJob",
]
