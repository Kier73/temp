"""Adapters from GitHub Actions API payloads to validated run evidence.

The caller must obtain run and job payloads from GitHub. This module performs
no network access and never treats missing job data as a successful receipt.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .run_evidence import (
    DependencyPin, RepositoryRunEvidence, RunEvidenceError, RunJob,
)


def _required(mapping: Mapping[str, Any], key: str, label: str | None = None) -> Any:
    value = mapping.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise RunEvidenceError(f"{label or key} is missing from GitHub payload")
    return value


def _runner(job: Mapping[str, Any]) -> str:
    name = job.get("runner_name")
    if isinstance(name, str) and name.strip():
        return name
    labels = job.get("labels")
    if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes)):
        clean = [item for item in labels if isinstance(item, str) and item.strip()]
        if clean:
            return " / ".join(clean)
    raise RunEvidenceError("job runner identity is missing from GitHub payload")


def evidence_from_github_actions(
    run: Mapping[str, Any],
    jobs: Sequence[Mapping[str, Any]],
    *,
    dependencies: Sequence[DependencyPin] = (),
) -> RepositoryRunEvidence:
    """Convert one completed GitHub Actions run and its job page into a receipt.

    The API's run and job objects are retained by the caller as source material;
    this adapter validates their identity fields and maps only observed values.
    It rejects incomplete runs, empty job inventories, null conclusions,
    duplicate jobs, and jobs associated with another run.
    """
    if not isinstance(run, Mapping):
        raise RunEvidenceError("run must be a GitHub Actions run mapping")
    if not isinstance(jobs, Sequence) or isinstance(jobs, (str, bytes)):
        raise RunEvidenceError("jobs must be a sequence of GitHub job mappings")
    if _required(run, "status") != "completed":
        raise RunEvidenceError("only completed GitHub Actions runs can be adapted")
    if not jobs:
        raise RunEvidenceError(
            "GitHub run has zero observed jobs; preserve as orchestration anomaly"
        )

    run_id = _required(run, "id")
    parsed_jobs: list[RunJob] = []
    for raw in jobs:
        if not isinstance(raw, Mapping):
            raise RunEvidenceError("each job must be a GitHub job mapping")
        job_run_id = _required(raw, "run_id", "job workflow run ID")
        if job_run_id != run_id:
            raise RunEvidenceError("job belongs to a different workflow run")
        if _required(raw, "status", "job status") != "completed":
            raise RunEvidenceError("all observed jobs must be completed")
        parsed_jobs.append(RunJob(
            job_id=_required(raw, "id", "job id"),
            name=_required(raw, "name", "job name"),
            conclusion=_required(raw, "conclusion", "job conclusion"),
            runner=_runner(raw),
        ))

    workflow_path = _required(run, "path", "workflow path")
    return RepositoryRunEvidence(
        repository=_required(run, "repository_full_name", "repository full name"),
        commit_sha=_required(run, "head_sha", "head commit SHA"),
        workflow_path=workflow_path,
        workflow_id=_required(run, "workflow_id"),
        run_id=run_id,
        attempt=_required(run, "run_attempt"),
        event=_required(run, "event"),
        branch=_required(run, "head_branch", "head branch"),
        conclusion=_required(run, "conclusion", "workflow conclusion"),
        started_at=_required(run, "run_started_at", "run start timestamp"),
        # The REST run payload exposes updated_at as its terminal update time.
        # Do not interpret it as a per-step or exact process completion instant.
        completed_at=_required(run, "updated_at", "run terminal update timestamp"),
        jobs=tuple(parsed_jobs),
        dependencies=tuple(dependencies),
    )


__all__ = ["evidence_from_github_actions"]
