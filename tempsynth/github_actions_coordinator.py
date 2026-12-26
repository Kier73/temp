"""Read-only GitHub Actions evidence collection across repositories.

The coordinator observes repository revisions and completed workflow runs,
normalizes only complete runs with job evidence, and preserves anomalies.
It never dispatches workflows or writes to source repositories.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .dependency_freshness import assess_evidence_freshness
from .external import value_digest
from .github_actions_evidence import evidence_from_github_actions
from .run_evidence import RunEvidenceError

JsonObject = Mapping[str, Any]
JsonGetter = Callable[[str, Mapping[str, str]], JsonObject]
API_ROOT = "https://api.github.com"


class CoordinatorError(RuntimeError):
    """The coordinator configuration or snapshot is invalid."""


def _http_get_json(url: str, headers: Mapping[str, str]) -> JsonObject:
    request = Request(url, headers=dict(headers), method="GET")
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise CoordinatorError(f"GitHub API returned HTTP {exc.code} for {url}") from exc
    except URLError as exc:
        raise CoordinatorError(f"GitHub API request failed for {url}: {exc.reason}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CoordinatorError(f"GitHub API returned invalid JSON for {url}") from exc
    if not isinstance(payload, Mapping):
        raise CoordinatorError(f"GitHub API returned a non-object response for {url}")
    return payload


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CoordinatorError(f"{label} must be non-empty text")
    return value


def _git_sha(value: Any, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 40
            or any(ch not in "0123456789abcdef" for ch in value)):
        raise CoordinatorError(f"{label} must be a lowercase 40-character Git SHA")
    return value


def _captured_at(value: str | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CoordinatorError("captured_at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CoordinatorError("captured_at must include a timezone offset")
    return value


def collect_repository_evidence(
    repositories: Sequence[str],
    *,
    token: str | None = None,
    api_root: str = API_ROOT,
    per_page: int = 10,
    captured_at: str | None = None,
    get_json: JsonGetter | None = None,
) -> dict[str, Any]:
    """Collect one latest completed Actions run per repository.

    Repository metadata selects each default branch. The exact branch commit
    is recorded independently from the run commit. Missing runs, zero-job
    runs, incomplete job pages, malformed payloads, and API errors become
    explicit per-repository anomalies; they are never converted into receipts.
    """
    if not isinstance(repositories, Sequence) or isinstance(repositories, (str, bytes)):
        raise CoordinatorError("repositories must be a sequence of owner/name strings")
    names = tuple(_nonempty(item, "repository") for item in repositories)
    if not names or len(set(names)) != len(names):
        raise CoordinatorError("repositories must be non-empty and unique")
    for name in names:
        if name.count("/") != 1 or name.startswith("/") or name.endswith("/"):
            raise CoordinatorError(f"repository must be owner/name: {name!r}")
    if isinstance(per_page, bool) or not isinstance(per_page, int) or not 1 <= per_page <= 100:
        raise CoordinatorError("per_page must be an integer from 1 through 100")

    root = api_root.rstrip("/")
    getter = get_json or _http_get_json
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "TEMP-read-only-evidence-coordinator",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    records: list[dict[str, Any]] = []
    expected_revisions: dict[str, str] = {}

    for repository in names:
        encoded_repo = "/".join(quote(part, safe="") for part in repository.split("/"))
        record: dict[str, Any] = {
            "repository": repository,
            "default_branch": None,
            "target_commit_sha": None,
            "run": None,
            "receipt": None,
            "freshness": None,
            "anomaly": None,
            "source_urls": {},
        }
        try:
            repo_url = f"{root}/repos/{encoded_repo}"
            repo_data = getter(repo_url, headers)
            branch = _nonempty(repo_data.get("default_branch"), "default branch")
            record["default_branch"] = branch

            branch_url = f"{root}/repos/{encoded_repo}/branches/{quote(branch, safe='')}"
            branch_data = getter(branch_url, headers)
            branch_commit = branch_data.get("commit")
            if not isinstance(branch_commit, Mapping):
                raise CoordinatorError("default branch response has no commit object")
            target_sha = _git_sha(branch_commit.get("sha"), "default branch commit SHA")
            record["target_commit_sha"] = target_sha
            expected_revisions[repository] = target_sha

            query = urlencode({"branch": branch, "per_page": per_page})
            runs_url = f"{root}/repos/{encoded_repo}/actions/runs?{query}"
            runs_data = getter(runs_url, headers)
            workflow_runs = runs_data.get("workflow_runs")
            if not isinstance(workflow_runs, list):
                raise CoordinatorError("workflow runs response has no workflow_runs list")
            completed = [
                item for item in workflow_runs
                if isinstance(item, Mapping) and item.get("status") == "completed"
            ]
            if not completed:
                record["anomaly"] = {
                    "kind": "no_completed_run_observed",
                    "detail": "No completed workflow run was present in the requested page.",
                    "observed_run_count": len(workflow_runs),
                }
                record["source_urls"] = {
                    "repository": repo_url, "branch": branch_url, "runs": runs_url,
                }
                records.append(record)
                continue

            run = completed[0]
            run_id = run.get("id")
            if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
                raise CoordinatorError("latest completed run has no valid run ID")
            jobs_url = f"{root}/repos/{encoded_repo}/actions/runs/{run_id}/jobs?per_page=100"
            jobs_data = getter(jobs_url, headers)
            jobs = jobs_data.get("jobs")
            total_jobs = jobs_data.get("total_count")
            if not isinstance(jobs, list):
                raise CoordinatorError("workflow jobs response has no jobs list")
            if (isinstance(total_jobs, bool) or not isinstance(total_jobs, int)
                    or total_jobs < 0):
                raise CoordinatorError("workflow jobs response has no valid total_count")
            if total_jobs != len(jobs):
                raise CoordinatorError(
                    f"incomplete workflow job page: observed {len(jobs)} of {total_jobs} jobs"
                )

            enriched_run = dict(run)
            enriched_run["repository_full_name"] = repository
            try:
                evidence = evidence_from_github_actions(enriched_run, jobs)
                freshness = assess_evidence_freshness(
                    evidence, {repository: target_sha},
                )
                record["receipt"] = evidence.to_dict()
                record["freshness"] = freshness.to_dict()
            except RunEvidenceError as exc:
                message = str(exc)
                kind = (
                    "zero_job_run" if "zero observed jobs" in message
                    else "invalid_run_evidence"
                )
                record["anomaly"] = {"kind": kind, "detail": message}

            record["run"] = {
                "run_id": run_id,
                "workflow_id": run.get("workflow_id"),
                "workflow_path": run.get("path"),
                "event": run.get("event"),
                "branch": run.get("head_branch"),
                "commit_sha": run.get("head_sha"),
                "status": run.get("status"),
                "conclusion": run.get("conclusion"),
                "attempt": run.get("run_attempt"),
                "started_at": run.get("run_started_at"),
                "terminal_updated_at": run.get("updated_at"),
                "observed_job_count": len(jobs),
                "reported_job_count": total_jobs,
            }
            record["source_urls"] = {
                "repository": repo_url,
                "branch": branch_url,
                "runs": runs_url,
                "jobs": jobs_url,
            }
        except CoordinatorError as exc:
            record["anomaly"] = {
                "kind": "collection_error",
                "detail": str(exc),
            }
        except Exception as exc:  # isolate one repository from the rest of the cycle
            record["anomaly"] = {
                "kind": "unexpected_collection_error",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        records.append(record)

    snapshot: dict[str, Any] = {
        "schema": "virtual-layer.repository-evidence-snapshot.v1",
        "captured_at": _captured_at(captured_at),
        "collection_mode": "read_only",
        "repository_count": len(records),
        "receipt_count": sum(item["receipt"] is not None for item in records),
        "anomaly_count": sum(item["anomaly"] is not None for item in records),
        "expected_revisions": dict(sorted(expected_revisions.items())),
        "repositories": records,
    }
    snapshot["fingerprint"] = value_digest(snapshot)
    return snapshot


def snapshot_json(snapshot: Mapping[str, Any]) -> str:
    """Serialize a snapshot deterministically for artifacts and review."""
    if not isinstance(snapshot, Mapping):
        raise CoordinatorError("snapshot must be a mapping")
    return json.dumps(snapshot, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


__all__ = ["CoordinatorError", "collect_repository_evidence", "snapshot_json"]
