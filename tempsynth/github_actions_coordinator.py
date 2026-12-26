"""Read-only GitHub Actions evidence collection across repositories.

Selects the latest completed run per workflow within a bounded run page,
normalizes only complete runs with job evidence, and preserves anomalies.
The coordinator never dispatches workflows or writes to source repositories.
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


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CoordinatorError(f"{label} must be a positive integer")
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


def _run_summary(run: Mapping[str, Any], job_count: int | None = None) -> dict[str, Any]:
    summary = {
        "run_id": run.get("id"),
        "workflow_id": run.get("workflow_id"),
        "workflow_name": run.get("name"),
        "workflow_path": run.get("path"),
        "event": run.get("event"),
        "branch": run.get("head_branch"),
        "commit_sha": run.get("head_sha"),
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "attempt": run.get("run_attempt"),
        "created_at": run.get("created_at"),
        "started_at": run.get("run_started_at"),
        "terminal_updated_at": run.get("updated_at"),
    }
    if job_count is not None:
        summary["observed_job_count"] = job_count
    return summary


def collect_repository_evidence(
    repositories: Sequence[str],
    *,
    token: str | None = None,
    api_root: str = API_ROOT,
    per_page: int = 100,
    captured_at: str | None = None,
    get_json: JsonGetter | None = None,
) -> dict[str, Any]:
    """Collect the latest completed Actions run for each observed workflow.

    Repository metadata selects each default branch. Its exact commit is
    recorded independently from each workflow run's commit. GitHub returns
    workflow runs newest-first; the first completed run for each workflow ID
    in the bounded page is selected. Missing runs, zero-job runs, incomplete
    job pages, malformed payloads, and API errors remain explicit evidence.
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
            "run_page": None,
            "workflows": [],
            "collection_anomalies": [],
            "coverage_warnings": [],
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
            total_runs = runs_data.get("total_count")
            if not isinstance(workflow_runs, list):
                raise CoordinatorError("workflow runs response has no workflow_runs list")
            if (isinstance(total_runs, bool) or not isinstance(total_runs, int)
                    or total_runs < len(workflow_runs)):
                raise CoordinatorError("workflow runs response has an invalid total_count")

            record["run_page"] = {
                "reported_total_count": total_runs,
                "observed_count": len(workflow_runs),
                "per_page": per_page,
                "truncated": total_runs > len(workflow_runs),
            }
            if total_runs > len(workflow_runs):
                record["coverage_warnings"].append({
                    "kind": "workflow_run_page_truncated",
                    "detail": (
                        f"Observed {len(workflow_runs)} of {total_runs} workflow runs; "
                        "older workflows may not be represented."
                    ),
                })

            # GitHub's workflow-runs endpoint is newest-first. Keep the first
            # completed run per workflow; do not let a successful sibling
            # workflow conceal a failure or orchestration anomaly elsewhere.
            latest_by_workflow: dict[int, Mapping[str, Any]] = {}
            for item in workflow_runs:
                if not isinstance(item, Mapping) or item.get("status") != "completed":
                    continue
                workflow_id = item.get("workflow_id")
                if (isinstance(workflow_id, bool) or not isinstance(workflow_id, int)
                        or workflow_id <= 0):
                    record["collection_anomalies"].append({
                        "kind": "run_missing_workflow_id",
                        "run_id": item.get("id"),
                        "detail": "Completed run has no valid workflow_id; it cannot be grouped safely.",
                    })
                    continue
                latest_by_workflow.setdefault(workflow_id, item)

            if not latest_by_workflow and not record["collection_anomalies"]:
                record["collection_anomalies"].append({
                    "kind": "no_completed_runs_observed",
                    "detail": "No completed workflow run was present in the requested page.",
                    "observed_run_count": len(workflow_runs),
                })

            for workflow_id, run in sorted(latest_by_workflow.items()):
                run_record: dict[str, Any] = {
                    "workflow_id": workflow_id,
                    "workflow_name": run.get("name"),
                    "workflow_path": run.get("path"),
                    "run": _run_summary(run),
                    "receipt": None,
                    "freshness": None,
                    "anomaly": None,
                    "source_urls": {},
                }
                run_id = run.get("id")
                if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
                    run_record["anomaly"] = {
                        "kind": "invalid_run_id",
                        "detail": "Selected completed run has no valid run ID.",
                    }
                    record["workflows"].append(run_record)
                    continue

                jobs_url = f"{root}/repos/{encoded_repo}/actions/runs/{run_id}/jobs?per_page=100"
                run_record["source_urls"] = {"jobs": jobs_url}
                try:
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
                        run_record["receipt"] = evidence.to_dict()
                        run_record["freshness"] = freshness.to_dict()
                    except RunEvidenceError as exc:
                        message = str(exc)
                        kind = (
                            "zero_job_run" if "zero observed jobs" in message
                            else "invalid_run_evidence"
                        )
                        run_record["anomaly"] = {"kind": kind, "detail": message}
                    run_record["run"] = _run_summary(run, len(jobs))
                except CoordinatorError as exc:
                    run_record["anomaly"] = {
                        "kind": "run_collection_error",
                        "detail": str(exc),
                    }
                except Exception as exc:
                    run_record["anomaly"] = {
                        "kind": "unexpected_run_collection_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                record["workflows"].append(run_record)

            record["source_urls"] = {
                "repository": repo_url,
                "branch": branch_url,
                "runs": runs_url,
            }
        except CoordinatorError as exc:
            record["collection_anomalies"].append({
                "kind": "collection_error",
                "detail": str(exc),
            })
        except Exception as exc:  # isolate one repository from the rest of the cycle
            record["collection_anomalies"].append({
                "kind": "unexpected_collection_error",
                "detail": f"{type(exc).__name__}: {exc}",
            })
        records.append(record)

    workflows = [
        workflow
        for repository_record in records
        for workflow in repository_record["workflows"]
    ]
    freshness_states = [
        workflow["freshness"]["status"]
        for workflow in workflows if workflow["freshness"] is not None
    ]
    snapshot: dict[str, Any] = {
        "schema": "virtual-layer.repository-evidence-snapshot.v2",
        "captured_at": _captured_at(captured_at),
        "collection_mode": "read_only",
        "repository_count": len(records),
        "workflow_count": len(workflows),
        "receipt_count": sum(workflow["receipt"] is not None for workflow in workflows),
        "anomaly_count": (
            sum(len(item["collection_anomalies"]) for item in records)
            + sum(workflow["anomaly"] is not None for workflow in workflows)
        ),
        "coverage_warning_count": sum(len(item["coverage_warnings"]) for item in records),
        "current_receipt_count": freshness_states.count("current"),
        "stale_receipt_count": freshness_states.count("stale"),
        "unknown_receipt_count": freshness_states.count("unknown"),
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
