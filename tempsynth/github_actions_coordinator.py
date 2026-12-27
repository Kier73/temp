"""Read-only GitHub Actions evidence collection across repositories.

Enumerates workflow definitions first, then queries each workflow's latest
completed run independently. This avoids losing older or infrequently-run
workflows behind a repository-wide run-page limit. The coordinator never
dispatches workflows or writes to source repositories.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .change_scope import ChangeScopeAssessment, assess_change_scope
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


def _workflow_inventory(
    getter: JsonGetter,
    root: str,
    encoded_repo: str,
    per_page: int,
    headers: Mapping[str, str],
) -> tuple[list[Mapping[str, Any]], int, list[dict[str, Any]]]:
    """Fetch every workflow definition, following pagination conservatively."""
    workflows: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()
    warnings: list[dict[str, Any]] = []
    page = 1
    reported_total: int | None = None

    while reported_total is None or len(workflows) < reported_total:
        query = urlencode({"per_page": per_page, "page": page})
        url = f"{root}/repos/{encoded_repo}/actions/workflows?{query}"
        payload = getter(url, headers)
        page_items = payload.get("workflows")
        total = payload.get("total_count")
        if not isinstance(page_items, list):
            raise CoordinatorError("workflow inventory response has no workflows list")
        if (isinstance(total, bool) or not isinstance(total, int)
                or total < 0 or total < len(page_items)):
            raise CoordinatorError("workflow inventory response has an invalid total_count")
        if reported_total is None:
            reported_total = total
        elif total != reported_total:
            warnings.append({
                "kind": "workflow_inventory_changed_during_collection",
                "detail": (
                    f"Workflow inventory total changed from {reported_total} "
                    f"to {total} while paging."
                ),
            })
            reported_total = max(reported_total, total)

        for item in page_items:
            if not isinstance(item, Mapping):
                warnings.append({
                    "kind": "invalid_workflow_inventory_entry",
                    "detail": "A workflow inventory entry was not an object.",
                })
                continue
            workflow_id = item.get("id")
            if (isinstance(workflow_id, bool) or not isinstance(workflow_id, int)
                    or workflow_id <= 0):
                warnings.append({
                    "kind": "workflow_missing_id",
                    "path": item.get("path"),
                    "detail": "Workflow inventory entry has no valid numeric ID.",
                })
                continue
            if workflow_id in seen_ids:
                warnings.append({
                    "kind": "duplicate_workflow_id",
                    "workflow_id": workflow_id,
                    "detail": "Workflow inventory returned a duplicate ID.",
                })
                continue
            seen_ids.add(workflow_id)
            workflows.append(item)

        if not page_items or len(page_items) < per_page:
            if len(workflows) < reported_total:
                warnings.append({
                    "kind": "workflow_inventory_incomplete",
                    "detail": (
                        f"Collected {len(workflows)} of {reported_total} "
                        "reported workflow definitions."
                    ),
                })
            break
        page += 1

    return workflows, reported_total or 0, warnings


def _compare_change_scope(
    getter: JsonGetter,
    root: str,
    encoded_repo: str,
    source_sha: str,
    target_sha: str,
    headers: Mapping[str, str],
) -> ChangeScopeAssessment:
    """Compare one receipt revision with current HEAD and classify changed paths."""
    if source_sha == target_sha:
        return assess_change_scope(())
    url = (
        f"{root}/repos/{encoded_repo}/compare/"
        f"{source_sha}...{target_sha}"
    )
    payload = getter(url, headers)
    status = payload.get("status")
    merge_base = payload.get("merge_base_commit")
    merge_base_sha = merge_base.get("sha") if isinstance(merge_base, Mapping) else None
    files = payload.get("files")

    if status == "identical" and isinstance(files, list) and not files:
        return assess_change_scope(())
    if status != "ahead" or merge_base_sha != source_sha:
        return assess_change_scope(
            (), complete=False,
            reason="Receipt commit is not the verified ancestor of the current default branch.",
        )
    if not isinstance(files, list):
        return assess_change_scope(
            (), complete=False,
            reason="GitHub compare response omitted the changed-file inventory.",
        )

    paths: list[str] = []
    malformed = False
    for item in files:
        if not isinstance(item, Mapping) or not isinstance(item.get("filename"), str):
            malformed = True
            continue
        paths.append(item["filename"])
    complete = len(files) < 300 and not malformed
    reason = None
    if not complete:
        reason = (
            "GitHub compare changed-file inventory may be truncated or malformed; "
            "known invalidating paths remain decisive."
        )
    return assess_change_scope(paths, complete=complete, reason=reason)


def collect_repository_evidence(
    repositories: Sequence[str],
    *,
    token: str | None = None,
    api_root: str = API_ROOT,
    per_page: int = 100,
    captured_at: str | None = None,
    get_json: JsonGetter | None = None,
) -> dict[str, Any]:
    """Collect the latest completed Actions run for every listed workflow.

    Repository metadata selects each default branch. Its exact commit is
    recorded independently from each workflow run's commit. Workflow
    definitions are enumerated through the workflows API, then each workflow
    is queried with branch=default and status=completed, per_page=1. Missing
    runs, zero-job runs, incomplete job pages, malformed payloads, and API
    errors remain explicit evidence.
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
    compare_cache: dict[tuple[str, str, str], ChangeScopeAssessment] = {}
    freshness_pending: list[tuple[dict[str, Any], Any, ChangeScopeAssessment]] = []

    for repository in names:
        encoded_repo = "/".join(quote(part, safe="") for part in repository.split("/"))
        record: dict[str, Any] = {
            "repository": repository,
            "default_branch": None,
            "target_commit_sha": None,
            "workflow_inventory": None,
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

            workflows_url = f"{root}/repos/{encoded_repo}/actions/workflows"
            inventory, inventory_total, inventory_warnings = _workflow_inventory(
                getter, root, encoded_repo, per_page, headers,
            )
            record["workflow_inventory"] = {
                "reported_total_count": inventory_total,
                "observed_count": len(inventory),
                "per_page": per_page,
                "complete": len(inventory) >= inventory_total
                    and not any(w["kind"] == "workflow_inventory_incomplete"
                                for w in inventory_warnings),
            }
            record["coverage_warnings"].extend(inventory_warnings)

            for workflow in sorted(inventory, key=lambda item: item["id"]):
                workflow_id = workflow["id"]
                workflow_path = workflow.get("path")
                workflow_name = workflow.get("name")
                run_record: dict[str, Any] = {
                    "workflow_id": workflow_id,
                    "workflow_name": workflow_name,
                    "workflow_path": workflow_path,
                    "workflow_state": workflow.get("state"),
                    "run": None,
                    "receipt": None,
                    "freshness": None,
                    "change_scope": None,
                    "anomaly": None,
                    "source_urls": {},
                }
                query = urlencode({
                    "branch": branch,
                    "status": "completed",
                    "per_page": 1,
                })
                runs_url = (
                    f"{root}/repos/{encoded_repo}/actions/workflows/"
                    f"{workflow_id}/runs?{query}"
                )
                run_record["source_urls"]["runs"] = runs_url
                try:
                    runs_data = getter(runs_url, headers)
                    runs = runs_data.get("workflow_runs")
                    total_runs = runs_data.get("total_count")
                    if not isinstance(runs, list):
                        raise CoordinatorError(
                            "workflow-specific runs response has no workflow_runs list"
                        )
                    if (isinstance(total_runs, bool) or not isinstance(total_runs, int)
                            or total_runs < len(runs) or total_runs < 0):
                        raise CoordinatorError(
                            "workflow-specific runs response has an invalid total_count"
                        )
                    if not runs:
                        run_record["anomaly"] = {
                            "kind": "no_completed_runs_observed",
                            "detail": (
                                "Workflow is present in the repository inventory but "
                                "has no completed run on the selected default branch."
                            ),
                            "reported_completed_run_count": total_runs,
                        }
                        record["workflows"].append(run_record)
                        continue

                    run = runs[0]
                    if not isinstance(run, Mapping):
                        raise CoordinatorError("workflow run entry is not an object")
                    if run.get("workflow_id") != workflow_id:
                        raise CoordinatorError(
                            "workflow-specific run response contains a different workflow ID"
                        )
                    run_record["run"] = _run_summary(run)
                    run_id = run.get("id")
                    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
                        run_record["anomaly"] = {
                            "kind": "invalid_run_id",
                            "detail": "Selected completed run has no valid run ID.",
                        }
                        record["workflows"].append(run_record)
                        continue

                    jobs_url = f"{root}/repos/{encoded_repo}/actions/runs/{run_id}/jobs?per_page=100"
                    run_record["source_urls"]["jobs"] = jobs_url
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
                        run_sha = evidence.commit_sha
                        cache_key = (repository, run_sha, target_sha)
                        compare_url = (
                            f"{root}/repos/{encoded_repo}/compare/"
                            f"{run_sha}...{target_sha}"
                        )
                        if cache_key not in compare_cache:
                            try:
                                compare_cache[cache_key] = _compare_change_scope(
                                    getter, root, encoded_repo, run_sha, target_sha, headers,
                                )
                            except Exception as compare_error:
                                compare_cache[cache_key] = assess_change_scope(
                                    (), complete=False,
                                    reason=(
                                        "GitHub compare request failed: "
                                        f"{type(compare_error).__name__}: {compare_error}"
                                    ),
                                )
                        change_scope = compare_cache[cache_key]
                        run_record["receipt"] = evidence.to_dict()
                        run_record["change_scope"] = change_scope.to_dict()
                        run_record["source_urls"]["compare"] = (
                            compare_url if run_sha != target_sha else None
                        )
                        if change_scope.status == "unknown" or not change_scope.complete:
                            record["coverage_warnings"].append({
                                "kind": (
                                    "change_scope_unknown"
                                    if change_scope.status == "unknown"
                                    else "change_scope_incomplete"
                                ),
                                "workflow_id": workflow_id,
                                "run_id": run_id,
                                "detail": change_scope.reason,
                            })
                        freshness_pending.append((run_record, evidence, change_scope))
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
                "workflows": workflows_url,
            }
        except CoordinatorError as exc:
            record["collection_anomalies"].append({
                "kind": "collection_error",
                "detail": str(exc),
            })
        except Exception as exc:
            record["collection_anomalies"].append({
                "kind": "unexpected_collection_error",
                "detail": f"{type(exc).__name__}: {exc}",
            })
        records.append(record)

    # Resolve dependency pins only after every repository target revision is known.
    # The receipt's own source revision is assessed separately through its changed paths.
    for run_record, evidence, change_scope in freshness_pending:
        dependency_targets = dict(expected_revisions)
        dependency_targets[evidence.repository] = evidence.commit_sha
        dependency_freshness = assess_evidence_freshness(evidence, dependency_targets)
        if dependency_freshness.status == "stale" or change_scope.status == "stale":
            combined_status = "stale"
        elif dependency_freshness.status == "unknown" or change_scope.status == "unknown":
            combined_status = "unknown"
        else:
            combined_status = "current"
        freshness_payload: dict[str, Any] = {
            "schema": "virtual-layer.workflow-freshness.v1",
            "status": combined_status,
            "source_commit_sha": evidence.commit_sha,
            "target_commit_sha": expected_revisions.get(evidence.repository),
            "dependency_assessment": dependency_freshness.to_dict(),
            "change_scope": change_scope.to_dict(),
        }
        freshness_payload["fingerprint"] = value_digest(freshness_payload)
        run_record["freshness"] = freshness_payload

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
        "schema": "virtual-layer.repository-evidence-snapshot.v4",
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
        "change_scope_status_counts": {
            status: sum(
                workflow["change_scope"]["status"] == status
                for workflow in workflows if workflow["change_scope"] is not None
            )
            for status in ("current", "stale", "unknown")
        },
        "change_scope_incomplete_count": sum(
            not workflow["change_scope"]["complete"]
            for workflow in workflows if workflow["change_scope"] is not None
        ),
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
