import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse

from tempsynth.github_actions_coordinator import (
    CoordinatorError, collect_repository_evidence, snapshot_json,
)

REPO = "Kier73/example"
SHA = "a" * 40


def run_payload(**overrides):
    result = {
        "id": 77,
        "workflow_id": 9,
        "name": "CI",
        "path": ".github/workflows/ci.yml",
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "event": "push",
        "head_branch": "main",
        "head_sha": SHA,
        "created_at": "2026-12-26T10:00:00Z",
        "run_started_at": "2026-12-26T10:00:00Z",
        "updated_at": "2026-12-26T10:01:00Z",
    }
    result.update(overrides)
    return result


def job_payload(run_id=77, **overrides):
    result = {
        "id": run_id + 100,
        "run_id": run_id,
        "name": "tests",
        "status": "completed",
        "conclusion": "success",
        "runner_name": "GitHub Actions 1000000000",
        "labels": ["ubuntu-latest"],
    }
    result.update(overrides)
    return result


def workflow_payload(workflow_id=9, **overrides):
    result = {
        "id": workflow_id,
        "name": "CI" if workflow_id == 9 else f"Workflow {workflow_id}",
        "path": ".github/workflows/ci.yml" if workflow_id == 9
            else f".github/workflows/workflow-{workflow_id}.yml",
        "state": "active",
    }
    result.update(overrides)
    return result


class FakeGitHub:
    def __init__(
        self, *, runs=None, jobs=None, jobs_by_run=None, branch_sha=SHA,
        workflow_inventory=None, workflow_total_count=None,
        workflow_runs_by_id=None, job_total_count=None, compare_payloads=None,
    ):
        self.runs = [run_payload()] if runs is None else runs
        self.jobs = jobs
        self.jobs_by_run = jobs_by_run or {}
        self.branch_sha = branch_sha
        self.workflow_inventory = workflow_inventory
        self.workflow_total_count = workflow_total_count
        self.workflow_runs_by_id = workflow_runs_by_id or {}
        self.job_total_count = job_total_count or {}
        self.compare_payloads = compare_payloads or {}
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append(url)
        parsed = urlparse(url)
        path = parsed.path
        query = parse_qs(parsed.query)
        if path.startswith("/repos/Kier73/") and path.count("/") == 3:
            return {"default_branch": "main"}
        if path.endswith("/branches/main"):
            return {"commit": {"sha": self.branch_sha}}
        if "/compare/" in path:
            base_head = path.split("/compare/", 1)[1]
            base_sha, head_sha = base_head.split("...", 1)
            return self.compare_payloads.get(
                (base_sha, head_sha),
                {
                    "status": "ahead",
                    "merge_base_commit": {"sha": base_sha},
                    "files": [],
                },
            )
        if path.endswith("/actions/workflows"):
            inventory = self.workflow_inventory
            if inventory is None:
                by_id = {}
                for run in self.runs:
                    wid = run.get("workflow_id")
                    by_id.setdefault(wid, workflow_payload(wid, name=run.get("name"),
                                                            path=run.get("path")))
                inventory = list(by_id.values())
            total = len(inventory) if self.workflow_total_count is None else self.workflow_total_count
            per_page = int(query.get("per_page", ["100"])[0])
            page = int(query.get("page", ["1"])[0])
            start = (page - 1) * per_page
            return {"total_count": total, "workflows": inventory[start:start + per_page]}
        if "/actions/workflows/" in path and path.endswith("/runs"):
            workflow_id = int(path.split("/actions/workflows/")[1].split("/")[0])
            runs = self.workflow_runs_by_id.get(
                workflow_id, [run for run in self.runs if run.get("workflow_id") == workflow_id]
            )
            runs = [run for run in runs if run.get("status") == "completed"
                    and run.get("head_branch") == query.get("branch", ["main"])[0]]
            return {"total_count": len(runs), "workflow_runs": runs[:1]}
        if "/actions/runs/" in path and path.endswith("/jobs"):
            run_id = int(path.split("/actions/runs/")[1].split("/")[0])
            jobs = self.jobs_by_run.get(
                run_id,
                self.jobs if self.jobs is not None else [job_payload(run_id=run_id)],
            )
            total = self.job_total_count.get(run_id, len(jobs))
            return {"total_count": total, "jobs": jobs}
        raise AssertionError(f"unexpected URL: {url}")


class ReadOnlyCoordinatorTests(unittest.TestCase):
    def collect(self, getter, repositories=None, per_page=100):
        return collect_repository_evidence(
            repositories or [REPO],
            get_json=getter,
            per_page=per_page,
            captured_at="2026-12-26T10:02:00Z",
        )

    def test_collects_receipt_and_current_freshness(self):
        getter = FakeGitHub()
        snapshot = self.collect(getter)
        record = snapshot["repositories"][0]
        workflow = record["workflows"][0]
        self.assertEqual(snapshot["schema"], "virtual-layer.repository-evidence-snapshot.v4")
        self.assertEqual(snapshot["receipt_count"], 1)
        self.assertEqual(snapshot["current_receipt_count"], 1)
        self.assertEqual(snapshot["anomaly_count"], 0)
        self.assertEqual(workflow["receipt"]["run_id"], 77)
        self.assertEqual(workflow["freshness"]["status"], "current")
        self.assertEqual(record["target_commit_sha"], SHA)
        self.assertEqual(len(getter.calls), 5)
        self.assertNotIn("Authorization", str(snapshot))

    def test_selects_latest_completed_run_per_workflow(self):
        older = run_payload(id=77, workflow_id=9, created_at="2026-12-26T10:01:00Z")
        latest = run_payload(id=78, workflow_id=9, created_at="2026-12-26T10:02:00Z")
        second = run_payload(id=90, workflow_id=10, name="Integration",
                             path=".github/workflows/integration.yml")
        getter = FakeGitHub(runs=[latest, older, second])
        snapshot = self.collect(getter)
        workflows = snapshot["repositories"][0]["workflows"]
        self.assertEqual(snapshot["workflow_count"], 2)
        self.assertEqual(snapshot["receipt_count"], 2)
        self.assertEqual(
            {item["workflow_id"]: item["run"]["run_id"] for item in workflows},
            {9: 78, 10: 90},
        )

    def test_zero_job_workflow_does_not_hide_sibling_workflow_receipt(self):
        runs = [
            run_payload(id=77, workflow_id=9),
            run_payload(id=90, workflow_id=10, name="Integration"),
        ]
        snapshot = self.collect(FakeGitHub(
            runs=runs,
            jobs_by_run={77: [], 90: [job_payload(run_id=90)]},
        ))
        workflows = snapshot["repositories"][0]["workflows"]
        self.assertEqual(snapshot["receipt_count"], 1)
        self.assertEqual(snapshot["anomaly_count"], 1)
        self.assertEqual(workflows[0]["anomaly"]["kind"], "zero_job_run")
        self.assertIsNotNone(workflows[1]["receipt"])

    def test_documentation_only_changes_keep_execution_receipt_current(self):
        target = "b" * 40
        getter = FakeGitHub(
            branch_sha=target,
            compare_payloads={(SHA, target): {
                "status": "ahead",
                "merge_base_commit": {"sha": SHA},
                "files": [{"filename": "README.md", "status": "modified"}],
            }},
        )
        workflow = self.collect(getter)["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["freshness"]["status"], "current")
        self.assertEqual(workflow["change_scope"]["changed_scopes"], ["documentation"])
        self.assertEqual(workflow["change_scope"]["invalidating_scopes"], [])

    def test_implementation_changes_invalidate_execution_receipt(self):
        target = "b" * 40
        getter = FakeGitHub(
            branch_sha=target,
            compare_payloads={(SHA, target): {
                "status": "ahead",
                "merge_base_commit": {"sha": SHA},
                "files": [{"filename": "mailcpu/worker.py", "status": "modified"}],
            }},
        )
        workflow = self.collect(getter)["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["freshness"]["status"], "stale")
        self.assertEqual(workflow["change_scope"]["invalidating_scopes"], ["implementation"])

    def test_incomplete_compare_inventory_is_unknown_without_known_invalidation(self):
        target = "b" * 40
        files = [{"filename": f"docs/page-{i}.md", "status": "modified"} for i in range(300)]
        getter = FakeGitHub(
            branch_sha=target,
            compare_payloads={(SHA, target): {
                "status": "ahead",
                "merge_base_commit": {"sha": SHA},
                "files": files,
            }},
        )
        snapshot = self.collect(getter)
        workflow = snapshot["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["freshness"]["status"], "unknown")
        self.assertFalse(workflow["change_scope"]["complete"])
        self.assertEqual(workflow["change_scope"]["changed_scopes"], ["documentation"])
        self.assertEqual(snapshot["coverage_warning_count"], 1)
        self.assertEqual(snapshot["change_scope_incomplete_count"], 1)

    def test_incomplete_compare_with_known_invalidation_is_stale_and_warned(self):
        target = "b" * 40
        files = [
            {"filename": "mailcpu/worker.py", "status": "modified"},
            *[
                {"filename": f"docs/page-{i}.md", "status": "modified"}
                for i in range(299)
            ],
        ]
        getter = FakeGitHub(
            branch_sha=target,
            compare_payloads={(SHA, target): {
                "status": "ahead",
                "merge_base_commit": {"sha": SHA},
                "files": files,
            }},
        )
        snapshot = self.collect(getter)
        workflow = snapshot["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["freshness"]["status"], "stale")
        self.assertFalse(workflow["change_scope"]["complete"])
        self.assertEqual(workflow["change_scope"]["invalidating_scopes"], ["implementation"])
        self.assertEqual(snapshot["coverage_warning_count"], 1)
        self.assertEqual(snapshot["change_scope_incomplete_count"], 1)

    def test_diverged_source_history_is_unknown_not_fresh(self):
        target = "b" * 40
        getter = FakeGitHub(
            branch_sha=target,
            compare_payloads={(SHA, target): {
                "status": "diverged",
                "merge_base_commit": {"sha": "c" * 40},
                "files": [],
            }},
        )
        workflow = self.collect(getter)["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["freshness"]["status"], "unknown")
        self.assertFalse(workflow["change_scope"]["complete"])

    def test_compare_is_cached_for_workflows_on_the_same_revision(self):
        target = "b" * 40
        runs = [
            run_payload(id=77, workflow_id=9),
            run_payload(id=78, workflow_id=10, name="Integration"),
        ]
        getter = FakeGitHub(runs=runs, branch_sha=target)
        snapshot = self.collect(getter)
        compare_calls = [url for url in getter.calls if "/compare/" in url]
        self.assertEqual(len(compare_calls), 1)
        self.assertEqual(snapshot["workflow_count"], 2)

    def test_failed_workflow_is_valid_execution_evidence(self):
        snapshot = self.collect(FakeGitHub(runs=[run_payload(conclusion="failure")]))
        workflow = snapshot["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["receipt"]["conclusion"], "failure")
        self.assertIsNone(workflow["anomaly"])

    def test_incomplete_job_page_is_anomaly_not_receipt(self):
        snapshot = self.collect(FakeGitHub(job_total_count={77: 101}))
        workflow = snapshot["repositories"][0]["workflows"][0]
        self.assertIsNone(workflow["receipt"])
        self.assertEqual(workflow["anomaly"]["kind"], "run_collection_error")
        self.assertIn("incomplete workflow job page", workflow["anomaly"]["detail"])

    def test_inventory_paginates_past_first_page(self):
        inventory = [workflow_payload(9), workflow_payload(10), workflow_payload(11)]
        runs = [
            run_payload(id=90, workflow_id=9),
            run_payload(id=100, workflow_id=10),
            run_payload(id=110, workflow_id=11),
        ]
        getter = FakeGitHub(
            runs=runs, workflow_inventory=inventory, workflow_total_count=3,
        )
        snapshot = self.collect(getter, per_page=2)
        record = snapshot["repositories"][0]
        self.assertEqual(record["workflow_inventory"]["observed_count"], 3)
        self.assertTrue(record["workflow_inventory"]["complete"])
        self.assertEqual(snapshot["workflow_count"], 3)
        self.assertEqual(snapshot["coverage_warning_count"], 0)
        inventory_calls = [url for url in getter.calls if urlparse(url).path.endswith("/actions/workflows")]
        self.assertEqual(len(inventory_calls), 2)

    def test_inventory_short_page_is_reported_as_incomplete(self):
        inventory = [workflow_payload(9)]
        getter = FakeGitHub(
            runs=[run_payload()], workflow_inventory=inventory,
            workflow_total_count=2,
        )
        snapshot = self.collect(getter, per_page=2)
        record = snapshot["repositories"][0]
        self.assertFalse(record["workflow_inventory"]["complete"])
        self.assertEqual(
            record["coverage_warnings"][0]["kind"], "workflow_inventory_incomplete",
        )

    def test_workflow_with_no_completed_run_remains_visible(self):
        getter = FakeGitHub(
            runs=[run_payload(status="in_progress", conclusion=None)],
            workflow_inventory=[workflow_payload(9)],
        )
        snapshot = self.collect(getter)
        workflow = snapshot["repositories"][0]["workflows"][0]
        self.assertEqual(workflow["anomaly"]["kind"], "no_completed_runs_observed")
        self.assertEqual(snapshot["workflow_count"], 1)
        self.assertEqual(snapshot["receipt_count"], 0)

    def test_invalid_default_branch_sha_is_anomaly(self):
        snapshot = self.collect(FakeGitHub(branch_sha="main"))
        self.assertEqual(
            snapshot["repositories"][0]["collection_anomalies"][0]["kind"],
            "collection_error",
        )

    def test_api_failure_is_isolated_to_one_repository(self):
        getter = FakeGitHub()

        def selective(url, headers):
            if url.endswith("/repos/Kier73/example/branches/main"):
                raise CoordinatorError("simulated API outage")
            return getter(url, headers)

        snapshot = self.collect(getter=selective, repositories=[REPO, "Kier73/second"])
        first, second = snapshot["repositories"]
        self.assertEqual(first["collection_anomalies"][0]["kind"], "collection_error")
        self.assertEqual(len(second["workflows"]), 1)
        self.assertEqual(snapshot["receipt_count"], 1)

    def test_cli_bootstraps_package_import_before_loading_targets(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "collect_repository_evidence.py"
        with tempfile.TemporaryDirectory() as directory:
            missing_targets = Path(directory) / "missing-targets.json"
            result = subprocess.run(
                [
                    sys.executable, str(script),
                    "--targets", str(missing_targets),
                    "--output", str(Path(directory) / "snapshot.json"),
                ],
                cwd=directory,
                env=dict(os.environ),
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("evidence collection failed", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)

    def test_invalid_targets_rejected(self):
        with self.assertRaises(CoordinatorError):
            collect_repository_evidence(["not-a-repository"], get_json=FakeGitHub())

    def test_snapshot_serialization_is_deterministic(self):
        snapshot = self.collect(FakeGitHub())
        self.assertEqual(snapshot_json(snapshot), snapshot_json(snapshot))
        self.assertTrue(snapshot_json(snapshot).endswith("\n"))


if __name__ == "__main__":
    unittest.main()
