import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import urlparse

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


class FakeGitHub:
    def __init__(
        self, *, runs=None, jobs=None, jobs_by_run=None, branch_sha=SHA,
        run_total_count=None, job_total_count=None,
    ):
        self.runs = [run_payload()] if runs is None else runs
        self.jobs = jobs
        self.jobs_by_run = jobs_by_run or {}
        self.branch_sha = branch_sha
        self.run_total_count = run_total_count
        self.job_total_count = job_total_count or {}
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append(url)
        path = urlparse(url).path
        if path.startswith("/repos/Kier73/") and path.count("/") == 3:
            return {"default_branch": "main"}
        if path.endswith("/branches/main"):
            return {"commit": {"sha": self.branch_sha}}
        if path.endswith("/actions/runs"):
            total = len(self.runs) if self.run_total_count is None else self.run_total_count
            return {"total_count": total, "workflow_runs": self.runs}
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
        self.assertEqual(snapshot["receipt_count"], 1)
        self.assertEqual(snapshot["current_receipt_count"], 1)
        self.assertEqual(snapshot["anomaly_count"], 0)
        self.assertEqual(workflow["receipt"]["run_id"], 77)
        self.assertEqual(workflow["freshness"]["status"], "current")
        self.assertEqual(record["target_commit_sha"], SHA)
        self.assertEqual(len(getter.calls), 4)
        self.assertNotIn("Authorization", str(snapshot))

    def test_selects_latest_completed_run_per_workflow(self):
        runs = [
            run_payload(id=78, workflow_id=9, created_at="2026-12-26T10:02:00Z"),
            run_payload(id=77, workflow_id=9, created_at="2026-12-26T10:01:00Z"),
            run_payload(id=90, workflow_id=10, name="Integration", path=".github/workflows/integration.yml"),
        ]
        snapshot = self.collect(FakeGitHub(runs=runs))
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

    def test_run_page_truncation_is_visible_as_coverage_warning(self):
        snapshot = self.collect(FakeGitHub(run_total_count=101))
        record = snapshot["repositories"][0]
        self.assertEqual(record["coverage_warnings"][0]["kind"], "workflow_run_page_truncated")
        self.assertEqual(snapshot["coverage_warning_count"], 1)

    def test_invalid_default_branch_sha_is_anomaly(self):
        snapshot = self.collect(FakeGitHub(branch_sha="main"))
        self.assertEqual(
            snapshot["repositories"][0]["collection_anomalies"][0]["kind"],
            "collection_error",
        )

    def test_no_completed_runs_is_explicit_anomaly(self):
        snapshot = self.collect(FakeGitHub(runs=[
            run_payload(status="in_progress", conclusion=None),
        ]))
        record = snapshot["repositories"][0]
        self.assertEqual(
            record["collection_anomalies"][0]["kind"],
            "no_completed_runs_observed",
        )
        self.assertEqual(record["workflows"], [])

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
