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
        "path": ".github/workflows/ci.yml",
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "event": "push",
        "head_branch": "main",
        "head_sha": SHA,
        "run_started_at": "2026-12-26T10:00:00Z",
        "updated_at": "2026-12-26T10:01:00Z",
    }
    result.update(overrides)
    return result


def job_payload(**overrides):
    result = {
        "id": 88,
        "run_id": 77,
        "name": "tests",
        "status": "completed",
        "conclusion": "success",
        "runner_name": "GitHub Actions 1000000000",
        "labels": ["ubuntu-latest"],
    }
    result.update(overrides)
    return result


class FakeGitHub:
    def __init__(self, *, jobs=None, runs=None, failure_url=None):
        self.jobs = [{"jobs": [job_payload()]}] if jobs is None else [{"jobs": jobs}]
        self.runs = [run_payload()] if runs is None else runs
        self.failure_url = failure_url
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append(url)
        if self.failure_url and url.endswith(self.failure_url):
            raise CoordinatorError("simulated API outage")
        path = urlparse(url).path
        if path == "/repos/Kier73/example":
            return {"default_branch": "main"}
        if path.endswith("/branches/main"):
            return {"commit": {"sha": SHA}}
        if path.endswith("/actions/runs"):
            return {"workflow_runs": self.runs}
        if path.endswith("/jobs"):
            payload = dict(self.jobs[0])
            payload.setdefault("total_count", len(payload["jobs"]))
            return payload
        raise AssertionError(f"unexpected URL: {url}")


class ReadOnlyCoordinatorTests(unittest.TestCase):
    def collect(self, getter):
        return collect_repository_evidence(
            [REPO], get_json=getter, captured_at="2026-12-26T10:02:00Z",
        )

    def test_collects_receipt_and_current_freshness(self):
        getter = FakeGitHub()
        snapshot = self.collect(getter)
        record = snapshot["repositories"][0]
        self.assertEqual(snapshot["receipt_count"], 1)
        self.assertEqual(snapshot["anomaly_count"], 0)
        self.assertEqual(record["receipt"]["run_id"], 77)
        self.assertEqual(record["freshness"]["status"], "current")
        self.assertEqual(record["target_commit_sha"], SHA)
        self.assertEqual(len(getter.calls), 4)
        self.assertNotIn("Authorization", str(snapshot))

    def test_incomplete_job_page_is_anomaly_not_receipt(self):
        # Simulate an API response whose total_count exceeds the first page.
        getter = FakeGitHub()
        original = getter

        def truncated(url, headers):
            result = original(url, headers)
            if url.endswith("/jobs?per_page=100"):
                return {"total_count": 101, "jobs": [job_payload()]}
            return result

        snapshot = self.collect(truncated)
        record = snapshot["repositories"][0]
        self.assertIsNone(record["receipt"])
        self.assertEqual(record["anomaly"]["kind"], "collection_error")
        self.assertIn("incomplete workflow job page", record["anomaly"]["detail"])

    def test_invalid_default_branch_sha_is_anomaly(self):
        getter = FakeGitHub()

        def malformed(url, headers):
            result = getter(url, headers)
            if url.endswith("/branches/main"):
                return {"commit": {"sha": "main"}}
            return result

        snapshot = self.collect(malformed)
        self.assertEqual(
            snapshot["repositories"][0]["anomaly"]["kind"],
            "collection_error",
        )

    def test_zero_job_run_is_anomaly_not_receipt(self):
        snapshot = self.collect(FakeGitHub(jobs=[]))
        record = snapshot["repositories"][0]
        self.assertIsNone(record["receipt"])
        self.assertEqual(record["anomaly"]["kind"], "zero_job_run")
        self.assertEqual(snapshot["anomaly_count"], 1)

    def test_no_completed_runs_is_explicit_anomaly(self):
        snapshot = self.collect(FakeGitHub(runs=[
            run_payload(status="in_progress", conclusion=None),
        ]))
        record = snapshot["repositories"][0]
        self.assertEqual(record["anomaly"]["kind"], "no_completed_run_observed")
        self.assertIsNone(record["receipt"])

    def test_api_failure_is_isolated_to_one_repository(self):
        getter = FakeGitHub(failure_url="/branches/main")
        snapshot = collect_repository_evidence(
            [REPO, "Kier73/second"],
            get_json=lambda url, headers: (
                (_ for _ in ()).throw(CoordinatorError("simulated API outage"))
                if url.endswith("/branches/main") else
                getter(url, headers)
            ),
            captured_at="2026-12-26T10:02:00Z",
        )
        self.assertEqual(snapshot["repository_count"], 2)
        self.assertTrue(all(x["anomaly"] for x in snapshot["repositories"]))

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
