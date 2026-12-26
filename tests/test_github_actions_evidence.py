import unittest

from tempsynth.github_actions_evidence import evidence_from_github_actions
from tempsynth.run_evidence import DependencyPin, RunEvidenceError


def run_payload(**overrides):
    value = {
        "id": 456,
        "workflow_id": 123,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        "path": ".github/workflows/ci.yml",
        "event": "push",
        "head_branch": "main",
        "head_sha": "a" * 40,
        "run_started_at": "2026-12-26T10:00:00Z",
        "updated_at": "2026-12-26T10:02:00Z",
        "repository_full_name": "Kier73/temp",
    }
    value.update(overrides)
    return value


def job_payload(**overrides):
    value = {
        "id": 789,
        "run_id": 456,
        "name": "verify (ubuntu, 3.12)",
        "status": "completed",
        "conclusion": "success",
        "runner_name": "GitHub Actions 42",
        "labels": ["ubuntu-latest", "self-hosted"],
    }
    value.update(overrides)
    return value


class GithubActionsEvidenceAdapterTests(unittest.TestCase):
    def test_maps_observed_fields_and_dependencies(self):
        pin = DependencyPin("Kier73/E-CPU", "b" * 40, "execution bridge")
        evidence = evidence_from_github_actions(
            run_payload(), [job_payload()], dependencies=[pin],
        )
        self.assertEqual(evidence.repository, "Kier73/temp")
        self.assertEqual(evidence.run_id, 456)
        self.assertEqual(evidence.jobs[0].runner, "GitHub Actions 42")
        self.assertEqual(evidence.dependencies, (pin,))
        self.assertEqual(len(evidence.fingerprint), 64)

    def test_uses_runner_labels_when_runner_name_is_absent(self):
        job = job_payload(runner_name=None)
        evidence = evidence_from_github_actions(run_payload(), [job])
        self.assertEqual(evidence.jobs[0].runner, "ubuntu-latest / self-hosted")

    def test_rejects_zero_job_run_as_orchestration_anomaly(self):
        with self.assertRaisesRegex(RunEvidenceError, "zero observed jobs"):
            evidence_from_github_actions(run_payload(), [])

    def test_rejects_non_completed_run(self):
        with self.assertRaisesRegex(RunEvidenceError, "only completed"):
            evidence_from_github_actions(run_payload(status="in_progress"), [job_payload()])

    def test_rejects_job_from_another_run(self):
        with self.assertRaisesRegex(RunEvidenceError, "different workflow run"):
            evidence_from_github_actions(run_payload(), [job_payload(run_id=999)])

    def test_rejects_job_without_run_identity(self):
        with self.assertRaisesRegex(RunEvidenceError, "job workflow run ID"):
            evidence_from_github_actions(
                run_payload(), [job_payload(run_id=None)],
            )

    def test_rejects_incomplete_job(self):
        with self.assertRaisesRegex(RunEvidenceError, "all observed jobs"):
            evidence_from_github_actions(
                run_payload(), [job_payload(status="queued", conclusion=None)],
            )

    def test_rejects_missing_runner_identity(self):
        with self.assertRaisesRegex(RunEvidenceError, "runner identity"):
            evidence_from_github_actions(
                run_payload(), [job_payload(runner_name=None, labels=[])],
            )

    def test_rejects_missing_run_provenance(self):
        with self.assertRaisesRegex(RunEvidenceError, "head commit SHA"):
            evidence_from_github_actions(
                run_payload(head_sha=None), [job_payload()],
            )


if __name__ == "__main__":
    unittest.main()
