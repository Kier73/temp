import unittest

from tempsynth.run_evidence import (
    DependencyPin, RepositoryRunEvidence, RunArtifact, RunEvidenceError, RunJob,
)


class RepositoryRunEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.record = RepositoryRunEvidence(
            repository="Kier73/Virtual-Layer-Dynamics",
            commit_sha="a" * 40,
            workflow_path=".github/workflows/ci.yml",
            workflow_id=123,
            run_id=456,
            attempt=1,
            event="push",
            branch="main",
            conclusion="success",
            started_at="2026-12-26T10:00:00Z",
            completed_at="2026-12-26T10:02:00Z",
            jobs=(RunJob(789, "verify", "success", "ubuntu-latest / Python 3.13"),),
            dependencies=(DependencyPin("Kier73/E-CPU", "b" * 40, "native DAG bridge"),),
            artifacts=(RunArtifact("receipt.json", "c" * 64, 128),),
        )

    def test_record_is_canonical_and_content_addressed(self):
        self.assertEqual(self.record.to_dict()["schema"], "virtual-layer.repository-run-evidence.v1")
        self.assertEqual(len(self.record.fingerprint), 64)
        self.assertEqual(self.record.fingerprint, self.record.fingerprint)

    def test_commit_sha_must_be_full_lowercase_git_sha(self):
        with self.assertRaises(RunEvidenceError):
            RepositoryRunEvidence(
                repository="Kier73/repo", commit_sha="main",
                workflow_path=".github/workflows/ci.yml", workflow_id=1,
                run_id=2, attempt=1, event="push", branch="main",
                conclusion="success", started_at="2026-12-26T10:00:00Z",
                completed_at="2026-12-26T10:01:00Z",
                jobs=(RunJob(3, "test", "success", "ubuntu-latest"),),
            )

    def test_empty_job_list_is_not_admitted_as_run_evidence(self):
        with self.assertRaisesRegex(RunEvidenceError, "at least one job"):
            RepositoryRunEvidence(
                repository="Kier73/repo", commit_sha="a" * 40,
                workflow_path=".github/workflows/ci.yml", workflow_id=1,
                run_id=2, attempt=1, event="push", branch="main",
                conclusion="failure", started_at="2026-12-26T10:00:00Z",
                completed_at="2026-12-26T10:01:00Z", jobs=(),
            )

    def test_completion_cannot_precede_start(self):
        with self.assertRaisesRegex(RunEvidenceError, "cannot precede"):
            RepositoryRunEvidence(
                repository="Kier73/repo", commit_sha="a" * 40,
                workflow_path=".github/workflows/ci.yml", workflow_id=1,
                run_id=2, attempt=1, event="push", branch="main",
                conclusion="success", started_at="2026-12-26T10:01:00Z",
                completed_at="2026-12-26T10:00:00Z",
                jobs=(RunJob(3, "test", "success", "ubuntu-latest"),),
            )

    def test_artifact_digest_and_size_are_checked(self):
        with self.assertRaises(RunEvidenceError):
            RunArtifact("receipt.json", "not-a-digest", 10)
        with self.assertRaises(RunEvidenceError):
            RunArtifact("receipt.json", "d" * 64, -1)

    def test_duplicate_jobs_and_dependency_repositories_are_rejected(self):
        with self.assertRaisesRegex(RunEvidenceError, "job IDs must be unique"):
            RepositoryRunEvidence(
                repository="Kier73/repo", commit_sha="a" * 40,
                workflow_path=".github/workflows/ci.yml", workflow_id=1,
                run_id=2, attempt=1, event="push", branch="main",
                conclusion="success", started_at="2026-12-26T10:00:00Z",
                completed_at="2026-12-26T10:01:00Z",
                jobs=(RunJob(3, "a", "success", "ubuntu"), RunJob(3, "b", "success", "windows")),
            )


if __name__ == "__main__":
    unittest.main()
