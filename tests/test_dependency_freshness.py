import unittest

from tempsynth.dependency_freshness import assess_evidence_freshness
from tempsynth.run_evidence import (
    DependencyPin, RepositoryRunEvidence, RunEvidenceError, RunJob,
)


def evidence(dependencies=()):
    return RepositoryRunEvidence(
        repository="Kier73/TEMP",
        commit_sha="a" * 40,
        workflow_path=".github/workflows/tests.yml",
        workflow_id=10,
        run_id=20,
        attempt=1,
        event="push",
        branch="main",
        conclusion="success",
        started_at="2026-12-26T10:00:00Z",
        completed_at="2026-12-26T10:01:00Z",
        jobs=(RunJob(30, "tests", "success", "ubuntu-latest"),),
        dependencies=tuple(dependencies),
    )


class EvidenceFreshnessTests(unittest.TestCase):
    def test_all_selected_revisions_match(self):
        receipt = evidence([DependencyPin("Kier73/E-CPU", "b" * 40, "bridge")])
        result = assess_evidence_freshness(receipt, {
            "Kier73/TEMP": "a" * 40,
            "Kier73/E-CPU": "b" * 40,
        })
        self.assertEqual(result.status, "current")
        self.assertEqual(result.stale_repositories, ())
        self.assertEqual(result.unknown_repositories, ())

    def test_changed_dependency_marks_receipt_stale(self):
        receipt = evidence([DependencyPin("Kier73/E-CPU", "b" * 40, "bridge")])
        result = assess_evidence_freshness(receipt, {
            "Kier73/TEMP": "a" * 40,
            "Kier73/E-CPU": "c" * 40,
        })
        self.assertEqual(result.status, "stale")
        self.assertEqual(result.stale_repositories, ("Kier73/E-CPU",))

    def test_missing_target_is_unknown_not_fresh(self):
        result = assess_evidence_freshness(evidence(), {})
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.unknown_repositories, ("Kier73/TEMP",))

    def test_staleness_takes_precedence_over_unknown(self):
        receipt = evidence([DependencyPin("Kier73/E-CPU", "b" * 40, "bridge")])
        result = assess_evidence_freshness(receipt, {"Kier73/TEMP": "c" * 40})
        self.assertEqual(result.status, "stale")
        self.assertEqual(result.stale_repositories, ("Kier73/TEMP",))
        self.assertEqual(result.unknown_repositories, ("Kier73/E-CPU",))

    def test_bad_target_revision_is_rejected(self):
        with self.assertRaisesRegex(RunEvidenceError, "Git SHA"):
            assess_evidence_freshness(evidence(), {"Kier73/TEMP": "main"})

    def test_receipt_is_not_mutated_and_assessment_is_content_addressed(self):
        receipt = evidence()
        before = receipt.to_dict()
        first = assess_evidence_freshness(receipt, {"Kier73/TEMP": "a" * 40})
        second = assess_evidence_freshness(receipt, {"Kier73/TEMP": "a" * 40})
        self.assertEqual(receipt.to_dict(), before)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_conflicting_pins_for_same_repository_are_rejected(self):
        receipt = evidence([
            DependencyPin("Kier73/TEMP", "b" * 40, "unexpected self pin"),
        ])
        with self.assertRaisesRegex(RunEvidenceError, "conflicting revisions"):
            assess_evidence_freshness(receipt, {"Kier73/TEMP": "a" * 40})


if __name__ == "__main__":
    unittest.main()
