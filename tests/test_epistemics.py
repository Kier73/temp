import unittest

from tempsynth.epistemics import (
    EpistemicError, EvidenceLink, StructuralClaim, VerificationReceipt,
    adjudicate_claim,
)


class EpistemicRecordTests(unittest.TestCase):
    def setUp(self):
        self.source = "1" * 64
        self.interpretation = "2" * 64
        self.observation = "3" * 64
        self.challenge = "4" * 64
        self.evidence = EvidenceLink(
            self.source, self.interpretation, self.observation,
            "document.sections[2].heading",
        )
        self.claim = StructuralClaim(
            proposition={"predicate": "section_heading", "value": "Methods"},
            status="observed",
            evidence=(self.evidence,),
            limitations=("This records parser output, not semantic correctness.",),
        )

    def receipt(self, outcome="supports", claim=None, evidence=None):
        target = claim or self.claim
        checked = (evidence or self.evidence,)
        return VerificationReceipt(
            claim_identity=target.identity_fingerprint,
            verifier_id="independent-fixture-oracle",
            verifier_version="1",
            challenge_set_digest=self.challenge,
            outcome=outcome,
            checked_evidence=tuple(item.fingerprint for item in checked),
            independence_basis="Separately implemented fixture oracle with disjoint test data.",
        )

    def test_evidence_is_source_and_interpretation_bound(self):
        self.assertEqual(len(self.evidence.fingerprint), 64)
        self.assertEqual(self.claim.status, "observed")
        self.assertEqual(self.claim.to_dict()["status"], "observed")

    def test_non_proposed_claim_requires_evidence(self):
        with self.assertRaises(EpistemicError):
            StructuralClaim({"predicate": "x"}, "inferred")

    def test_verified_requires_a_receipt(self):
        with self.assertRaises(EpistemicError):
            StructuralClaim({"predicate": "x"}, "verified", (self.evidence,))

    def test_supporting_independent_challenge_adjudicates_verified(self):
        result = adjudicate_claim(self.claim, self.receipt())
        self.assertEqual(result.status, "verified")
        self.assertIsNotNone(result.verification)
        self.assertEqual(result.verification.outcome, "supports")

    def test_refuting_challenge_adjudicates_refuted(self):
        result = adjudicate_claim(self.claim, self.receipt("refutes"))
        self.assertEqual(result.status, "refuted")

    def test_inconclusive_challenge_is_preserved_not_promoted(self):
        result = adjudicate_claim(self.claim, self.receipt("inconclusive"))
        self.assertEqual(result.status, "challenged")
        self.assertIsNotNone(result.verification)
        self.assertNotEqual(result.status, "verified")

    def test_receipt_for_another_claim_is_rejected(self):
        other = StructuralClaim(
            {"predicate": "section_heading", "value": "Results"},
            "observed", (self.evidence,),
        )
        with self.assertRaises(EpistemicError):
            adjudicate_claim(self.claim, self.receipt(claim=other))

    def test_verifier_cannot_reference_unlinked_evidence(self):
        unrelated = EvidenceLink("5" * 64, "6" * 64, "7" * 64, "elsewhere")
        with self.assertRaises(EpistemicError):
            adjudicate_claim(self.claim, self.receipt(evidence=unrelated))

    def test_adjudicated_claim_cannot_be_rewritten(self):
        result = adjudicate_claim(self.claim, self.receipt())
        with self.assertRaises(EpistemicError):
            adjudicate_claim(result, self.receipt(claim=result))


if __name__ == "__main__":
    unittest.main()
