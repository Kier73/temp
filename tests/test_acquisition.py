import unittest

from tempsynth.acquisition import (
    AcquisitionBudget, AcquisitionError, AcquisitionQuery,
    apply_acquisition_observation, select_next_acquisition,
)


SOURCE = "1" * 64
OBSERVATION = "2" * 64


def query(query_id, *, length, likelihoods, locator=None):
    return AcquisitionQuery(
        query_id=query_id,
        source_address_fingerprint=SOURCE,
        locator=locator or f"fixture://source/{query_id}",
        byte_start=0,
        byte_length=length,
        hypotheses=("H0", "H1"),
        prior=(0.5, 0.5),
        outcomes=("yes", "no"),
        likelihoods=likelihoods,
        predictor_id="fixture-likelihood-model",
        predictor_version="1",
    )


class ActiveAcquisitionTests(unittest.TestCase):
    def test_perfect_observation_has_one_bit_expected_information_gain(self):
        candidate = query(
            "perfect", length=8,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        prior, expected, gain, outcomes = candidate.information_metrics()
        self.assertAlmostEqual(prior, 1.0)
        self.assertAlmostEqual(expected, 0.0)
        self.assertAlmostEqual(gain, 1.0)
        self.assertEqual(outcomes, (("yes", 0.5), ("no", 0.5)))

    def test_noisy_observation_has_lower_information_gain(self):
        candidate = query(
            "noisy", length=1,
            likelihoods=((0.8, 0.2), (0.2, 0.8)),
        )
        self.assertAlmostEqual(
            candidate.information_metrics()[2],
            1.0 - (-(0.8 * __import__("math").log2(0.8) +
                     0.2 * __import__("math").log2(0.2))),
            places=9,
        )

    def test_selects_highest_information_gain_per_byte(self):
        perfect = query(
            "perfect", length=10,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        noisy = query(
            "noisy", length=1,
            likelihoods=((0.8, 0.2), (0.2, 0.8)),
        )
        plan = select_next_acquisition(
            (perfect, noisy), AcquisitionBudget(max_bytes=10),
        )
        self.assertEqual(plan.query_id, "noisy")
        self.assertAlmostEqual(plan.information_gain_per_byte, plan.predicted_information_gain_bits)

    def test_observation_updates_posterior_and_binds_evidence(self):
        candidate = query(
            "noisy", length=1,
            likelihoods=((0.8, 0.2), (0.2, 0.8)),
        )
        plan = select_next_acquisition((candidate,), AcquisitionBudget(max_bytes=1))
        receipt = apply_acquisition_observation(
            plan, candidate,
            source_address_fingerprint=SOURCE,
            observation_digest=OBSERVATION,
            observed_outcome="yes",
        )
        self.assertAlmostEqual(receipt.outcome_probability, 0.5)
        self.assertEqual(receipt.posterior, (("H0", 0.8), ("H1", 0.2)))
        self.assertEqual(receipt.plan_fingerprint, plan.fingerprint)

    def test_budget_rejects_overlarge_observation(self):
        candidate = query(
            "too-large", length=20,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        with self.assertRaises(AcquisitionError):
            select_next_acquisition((candidate,), AcquisitionBudget(max_bytes=10))

    def test_minimum_information_threshold_rejects_uninformative_query(self):
        candidate = query(
            "uninformative", length=1,
            likelihoods=((0.5, 0.5), (0.5, 0.5)),
        )
        with self.assertRaises(AcquisitionError):
            select_next_acquisition(
                (candidate,),
                AcquisitionBudget(max_bytes=10, min_information_gain_bits=0.01),
            )

    def test_likelihoods_must_form_normalized_distributions(self):
        with self.assertRaises(AcquisitionError):
            query("bad", length=1, likelihoods=((0.8, 0.2), (0.1, 0.1)))

    def test_candidate_queries_must_share_the_same_prior(self):
        first = query(
            "first", length=1,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        second = AcquisitionQuery(
            "second", SOURCE, "fixture://second", 0, 1,
            ("H0", "H1"), (0.7, 0.3), ("yes", "no"),
            ((1.0, 0.0), (0.0, 1.0)), "model", "1",
        )
        with self.assertRaises(AcquisitionError):
            select_next_acquisition((first, second), AcquisitionBudget(max_bytes=2))

    def test_observation_cannot_be_bound_to_different_source_revision(self):
        candidate = query(
            "source-bound", length=1,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        plan = select_next_acquisition((candidate,), AcquisitionBudget(max_bytes=1))
        with self.assertRaises(AcquisitionError):
            apply_acquisition_observation(
                plan, candidate, source_address_fingerprint="3" * 64,
                observation_digest=OBSERVATION, observed_outcome="yes",
            )

    def test_observed_outcome_must_be_declared_and_possible(self):
        candidate = query(
            "impossible", length=1,
            likelihoods=((1.0, 0.0), (0.0, 1.0)),
        )
        plan = select_next_acquisition((candidate,), AcquisitionBudget(max_bytes=1))
        with self.assertRaises(AcquisitionError):
            apply_acquisition_observation(
                plan, candidate, source_address_fingerprint=SOURCE,
                observation_digest=OBSERVATION, observed_outcome="maybe",
            )


if __name__ == "__main__":
    unittest.main()
