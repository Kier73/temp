import math
import unittest

from tempsynth.sequence import ContextByteModel
from examples.manual_byte_predictor import build_model


class ContextByteModelTests(unittest.TestCase):
    def test_manual_context_lookup_and_backoff(self):
        model = build_model()
        self.assertEqual(model.predict_next(b"th")[0], ord("e"))
        self.assertEqual(model.predict_next(b"unknown")[0], ord(" "))

    def test_probability_mass_is_normalized_by_residual(self):
        model = build_model()
        probabilities = [model.probability(b"", symbol) for symbol in range(256)]
        self.assertAlmostEqual(math.fsum(probabilities), 1.0, places=12)

    def test_log_loss_is_finite_for_supported_sample(self):
        score = build_model().bits_per_byte(b"the time")
        self.assertTrue(math.isfinite(score))
        self.assertGreater(score, 0.0)

    def test_identity_is_stable(self):
        self.assertEqual(build_model().fingerprint, build_model().fingerprint)

    def test_rejects_missing_base_distribution(self):
        with self.assertRaises(ValueError):
            ContextByteModel.from_probabilities({b"a": {97: 0.5}})

    def test_rejects_probability_mass_above_one(self):
        with self.assertRaises(ValueError):
            ContextByteModel.from_probabilities({b"": {97: 0.8, 98: 0.8}})


if __name__ == "__main__":
    unittest.main()
