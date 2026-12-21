import math
import unittest

from tempsynth import Layer, ManualNetwork, NetworkError
from examples.manual_xor import build_xor


class ManualNetworkTests(unittest.TestCase):
    def test_manual_xor_truth_table(self):
        model = build_xor()
        observed = [int(model.run(pair)[0]) for pair in ((0, 0), (0, 1), (1, 0), (1, 1))]
        self.assertEqual(observed, [0, 1, 1, 0])

    def test_fingerprint_is_stable(self):
        self.assertEqual(build_xor().fingerprint, build_xor().fingerprint)
        self.assertEqual(len(build_xor().fingerprint), 64)

    def test_parameter_and_nonzero_counts(self):
        model = build_xor()
        self.assertEqual(model.parameter_count, 9)
        self.assertEqual(model.nonzero_weight_count, 6)

    def test_rejects_bad_layer_dimensions(self):
        with self.assertRaises(NetworkError):
            Layer(weights=((1.0, 2.0), (1.0,)), biases=(0.0, 0.0))

    def test_rejects_nonfinite_parameters(self):
        with self.assertRaises(NetworkError):
            Layer(weights=((math.inf,),), biases=(0.0,))

    def test_rejects_nonfinite_inputs(self):
        with self.assertRaises(NetworkError):
            build_xor().run((math.nan, 0.0))

    def test_rejects_layer_chain_mismatch(self):
        with self.assertRaises(NetworkError):
            ManualNetwork(
                input_size=2,
                layers=(Layer(weights=((1.0,),), biases=(0.0,)),),
            )

    def test_rejects_wrong_input_width(self):
        with self.assertRaises(NetworkError):
            build_xor().run((1.0,))


if __name__ == "__main__":
    unittest.main()
