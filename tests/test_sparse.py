import unittest

from tempsynth import ArtifactError, Layer, ManualNetwork, SparseLayer, deserialize_network, serialize_network
from examples.manual_xor import build_xor
from examples.manual_sparse_xor import build_sparse_xor


class SparseLayerTests(unittest.TestCase):
    def test_sparse_and_dense_xor_are_equivalent(self):
        dense = build_xor()
        sparse = build_sparse_xor()
        for pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
            self.assertEqual(dense.run(pair), sparse.run(pair))

    def test_sparse_representation_stores_only_declared_edges(self):
        model = build_sparse_xor()
        self.assertEqual(model.nonzero_weight_count, 6)
        self.assertEqual(model.parameter_count, 9)

    def test_sparse_artifact_round_trip(self):
        model = build_sparse_xor()
        restored = deserialize_network(serialize_network(model))
        self.assertEqual(model.fingerprint, restored.fingerprint)
        self.assertEqual(restored.run((1, 0)), (1.0,))

    def test_rejects_duplicate_sparse_indices(self):
        with self.assertRaises(ValueError):
            SparseLayer(
                input_size=2,
                connections=(((0, 1.0), (0, 2.0)),),
                biases=(0.0,),
            )

    def test_rejects_zero_sparse_edges(self):
        with self.assertRaises(ValueError):
            SparseLayer(input_size=1, connections=(((0, 0.0),),), biases=(0.0,))

    def test_rejects_sparse_index_out_of_range(self):
        with self.assertRaises(ValueError):
            SparseLayer(input_size=1, connections=(((1, 1.0),),), biases=(0.0,))


if __name__ == "__main__":
    unittest.main()
