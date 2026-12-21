import json
import unittest

from tempsynth.artifact import ArtifactError, deserialize_network, serialize_network
from examples.manual_xor import build_xor


class ArtifactTests(unittest.TestCase):
    def test_round_trip_preserves_behavior_and_identity(self):
        original = build_xor()
        restored = deserialize_network(serialize_network(original))
        self.assertEqual(original.fingerprint, restored.fingerprint)
        for pair in ((0, 0), (0, 1), (1, 0), (1, 1)):
            self.assertEqual(original.run(pair), restored.run(pair))

    def test_serialization_is_deterministic(self):
        model = build_xor()
        self.assertEqual(serialize_network(model), serialize_network(model))

    def test_rejects_tampered_model(self):
        document = json.loads(serialize_network(build_xor()))
        document["model"]["layers"][0]["biases"][0] = -99.0
        payload = json.dumps(document).encode()
        with self.assertRaises(ArtifactError):
            deserialize_network(payload)

    def test_rejects_unknown_schema(self):
        with self.assertRaises(ArtifactError):
            deserialize_network(b'{"artifact_schema":"future"}')


if __name__ == "__main__":
    unittest.main()
