import unittest

from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, CompositionError, Connection, EvaluatorRegistry, ModelGraph, Port
from tempsynth.relations import Atom, RelationalModel, Rule
from tempsynth.structural import StructuralTokenError, observation_to_facts


SOURCE = {
    "source_id": "fixture-scene",
    "revision": "renderer-v1",
    "digest": "0" * 64,
    "scope": "synthetic-fixture",
    "provenance": "deterministic-test-renderer",
}


def observation():
    return {
        "source_id": "fixture-scene",
        "modality": "image",
        "units": [
            {
                "id": "u1", "modality": "image", "kind": "patch",
                "features": {"edge_density": 0.5, "red_mean": 0.25},
                "position": {"x": 0.0, "y": 0.0},
                "provenance": {"source": "fixture-scene", "locator": "frame/0/patch/0", "byte_start": 0, "byte_end": 16},
                "metadata": {"scale": "fine"},
            },
            {
                "id": "u2", "modality": "image", "kind": "patch",
                "features": {"edge_density": 0.75},
                "position": {"x": 1.0, "y": 0.0},
                "provenance": {"source": "fixture-scene", "locator": "frame/0/patch/1", "byte_start": 16, "byte_end": 32},
                "metadata": {},
            },
            {
                "id": "u3", "modality": "image", "kind": "object",
                "features": {"confidence": 0.875},
                "position": {"x": 2.0, "y": 0.0},
                "provenance": {"source": "fixture-scene", "locator": "frame/0/object/0", "byte_start": 32, "byte_end": 48},
                "metadata": {"role": "target"},
            },
        ],
        "relationships": [
            {"source_id": "u1", "target_id": "u2", "kind": "adjacent", "weight": 1.0},
            {"source_id": "u2", "target_id": "u3", "kind": "contains", "weight": 0.5},
        ],
        "metadata": {"frame": 0, "colour_space": "RGBA"},
    }


class StructuralTokenTests(unittest.TestCase):
    def test_emits_source_linked_units_features_positions_and_relations(self):
        facts = observation_to_facts(SOURCE, observation())
        self.assertIn({
            "relation": "source-evidence",
            "terms": ["fixture-scene", "renderer-v1", "0" * 64, "synthetic-fixture", "deterministic-test-renderer"],
        }, facts)
        self.assertIn({"relation": "unit", "terms": ["u1", "image", "patch"]}, facts)
        self.assertIn({"relation": "feature", "terms": ["u1", "edge_density", float(0.5).hex()]}, facts)
        self.assertIn({"relation": "position", "terms": ["u2", "x", float(1.0).hex()]}, facts)
        self.assertIn({"relation": "relationship", "terms": ["u2", "contains", "u3", float(0.5).hex()]}, facts)
        self.assertIn({"relation": "linked", "terms": ["u1", "u2"]}, facts)

    def test_tokenization_is_deterministic_and_deduplicated(self):
        first = observation_to_facts(SOURCE, observation())
        second = observation_to_facts(SOURCE, observation())
        self.assertEqual(first, second)
        self.assertEqual(len(first), len({(item["relation"], tuple(item["terms"])) for item in first}))

    def test_preserves_partial_provenance_range(self):
        data = observation()
        data["units"][0]["provenance"]["byte_end"] = None
        facts = observation_to_facts(SOURCE, data)
        self.assertIn({"relation": "byte-range", "terms": ["u1", "0", "<none>"]}, facts)

    def test_rejects_source_identity_mismatch(self):
        data = observation()
        data["source_id"] = "other"
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(SOURCE, data)

    def test_rejects_malformed_source_digest(self):
        source = dict(SOURCE, digest="not-a-digest")
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(source, observation())

    def test_rejects_duplicate_unit_ids(self):
        data = observation()
        data["units"][1]["id"] = "u1"
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(SOURCE, data)

    def test_rejects_dangling_relationships(self):
        data = observation()
        data["relationships"][0]["target_id"] = "missing"
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(SOURCE, data)

    def test_rejects_non_finite_feature_values(self):
        data = observation()
        data["units"][0]["features"]["edge_density"] = float("nan")
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(SOURCE, data)

    def test_rejects_reversed_byte_range(self):
        data = observation()
        data["units"][0]["provenance"]["byte_start"] = 10
        data["units"][0]["provenance"]["byte_end"] = 0
        with self.assertRaises(StructuralTokenError):
            observation_to_facts(SOURCE, data)

    def test_composes_structural_tokens_with_relational_reasoning(self):
        rules = RelationalModel((
            Rule("direct-reach", (Atom("linked", ("$x", "$y")),), Atom("reachable", ("$x", "$y"))),
            Rule("transitive-reach", (
                Atom("reachable", ("$x", "$y")),
                Atom("linked", ("$y", "$z")),
            ), Atom("reachable", ("$x", "$z"))),
            Rule("feature-description", (
                Atom("unit", ("$id", "$modality", "$kind")),
                Atom("feature", ("$id", "$feature", "$value")),
            ), Atom("described-by", ("$id", "$kind", "$feature", "$value"))),
        ), name="structural-reachability-and-description")
        graph = ModelGraph((
            ComponentSpec(
                "observe", "structural_observation", "1",
                (Port("source_ref", "json"), Port("observation", "json")),
                Port("facts", "facts"),
                {"schema": "structural-vision-observation.v1"},
            ),
            ComponentSpec(
                "reason", "relational_model", "1",
                (Port("facts", "facts"),), Port("inference", "json"),
                {"model": rules.manifest(), "model_fingerprint": rules.fingerprint, "max_rounds": 20},
            ),
        ), (Connection("observe", "reason", "facts"),), name="structural-observation-to-relational-reasoner")
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)
        result = graph.execute({
            "observe": {"source_ref": SOURCE, "observation": observation()},
        }, registry)
        inferred = result.outputs["reason"]["facts"]
        self.assertIn({"relation": "reachable", "terms": ["u1", "u3"]}, inferred)
        self.assertIn({
            "relation": "described-by",
            "terms": ["u3", "object", "confidence", float(0.875).hex()],
        }, inferred)
        self.assertEqual(len(result.receipts), 2)


if __name__ == "__main__":
    unittest.main()
