import unittest

from tempsynth.attention import select_attention_targets
from tempsynth.composition import ComponentSpec, CompositionError, EvaluatorRegistry, ModelGraph, Port
from tempsynth.adapters import register_core_evaluators


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.predictions = [
            {"target_id": "low", "residual": 0.1, "uncertainty": 0.2},
            {"target_id": "high", "residual": 0.8, "uncertainty": 0.2},
            {"target_id": "unknown", "residual": None, "uncertainty": 1.0},
        ]

    def test_ranks_residual_and_uncertainty(self):
        result = select_attention_targets(self.predictions, top_k=2)
        self.assertEqual([item["unit_id"] for item in result["targets"]], ["unknown", "high"])
        self.assertEqual(result["targets"][0]["reason"], "insufficient_context")
        self.assertEqual(result["targets"][1]["reason"], "high_structural_residual")

    def test_priority_formula_matches_structural_vision_policy(self):
        result = select_attention_targets(self.predictions, top_k=3)
        priorities = {item["unit_id"]: item["priority"] for item in result["targets"]}
        self.assertAlmostEqual(priorities["high"], 0.8)
        self.assertAlmostEqual(priorities["low"], 0.14375)
        self.assertAlmostEqual(priorities["unknown"], 1.0)

    def test_tie_breaking_is_deterministic(self):
        data = [
            {"target_id": "alpha", "residual": 0.5, "uncertainty": 0.5},
            {"target_id": "zeta", "residual": 0.5, "uncertainty": 0.5},
        ]
        self.assertEqual(
            [item["unit_id"] for item in select_attention_targets(data, 2)["targets"]],
            ["zeta", "alpha"],
        )

    def test_zero_budget_returns_no_targets(self):
        result = select_attention_targets(self.predictions, top_k=0)
        self.assertEqual(result["targets"], [])
        self.assertEqual(result["candidate_count"], 3)

    def test_rejects_duplicate_target_ids(self):
        with self.assertRaises(CompositionError):
            select_attention_targets([
                {"target_id": "same", "residual": 0.1, "uncertainty": 0.1},
                {"target_id": "same", "residual": 0.2, "uncertainty": 0.2},
            ])

    def test_rejects_invalid_uncertainty(self):
        with self.assertRaises(CompositionError):
            select_attention_targets([
                {"target_id": "x", "residual": 0.1, "uncertainty": 1.1},
            ])

    def test_rejects_negative_or_non_finite_residual(self):
        for residual in (-0.1, float("inf")):
            with self.subTest(residual=residual):
                with self.assertRaises(CompositionError):
                    select_attention_targets([
                        {"target_id": "x", "residual": residual, "uncertainty": 0.2},
                    ])

    def test_attention_runs_as_a_versioned_graph_component(self):
        component = ComponentSpec(
            "attention", "structural_attention", "1",
            (Port("predictions", "json"),), Port("plan", "json"),
            {"top_k": 1},
        )
        graph = ModelGraph((component,))
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)
        result = graph.execute({"attention": {"predictions": self.predictions}}, registry)
        self.assertEqual(result.outputs["attention"]["targets"][0]["unit_id"], "unknown")
        self.assertEqual(result.receipts[0].evaluator_id, "structural_attention")


if __name__ == "__main__":
    unittest.main()
