import unittest

from tempsynth.composition import (
    ComponentSpec, EvaluatorRegistry, ExecutionContext, ModelGraph, Port,
)
from tempsynth.synthesis import (
    CandidateProposal, ExperimentCase, SynthesisError, SynthesisLab,
    SynthesisPolicy,
)


def graph_for(scale, *, bias=0):
    component = ComponentSpec(
        "predict", "affine", "1",
        (Port("x", "number"),), Port("y", "number"),
        {"scale": scale, "bias": bias},
    )
    return ModelGraph((component,), name=f"affine-{scale}-{bias}")


def context():
    return ExecutionContext(
        source_refs=({
            "source_id": "fixture://synthesis", "revision": 1,
            "digest": "a" * 64, "scope": "synthetic-known-answer",
            "provenance": "unit-test",
        },),
        ground={"ground_id": "integer-affine", "revision": 1, "digest": "b" * 64},
        intention={
            "intention_id": "double-input", "revision": 1,
            "task": "double every input",
            "actions": ["evaluate"], "required_predicates": ["exact-output"],
        },
        resource_budget={"max_result_bytes": 10000},
    )


class SynthesisLabTests(unittest.TestCase):
    def setUp(self):
        self.registry = EvaluatorRegistry()
        self.registry.register(
            "affine", "1",
            lambda config, inputs: inputs["x"] * config["scale"] + config["bias"],
        )
        self.cases = (
            ExperimentCase("zero", {"predict": {"x": 0}}, critical=True),
            ExperimentCase("one", {"predict": {"x": 1}}, critical=True),
            ExperimentCase("negative", {"predict": {"x": -3}}, weight=2),
            ExperimentCase("large", {"predict": {"x": 17}}),
        )
        self.lab = SynthesisLab(
            self.registry,
            lambda case: case.external_inputs["predict"]["x"] * 2,
            oracle_id="independent-integer-doubling",
            oracle_version="1",
        )

    def proposal(self, candidate_id, scale, bias=0):
        return CandidateProposal(
            candidate_id=candidate_id,
            graph=graph_for(scale, bias=bias),
            output_component="predict",
            rationale=f"explicit affine candidate scale={scale}, bias={bias}",
        )

    def test_exact_candidate_promoted_over_weak_baseline(self):
        result = self.lab.run(
            "integer-doubling-v1", self.cases,
            (self.proposal("exact", 2), self.proposal("wrong", 3)),
            baseline=self.proposal("baseline", 1),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000, min_improvement_ppm=1_000_000),
            context=context(),
        )
        self.assertEqual(result.promoted_candidate_id, "exact")
        self.assertEqual(result.context_digest, context().fingerprint)
        self.assertEqual(result.reports[0].candidate_id, "exact")
        self.assertEqual(result.reports[0].accuracy_ppm, 1_000_000)
        self.assertTrue(result.verify())

    def test_critical_counterexample_blocks_promotion(self):
        cases = self.cases + (
            ExperimentCase("adversarial", {"predict": {"x": 11}}, critical=True),
        )
        result = self.lab.run(
            "critical-gate", cases,
            (self.proposal("biased", 2, bias=1),),
            policy=SynthesisPolicy(min_accuracy_ppm=0, max_critical_failures=0),
        )
        report = result.reports[0]
        self.assertFalse(report.accepted)
        self.assertEqual(report.critical_failures, 4)
        self.assertIsNone(result.promoted_candidate_id)

    def test_insufficient_accuracy_is_rejected(self):
        result = self.lab.run(
            "accuracy-gate", self.cases, (self.proposal("wrong", 4),),
            policy=SynthesisPolicy(min_accuracy_ppm=750_000),
        )
        self.assertFalse(result.reports[0].accepted)
        self.assertIn("accuracy_below_threshold", result.reports[0].rejection_reasons)

    def test_baseline_improvement_is_required(self):
        result = self.lab.run(
            "baseline-gate", self.cases, (self.proposal("tie", 1),),
            baseline=self.proposal("baseline", 1),
            policy=SynthesisPolicy(min_accuracy_ppm=0, min_improvement_ppm=1),
        )
        self.assertFalse(result.reports[0].accepted)
        self.assertIn("insufficient_improvement_over_baseline", result.reports[0].rejection_reasons)

    def test_graph_artifact_round_trip_is_reported(self):
        result = self.lab.run(
            "round-trip", self.cases, (self.proposal("exact", 2),),
        )
        self.assertEqual(
            result.reports[0].graph_fingerprint,
            self.proposal("exact", 2).graph.fingerprint,
        )
        self.assertTrue(all(item.execution_receipt_digest for item in result.reports[0].cases))

    def test_reports_preserve_case_level_provenance(self):
        result = self.lab.run(
            "case-receipts", self.cases, (self.proposal("exact", 2),),
            context=context(),
        )
        receipt = result.reports[0].cases[0]
        self.assertEqual(receipt.case_id, "zero")
        self.assertEqual(len(receipt.input_digest), 64)
        self.assertEqual(len(receipt.reference_digest), 64)
        self.assertTrue(receipt.correct)
        self.assertTrue(receipt.critical)

    def test_candidate_failures_are_recorded_not_promoted(self):
        unknown = ComponentSpec(
            "predict", "missing", "1", (Port("x", "number"),),
            Port("y", "number"), {},
        )
        proposal = CandidateProposal(
            "missing-evaluator", ModelGraph((unknown,)), "predict",
            "deliberately unavailable evaluator",
        )
        result = self.lab.run(
            "runtime-failure", self.cases, (proposal,),
            policy=SynthesisPolicy(min_accuracy_ppm=0),
        )
        report = result.reports[0]
        self.assertEqual(report.accuracy_ppm, 0)
        self.assertIsNotNone(report.cases[0].error)
        self.assertIsNone(result.promoted_candidate_id)

    def test_duplicate_case_ids_rejected(self):
        duplicate = ExperimentCase("zero", {"predict": {"x": 9}})
        with self.assertRaises(SynthesisError):
            self.lab.run("duplicate-cases", (self.cases[0], duplicate), (self.proposal("p", 2),))

    def test_duplicate_candidate_ids_rejected(self):
        with self.assertRaises(SynthesisError):
            self.lab.run(
                "duplicate-candidates", self.cases,
                (self.proposal("same", 2), self.proposal("same", 3)),
            )

    def test_unknown_output_component_rejected_at_proposal(self):
        with self.assertRaises(SynthesisError):
            CandidateProposal("bad", graph_for(2), "missing", "bad output")

    def test_policy_rejects_out_of_range_accuracy(self):
        with self.assertRaises(SynthesisError):
            SynthesisPolicy(min_accuracy_ppm=1_000_001)

    def test_no_accepted_candidate_produces_no_promotion(self):
        result = self.lab.run(
            "no-promotion", self.cases, (self.proposal("wrong", 9),),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        self.assertIsNone(result.promoted_candidate_id)
        self.assertTrue(result.verify())


if __name__ == "__main__":
    unittest.main()
