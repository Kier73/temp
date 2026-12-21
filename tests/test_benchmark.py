import unittest

from tempsynth import (
    CandidateProposal, ComponentSpec, EvaluatorRegistry, ExperimentCase,
    ModelGraph, Port, benchmark_candidate,
)
from tempsynth.evolution import EvolutionError


class CandidateBenchmarkTests(unittest.TestCase):
    def setUp(self):
        component = ComponentSpec(
            "predict", "affine", "1", (Port("x", "number"),),
            Port("y", "number"), {"scale": 2, "bias": 0},
        )
        self.proposal = CandidateProposal(
            "double", ModelGraph((component,)), "predict", "exact integer doubling",
        )
        self.cases = (
            ExperimentCase("zero", {"predict": {"x": 0}}),
            ExperimentCase("two", {"predict": {"x": 2}}),
        )
        self.registry = EvaluatorRegistry()
        self.registry.register(
            "affine", "1",
            lambda config, inputs: config["scale"] * inputs["x"] + config["bias"],
        )

    def test_returns_provenance_bound_measurement(self):
        result = benchmark_candidate(
            self.proposal, self.cases, self.registry,
            measurement_id="measurement-001",
            information_retention=lambda proposal, cases: 1_000_000,
            warmup_runs=0, repetitions=2,
        )
        self.assertEqual(result.candidate_id, "double")
        self.assertGreater(result.latency_ns, 0)
        self.assertGreater(result.peak_memory_bytes, 0)
        self.assertGreater(result.recovery_cost_bytes, 0)
        self.assertEqual(result.information_retained_ppm, 1_000_000)
        self.assertEqual(len(result.environment_digest), 64)
        self.assertIn("tracemalloc", result.method)

    def test_requires_task_specific_information_retention_oracle(self):
        with self.assertRaises(EvolutionError):
            benchmark_candidate(
                self.proposal, self.cases, self.registry,
                measurement_id="measurement-002",
                information_retention=None,
                warmup_runs=0, repetitions=1,
            )

    def test_rejects_invalid_information_retention_result(self):
        with self.assertRaises(EvolutionError):
            benchmark_candidate(
                self.proposal, self.cases, self.registry,
                measurement_id="measurement-003",
                information_retention=lambda proposal, cases: -1,
                warmup_runs=0, repetitions=1,
            )

    def test_rejects_unbounded_repetition_request(self):
        with self.assertRaises(EvolutionError):
            benchmark_candidate(
                self.proposal, self.cases, self.registry,
                measurement_id="measurement-004",
                information_retention=lambda proposal, cases: 500_000,
                warmup_runs=0, repetitions=1001,
            )


if __name__ == "__main__":
    unittest.main()
