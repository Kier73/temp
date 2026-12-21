import unittest

from tempsynth import (
    CandidateProposal, ComponentSpec, EvaluatorRegistry, ExperimentCase,
    ExecutionContext, ModelGraph, Port, SynthesisLab, SynthesisPolicy,
)
from tempsynth.datasets import (
    DatasetError, DatasetPartition, ExperimentDataset, PartitionedSynthesisLab,
)


def context(split):
    return ExecutionContext(
        source_refs=({
            "source_id": f"fixture://dataset/{split}",
            "revision": 1,
            "digest": ({"train": "a", "validation": "b", "challenge": "c"}[split]) * 64,
            "scope": f"synthetic-{split}",
            "provenance": "partitioned-evaluation-test",
        },),
        ground={"ground_id": "integer-domain", "revision": 1, "digest": "d" * 64},
        intention={
            "intention_id": "double-input", "revision": 1,
            "task": "double integer input",
            "actions": ["evaluate"], "required_predicates": ["exact-output"],
        },
        resource_budget={"max_result_bytes": 10000},
    )


def make_dataset(train_value=1, validation_value=2, challenge_value=3):
    return ExperimentDataset(
        DatasetPartition(
            "split-train", "train", context("train"),
            (ExperimentCase("train-case", {"predict": {"x": train_value}}),),
        ),
        DatasetPartition(
            "split-validation", "validation", context("validation"),
            (ExperimentCase("validation-case", {"predict": {"x": validation_value}}),),
        ),
        DatasetPartition(
            "split-challenge", "challenge", context("challenge"),
            (ExperimentCase("challenge-case", {"predict": {"x": challenge_value}}, critical=True),),
        ),
    )


def proposal(evaluator="affine", config=None, candidate_id="exact"):
    component = ComponentSpec(
        "predict", evaluator, "1", (Port("x", "number"),),
        Port("y", "number"), config or {"scale": 2, "bias": 0},
    )
    return CandidateProposal(
        candidate_id, ModelGraph((component,), name=f"dataset-{candidate_id}"),
        "predict", "partitioned evaluation fixture",
    )


def make_lab():
    registry = EvaluatorRegistry()
    registry.register(
        "affine", "1",
        lambda config, inputs: config["scale"] * inputs["x"] + config["bias"],
    )
    registry.register(
        "piecewise", "1",
        lambda config, inputs: (
            inputs["x"] * 2 if inputs["x"] <= config["cutoff"]
            else inputs["x"] * 3
        ),
    )
    registry.register(
        "single-exception", "1",
        lambda config, inputs: (
            inputs["x"] * 3 if inputs["x"] == config["exception_value"]
            else inputs["x"] * 2
        ),
    )
    return PartitionedSynthesisLab(SynthesisLab(
        registry,
        lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="independent-integer-double",
        oracle_version="1",
    ))


class PartitionedDatasetTests(unittest.TestCase):
    def test_dataset_fingerprint_binds_sources_ground_intention_and_cases(self):
        first = make_dataset()
        second = make_dataset(challenge_value=4)
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.fingerprint), 64)

    def test_rejects_case_id_leakage_between_partitions(self):
        with self.assertRaises(DatasetError):
            ExperimentDataset(
                DatasetPartition("tr", "train", context("train"), (
                    ExperimentCase("same", {"predict": {"x": 1}}),
                )),
                DatasetPartition("va", "validation", context("validation"), (
                    ExperimentCase("same", {"predict": {"x": 2}}),
                )),
                DatasetPartition("ch", "challenge", context("challenge"), (
                    ExperimentCase("challenge", {"predict": {"x": 3}}),
                )),
            )

    def test_rejects_identical_input_leakage_with_different_ids(self):
        with self.assertRaises(DatasetError):
            ExperimentDataset(
                DatasetPartition("tr", "train", context("train"), (
                    ExperimentCase("train", {"predict": {"x": 1}}),
                )),
                DatasetPartition("va", "validation", context("validation"), (
                    ExperimentCase("validation", {"predict": {"x": 1}}),
                )),
                DatasetPartition("ch", "challenge", context("challenge"), (
                    ExperimentCase("challenge", {"predict": {"x": 3}}),
                )),
            )

    def test_rejects_partition_without_source_provenance(self):
        original = context("train")
        unbound = ExecutionContext(
            source_refs=(), ground=original.ground, intention=original.intention,
            resource_budget=original.resource_budget,
        )
        with self.assertRaises(DatasetError):
            DatasetPartition(
                "unbound", "train", unbound,
                (ExperimentCase("case", {"predict": {"x": 1}}),),
            )

    def test_requires_same_ground_across_partitions(self):
        changed = ExecutionContext(
            source_refs=context("validation").source_refs,
            ground={"ground_id": "other-ground", "revision": 1, "digest": "e" * 64},
            intention=context("validation").intention,
            resource_budget={"max_result_bytes": 10000},
        )
        with self.assertRaises(DatasetError):
            ExperimentDataset(
                DatasetPartition("tr", "train", context("train"), (
                    ExperimentCase("t", {"predict": {"x": 1}}),
                )),
                DatasetPartition("va", "validation", changed, (
                    ExperimentCase("v", {"predict": {"x": 2}}),
                )),
                DatasetPartition("ch", "challenge", context("challenge"), (
                    ExperimentCase("c", {"predict": {"x": 3}}),
                )),
            )

    def test_requires_same_intention_across_partitions(self):
        original = context("challenge")
        changed = ExecutionContext(
            source_refs=original.source_refs,
            ground=original.ground,
            intention={
                "intention_id": "different", "revision": 1,
                "task": "different task", "actions": ["evaluate"],
                "required_predicates": ["exact-output"],
            },
            resource_budget=original.resource_budget,
        )
        with self.assertRaises(DatasetError):
            ExperimentDataset(
                DatasetPartition("tr", "train", context("train"), (
                    ExperimentCase("t", {"predict": {"x": 1}}),
                )),
                DatasetPartition("va", "validation", context("validation"), (
                    ExperimentCase("v", {"predict": {"x": 2}}),
                )),
                DatasetPartition("ch", "challenge", changed, (
                    ExperimentCase("c", {"predict": {"x": 3}}),
                )),
            )

    def test_exact_candidate_promoted_only_after_validation_and_challenge(self):
        result = make_lab().run(
            "partitioned-task", make_dataset(),
            (proposal(), proposal(config={"scale": 3, "bias": 0}, candidate_id="wrong")),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        self.assertEqual(result.promoted_candidate_id, "exact")
        exact = next(item for item in result.candidates if item.candidate_id == "exact")
        self.assertEqual(exact.train_accuracy_ppm, 1_000_000)
        self.assertEqual(exact.validation_accuracy_ppm, 1_000_000)
        self.assertEqual(exact.challenge_accuracy_ppm, 1_000_000)
        self.assertTrue(result.verify())

    def test_train_success_cannot_override_challenge_failure(self):
        candidate = proposal(
            evaluator="piecewise",
            config={"cutoff": 5},
            candidate_id="overfit",
        )
        result = make_lab().run(
            "challenge-gate",
            make_dataset(train_value=1, validation_value=2, challenge_value=11),
            (candidate,),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        report = result.candidates[0]
        self.assertEqual(report.train_accuracy_ppm, 1_000_000)
        self.assertEqual(report.validation_accuracy_ppm, 1_000_000)
        self.assertEqual(report.challenge_accuracy_ppm, 0)
        self.assertFalse(report.accepted)
        self.assertIsNone(result.promoted_candidate_id)
        self.assertTrue(any(item.startswith("challenge:") for item in report.rejection_reasons))

    def test_train_metrics_are_diagnostic_not_promotion_gate(self):
        candidate = proposal(
            evaluator="single-exception",
            config={"exception_value": 1},
            candidate_id="train-failure",
        )
        result = make_lab().run(
            "train-diagnostic",
            make_dataset(train_value=1, validation_value=2, challenge_value=3),
            (candidate,),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        report = result.candidates[0]
        self.assertEqual(report.train_accuracy_ppm, 0)
        self.assertEqual(report.validation_accuracy_ppm, 1_000_000)
        self.assertEqual(report.challenge_accuracy_ppm, 1_000_000)
        self.assertTrue(report.accepted)
        self.assertEqual(result.promoted_candidate_id, "train-failure")

    def test_partition_runs_keep_separate_context_digests(self):
        result = make_lab().run(
            "contexts", make_dataset(), (proposal(),),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        self.assertNotEqual(result.train_run.context_digest, result.validation_run.context_digest)
        self.assertNotEqual(result.validation_run.context_digest, result.challenge_run.context_digest)


if __name__ == "__main__":
    unittest.main()
