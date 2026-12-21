"""Demonstrate train-diagnostic and validation/challenge-gated model selection."""
from tempsynth import (
    CandidateProposal, ComponentSpec, DatasetPartition, EvaluatorRegistry,
    ExperimentCase, ExperimentDataset, ExecutionContext, ModelGraph,
    PartitionedSynthesisLab, Port, SynthesisLab, SynthesisPolicy,
)


def context(split):
    return ExecutionContext(
        source_refs=({
            "source_id": f"fixture://partition-demo/{split}",
            "revision": 1,
            "digest": {"train": "a", "validation": "b", "challenge": "c"}[split] * 64,
            "scope": f"demo-{split}",
            "provenance": "executable-demo",
        },),
        ground={"ground_id": "integer-double", "revision": 1, "digest": "d" * 64},
        intention={
            "intention_id": "double", "revision": 1, "task": "double integer input",
            "actions": ["evaluate"], "required_predicates": ["exact-output"],
        },
        resource_budget={"max_result_bytes": 10000},
    )


def candidate():
    component = ComponentSpec(
        "predict", "piecewise", "1", (Port("x", "number"),),
        Port("y", "number"), {"cutoff": 5},
    )
    graph = ModelGraph((component,), name="piecewise-candidate")
    return CandidateProposal(
        "piecewise", graph, "predict",
        "Correct on the declared train/validation values but fails the held-out challenge.",
    )


def main():
    registry = EvaluatorRegistry()
    registry.register(
        "piecewise", "1",
        lambda config, inputs: (
            inputs["x"] * 2 if inputs["x"] <= config["cutoff"]
            else inputs["x"] * 3
        ),
    )
    dataset = ExperimentDataset(
        DatasetPartition("train", "train", context("train"), (
            ExperimentCase("train-1", {"predict": {"x": 1}}),
        )),
        DatasetPartition("validation", "validation", context("validation"), (
            ExperimentCase("validation-2", {"predict": {"x": 2}}),
        )),
        DatasetPartition("challenge", "challenge", context("challenge"), (
            ExperimentCase("challenge-11", {"predict": {"x": 11}}, critical=True),
        )),
    )
    lab = PartitionedSynthesisLab(SynthesisLab(
        registry,
        lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="independent-double",
        oracle_version="1",
    ))
    result = lab.run(
        "held-out-demo", dataset, (candidate(),),
        policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
    )
    report = result.candidates[0]
    print("train_accuracy_ppm:", report.train_accuracy_ppm)
    print("validation_accuracy_ppm:", report.validation_accuracy_ppm)
    print("challenge_accuracy_ppm:", report.challenge_accuracy_ppm)
    print("accepted:", report.accepted)
    print("promoted_candidate_id:", result.promoted_candidate_id)
    print("run_verified:", result.verify())


if __name__ == "__main__":
    main()
