"""Demonstrate proposal, independent challenge, evaluation and promotion."""
from tempsynth import (
    CandidateProposal, ComponentSpec, EvaluatorRegistry, ExperimentCase,
    ModelGraph, Port, SynthesisLab, SynthesisPolicy,
)


def candidate(candidate_id, scale, rationale):
    graph = ModelGraph((
        ComponentSpec(
            "predict", "affine", "1",
            (Port("x", "number"),), Port("y", "number"),
            {"scale": scale, "bias": 0},
        ),
    ), name=f"{candidate_id}-model")
    return CandidateProposal(candidate_id, graph, "predict", rationale)


if __name__ == "__main__":
    registry = EvaluatorRegistry()
    registry.register(
        "affine", "1",
        lambda config, inputs: inputs["x"] * config["scale"] + config["bias"],
    )
    cases = (
        ExperimentCase("zero", {"predict": {"x": 0}}, critical=True),
        ExperimentCase("positive", {"predict": {"x": 7}}, critical=True),
        ExperimentCase("negative", {"predict": {"x": -4}}),
        ExperimentCase("held-out-large", {"predict": {"x": 101}}),
    )
    # The reference is separate from the candidate graph and evaluator.
    lab = SynthesisLab(
        registry,
        lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="integer-doubling-reference",
        oracle_version="1",
    )
    run = lab.run(
        "integer-doubling-demo",
        cases,
        (
            candidate("identity", 1, "Baseline: preserve input."),
            candidate("double", 2, "Hypothesis: exact doubling is affine."),
            candidate("triple", 3, "Adversarial alternative."),
        ),
        baseline=candidate("baseline", 1, "Frozen comparison candidate."),
        policy=SynthesisPolicy(
            min_accuracy_ppm=1_000_000,
            min_improvement_ppm=1,
            max_critical_failures=0,
        ),
    )
    print(f"run_sha256={run.run_digest}")
    print(f"promoted_candidate={run.promoted_candidate_id}")
    for report in run.reports:
        print(
            f"{report.candidate_id}: accuracy_ppm={report.accuracy_ppm}, "
            f"critical_failures={report.critical_failures}, "
            f"accepted={report.accepted}, reasons={list(report.rejection_reasons)}"
        )
