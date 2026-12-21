"""Demonstrate bounded candidate generation and evidence-gated promotion."""
from tempsynth import (
    CandidateProposal, ComponentSpec, ConfigMutation, EvaluatorRegistry,
    ExperimentCase, ModelGraph, Port, SynthesisLab, SynthesisPolicy,
    enumerate_candidates,
)


def base_candidate():
    graph = ModelGraph((
        ComponentSpec(
            "predict", "affine", "1",
            (Port("x", "number"),), Port("y", "number"),
            {"scale": 1, "bias": 0},
        ),
    ), name="integer-model-seed")
    return CandidateProposal(
        "seed", graph, "predict", "Explicit affine seed for bounded search."
    )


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
    seed = base_candidate()
    proposals = enumerate_candidates(
        seed,
        (
            ConfigMutation("predict", "scale", (1, 2, 3)),
            ConfigMutation("predict", "bias", (0,)),
        ),
        candidate_prefix="affine-grid",
        max_candidates=3,
    )
    run = lab.run(
        "integer-doubling-demo",
        cases,
        proposals,
        baseline=seed,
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
