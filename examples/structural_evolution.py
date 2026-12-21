"""Demonstrate structural variants and measured Pareto selection."""
from tempsynth import (
    AddComponent, CandidateProposal, ComponentSpec, Connection, EvaluatorRegistry,
    ExperimentCase, ModelGraph, Port, SynthesisLab, SynthesisPolicy,
    apply_structural_mutations, benchmark_candidate, build_pareto_frontier,
)


def affine(component_id, scale, bias=0):
    return ComponentSpec(
        component_id, "affine", "1", (Port("x", "number"),),
        Port("y", "number"), {"scale": scale, "bias": bias},
    )


def main():
    registry = EvaluatorRegistry()
    registry.register(
        "affine", "1",
        lambda config, inputs: config["scale"] * inputs["x"] + config["bias"],
    )
    seed = CandidateProposal(
        "manual-double",
        ModelGraph((affine("predict", 2),), name="manual-double"),
        "predict",
        "Exact manually specified integer doubling.",
    )
    variants = apply_structural_mutations(
        seed,
        (AddComponent(
            affine("unused-expert", 1),
            (Connection("predict", "unused-expert", "x"),),
        ),),
        candidate_prefix="morph",
    )
    proposals = (
        CandidateProposal(
            "manual-double", seed.graph, "predict", "Unchanged reference architecture.",
        ),
        variants[0],
    )
    cases = (
        ExperimentCase("zero", {"predict": {"x": 0}}, critical=True),
        ExperimentCase("one", {"predict": {"x": 1}}, critical=True),
        ExperimentCase("negative", {"predict": {"x": -5}}),
        ExperimentCase("large", {"predict": {"x": 100}}),
    )
    lab = SynthesisLab(
        registry,
        lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="independent-integer-double",
        oracle_version="1",
    )
    run = lab.run(
        "structural-morphogenesis-demo",
        cases,
        proposals,
        policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
    )
    measurements = tuple(
        benchmark_candidate(
            proposal,
            cases,
            registry,
            measurement_id=f"local-{proposal.candidate_id}-001",
            information_retention=lambda candidate, fixtures: 1_000_000,
            warmup_runs=2,
            repetitions=7,
        )
        for proposal in proposals
    )
    frontier = build_pareto_frontier(run.reports, proposals, measurements)
    print("oracle:", run.oracle_id, run.oracle_version)
    for report in run.reports:
        print("candidate:", report.candidate_id, "accuracy_ppm:", report.accuracy_ppm)
    print("frontier:", [point.candidate_id for point in frontier.points])
    print("dominated:", list(frontier.dominated_candidate_ids))
    print("excluded:", list(frontier.excluded_candidate_ids))
    print("frontier_digest:", frontier.frontier_digest)


if __name__ == "__main__":
    main()
