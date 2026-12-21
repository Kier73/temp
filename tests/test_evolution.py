import unittest

from tempsynth import (
    AddComponent, CandidateProposal, ComponentSpec, Connection,
    EvaluatorRegistry, ExperimentCase, ModelGraph, Port, SynthesisLab,
    apply_structural_mutations, register_core_evaluators,
)
from tempsynth.evolution import (
    EvolutionError, RemoveComponent, RewireConnection, ResourceMeasurement,
    build_pareto_frontier, dominates,
)


def affine_component(component_id, scale, bias=0):
    return ComponentSpec(
        component_id, "affine", "1", (Port("x", "number"),),
        Port("y", "number"), {"scale": scale, "bias": bias},
    )


def base():
    graph = ModelGraph((affine_component("predict", 2),), name="evolution-base")
    return CandidateProposal("base", graph, "predict", "manual affine reference")


def lab():
    registry = EvaluatorRegistry()
    registry.register(
        "affine", "1",
        lambda config, inputs: config["scale"] * inputs["x"] + config["bias"],
    )
    return SynthesisLab(
        registry, lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="independent-double", oracle_version="1",
    )


def cases():
    return (
        ExperimentCase("zero", {"predict": {"x": 0}}, critical=True),
        ExperimentCase("one", {"predict": {"x": 1}}, critical=True),
        ExperimentCase("negative", {"predict": {"x": -3}}),
        ExperimentCase("large", {"predict": {"x": 100}}),
    )


def measurement(candidate_id, *, latency=100, memory=1000, info=1_000_000, recovery=100):
    return ResourceMeasurement(
        candidate_id=candidate_id,
        measurement_id=f"measure-{candidate_id}",
        environment_digest="a" * 64,
        method="isolated-repeat-median-v1",
        latency_ns=latency,
        peak_memory_bytes=memory,
        information_retained_ppm=info,
        recovery_cost_bytes=recovery,
    )


class StructuralEvolutionTests(unittest.TestCase):
    def test_add_component_creates_lineaged_graph_variant(self):
        proposal = apply_structural_mutations(
            base(),
            (AddComponent(affine_component("expert", 1)),),
        )[0]
        self.assertEqual(len(proposal.graph.components), 2)
        self.assertEqual(proposal.parent_graph_fingerprint, base().graph.fingerprint)
        self.assertEqual(proposal.output_component, "predict")

    def test_remove_disconnected_leaf_component(self):
        parent = CandidateProposal(
            "parent",
            ModelGraph(
                (affine_component("predict", 2), affine_component("unused", 1)),
                name="with-unused",
            ),
            "predict", "unused component baseline",
        )
        child = apply_structural_mutations(
            parent, (RemoveComponent("unused"),)
        )[0]
        self.assertEqual([item.component_id for item in child.graph.components], ["predict"])

    def test_rejects_removing_component_with_dependents(self):
        left = affine_component("left", 2)
        join = ComponentSpec(
            "join", "sum", "1",
            (Port("a", "number"), Port("b", "number")),
            Port("y", "number"), {},
        )
        graph = ModelGraph(
            (left, affine_component("right", 1), join),
            (Connection("left", "join", "a"), Connection("right", "join", "b")),
        )
        proposal = CandidateProposal("parent", graph, "join", "two-input sum")
        with self.assertRaises(EvolutionError):
            apply_structural_mutations(proposal, (RemoveComponent("left"),))

    def test_rewire_preserves_target_port_and_validates_graph(self):
        join = ComponentSpec(
            "join", "sum", "1",
            (Port("a", "number"), Port("b", "number")),
            Port("y", "number"), {},
        )
        edge = Connection("left", "join", "a")
        graph = ModelGraph(
            (affine_component("left", 1), affine_component("right", 2), join),
            (edge, Connection("right", "join", "b")),
        )
        proposal = CandidateProposal("parent", graph, "join", "sum")
        child = apply_structural_mutations(
            proposal,
            (RewireConnection(edge, Connection("right", "join", "a")),),
        )[0]
        self.assertIn(Connection("right", "join", "a"), child.graph.connections)
        self.assertNotIn(edge, child.graph.connections)

    def test_rejects_type_invalid_rewire(self):
        text = ComponentSpec(
            "text", "text", "1", (Port("x", "text"),),
            Port("y", "text"), {},
        )
        join = ComponentSpec(
            "join", "sum", "1", (Port("a", "number"), Port("b", "number")),
            Port("y", "number"), {},
        )
        edge = Connection("left", "join", "a")
        graph = ModelGraph(
            (affine_component("left", 1), text, join),
            (edge,),
        )
        proposal = CandidateProposal("parent", graph, "join", "type test")
        with self.assertRaises(EvolutionError):
            apply_structural_mutations(
                proposal, (RewireConnection(edge, Connection("text", "join", "a")),)
            )

    def test_rejects_mutation_budget_overflow(self):
        with self.assertRaises(EvolutionError):
            apply_structural_mutations(
                base(), tuple(AddComponent(affine_component(f"x{i}", 1)) for i in range(2)),
                max_mutations=1,
            )

    def test_pareto_frontier_excludes_dominated_candidate(self):
        seed = base()
        bloated = apply_structural_mutations(
            seed,
            (AddComponent(
                affine_component("extra", 1),
                (Connection("predict", "extra", "x"),),
            ),),
        )[0]
        proposals = (
            CandidateProposal("lean", seed.graph, "predict", "lean exact"),
            CandidateProposal("bloated", bloated.graph, "predict", "larger exact"),
        )
        reports = lab().run(
            "pareto-test", cases(), proposals,
        ).reports
        frontier = build_pareto_frontier(
            reports, proposals,
            (
                measurement("lean", latency=10, memory=100, recovery=10),
                measurement("bloated", latency=20, memory=200, recovery=20),
            ),
        )
        self.assertEqual([item.candidate_id for item in frontier.points], ["lean"])
        self.assertEqual(frontier.dominated_candidate_ids, ("bloated",))
        self.assertTrue(frontier.verify())

    def test_tradeoff_candidates_both_remain_on_frontier(self):
        seed = base()
        proposals = (
            CandidateProposal("fast", seed.graph, "predict", "fast exact"),
            CandidateProposal("small-memory", seed.graph, "predict", "memory efficient exact"),
        )
        reports = lab().run("tradeoff", cases(), proposals).reports
        frontier = build_pareto_frontier(
            reports, proposals,
            (
                measurement("fast", latency=5, memory=200),
                measurement("small-memory", latency=10, memory=100),
            ),
        )
        self.assertEqual({item.candidate_id for item in frontier.points}, {"fast", "small-memory"})
        self.assertEqual(frontier.dominated_candidate_ids, ())

    def test_missing_measurement_is_excluded_not_guessed(self):
        proposal = base()
        report = lab().run("missing-measure", cases(), (proposal,)).reports
        frontier = build_pareto_frontier(report, (proposal,), ())
        self.assertEqual(frontier.points, ())
        self.assertEqual(frontier.excluded_candidate_ids, ("base",))

    def test_unaccepted_candidate_is_excluded_by_default(self):
        proposal = CandidateProposal(
            "wrong",
            ModelGraph((affine_component("predict", 9),)),
            "predict", "deliberately wrong",
        )
        report = lab().run("unaccepted", cases(), (proposal,)).reports
        frontier = build_pareto_frontier(
            report, (proposal,), (measurement("wrong"),)
        )
        self.assertEqual(frontier.excluded_candidate_ids, ("wrong",))

    def test_report_proposal_identity_mismatch_rejected(self):
        proposal = base()
        wrong = CandidateProposal(
            "base", ModelGraph((affine_component("predict", 3),)),
            "predict", "different graph",
        )
        report = lab().run("mismatch", cases(), (proposal,)).reports
        with self.assertRaises(EvolutionError):
            build_pareto_frontier(report, (wrong,), (measurement("base"),))

    def test_resource_measurement_units_and_ranges_validated(self):
        with self.assertRaises(EvolutionError):
            ResourceMeasurement("x", "m", "a" * 64, "method", -1, 1, 1_000_001, 0)

    def test_dominance_requires_at_least_one_strict_improvement(self):
        from tempsynth.evolution import ParetoPoint
        a = ParetoPoint("a", "a" * 64, 900_000, 1, 0, 100, 10, 100, 900_000, 10, "b" * 64)
        b = ParetoPoint("b", "b" * 64, 900_000, 1, 0, 100, 10, 100, 900_000, 10, "c" * 64)
        self.assertFalse(dominates(a, b))


if __name__ == "__main__":
    unittest.main()
