import unittest

from tempsynth import (
    CandidateProposal, ComponentSpec, EvaluatorRegistry, ExperimentCase,
    ModelGraph, Port, SynthesisLab, SynthesisPolicy,
)
from tempsynth.cegis import CEGISError, CounterexampleGuidedEvolution


def affine(component_id, scale):
    return ComponentSpec(
        component_id, "affine", "1", (Port("x", "number"),),
        Port("y", "number"), {"scale": scale, "bias": 0},
    )


def proposal(candidate_id, scale, parent=None):
    graph = ModelGraph((affine("predict", scale),), name=f"affine-{scale}")
    return CandidateProposal(
        candidate_id, graph, "predict", "explicit affine hypothesis", parent
    )


def lab():
    registry = EvaluatorRegistry()
    registry.register(
        "affine", "1",
        lambda config, inputs: config["scale"] * inputs["x"] + config["bias"],
    )
    return SynthesisLab(
        registry,
        lambda case: case.external_inputs["predict"]["x"] * 2,
        oracle_id="independent-double", oracle_version="1",
    )


class CEGISTests(unittest.TestCase):
    def test_counterexample_guides_child_to_accepted_model(self):
        initial = proposal("initial", 1)
        cases = (
            ExperimentCase("zero", {"predict": {"x": 0}}, critical=True),
            ExperimentCase("one", {"predict": {"x": 1}}, critical=True),
            ExperimentCase("negative", {"predict": {"x": -3}}),
        )
        generated = []

        def propose(parent, counterexamples, round_index):
            generated.extend(counterexamples)
            self.assertEqual(parent.candidate_id, "initial")
            self.assertTrue(any(item.case_id == "one" for item in counterexamples))
            return (proposal(
                "corrected", 2, parent.graph.fingerprint
            ),)

        controller = CounterexampleGuidedEvolution(
            lab(), propose, lambda candidate, report, index: (),
            max_rounds=3,
        )
        result = controller.run(
            "affine-task", initial, cases,
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000),
        )
        self.assertTrue(result.verify())
        self.assertEqual(result.accepted_candidate_id, "corrected")
        self.assertEqual(result.termination_reason, "candidate_accepted")
        self.assertEqual(len(result.rounds), 2)
        self.assertGreaterEqual(len(generated), 1)

    def test_challenge_cases_expand_after_failed_round(self):
        initial = proposal("initial", 1)
        cases = (ExperimentCase("zero", {"predict": {"x": 0}}),)
        extra = ExperimentCase(
            "held-out-one", {"predict": {"x": 1}}, critical=True
        )

        def propose(parent, counterexamples, round_index):
            return (proposal("still-wrong", 1, parent.graph.fingerprint),)

        controller = CounterexampleGuidedEvolution(
            lab(), propose,
            lambda candidate, report, index: (extra,),
            max_rounds=2,
        )
        result = controller.run("expand", initial, cases)
        self.assertTrue(result.verify())
        self.assertEqual(len(result.rounds), 2)
        self.assertEqual(
            result.rounds[1].run.reports[0].case_count, 2
        )
        self.assertEqual(result.termination_reason, "round_budget_exhausted")

    def test_rejects_child_without_parent_lineage(self):
        initial = proposal("initial", 1)
        controller = CounterexampleGuidedEvolution(
            lab(),
            lambda parent, errors, index: (proposal("orphan", 2),),
            lambda candidate, report, index: (),
            max_rounds=2,
        )
        with self.assertRaises(CEGISError):
            controller.run(
                "lineage", initial,
                (ExperimentCase("one", {"predict": {"x": 1}}),),
            )

    def test_candidate_budget_is_enforced(self):
        with self.assertRaises(CEGISError):
            CounterexampleGuidedEvolution(
                lab(), lambda *args: (), lambda *args: (),
                max_candidates_per_round=0,
            )


if __name__ == "__main__":
    unittest.main()
