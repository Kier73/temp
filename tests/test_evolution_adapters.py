import unittest

from tempsynth import (
    CandidateProposal, CandidateReport, ComponentSpec, ExecutionContext,
    ModelGraph, Port,
)
from tempsynth.cegis import Counterexample
from tempsynth.evolution import AddComponent
from tempsynth.evolution_adapters import (
    EvolutionAdapterError, ObserverChallengeSource, RecipeProposalSource,
)
from tempsynth.recipes import DeterministicMutationPlanner, FailureSignature, MutationRecipe


def proposal():
    graph = ModelGraph((ComponentSpec(
        "predict", "identity", "1", (Port("x", "number"),),
        Port("y", "number"), {},
    ),))
    return CandidateProposal("candidate", graph, "predict", "fixture")


def context():
    return ExecutionContext(
        source_refs=({
            "source_id": "fixture://observer", "revision": 1,
            "digest": "a" * 64, "scope": "test", "provenance": "unit-test",
        },),
        ground={"ground_id": "observer-ground", "revision": 1, "digest": "b" * 64},
        intention={
            "intention_id": "distinguish", "revision": 1,
            "task": "find a distinguishing action sequence",
            "actions": ["step"], "required_predicates": ["witness-or-unresolved"],
        },
        resource_budget={"max_result_bytes": 100000},
    )


def system():
    return {
        "schema": "tempsynth.partial-observer.v1",
        "system_id": "two-state-observer",
        "states": ["left", "right", "left-done", "right-done"],
        "actions": ["step"],
        "transitions": [
            {"state": "left", "action": "step", "next_state": "left-done"},
            {"state": "right", "action": "step", "next_state": "right-done"},
        ],
        "observations": {
            "left": {"frame": "same"},
            "right": {"frame": "same"},
            "left-done": {"frame": "L"},
            "right-done": {"frame": "R"},
        },
        "enabled_actions": {
            "left": ["step"], "right": ["step"],
            "left-done": [], "right-done": [],
        },
        "candidate_states": ["left", "right"],
        "pairs": [["left", "right"]],
    }


class EvolutionAdapterTests(unittest.TestCase):
    def test_recipe_source_is_directly_usable_as_cegis_proposal_callback(self):
        extra = ComponentSpec(
            "probe", "identity", "1", (Port("x", "number"),),
            Port("y", "number"), {},
        )
        planner = DeterministicMutationPlanner((MutationRecipe(
            "probe", FailureSignature(True, False), (AddComponent(extra),),
        ),))
        source = RecipeProposalSource(planner)
        failure = Counterexample(
            "candidate", "c" * 64, "case", "a" * 64, "b" * 64,
            "d" * 64, True, 0,
        )
        result = source(proposal(), (failure,), 1)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].parent_graph_fingerprint, proposal().graph.fingerprint)

    def test_observer_source_emits_candidate_specific_source_bound_challenges(self):
        source = ObserverChallengeSource(context(), (system(),))
        candidate = proposal()
        report = CandidateReport(
            candidate_id=candidate.candidate_id,
            candidate_fingerprint=candidate.fingerprint,
            graph_fingerprint=candidate.graph.fingerprint,
            output_component="predict", case_count=1,
            weighted_correct=0, weighted_total=1, accuracy_ppm=0,
            critical_failures=1, component_count=1, total_result_bytes=0,
            cases=(), accepted=False, rejection_reasons=("fixture",),
        )
        first = source(candidate, report, 0)
        second = source(candidate, report, 0)
        self.assertEqual(len(first), 1)
        self.assertEqual(first, second)
        self.assertEqual(first[0].case_id, "r0:candidate:two-state-observer:left:right")
        self.assertEqual(first[0].external_inputs["witness"]["system"]["system_id"], "two-state-observer")

    def test_observer_source_rejects_candidate_report_mismatch(self):
        candidate = proposal()
        report = CandidateReport(
            candidate_id="other", candidate_fingerprint="a" * 64,
            graph_fingerprint="b" * 64, output_component="predict",
            case_count=0, weighted_correct=0, weighted_total=0,
            accuracy_ppm=0, critical_failures=0, component_count=1,
            total_result_bytes=0, cases=(), accepted=False,
            rejection_reasons=(),
        )
        with self.assertRaises(EvolutionAdapterError):
            ObserverChallengeSource(context(), (system(),))(candidate, report, 0)


if __name__ == "__main__":
    unittest.main()
