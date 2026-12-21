import unittest

from tempsynth import CandidateProposal, ComponentSpec, ModelGraph, Port
from tempsynth.cegis import Counterexample
from tempsynth.evolution import AddComponent
from tempsynth.recipes import (
    DeterministicMutationPlanner, FailureSignature, MutationRecipe, RecipeError,
)


def base():
    component = ComponentSpec(
        "predict", "identity", "1", (Port("x", "number"),),
        Port("y", "number"), {},
    )
    return CandidateProposal("base", ModelGraph((component,)), "predict", "base")


def failure(*, critical=True, observed="b" * 64):
    return Counterexample(
        "candidate", "a" * 64, "case-1", "c" * 64, "d" * 64,
        observed, critical, 0,
    )


class MutationRecipeTests(unittest.TestCase):
    def test_signature_is_typed_and_distinguishes_missing_output(self):
        self.assertEqual(
            FailureSignature.from_counterexample(failure()).key,
            "critical-mismatched-output",
        )
        self.assertEqual(
            FailureSignature.from_counterexample(failure(observed=None)).key,
            "critical-missing-output",
        )

    def test_matching_recipe_emits_deterministic_lineaged_proposal(self):
        extra = ComponentSpec(
            "probe", "identity", "1", (Port("x", "number"),),
            Port("y", "number"), {},
        )
        recipe = MutationRecipe(
            "add-probe",
            FailureSignature(critical=True, observed_missing=False),
            (AddComponent(extra),),
        )
        planner = DeterministicMutationPlanner((recipe,))
        first = planner.propose(base(), (failure(),))
        second = planner.propose(base(), (failure(),))
        self.assertEqual(\n            [(item.candidate_id, item.fingerprint) for item in first],\n            [(item.candidate_id, item.fingerprint) for item in second],\n        )
        self.assertEqual(first[0].candidate_id, "recipe-add-probe-0001")
        self.assertEqual(first[0].parent_graph_fingerprint, base().graph.fingerprint)
        self.assertEqual(len(first[0].graph.components), 2)

    def test_unmatched_signature_emits_no_proposal(self):
        recipe = MutationRecipe(
            "missing-only", FailureSignature(True, True),
            (AddComponent(ComponentSpec(
                "probe", "identity", "1", (Port("x", "number"),),
                Port("y", "number"), {},
            )),),
        )
        self.assertEqual(
            DeterministicMutationPlanner((recipe,)).propose(base(), (failure(),)),
            (),
        )

    def test_recipe_book_rejects_duplicate_ids_and_budget_overflow(self):
        recipe = MutationRecipe(
            "same", FailureSignature(True, False),
            (AddComponent(ComponentSpec(
                "probe", "identity", "1", (Port("x", "number"),),
                Port("y", "number"), {},
            )),),
        )
        with self.assertRaises(RecipeError):
            DeterministicMutationPlanner((recipe, recipe))
        with self.assertRaises(RecipeError):
            DeterministicMutationPlanner((), max_recipes=0)


if __name__ == "__main__":
    unittest.main()
