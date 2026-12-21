import unittest

from tempsynth import (
    CandidateProposal, ComponentSpec, ConfigMutation, ModelGraph, Port,
    SearchError, enumerate_candidates,
)


def base_candidate():
    graph = ModelGraph((
        ComponentSpec(
            "predict", "affine", "1", (Port("x", "number"),),
            Port("y", "number"), {"scale": 1, "bias": 0},
        ),
    ), name="search-base")
    return CandidateProposal("base", graph, "predict", "fixed seed model")


class BoundedSearchTests(unittest.TestCase):
    def test_enumerates_complete_cartesian_grid(self):
        base = base_candidate()
        candidates = enumerate_candidates(
            base,
            (
                ConfigMutation("predict", "scale", (1, 2, 3)),
                ConfigMutation("predict", "bias", (0, 1)),
            ),
            max_candidates=6,
        )
        self.assertEqual(len(candidates), 6)
        self.assertEqual(
            [item.candidate_id for item in candidates],
            [f"grid-{i:04d}" for i in range(1, 7)],
        )

    def test_search_is_deterministic(self):
        base = base_candidate()
        mutations = (ConfigMutation("predict", "scale", (2, 3)),)
        first = enumerate_candidates(base, mutations)
        second = enumerate_candidates(base, mutations)
        self.assertEqual(
            [item.fingerprint for item in first],
            [item.fingerprint for item in second],
        )

    def test_candidates_preserve_parent_identity_and_target(self):
        base = base_candidate()
        candidates = enumerate_candidates(
            base, (ConfigMutation("predict", "scale", (2,)),)
        )
        self.assertEqual(candidates[0].parent_graph_fingerprint, base.graph.fingerprint)
        self.assertEqual(candidates[0].output_component, "predict")
        self.assertEqual(candidates[0].graph.components[0].revision, 2)

    def test_candidate_artifacts_round_trip(self):
        candidates = enumerate_candidates(
            base_candidate(), (ConfigMutation("predict", "scale", (2,)),)
        )
        restored = ModelGraph.deserialize(candidates[0].graph.serialize())
        self.assertEqual(restored.fingerprint, candidates[0].graph.fingerprint)

    def test_rejects_search_larger_than_budget_before_enumeration(self):
        with self.assertRaises(SearchError):
            enumerate_candidates(
                base_candidate(),
                (ConfigMutation("predict", "scale", tuple(range(10))),),
                max_candidates=9,
            )

    def test_rejects_unknown_component(self):
        with self.assertRaises(SearchError):
            enumerate_candidates(
                base_candidate(), (ConfigMutation("missing", "scale", (2,)),)
            )

    def test_rejects_unknown_config_key(self):
        with self.assertRaises(SearchError):
            enumerate_candidates(
                base_candidate(), (ConfigMutation("predict", "unknown", (2,)),)
            )

    def test_rejects_duplicate_mutation_dimension(self):
        with self.assertRaises(SearchError):
            enumerate_candidates(
                base_candidate(),
                (
                    ConfigMutation("predict", "scale", (2,)),
                    ConfigMutation("predict", "scale", (3,)),
                ),
            )

    def test_rejects_duplicate_values(self):
        with self.assertRaises(SearchError):
            ConfigMutation("predict", "scale", (2, 2))

    def test_rejects_non_json_mutation_value(self):
        with self.assertRaises(SearchError):
            ConfigMutation("predict", "scale", (object(),))

    def test_rejects_invalid_budget(self):
        with self.assertRaises(SearchError):
            enumerate_candidates(
                base_candidate(),
                (ConfigMutation("predict", "scale", (2,)),),
                max_candidates=0,
            )


if __name__ == "__main__":
    unittest.main()
