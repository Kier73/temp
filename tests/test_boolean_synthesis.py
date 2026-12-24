import itertools
import unittest

from tempsynth.boolean_synthesis import (
    ActiveBooleanInterpreterSynthesizer, AmbiguousModelError,
    BooleanSynthesisError, BooleanTransitionModel, NoConsistentModelError,
    enumerate_boolean_expressions, evaluate_boolean_expression,
)


def transition(state):
    x0, x1, x2 = state
    return (
        x0 ^ (x1 & x2),
        x1 ^ x0,
        1 - x2,
    )


class ActiveBooleanInterpreterSynthesisTests(unittest.TestCase):
    def setUp(self):
        self.library = enumerate_boolean_expressions(
            3, max_nodes=5,
            operators=("not", "and", "or", "xor"),
            max_expressions=512,
        )
        self.synthesizer = ActiveBooleanInterpreterSynthesizer(self.library)


    def test_action_conditioned_synthesis_supports_distinct_input_and_output_dimensions(self):
        def transition(bits):
            s0, s1, s2, action = bits
            return (s0 ^ action, s1 ^ (s0 & action), s2)

        library = enumerate_boolean_expressions(
            4, max_nodes=5, operators=("and", "xor"), max_expressions=4096,
        )
        observations = {
            state: transition(state)
            for state in itertools.product((0, 1), repeat=4)
        }
        model = ActiveBooleanInterpreterSynthesizer(library).synthesize(observations)

        self.assertEqual(model.input_dimension, 4)
        self.assertEqual(model.output_dimension, 3)
        for state in itertools.product((0, 1), repeat=4):
            self.assertEqual(model.predict(state), transition(state))
        restored = BooleanTransitionModel.from_dict(model.to_dict())
        self.assertEqual(restored.model_fingerprint, model.model_fingerprint)
        self.assertEqual(restored.predict((1, 0, 1, 1)), transition((1, 0, 1, 1)))

    def test_active_query_pool_can_be_restricted_to_training_observations(self):
        observations = {(0, 0, 0): transition((0, 0, 0))}
        training_pool = ((1, 0, 0), (0, 1, 0))
        query = self.synthesizer.select_next_query(
            observations, candidate_states=training_pool,
        )
        self.assertIn(query.state, training_pool)
        with self.assertRaises(BooleanSynthesisError):
            self.synthesizer.select_next_query(
                observations, candidate_states=((1, 0, 0), (1, 0, 0)),
            )

    def test_library_contains_nonlinear_boolean_target_without_polynomial_assumption(self):
        self.assertFalse(self.library.truncated)
        self.assertLessEqual(len(self.library.expressions), 512)
        model_observations = {
            (0, 0, 0): transition((0, 0, 0)),
            (1, 1, 1): transition((1, 1, 1)),
            (0, 1, 1): transition((0, 1, 1)),
            (0, 0, 1): transition((0, 0, 1)),
            (0, 1, 0): transition((0, 1, 0)),
            (1, 0, 0): transition((1, 0, 0)),
        }
        model = self.synthesizer.synthesize(model_observations)
        self.assertEqual(model.node_counts, (5, 3, 2))
        self.assertEqual(model.predict((1, 0, 1)), transition((1, 0, 1)))
        self.assertEqual(model.predict((1, 1, 0)), transition((1, 1, 0)))
        self.assertIn("and", repr(model.expressions[0]))
        self.assertIn("not", repr(model.expressions[2]))

    def test_active_queries_identify_model_from_six_of_eight_states(self):
        observations = {(0, 0, 0): transition((0, 0, 0))}
        selected = []
        while True:
            query = self.synthesizer.select_next_query(observations)
            if query is None:
                break
            selected.append(query.state)
            observations[query.state] = transition(query.state)
            counts = tuple(
                len(item) for item in self.library.candidate_sets(observations)
            )
            if counts == (1, 1, 1):
                break
        self.assertEqual(len(observations), 6)
        self.assertEqual(selected[0], (1, 1, 1))
        self.assertEqual(counts, (1, 1, 1))
        model = self.synthesizer.synthesize(observations)
        held_out = next(
            state for state in itertools.product((0, 1), repeat=3)
            if state not in observations
        )
        self.assertEqual(model.predict(held_out), transition(held_out))
        self.assertEqual(model.to_dict()["model_fingerprint"], model.model_fingerprint)

    def test_first_query_maximizes_candidate_disagreement(self):
        observations = {(0, 0, 0): transition((0, 0, 0))}
        query = self.synthesizer.select_next_query(observations)
        self.assertEqual(query.state, (1, 1, 1))
        self.assertGreater(query.information_score, 2.9)
        self.assertEqual(query.candidate_counts, (40, 40, 19))

    def test_one_observation_is_not_enough_to_claim_a_unique_model(self):
        observations = {(0, 0, 0): transition((0, 0, 0))}
        with self.assertRaises(AmbiguousModelError):
            self.synthesizer.synthesize(observations)

    def test_no_consistent_model_is_reported(self):
        library = enumerate_boolean_expressions(2, max_nodes=1)
        observations = {
            (0, 0): (0, 0),
            (0, 1): (1, 0),
            (1, 1): (0, 0),
        }
        with self.assertRaises(NoConsistentModelError):
            library.candidate_sets(observations)

    def test_ast_evaluator_rejects_untrusted_operators_and_invalid_indices(self):
        with self.assertRaises(BooleanSynthesisError):
            evaluate_boolean_expression({"op": "python", "code": "x"}, (0, 1))
        with self.assertRaises(BooleanSynthesisError):
            evaluate_boolean_expression({"op": "var", "index": 2}, (0, 1))

    def test_observations_must_be_bits_and_correctly_sized(self):
        with self.assertRaises(BooleanSynthesisError):
            self.library.candidate_sets({(0, 0, 0): (0, 0, 2)})
        with self.assertRaises(BooleanSynthesisError):
            self.library.candidate_sets({(0, 0): (0, 0, 1)})


if __name__ == "__main__":
    unittest.main()
