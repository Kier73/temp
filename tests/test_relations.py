import unittest

from tempsynth.relations import Atom, InferenceLimitError, RelationalModel, Rule
from examples.manual_relational_model import build_model


class RelationalModelTests(unittest.TestCase):
    def setUp(self):
        self.initial = (
            Atom("isa", ("robin", "bird")),
            Atom("isa", ("bird", "animal")),
            Atom("has-property", ("animal", "breathes")),
        )

    def test_composes_transitivity_and_property_inheritance(self):
        facts, proofs = build_model().infer(self.initial)
        self.assertIn(Atom("isa", ("robin", "animal")), facts)
        self.assertIn(Atom("has-property", ("robin", "breathes")), facts)
        self.assertGreaterEqual(len(proofs), 2)

    def test_inference_is_deterministic(self):
        model = build_model()
        first = model.infer(self.initial)
        second = model.infer(reversed(self.initial))
        self.assertEqual(first, second)

    def test_model_identity_is_stable(self):
        self.assertEqual(build_model().fingerprint, build_model().fingerprint)

    def test_rejects_unbound_conclusion_variable(self):
        with self.assertRaises(ValueError):
            Rule(
                "unsafe",
                premises=(Atom("known", ("$x",)),),
                conclusion=Atom("unknown", ("$y",)),
            )

    def test_rejects_non_ground_initial_facts(self):
        with self.assertRaises(ValueError):
            build_model().infer((Atom("isa", ("$x", "bird")),))

    def test_enforces_round_limit(self):
        chain = RelationalModel((
            Rule("r1", (Atom("a", ("$x", "$y")),), Atom("b", ("$x", "$y"))),
            Rule("r2", (Atom("b", ("$x", "$y")),), Atom("c", ("$x", "$y"))),
        ))
        with self.assertRaises(InferenceLimitError):
            chain.infer((Atom("a", ("one", "two")),), max_rounds=1)


if __name__ == "__main__":
    unittest.main()
