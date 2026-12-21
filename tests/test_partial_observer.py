import unittest

from tempsynth import ComponentSpec, EvaluatorRegistry, ModelGraph, Port
from tempsynth.partial_observer import (
    PartialObserverError, common_enabled_actions,
    minimize_partial_future_observer, register_partial_observer_evaluator,
)


def pix013_fixture():
    states = [
        "pL0", "pR0", "aL0", "aR0",
        "pL1", "pR1", "aL1", "aR1",
        "pL2", "pR2",
        "v_enabled", "v_disabled", "v_after",
    ]
    enabled = {
        "pL0": ["reveal"], "pR0": ["reveal"],
        "aL0": ["reveal"], "aR0": ["reveal"],
        "pL1": ["step"], "pR1": ["step"],
        "aL1": [], "aR1": [],
        "pL2": [], "pR2": [],
        "v_enabled": ["step"], "v_disabled": [], "v_after": [],
    }
    observations = {
        state: {"frame": "initial"} for state in ("pL0", "pR0", "aL0", "aR0")
    }
    observations.update({
        "pL1": {"frame": "target-visible"},
        "pR1": {"frame": "target-visible"},
        "aL1": {"frame": "target-absent"},
        "aR1": {"frame": "target-absent"},
        "pL2": {"frame": "moved-left"},
        "pR2": {"frame": "moved-right"},
        "v_enabled": {"frame": "same-frame"},
        "v_disabled": {"frame": "same-frame"},
        "v_after": {"frame": "after-step"},
    })
    transitions = [
        {"state": "pL0", "action": "reveal", "next_state": "pL1"},
        {"state": "pR0", "action": "reveal", "next_state": "pR1"},
        {"state": "aL0", "action": "reveal", "next_state": "aL1"},
        {"state": "aR0", "action": "reveal", "next_state": "aR1"},
        {"state": "pL1", "action": "step", "next_state": "pL2"},
        {"state": "pR1", "action": "step", "next_state": "pR2"},
        {"state": "v_enabled", "action": "step", "next_state": "v_after"},
    ]
    return {
        "schema": "tempsynth.partial-observer.v1",
        "system_id": "pix013-partial-actions",
        "states": states,
        "actions": ["reveal", "step"],
        "transitions": transitions,
        "observations": observations,
        "enabled_actions": enabled,
        "candidate_states": ["pL0", "pR0", "aL0", "aR0"],
        "pairs": [["pL0", "pR0"], ["aL0", "aR0"], ["v_enabled", "v_disabled"]],
    }


class PartialActionObserverTests(unittest.TestCase):
    def test_common_actions_require_admission_in_every_possible_state(self):
        spec = pix013_fixture()
        self.assertEqual(
            common_enabled_actions(spec, ["pL0", "pR0", "aL0", "aR0"]),
            ("reveal",),
        )
        self.assertEqual(common_enabled_actions(spec, ["pL1", "pR1"]), ("step",))
        self.assertEqual(common_enabled_actions(spec, ["aL1", "aR1"]), ())

    def test_direction_requires_reveal_then_step(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        witness = witnesses[("pL0", "pR0")]
        self.assertEqual(witness["kind"], "observation")
        self.assertEqual(witness["action_word"], ["reveal", "step"])

    def test_absent_direction_remains_unobservable(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        self.assertIsNone(witnesses[("aL0", "aR0")])

    def test_enabledness_itself_is_an_observable_distinction(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        witness = witnesses[("v_enabled", "v_disabled")]
        self.assertEqual(witness, {
            "kind": "availability",
            "action_word": [],
            "action": "step",
            "left_enabled": True,
            "right_enabled": False,
        })

    def test_quotient_refines_states_with_different_enabled_action_sets(self):
        result = minimize_partial_future_observer(pix013_fixture())
        self.assertNotEqual(result["block_of"]["v_enabled"], result["block_of"]["v_disabled"])
        self.assertEqual(result["block_of"]["aL1"], result["block_of"]["aR1"])

    def test_partial_quotient_is_deterministic_and_replay_verified(self):
        spec = pix013_fixture()
        first = minimize_partial_future_observer(spec)
        second = minimize_partial_future_observer(spec)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["refinement_rounds"], 1)

    def test_rejects_transition_for_disabled_action(self):
        spec = pix013_fixture()
        spec["transitions"].append({
            "state": "aL1", "action": "step", "next_state": "aL1",
        })
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_rejects_missing_transition_for_enabled_action(self):
        spec = pix013_fixture()
        spec["transitions"] = [
            item for item in spec["transitions"]
            if not (item["state"] == "pL1" and item["action"] == "step")
        ]
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_rejects_unknown_enabled_action(self):
        spec = pix013_fixture()
        spec["enabled_actions"]["pL0"] = ["reveal", "teleport"]
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_registered_evaluator_composes_in_model_graph(self):
        registry = EvaluatorRegistry()
        register_partial_observer_evaluator(registry)
        component = ComponentSpec(
            "observer", "partial_observer", "1",
            (Port("systems", "json"),), Port("results", "json"),
            {"schema": "tempsynth.partial-observer.v1"},
        )
        graph = ModelGraph((component,), name="partial-observer-component")
        execution = graph.execute(
            {"observer": {"systems": [pix013_fixture()]}},
            registry,
        )
        result = execution.outputs["observer"]
        self.assertEqual(result["schema"], "tempsynth.partial-observer-results.v1")
        self.assertEqual(result["systems"][0]["system_id"], "pix013-partial-actions")
        self.assertEqual(
            result["systems"][0]["distinguishing_witnesses"][0]["witness"]["action_word"],
            ["reveal", "step"],
        )


if __name__ == "__main__":
    unittest.main()
