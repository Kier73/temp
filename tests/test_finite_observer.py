import copy
import unittest

from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, CompositionError, EvaluatorRegistry, ModelGraph, Port
from tempsynth.finite_observer import FiniteObserverError, minimize_future_observer


STATES = [
    "pL0", "pR0", "aL0", "aR0",
    "pL1", "pR1", "aL1", "aR1",
    "pPresent", "pAbsent", "pLeft", "pRight",
]
OBSERVATIONS = {
    "pL0": "frame-0", "pR0": "frame-0", "aL0": "frame-0", "aR0": "frame-0",
    "pL1": "frame-1", "pR1": "frame-1", "aL1": "frame-1", "aR1": "frame-1",
    "pPresent": "present", "pAbsent": "absent", "pLeft": "left", "pRight": "right",
}


def build_system(system_id, actions):
    transitions = {}
    for state in STATES:
        for action in actions:
            if state == "pL0":
                target = "pL1" if action == "tick" else "pPresent"
            elif state == "pR0":
                target = "pR1" if action == "tick" else "pPresent"
            elif state == "aL0":
                target = "aL1" if action == "tick" else "pAbsent"
            elif state == "aR0":
                target = "aR1" if action == "tick" else "pAbsent"
            elif state == "pL1":
                target = "pL1" if action == "tick" else "pLeft"
            elif state == "pR1":
                target = "pR1" if action == "tick" else "pRight"
            elif state in ("aL1", "aR1"):
                target = state if action == "tick" else "pAbsent"
            else:
                target = state
            transitions[(state, action)] = target
    return {
        "system_id": system_id,
        "states": list(STATES),
        "actions": list(actions),
        "transitions": [
            {"state": state, "action": action, "next_state": target}
            for (state, action), target in transitions.items()
        ],
        "observations": dict(OBSERVATIONS),
        "candidate_states": ["pL0", "pR0", "aL0", "aR0"],
        "pairs": [["pL0", "pR0"], ["pL0", "aL0"], ["aL0", "aR0"]],
    }


class FiniteObserverTests(unittest.TestCase):
    def test_intention_relative_candidate_quotients_match_pix010(self):
        current = minimize_future_observer(build_system("current", []))
        presence = minimize_future_observer(build_system("presence", ["reveal"]))
        trajectory = minimize_future_observer(build_system("trajectory", ["tick", "reveal"]))
        self.assertEqual(current["candidate_class_count"], 1)
        self.assertEqual(presence["candidate_class_count"], 2)
        self.assertEqual(trajectory["candidate_class_count"], 3)

    def test_shortest_distinguishing_words_match_declared_actions(self):
        presence = minimize_future_observer(build_system("presence", ["reveal"]))
        trajectory = minimize_future_observer(build_system("trajectory", ["tick", "reveal"]))
        self.assertEqual(presence["distinguishing_words"][1]["word"], ["reveal"])
        self.assertIsNone(presence["distinguishing_words"][0]["word"])
        self.assertEqual(trajectory["distinguishing_words"][0]["word"], ["tick", "reveal"])
        self.assertEqual(trajectory["distinguishing_words"][1]["word"], ["reveal"])
        self.assertIsNone(trajectory["distinguishing_words"][2]["word"])

    def test_hidden_absent_states_remain_merged_without_a_distinguishing_action(self):
        result = minimize_future_observer(build_system("trajectory", ["tick", "reveal"]))
        block_of = result["block_of"]
        self.assertEqual(block_of["aL0"], block_of["aR0"])

    def test_result_is_deterministic_under_input_order(self):
        system = build_system("trajectory", ["tick", "reveal"])
        first = minimize_future_observer(system)
        shuffled = copy.deepcopy(system)
        shuffled["states"].reverse()
        shuffled["actions"].reverse()
        shuffled["transitions"].reverse()
        second = minimize_future_observer(shuffled)
        self.assertEqual(first, second)

    def test_rejects_incomplete_transition_table(self):
        system = build_system("bad", ["tick"])
        system["transitions"].pop()
        with self.assertRaises(FiniteObserverError):
            minimize_future_observer(system)

    def test_rejects_duplicate_transition(self):
        system = build_system("bad", ["tick"])
        system["transitions"].append(system["transitions"][0])
        with self.assertRaises(FiniteObserverError):
            minimize_future_observer(system)

    def test_rejects_missing_observation(self):
        system = build_system("bad", ["reveal"])
        del system["observations"]["pL0"]
        with self.assertRaises(FiniteObserverError):
            minimize_future_observer(system)

    def test_rejects_unknown_candidate_or_pair(self):
        system = build_system("bad", ["reveal"])
        system["candidate_states"] = ["unknown"]
        with self.assertRaises(FiniteObserverError):
            minimize_future_observer(system)

    def test_runs_as_a_versioned_model_graph_component(self):
        component = ComponentSpec(
            "quotient", "finite_observer", "1",
            (Port("systems", "json"),), Port("results", "json"),
            {"schema": "tempsynth.finite-observer.v1"},
        )
        graph = ModelGraph((component,))
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)
        systems = [
            build_system("current", []),
            build_system("presence", ["reveal"]),
            build_system("trajectory", ["tick", "reveal"]),
        ]
        result = graph.execute({"quotient": {"systems": systems}}, registry)
        counts = {
            item["system_id"]: item["candidate_class_count"]
            for item in result.outputs["quotient"]["systems"]
        }
        self.assertEqual(counts, {"current": 1, "presence": 2, "trajectory": 3})


if __name__ == "__main__":
    unittest.main()
