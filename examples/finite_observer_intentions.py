"""Exact finite future-observation quotients under three different intentions."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, EvaluatorRegistry, ModelGraph, Port

STATES = ["pL0", "pR0", "aL0", "aR0", "pL1", "pR1", "aL1", "aR1", "pPresent", "pAbsent", "pLeft", "pRight"]
OBSERVATIONS = {
    "pL0": "frame-0", "pR0": "frame-0", "aL0": "frame-0", "aR0": "frame-0",
    "pL1": "frame-1", "pR1": "frame-1", "aL1": "frame-1", "aR1": "frame-1",
    "pPresent": "present", "pAbsent": "absent", "pLeft": "left", "pRight": "right",
}


def build_system(system_id, actions):
    transitions = []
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
            transitions.append({"state": state, "action": action, "next_state": target})
    return {
        "system_id": system_id, "states": list(STATES), "actions": list(actions),
        "transitions": transitions, "observations": dict(OBSERVATIONS),
        "candidate_states": ["pL0", "pR0", "aL0", "aR0"],
        "pairs": [["pL0", "pR0"], ["pL0", "aL0"], ["aL0", "aR0"]],
    }


if __name__ == "__main__":
    systems = [
        build_system("current-view", []),
        build_system("presence-inspection", ["reveal"]),
        build_system("trajectory-tracking", ["tick", "reveal"]),
    ]
    graph = ModelGraph((
        ComponentSpec(
            "future_quotients", "finite_observer", "1",
            (Port("systems", "json"),), Port("results", "json"),
            {"schema": "tempsynth.finite-observer.v1"},
        ),
    ), name="intention-relative-finite-observer")
    registry = EvaluatorRegistry()
    register_core_evaluators(registry)
    result = graph.execute({"future_quotients": {"systems": systems}}, registry)
    for item in result.outputs["future_quotients"]["systems"]:
        print(f"{item['system_id']}: candidate_classes={item['candidate_class_count']} refinement_rounds={item['refinement_rounds']}")
        for witness in item["distinguishing_words"]:
            print(f"  {witness['left']} vs {witness['right']} -> {witness['word']}")
