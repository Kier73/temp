"""Show task-relative future distinctions under partial action availability."""
from tempsynth import (
    ComponentSpec, EvaluatorRegistry, ModelGraph, Port,
    register_partial_observer_evaluator,
)


def system():
    states = [
        "present-left-hidden", "present-right-hidden",
        "absent-left-hidden", "absent-right-hidden",
        "present-left-visible", "present-right-visible",
        "absent-left-visible", "absent-right-visible",
        "present-left-after-step", "present-right-after-step",
    ]
    enabled = {
        state: ["reveal"] for state in states[:4]
    }
    enabled.update({
        "present-left-visible": ["step"],
        "present-right-visible": ["step"],
        "absent-left-visible": [],
        "absent-right-visible": [],
        "present-left-after-step": [],
        "present-right-after-step": [],
    })
    observations = {
        state: {"frame": "same-initial-frame"} for state in states[:4]
    }
    observations.update({
        "present-left-visible": {"frame": "target-visible"},
        "present-right-visible": {"frame": "target-visible"},
        "absent-left-visible": {"frame": "target-absent"},
        "absent-right-visible": {"frame": "target-absent"},
        "present-left-after-step": {"frame": "left"},
        "present-right-after-step": {"frame": "right"},
    })
    transitions = [
        {"state": "present-left-hidden", "action": "reveal", "next_state": "present-left-visible"},
        {"state": "present-right-hidden", "action": "reveal", "next_state": "present-right-visible"},
        {"state": "absent-left-hidden", "action": "reveal", "next_state": "absent-left-visible"},
        {"state": "absent-right-hidden", "action": "reveal", "next_state": "absent-right-visible"},
        {"state": "present-left-visible", "action": "step", "next_state": "present-left-after-step"},
        {"state": "present-right-visible", "action": "step", "next_state": "present-right-after-step"},
    ]
    return {
        "schema": "tempsynth.partial-observer.v1",
        "system_id": "task-relative-visual-inquiry",
        "states": states,
        "actions": ["reveal", "step"],
        "transitions": transitions,
        "observations": observations,
        "enabled_actions": enabled,
        "candidate_states": states[:4],
        "pairs": [
            ["present-left-hidden", "present-right-hidden"],
            ["absent-left-hidden", "absent-right-hidden"],
        ],
    }


def main():
    registry = EvaluatorRegistry()
    register_partial_observer_evaluator(registry)
    component = ComponentSpec(
        "observer", "partial_observer", "1",
        (Port("systems", "json"),), Port("results", "json"),
        {"schema": "tempsynth.partial-observer.v1"},
    )
    graph = ModelGraph((component,), name="task-relative-visual-inquiry")
    result = graph.execute(
        {"observer": {"systems": [system()]}}, registry,
    ).outputs["observer"]["systems"][0]
    print("initial common actions: reveal")
    print("after present reveal: step")
    print("present direction witness:", result["distinguishing_witnesses"][0]["witness"])
    print("absent direction witness:", result["distinguishing_witnesses"][1]["witness"])


if __name__ == "__main__":
    main()
