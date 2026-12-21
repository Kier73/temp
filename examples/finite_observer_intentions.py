"""Exact finite future-observation quotients under three different intentions."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, EvaluatorRegistry, ModelGraph, Port
from tests.test_finite_observer import build_system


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
        print(
            f"{item['system_id']}: candidate_classes={item['candidate_class_count']} "
            f"refinement_rounds={item['refinement_rounds']}"
        )
        for witness in item["distinguishing_words"]:
            print(f"  {witness['left']} vs {witness['right']} -> {witness['word']}")
