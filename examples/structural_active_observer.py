"""Compose source-linked visual tokens, graph reasoning, and active attention."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, Connection, EvaluatorRegistry, ExecutionContext, ModelGraph, Port
from tempsynth.relations import Atom, RelationalModel, Rule


def build_graph() -> ModelGraph:
    relation_model = RelationalModel((
        Rule("direct-reach", (Atom("linked", ("$x", "$y")),), Atom("reachable", ("$x", "$y"))),
        Rule("transitive-reach", (
            Atom("reachable", ("$x", "$y")),
            Atom("linked", ("$y", "$z")),
        ), Atom("reachable", ("$x", "$z"))),
    ), name="visual-graph-reachability")
    components = (
        ComponentSpec(
            "observation_tokens", "structural_observation", "1",
            (Port("source_ref", "json"), Port("observation", "json")),
            Port("facts", "facts"),
            {"schema": "structural-vision-observation.v1"},
        ),
        ComponentSpec(
            "relational_reasoner", "relational_model", "1",
            (Port("facts", "facts"),), Port("inference", "json"),
            {"model": relation_model.manifest(), "model_fingerprint": relation_model.fingerprint, "max_rounds": 20},
        ),
        ComponentSpec(
            "active_attention", "structural_attention", "1",
            (Port("predictions", "json"),), Port("plan", "json"),
            {"top_k": 2},
        ),
        ComponentSpec(
            "observer_report", "observer_report", "1",
            (Port("inference", "json"), Port("attention", "json")),
            Port("report", "json"), {},
        ),
    )
    connections = (
        Connection("observation_tokens", "relational_reasoner", "facts"),
        Connection("relational_reasoner", "observer_report", "inference"),
        Connection("active_attention", "observer_report", "attention"),
    )
    return ModelGraph(components, connections, name="structural-active-observer")


def build_registry() -> EvaluatorRegistry:
    registry = EvaluatorRegistry()
    register_core_evaluators(registry)

    def report(config, inputs):
        reachable = [
            item["terms"] for item in inputs["inference"]["facts"]
            if item["relation"] == "reachable"
        ]
        return {
            "reachable_pairs": reachable,
            "selected_targets": inputs["attention"]["targets"],
            "candidate_count": inputs["attention"]["candidate_count"],
            "inspection_budget": inputs["attention"]["budget"],
        }

    registry.register("observer_report", "1", report)
    return registry


if __name__ == "__main__":
    source = {
        "source_id": "scene-001", "revision": "renderer-v1",
        "digest": "0" * 64, "scope": "synthetic-fixture",
        "provenance": "deterministic-example",
    }
    observation = {
        "source_id": "scene-001", "modality": "image",
        "units": [
            {"id": "patch-0", "modality": "image", "kind": "patch",
             "features": {"edge_density": 0.5}, "position": {"x": 0.0},
             "provenance": {"source": "scene-001", "locator": "frame/0/patch/0", "byte_start": 0, "byte_end": 16}, "metadata": {}},
            {"id": "patch-1", "modality": "image", "kind": "patch",
             "features": {"edge_density": 0.75}, "position": {"x": 1.0},
             "provenance": {"source": "scene-001", "locator": "frame/0/patch/1", "byte_start": 16, "byte_end": 32}, "metadata": {}},
            {"id": "object-0", "modality": "image", "kind": "object",
             "features": {"confidence": 0.875}, "position": {"x": 2.0},
             "provenance": {"source": "scene-001", "locator": "frame/0/object/0", "byte_start": 32, "byte_end": 48}, "metadata": {}},
        ],
        "relationships": [
            {"source_id": "patch-0", "target_id": "patch-1", "kind": "adjacent", "weight": 1.0},
            {"source_id": "patch-1", "target_id": "object-0", "kind": "contains", "weight": 0.5},
        ],
        "metadata": {"frame": 0},
    }
    # These predictions are an explicit input from the upstream observer;
    # TEMP does not infer hidden visual state from this fixture.
    predictions = [
        {"target_id": "patch-0", "residual": 0.1, "uncertainty": 0.2},
        {"target_id": "patch-1", "residual": 0.8, "uncertainty": 0.2},
        {"target_id": "object-0", "residual": None, "uncertainty": 1.0},
    ]
    context = ExecutionContext(
        source_refs=({"source_id": "scene-001", "revision": 1, "digest": "0" * 64,
                      "scope": "synthetic-fixture", "provenance": "deterministic-example"},),
        ground={"ground_id": "structural-ground-v1", "revision": 1, "digest": "1" * 64},
        intention={"intention_id": "inspect-scene", "revision": 1,
                   "task": "derive visual reachability and rank uncertain regions",
                   "actions": ["inspect"], "required_predicates": ["reachability", "attention"]},
        resource_budget={"max_result_bytes": 100_000},
    )
    result = build_graph().execute({
        "observation_tokens": {"source_ref": source, "observation": observation},
        "active_attention": {"predictions": predictions},
    }, build_registry(), context=context)
    report = result.outputs["observer_report"]
    print(f"graph_sha256={result.graph_fingerprint}")
    print(f"reachable_pairs={report['reachable_pairs']}")
    print(f"selected_targets={[item['unit_id'] for item in report['selected_targets']]}")
    print(f"inspection_budget={report['inspection_budget']}")
