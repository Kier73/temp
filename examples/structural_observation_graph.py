"""Turn a Structural Vision-shaped observation into tokens and reason over its graph."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, Connection, EvaluatorRegistry, ModelGraph, Port
from tempsynth.relations import Atom, RelationalModel, Rule


def build_graph() -> ModelGraph:
    model = RelationalModel((
        Rule("direct-reach", (Atom("linked", ("$x", "$y")),), Atom("reachable", ("$x", "$y"))),
        Rule("transitive-reach", (
            Atom("reachable", ("$x", "$y")),
            Atom("linked", ("$y", "$z")),
        ), Atom("reachable", ("$x", "$z"))),
        Rule("feature-description", (
            Atom("unit", ("$id", "$modality", "$kind")),
            Atom("feature", ("$id", "$feature", "$value")),
        ), Atom("described-by", ("$id", "$kind", "$feature", "$value"))),
    ), name="structural-reachability-and-description")
    return ModelGraph((
        ComponentSpec(
            "observation_tokens", "structural_observation", "1",
            (Port("source_ref", "json"), Port("observation", "json")),
            Port("facts", "facts"),
            {"schema": "structural-vision-observation.v1"},
        ),
        ComponentSpec(
            "relational_reasoner", "relational_model", "1",
            (Port("facts", "facts"),), Port("inference", "json"),
            {"model": model.manifest(), "model_fingerprint": model.fingerprint, "max_rounds": 20},
        ),
    ), (Connection("observation_tokens", "relational_reasoner", "facts"),), name="structural-observation-to-relational-reasoner")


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
             "provenance": {"source": "scene-001", "locator": "frame/0/patch/0", "byte_start": 0, "byte_end": 16},
             "metadata": {}},
            {"id": "patch-1", "modality": "image", "kind": "patch",
             "features": {"edge_density": 0.75}, "position": {"x": 1.0},
             "provenance": {"source": "scene-001", "locator": "frame/0/patch/1", "byte_start": 16, "byte_end": 32},
             "metadata": {}},
            {"id": "object-0", "modality": "image", "kind": "object",
             "features": {"confidence": 0.875}, "position": {"x": 2.0},
             "provenance": {"source": "scene-001", "locator": "frame/0/object/0", "byte_start": 32, "byte_end": 48},
             "metadata": {"role": "target"}},
        ],
        "relationships": [
            {"source_id": "patch-0", "target_id": "patch-1", "kind": "adjacent", "weight": 1.0},
            {"source_id": "patch-1", "target_id": "object-0", "kind": "contains", "weight": 0.5},
        ],
        "metadata": {"frame": 0},
    }
    registry = EvaluatorRegistry()
    register_core_evaluators(registry)
    result = build_graph().execute({
        "observation_tokens": {"source_ref": source, "observation": observation},
    }, registry)
    facts = result.outputs["relational_reasoner"]["facts"]
    print(f"graph_sha256={result.graph_fingerprint}")
    print(f"source_tokens={len(result.outputs['observation_tokens'])}")
    print(f"inferred_facts={len(facts)}")
    print("reachable_patch_to_object=", {
        "relation": "reachable", "terms": ["patch-0", "object-0"]
    } in facts)
