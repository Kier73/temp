"""Verify PIX-009 adaptive tokens before applying relational inspection rules."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, Connection, EvaluatorRegistry, ModelGraph, Port, digest
from tempsynth.relations import Atom, RelationalModel, Rule


def make_token():
    identity = {
        "schema": "pixel.adaptive-token-identity.v1",
        "source_id": "source-1", "source_revision": 2,
        "source_revision_id": "1" * 64, "ground_version": "visual-ground-v1",
        "intention_id": "track-motion", "intention_revision": 3,
        "modality": "image", "token_kind": "event", "frame_index": 4,
        "first_sequence": 10, "last_sequence": 10, "unit_ids": ["unit-0"],
        "parent_token_id": None,
    }
    token_id = digest(identity)
    body = {
        "schema": "pixel.adaptive-token.v1", "token_id": token_id,
        "source_id": "source-1", "source_revision": 2,
        "source_revision_id": "1" * 64, "ground_version": "visual-ground-v1",
        "intention_id": "track-motion", "intention_revision": 3,
        "modality": "image", "token_kind": "event", "frame_index": 4,
        "first_sequence": 10, "last_sequence": 10, "unit_ids": ["unit-0"],
        "evidence_refs": ["radiance://source-1/frame/4/unit/0"],
        "frame_digests": ["2" * 64], "features": {"motion": 0.9},
        "position": {"x": 2.0}, "event_flags": ["motion"],
        "complexity": 0.9, "novelty": 0.95, "resolution_units": 1,
        "estimated_bytes": 128, "parent_token_id": None,
    }
    return {**body, "token_digest": digest(body)}


def build_graph():
    model = RelationalModel((
        Rule("event-admission", (
            Atom("token-event", ("$token", "motion")),
        ), Atom("requires-inspection", ("$token",))),
        Rule("token-coverage", (
            Atom("token-member", ("$token", "$index", "$unit", "$evidence", "$digest")),
        ), Atom("covers-unit", ("$token", "$unit"))),
    ), name="adaptive-token-inspection-rules")
    return ModelGraph((
        ComponentSpec(
            "verify_tokens", "adaptive_token", "1",
            (Port("tokens", "json"),), Port("facts", "facts"),
            {"schema": "pixel.adaptive-token.v1"},
        ),
        ComponentSpec(
            "reason", "relational_model", "1",
            (Port("facts", "facts"),), Port("inference", "json"),
            {"model": model.manifest(), "model_fingerprint": model.fingerprint, "max_rounds": 20},
        ),
    ), (Connection("verify_tokens", "reason", "facts"),), name="verified-adaptive-token-reasoner")


if __name__ == "__main__":
    registry = EvaluatorRegistry()
    register_core_evaluators(registry)
    result = build_graph().execute({"verify_tokens": {"tokens": [make_token()]}}, registry)
    facts = result.outputs["reason"]["facts"]
    print(f"graph_sha256={result.graph_fingerprint}")
    print(f"verified_tokens={len(result.outputs['verify_tokens'])}")
    print("requires_inspection=", any(f["relation"] == "requires-inspection" for f in facts))
