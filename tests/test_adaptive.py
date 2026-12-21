import copy
import unittest

from tempsynth.adapters import register_core_evaluators
from tempsynth.adaptive import AdaptiveTokenError, adaptive_token_to_facts, verify_adaptive_token
from tempsynth.composition import ComponentSpec, Connection, EvaluatorRegistry, ModelGraph, Port, digest
from tempsynth.relations import Atom, RelationalModel, Rule


def make_token(token_kind="patch", unit_id="unit-0", parent_token_id=None, event_flags=None):
    identity = {
        "schema": "pixel.adaptive-token-identity.v1",
        "source_id": "source-1",
        "source_revision": 2,
        "source_revision_id": "1" * 64,
        "ground_version": "visual-ground-v1",
        "intention_id": "track-motion",
        "intention_revision": 3,
        "modality": "image",
        "token_kind": token_kind,
        "frame_index": 4,
        "first_sequence": 10,
        "last_sequence": 10,
        "unit_ids": [unit_id],
        "parent_token_id": parent_token_id,
    }
    token_id = digest(identity)
    body = {
        "schema": "pixel.adaptive-token.v1",
        "token_id": token_id,
        "source_id": "source-1",
        "source_revision": 2,
        "source_revision_id": "1" * 64,
        "ground_version": "visual-ground-v1",
        "intention_id": "track-motion",
        "intention_revision": 3,
        "modality": "image",
        "token_kind": token_kind,
        "frame_index": 4,
        "first_sequence": 10,
        "last_sequence": 10,
        "unit_ids": [unit_id],
        "evidence_refs": [f"radiance://source-1/frame/4/unit/{unit_id}"],
        "frame_digests": ["2" * 64],
        "features": {"edge_density": 0.75, "motion": 0.5},
        "position": {"x": 2.0, "y": 1.0},
        "event_flags": sorted(event_flags or []),
        "complexity": 0.8,
        "novelty": 0.9,
        "resolution_units": 1,
        "estimated_bytes": 128,
        "parent_token_id": parent_token_id,
    }
    return {**body, "token_digest": digest(body)}


class AdaptiveTokenTests(unittest.TestCase):
    def test_verifies_identity_and_content_digests(self):
        token = make_token(event_flags=["motion", "occlusion"])
        verified = verify_adaptive_token(token)
        self.assertEqual(verified["token_id"], token["token_id"])
        self.assertEqual(verified["token_digest"], token["token_digest"])

    def test_emits_source_and_intention_bound_facts(self):
        token = make_token(event_flags=["motion", "occlusion"])
        facts = adaptive_token_to_facts(token)
        self.assertIn({
            "relation": "adaptive-token",
            "terms": [
                token["token_id"], "source-1", "2", "1" * 64,
                "visual-ground-v1", "track-motion", "3", "image", "patch",
                "4", "10", "10", float(0.8).hex(), float(0.9).hex(), "1", "128",
            ],
        }, facts)
        self.assertIn({
            "relation": "token-member",
            "terms": [token["token_id"], "0", "unit-0", token["evidence_refs"][0], "2" * 64],
        }, facts)
        self.assertIn({"relation": "token-event", "terms": [token["token_id"], "occlusion"]}, facts)

    def test_rejects_content_tampering(self):
        token = make_token()
        token["features"]["edge_density"] = 0.25
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_rejects_identity_tampering(self):
        token = make_token()
        token["intention_id"] = "different-task"
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_rejects_unaligned_source_witnesses(self):
        token = make_token()
        token["evidence_refs"].append("extra")
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_rejects_duplicate_member_ids(self):
        token = make_token()
        token["unit_ids"] = ["same", "same"]
        token["evidence_refs"] = ["ref-a", "ref-b"]
        token["frame_digests"] = ["2" * 64, "3" * 64]
        token["resolution_units"] = 2
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_rejects_wrong_resolution_count(self):
        token = make_token()
        token["resolution_units"] = 2
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_rejects_invalid_source_digest(self):
        token = make_token()
        token["source_revision_id"] = "not-a-digest"
        with self.assertRaises(AdaptiveTokenError):
            verify_adaptive_token(token)

    def test_preserves_parent_token_lineage(self):
        parent = make_token(token_kind="coarse", unit_id="unit-parent")
        child = make_token(token_kind="refined", unit_id="unit-child", parent_token_id=parent["token_id"])
        facts = adaptive_token_to_facts(child)
        self.assertIn({
            "relation": "token-parent",
            "terms": [child["token_id"], parent["token_id"]],
        }, facts)

    def test_composes_verified_tokens_with_relational_reasoning(self):
        model = RelationalModel((
            Rule("event-admission", (
                Atom("token-event", ("$token", "occlusion")),
            ), Atom("requires-inspection", ("$token",))),
            Rule("token-coverage", (
                Atom("token-member", ("$token", "$index", "$unit", "$evidence", "$digest")),
            ), Atom("covers-unit", ("$token", "$unit"))),
        ), name="adaptive-token-inspection-rules")
        graph = ModelGraph((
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
        ), (Connection("verify_tokens", "reason", "facts"),))
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)
        token = make_token(event_flags=["motion", "occlusion"])
        result = graph.execute({"verify_tokens": {"tokens": [token]}}, registry)
        inferred = result.outputs["reason"]["facts"]
        self.assertIn({
            "relation": "requires-inspection", "terms": [token["token_id"]],
        }, inferred)
        self.assertIn({
            "relation": "covers-unit", "terms": [token["token_id"], "unit-0"],
        }, inferred)


if __name__ == "__main__":
    unittest.main()
