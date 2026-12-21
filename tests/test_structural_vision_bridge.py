import unittest
from types import SimpleNamespace

from tempsynth import ExecutionContext
from tempsynth.structural_vision_bridge import (
    StructuralVisionBridgeError, structural_vision_challenge_partition,
    structural_vision_finite_ground,
)


def fixture():
    source = SimpleNamespace(to_dict=lambda: {
        "schema": "structural-vision.source-ref.v1",
        "source_id": "fixture://sv-ground", "revision": "r1",
        "content_digest": "a" * 64, "scope": "synthetic-fixture",
        "locator": {}, "provenance": {},
    })
    ground_ref = SimpleNamespace(to_dict=lambda: {
        "schema": "structural-vision.ground-ref.v1",
        "ground_id": "sv-ground", "revision": "1",
        "spec_digest": "b" * 64,
    })
    ground = SimpleNamespace(
        ground_id="sv-ground", revision="1", ref=ground_ref,
    )
    data_ground = SimpleNamespace(source=source, digest="c" * 64)
    lens_view = SimpleNamespace(digest="d" * 64)
    return SimpleNamespace(
        states=("A", "B", "A1", "B1"),
        actions=("step",),
        transitions={
            "A": {"step": "A1"}, "B": {"step": "B1"},
            "A1": {"step": "A1"}, "B1": {"step": "B1"},
        },
        outputs={
            "A": {"frame": "same"}, "B": {"frame": "same"},
            "A1": {"frame": "left"}, "B1": {"frame": "right"},
        },
        data_ground=data_ground, ground=ground, lens_view=lens_view,
    )


def context(*, source_digest="a" * 64, ground_digest="b" * 64):
    return ExecutionContext(
        source_refs=({
            "source_id": "sv:fixture://sv-ground@r1", "revision": 0,
            "digest": source_digest, "scope": "synthetic-fixture",
            "provenance": "structural-vision",
        },),
        ground={"ground_id": "sv:sv-ground@1", "revision": 0, "digest": ground_digest},
        intention={
            "intention_id": "distinguish", "revision": 1,
            "task": "derive finite observer witnesses", "actions": ["step"],
            "required_predicates": ["witness-or-unresolved"],
        },
        resource_budget={"max_result_bytes": 100000},
    )


class StructuralVisionBridgeTests(unittest.TestCase):
    def test_converts_finite_ground_and_preserves_exact_provenance(self):
        envelope = structural_vision_finite_ground(fixture(), (("A", "B"),))
        self.assertEqual(envelope.observer_system["system_id"], "sv:sv-ground:1")
        self.assertEqual(envelope.observer_system["enabled_actions"]["A"], ["step"])
        self.assertEqual(envelope.source_ref["content_digest"], "a" * 64)
        self.assertEqual(envelope.ground_ref["spec_digest"], "b" * 64)

    def test_challenge_partition_requires_exact_source_and_ground_context(self):
        envelope = structural_vision_finite_ground(fixture(), (("A", "B"),))
        partition = structural_vision_challenge_partition(
            "sv-challenge", context(), envelope,
        )
        self.assertEqual(partition.purpose, "challenge")
        self.assertEqual(len(partition.cases), 1)
        self.assertEqual(
            partition.cases[0].external_inputs["witness"]["system"]["system_id"],
            "sv:sv-ground:1",
        )

    def test_rejects_source_or_ground_revision_mismatch(self):
        envelope = structural_vision_finite_ground(fixture(), (("A", "B"),))
        with self.assertRaises(StructuralVisionBridgeError):
            structural_vision_challenge_partition(
                "bad-source", context(source_digest="e" * 64), envelope,
            )
        with self.assertRaises(StructuralVisionBridgeError):
            structural_vision_challenge_partition(
                "bad-ground", context(ground_digest="f" * 64), envelope,
            )

    def test_rejects_invalid_pair_and_partial_transition_system(self):
        with self.assertRaises(StructuralVisionBridgeError):
            structural_vision_finite_ground(fixture(), (("A", "unknown"),))
        broken = fixture()
        broken.transitions["A"].pop("step")
        with self.assertRaises(StructuralVisionBridgeError):
            structural_vision_finite_ground(broken, (("A", "B"),))


if __name__ == "__main__":
    unittest.main()
