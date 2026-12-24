import hashlib
import itertools
import unittest
from types import SimpleNamespace

from tempsynth.boolean_source import (
    BooleanSourceError,
    BooleanTransitionSource,
    synthesize_boolean_source,
    synthesize_boolean_source_adaptive,
)


def transition(state):
    x0, x1, x2 = state
    return (x0 ^ (x1 & x2), x1 ^ x0, 1 - x2)


def make_payload():
    header = bytes((84, 66, 79, 79, 76, 49, 0, 3))
    rows = bytearray()
    for state in itertools.product((0, 1), repeat=3):
        output = transition(state)
        rows.append(sum(bit << index for index, bit in enumerate(output)))
    return header + bytes(rows)


class FakeRemote:
    def __init__(self, payload=None, *, drift_after_header=False, bad_digest=False):
        self.payload = make_payload() if payload is None else payload
        self.drift_after_header = drift_after_header
        self.bad_digest = bad_digest
        self.reads = 0
        self.descriptor = SimpleNamespace(
            revision_id="revision-001",
            media_type="application/x-tbool",
            revision_strength="strong",
            size=len(self.payload),
        )

    def describe(self):
        return self.descriptor

    def read_range(self, start, length):
        self.reads += 1
        revision = "revision-002" if self.drift_after_header and self.reads > 1 else "revision-001"
        data = self.payload[start:start + length]
        digest = hashlib.sha256(data).hexdigest()
        if self.bad_digest:
            digest = "0" * 64
        return SimpleNamespace(
            data=data,
            start=start,
            end=start + len(data) - 1,
            total_length=len(self.payload),
            content_digest=digest,
            revision_id=revision,
        )


class BooleanSourceGroundTests(unittest.TestCase):
    def test_active_source_synthesis_and_full_heldout_domain(self):
        remote = FakeRemote()
        envelope = synthesize_boolean_source(
            remote, "https://example.test/transition-table",
            max_training_observations=6,
        )
        self.assertEqual(envelope["model"]["dimension"], 3)
        self.assertEqual(envelope["model"]["node_counts"], [5, 3, 2])
        self.assertEqual(envelope["search"]["training_observations"], 6)
        self.assertGreater(envelope["verification"]["heldout_count"], 0)
        self.assertTrue(envelope["verification"]["heldout_passed"])
        self.assertTrue(envelope["verification"]["all_domain_states_observed"])
        self.assertEqual(envelope["retention"]["raw_source_bytes_retained"], 0)
        self.assertEqual(envelope["source"]["media_type"], "application/x-tbool")
        self.assertEqual(envelope["source"]["header_range"]["scope"], "bytes:0-7/16")
        self.assertEqual(len(envelope["source"]["header_range"]["sha256"]), 64)
        self.assertNotIn("payload", repr(envelope))
        self.assertEqual(remote.reads, 9)  # header + six training + two held-out rows

    def test_range_source_rejects_revision_drift(self):
        with self.assertRaisesRegex(BooleanSourceError, "revision changed"):
            synthesize_boolean_source(
                FakeRemote(drift_after_header=True),
                "https://example.test/transition-table",
            )

    def test_range_source_rejects_digest_mismatch(self):
        with self.assertRaisesRegex(BooleanSourceError, "digest mismatch"):
            BooleanTransitionSource(
                FakeRemote(bad_digest=True),
                "https://example.test/transition-table",
            )

    def test_wire_header_and_exact_object_size_are_required(self):
        bad_header = b"NOTBOOL!" + bytes(8)
        with self.assertRaisesRegex(BooleanSourceError, "header"):
            BooleanTransitionSource(
                FakeRemote(payload=bad_header),
                "https://example.test/transition-table",
            )
        truncated = make_payload()[:-1]
        with self.assertRaisesRegex(BooleanSourceError, "exactly"):
            BooleanTransitionSource(
                FakeRemote(payload=truncated),
                "https://example.test/transition-table",
            )

    def test_output_mask_cannot_escape_declared_dimension(self):
        payload = bytearray(make_payload())
        payload[8] |= 0x80
        with self.assertRaisesRegex(BooleanSourceError, "outside the declared dimension"):
            BooleanTransitionSource(
                FakeRemote(payload=bytes(payload)),
                "https://example.test/transition-table",
            ).observe((0, 0, 0))


class AdaptiveGrammarTests(unittest.TestCase):
    def test_counterexample_refutes_small_grammar_then_expands_and_recovers(self):
        dimension = 2
        rows = []
        for x0, x1 in itertools.product((0, 1), repeat=dimension):
            output = (x0 & x1, (1 - x0) ^ x1)
            rows.append(output[0] | (output[1] << 1))
        payload = bytes((84, 66, 79, 79, 76, 49, 0, dimension)) + bytes(rows)

        class Remote:
            def __init__(self):
                self.revision = "adaptive-revision-001"
                self.media_type = "application/x-tbool1"
            def describe(self):
                return SimpleNamespace(
                    revision_id=self.revision,
                    revision_strength="strong",
                    media_type=self.media_type,
                    size=len(payload),
                )
            def read_range(self, start, length):
                data = payload[start:start + length]
                return SimpleNamespace(
                    revision_id=self.revision,
                    start=start,
                    end=start + length - 1,
                    total_length=len(payload),
                    data=data,
                    content_digest=hashlib.sha256(data).hexdigest(),
                )

        envelope = synthesize_boolean_source_adaptive(
            Remote(),
            "fixture://adaptive-grammar/nonlinear-two-bit",
            grammar_ladder=(
                {"max_nodes": 3, "max_expressions": 128},
                {"max_nodes": 5, "max_expressions": 512},
            ),
        )
        ladder = envelope["search"]["grammar_ladder"]
        self.assertIn(ladder[0]["outcome"], {"refuted_by_observation", "identified_and_heldout_passed"})
        self.assertEqual(ladder[0]["candidate_counts"], [0, 0])
        self.assertEqual(ladder[1]["outcome"], "identified_and_heldout_passed")
        self.assertEqual(ladder[1]["candidate_counts"], [1, 1])
        self.assertEqual(envelope["search"]["selected_stage"], 1)
        self.assertEqual(envelope["model"]["node_counts"], [3, 4])
        self.assertTrue(envelope["verification"]["heldout_passed"])
        self.assertTrue(envelope["verification"]["all_domain_states_observed"])
        self.assertEqual(len(envelope["training_receipts"]) + len(envelope["heldout_receipts"]), 4)
        self.assertEqual(envelope["search"]["strategy"], "counterexample_guided_grammar_ladder.v1")

    def test_adaptive_grammar_ladder_requires_explicit_bounded_stages(self):
        with self.assertRaisesRegex(BooleanSourceError, "at least one stage"):
            synthesize_boolean_source_adaptive(
                FakeRemote(), "fixture://empty-ladder", grammar_ladder=(),
            )


    def test_heldout_counterexample_promotes_and_expands_model_class(self):
        remote = FakeRemote()
        envelope = synthesize_boolean_source_adaptive(
            remote,
            "fixture://adaptive-grammar/three-bit-nonlinear",
            grammar_ladder=(
                {"max_nodes": 3, "max_expressions": 128},
                {"max_nodes": 5, "max_expressions": 512},
            ),
        )
        ladder = envelope["search"]["grammar_ladder"]
        self.assertEqual(ladder[0]["outcome"], "refuted_by_observation")
        self.assertEqual(ladder[1]["outcome"], "identified_and_heldout_passed")
        self.assertIsNotNone(ladder[0]["counterexample"])
        self.assertGreater(ladder[0]["counterexample"]["state"].__len__(), 0)
        self.assertTrue(envelope["verification"]["heldout_passed"])
        self.assertGreater(envelope["verification"]["heldout_count"], 0)
        self.assertEqual(
            len(envelope["training_receipts"]) + len(envelope["heldout_receipts"]),
            8,
        )



if __name__ == "__main__":
    unittest.main()
