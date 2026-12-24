import hashlib
import itertools
import unittest
from types import SimpleNamespace

from tempsynth.boolean_source import (
    BooleanSourceError,
    BooleanTransitionSource,
    synthesize_boolean_source,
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
        self.assertEqual(envelope["verification"]["heldout_count"], 2)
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


if __name__ == "__main__":
    unittest.main()
