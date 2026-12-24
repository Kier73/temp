import hashlib
import unittest
from fractions import Fraction

from tempsynth.external import SourceAddress
from tempsynth.structural_acquisition_bridge import (
    StructuralAcquisitionError, build_structural_range_plan,
    execute_structural_range_plan,
)


class _Option:
    def __init__(self, name, action, state, cost):
        self.name, self.action, self.state, self.cost = name, action, state, cost


class _Selection:
    def __init__(self, options, *, complete=True, verified=True):
        self.selected_options = tuple(options)
        self.recovery_complete = complete
        self._verified = verified

    def verify(self):
        return self._verified

    def to_dict(self):
        return {
            "schema": "fixture.structural-selection.v1",
            "selected_names": [item.name for item in self.selected_options],
            "recovery_complete": self.recovery_complete,
            "optimality_scope": "minimum-cost-within-fixture-candidates",
        }


class _Descriptor:
    def __init__(self, address):
        self.locator = address.locator
        self.revision_id = address.revision
        self.revision_strength = address.revision_strength
        self.size = address.object_size


class _Observation:
    def __init__(self, start, data, total, revision):
        self.start = start
        self.end = start + len(data) - 1
        self.total_length = total
        self.data = data
        self.revision_id = revision
        self.content_digest = hashlib.sha256(data).hexdigest()


class _Source:
    def __init__(self, descriptor):
        self.cached_descriptor = descriptor
        self.calls = []

    def read_range(self, start, length):
        self.calls.append((start, length))
        data = bytes([start % 256]) * length
        return _Observation(start, data, self.cached_descriptor.size, self.cached_descriptor.revision_id)


class StructuralAcquisitionBridgeTests(unittest.TestCase):
    def setUp(self):
        self.strong = SourceAddress(
            "fixture://source", "revision-1", "application/octet-stream",
            "strong", 100,
        )
        self.unknown = SourceAddress(
            "fixture://source", "session-1", "application/octet-stream",
            "unknown", 100,
        )
        self.options = (
            _Option("transition-a", "step", (0, 0), Fraction(1, 2)),
            _Option("transition-b", "step", (0, 1), Fraction(1, 1)),
        )
        self.manifest = {
            "transition-a": {"byte_start": 0, "byte_length": 8},
            "transition-b": {"byte_start": 16, "byte_length": 8},
        }

    def test_builds_source_bound_plan_from_replay_verified_selection(self):
        plan = build_structural_range_plan(
            _Selection(self.options), self.strong, self.manifest,
            max_bytes=32, max_reads=2,
        )
        self.assertTrue(plan.verify())
        self.assertEqual(plan.total_bytes, 16)
        self.assertEqual(plan.selection_complete, True)
        self.assertEqual(plan.entries[0].acquisition_cost, "1/2")
        self.assertEqual(plan.entries[1].byte_start, 16)

    def test_executes_multiple_ranges_through_revision_pinned_source(self):
        plan = build_structural_range_plan(
            _Selection(self.options), self.strong, self.manifest,
            max_bytes=32, max_reads=2,
        )
        descriptor = _Descriptor(self.strong)
        source = _Source(descriptor)
        execution = execute_structural_range_plan(
            plan, self.strong, descriptor, source,
        )
        self.assertEqual(source.calls, [(0, 8), (16, 8)])
        self.assertEqual(execution.bytes_transferred, 16)
        self.assertEqual(plan.to_dict()["status"], "planned")
        self.assertEqual(execution.to_dict()["status"], "executed")
        self.assertEqual(len(execution.receipts), 2)
        self.assertEqual(execution.to_dict()["raw_observation_bytes_retained_in_receipt"], 0)

    def test_unknown_revision_strength_limits_plan_to_one_range(self):
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options), self.unknown, self.manifest,
                max_bytes=32, max_reads=2,
            )

    def test_unknown_revision_strength_allows_one_range(self):
        plan = build_structural_range_plan(
            _Selection(self.options[:1]), self.unknown, self.manifest,
            max_bytes=8, max_reads=1,
        )
        self.assertEqual(len(plan.entries), 1)

    def test_unverified_selection_is_rejected(self):
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options, verified=False), self.strong,
                self.manifest, max_bytes=32, max_reads=2,
            )

    def test_range_manifest_must_cover_every_selected_candidate(self):
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options), self.strong,
                {"transition-a": self.manifest["transition-a"]},
                max_bytes=32, max_reads=2,
            )

    def test_byte_and_read_budgets_are_enforced(self):
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options), self.strong, self.manifest,
                max_bytes=15, max_reads=2,
            )
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options), self.strong, self.manifest,
                max_bytes=32, max_reads=1,
            )

    def test_overlapping_ranges_are_rejected(self):
        overlap = {
            "transition-a": {"byte_start": 0, "byte_length": 16},
            "transition-b": {"byte_start": 8, "byte_length": 8},
        }
        with self.assertRaises(StructuralAcquisitionError):
            build_structural_range_plan(
                _Selection(self.options), self.strong, overlap,
                max_bytes=32, max_reads=2,
            )

    def test_execution_refuses_different_source_revision(self):
        plan = build_structural_range_plan(
            _Selection(self.options[:1]), self.strong, self.manifest,
            max_bytes=8, max_reads=1,
        )
        other = SourceAddress(
            "fixture://source", "revision-2", "application/octet-stream",
            "strong", 100,
        )
        with self.assertRaises(StructuralAcquisitionError):
            execute_structural_range_plan(
                plan, other, _Descriptor(other), _Source(_Descriptor(other)),
            )

    def test_execution_refuses_wrong_range_digest(self):
        class BadSource:
            def read_range(self, start, length):
                item = _Observation(start, b"x" * length, 100, self_revision)
                item.content_digest = "0" * 64
                return item
        self_revision = self.strong.revision
        plan = build_structural_range_plan(
            _Selection(self.options[:1]), self.strong, self.manifest,
            max_bytes=8, max_reads=1,
        )
        with self.assertRaises(StructuralAcquisitionError):
            execute_structural_range_plan(
                plan, self.strong, _Descriptor(self.strong), BadSource(),
            )


if __name__ == "__main__":
    unittest.main()
