"""Tests for arbitrary-width exact GF(2) ANF active synthesis over TBOOL2 sources."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import unittest

from tempsynth.anf_synthesis import (
    ANFSynthesisError,
    GF2IncrementalANFSolver,
    NoConsistentANFModelError,
    SCHEMA_V2,
    TBOOL2_HEADER_BYTES,
    encode_tbool2,
    monomial_basis,
    synthesize_boolean_anf_source_adaptive,
)
from tempsynth.boolean_synthesis import evaluate_boolean_expression


@dataclass(frozen=True)
class _Descriptor:
    locator: str
    revision_id: str
    revision_strength: str
    size: int
    media_type: str = "application/octet-stream"


@dataclass(frozen=True)
class _RangeObservation:
    start: int
    end: int
    total_length: int
    data: bytes
    revision_id: str
    content_digest: str


class _MemoryRangeSource:
    """Strict FileVisor-compatible byte-range source tracking exact transfer costs."""

    def __init__(self, payload: bytes, locator: str, revision: str = "sha256:tbool2-rev-1"):
        self.payload = payload
        self.locator = locator
        self.revision = revision
        self.range_reads = 0
        self.bytes_read = 0

    def describe(self) -> _Descriptor:
        return _Descriptor(
            locator=self.locator,
            revision_id=self.revision,
            revision_strength="strong",
            size=len(self.payload),
        )

    def read_range(self, start: int, length: int) -> _RangeObservation:
        if start < 0 or length < 1 or start + length > len(self.payload):
            raise ValueError("range out of bounds")
        chunk = self.payload[start : start + length]
        self.range_reads += 1
        self.bytes_read += len(chunk)
        return _RangeObservation(
            start=start,
            end=start + length - 1,
            total_length=len(self.payload),
            data=chunk,
            revision_id=self.revision,
            content_digest=hashlib.sha256(chunk).hexdigest(),
        )


def _nonlinear_16bit_nfsr(state: tuple[int, ...]) -> tuple[int, ...]:
    """16-bit quadratic nonlinear shift/mixing transition (65,536 states)."""
    # Bit 0 gets nonlinear feedback; bits 1..15 shift with cross-quadratic taps
    fb0 = state[15] ^ state[11] ^ (state[0] & state[3]) ^ (state[2] & state[7]) ^ 1
    out = [fb0]
    for i in range(1, 16):
        bit = state[i - 1]
        if i == 5:
            bit ^= state[4] & state[9]
        elif i == 10:
            bit ^= state[1] & state[13]
        elif i == 15:
            bit ^= state[6] & state[14]
        out.append(bit)
    return tuple(out)


def _cubic_10bit_transition(state: tuple[int, ...]) -> tuple[int, ...]:
    """10-bit degree-3 nonlinear transition (1,024 states)."""
    fb = state[9] ^ state[6] ^ (state[0] & state[2]) ^ (state[1] & state[4] & state[7])
    return (fb,) + state[:9]


class ANFSynthesisTests(unittest.TestCase):
    def test_16bit_nonlinear_tbool2_synthesis_escalates_and_matches_all_65536_states(self):
        payload = encode_tbool2(16, _nonlinear_16bit_nfsr)
        self.assertEqual(len(payload), TBOOL2_HEADER_BYTES + (1 << 16) * 2)  # 131,084 bytes
        locator = "https://example.invalid/fixtures/nfsr-16bit.tbool2"
        remote = _MemoryRangeSource(payload, locator)

        envelope = synthesize_boolean_anf_source_adaptive(
            remote,
            locator,
            degree_ladder=(1, 2, 3),
            heldout_challenges=64,
        )

        self.assertEqual(envelope["schema"], SCHEMA_V2)
        self.assertEqual(envelope["wire_format"]["name"], "TBOOL2")
        self.assertEqual(envelope["wire_format"]["dimension"], 16)
        self.assertEqual(envelope["wire_format"]["row_bytes"], 2)
        self.assertEqual(envelope["search"]["max_degree"], 2)
        self.assertEqual(envelope["search"]["selected_stage"], 1)
        # Stage 0 (degree 1) MUST be refuted by a real held-out counterexample!
        ladder = envelope["search"]["degree_ladder"]
        self.assertEqual(len(ladder), 2)
        self.assertEqual(ladder[0]["outcome"], "refuted_by_heldout_counterexample")
        self.assertIsNotNone(ladder[0]["counterexample"])
        self.assertEqual(ladder[1]["outcome"], "identified_and_heldout_passed")
        self.assertTrue(envelope["verification"]["heldout_passed"])
        self.assertEqual(envelope["verification"]["heldout_count"], 64)
        self.assertEqual(envelope["retention"]["raw_source_bytes_retained"], 0)

        # Massive transfer compression: read < 0.5% of the 131,084-byte address space
        self.assertEqual(remote.bytes_read, envelope["search"]["bytes_transferred"])
        self.assertLess(remote.bytes_read, 500)
        self.assertGreater(envelope["search"]["transfer_compression_milli"], 250_000)

        # Exhaustive ground-truth oracle check over ALL 65,536 states of GF(2)^16!
        expressions = envelope["model"]["expressions"]
        for idx in range(1 << 16):
            state = tuple((idx >> (15 - i)) & 1 for i in range(16))
            expected = _nonlinear_16bit_nfsr(state)
            predicted = tuple(evaluate_boolean_expression(expr, state, max_depth=64) for expr in expressions)
            if predicted != expected:
                self.fail(f"mismatch at state {state}: predicted={predicted}, expected={expected}")

    def test_10bit_cubic_escalates_through_degrees_1_2_to_3(self):
        payload = encode_tbool2(10, _cubic_10bit_transition)
        locator = "https://example.invalid/fixtures/cubic-10bit.tbool2"
        remote = _MemoryRangeSource(payload, locator)

        envelope = synthesize_boolean_anf_source_adaptive(
            remote,
            locator,
            degree_ladder=(1, 2, 3),
            heldout_challenges=32,
        )
        self.assertEqual(envelope["search"]["max_degree"], 3)
        self.assertEqual(envelope["search"]["selected_stage"], 2)
        ladder = envelope["search"]["degree_ladder"]
        self.assertEqual(ladder[0]["outcome"], "refuted_by_heldout_counterexample")
        self.assertIn(ladder[1]["outcome"], ("refuted_by_prior_observation", "refuted_by_heldout_counterexample"))
        self.assertEqual(ladder[2]["outcome"], "identified_and_heldout_passed")
        # Verify all 1,024 states exact
        expressions = envelope["model"]["expressions"]
        for idx in range(1 << 10):
            state = tuple((idx >> (9 - i)) & 1 for i in range(10))
            expected = _cubic_10bit_transition(state)
            predicted = tuple(evaluate_boolean_expression(expr, state, max_depth=64) for expr in expressions)
            self.assertEqual(predicted, expected)

    def test_refuses_insufficient_degree_ladder_and_revision_drift(self):
        payload = encode_tbool2(4, lambda s: (s[0] & s[1] & s[2], s[1], s[2], s[3]))
        remote = _MemoryRangeSource(payload, "https://example.invalid/cubic4.tbool2")
        with self.assertRaises(ANFSynthesisError):
            synthesize_boolean_anf_source_adaptive(remote, remote.locator, degree_ladder=(1, 2), heldout_challenges=4)

        class _DriftingSource(_MemoryRangeSource):
            def read_range(self, start: int, length: int) -> _RangeObservation:
                obs = super().read_range(start, length)
                if self.range_reads > 2:
                    return _RangeObservation(
                        obs.start, obs.end, obs.total_length, obs.data,
                        "sha256:drifted", obs.content_digest,
                    )
                return obs

        drifting = _DriftingSource(payload, "https://example.invalid/drift.tbool2")
        with self.assertRaises(ANFSynthesisError):
            synthesize_boolean_anf_source_adaptive(drifting, drifting.locator, degree_ladder=(1, 2, 3))

    def test_gf2_incremental_solver_detects_inconsistency(self):
        solver = GF2IncrementalANFSolver(3, 1)
        # x0 AND x1 is degree 2, cannot fit degree 1
        for state in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            self.assertTrue(solver.add_observation(state, (state[0] & state[1], 0, 0)))
        self.assertTrue(solver.is_full_rank)
        with self.assertRaises(NoConsistentANFModelError):
            solver.add_observation((1, 1, 0), (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
