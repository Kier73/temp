"""Tests for arbitrary-width exact GF(2) ANF active synthesis over TBOOL2 sources."""
from __future__ import annotations

import hashlib
import unittest
from dataclasses import dataclass

from tempsynth.anf_synthesis import (
    SCHEMA_V2,
    TBOOL2_HEADER_BYTES,
    ANFSynthesisError,
    GF2IncrementalANFSolver,
    NoConsistentANFModelError,
    encode_tbool2,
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

    def test_full_degree_and_one_bit_exhaustive_synthesis_succeed(self):
        # 1-bit inversion (degree 1 == dimension 1 => exhaustive 2/2 states)
        p1 = encode_tbool2(1, lambda s: (1 - s[0],))
        r1 = _MemoryRangeSource(p1, "https://example.invalid/inv1.tbool2")
        env1 = synthesize_boolean_anf_source_adaptive(r1, r1.locator, degree_ladder=(0, 1))
        self.assertEqual(env1["search"]["max_degree"], 1)
        self.assertTrue(env1["verification"]["all_domain_states_observed"])
        self.assertEqual(env1["verification"]["heldout_count"], 0)
        self.assertEqual(env1["search"]["degree_ladder"][-1]["outcome"], "identified_exhaustively")
        for x in ((0,), (1,)):
            self.assertEqual(evaluate_boolean_expression(env1["model"]["expressions"][0], x), 1 - x[0])

        # 3-bit full-degree cubic (degree 3 == dimension 3 => exhaustive 8/8 states)
        fn3 = lambda s: (s[0] & s[1] & s[2], s[1], s[2])
        p3 = encode_tbool2(3, fn3)
        r3 = _MemoryRangeSource(p3, "https://example.invalid/cubic3.tbool2")
        env3 = synthesize_boolean_anf_source_adaptive(r3, r3.locator, degree_ladder=(1, 2, 3))
        self.assertEqual(env3["search"]["max_degree"], 3)
        self.assertTrue(env3["verification"]["all_domain_states_observed"])
        self.assertEqual(env3["search"]["degree_ladder"][-1]["outcome"], "identified_exhaustively")
        for idx in range(8):
            st = tuple((idx >> (2 - i)) & 1 for i in range(3))
            pred = tuple(evaluate_boolean_expression(e, st) for e in env3["model"]["expressions"])
            self.assertEqual(pred, fn3(st))

    def test_stratified_heldout_catches_32bit_high_weight_trap_and_covers_80bit_upper_bits(self):
        from tempsynth.anf_synthesis import (
            TBOOL2_MAGIC,
            _default_heldout_states,
            row_bytes_for_dimension,
        )

        class _VirtualTBOOL2:
            def __init__(self, dim: int, fn):
                self.dim = dim
                self.fn = fn
                self.row_bytes = row_bytes_for_dimension(dim)
                self.size = TBOOL2_HEADER_BYTES + (1 << dim) * self.row_bytes
                self.header = (
                    TBOOL2_MAGIC
                    + dim.to_bytes(2, "little")
                    + self.row_bytes.to_bytes(2, "little")
                )
                self.rev = "sha256:" + hashlib.sha256(self.header).hexdigest()

            def describe(self) -> _Descriptor:
                return _Descriptor(
                    locator=f"https://example.invalid/virtual-{self.dim}.tbool2",
                    revision_id=self.rev,
                    revision_strength="strong",
                    size=self.size,
                )

            def read_range(self, start: int, length: int) -> _RangeObservation:
                if start == 0 and length == TBOOL2_HEADER_BYTES:
                    chunk = self.header
                else:
                    row_idx = (start - TBOOL2_HEADER_BYTES) // self.row_bytes
                    st = tuple((row_idx >> (self.dim - 1 - i)) & 1 for i in range(self.dim))
                    mask = sum(b << i for i, b in enumerate(self.fn(st)))
                    chunk = mask.to_bytes(self.row_bytes, "little")
                return _RangeObservation(
                    start=start, end=start + length - 1, total_length=self.size,
                    data=chunk, revision_id=self.rev,
                    content_digest=hashlib.sha256(chunk).hexdigest(),
                )

        # Trap vanishes identically on all weight-32 and weight-31 states!
        def fn32_trap(s: tuple[int, ...]) -> tuple[int, ...]:
            trap = (1 ^ s[30]) & (1 ^ s[31]) & s[0] & s[1]
            return (s[0] ^ trap,) + s[1:]

        v32 = _VirtualTBOOL2(32, fn32_trap)
        with self.assertRaises(ANFSynthesisError):
            synthesize_boolean_anf_source_adaptive(
                v32, v32.describe().locator, degree_ladder=(1, 2), heldout_challenges=32,
            )

        # 80-bit held-out states must actively vary bits 0..15 (beyond 64-bit SplitMix width)
        ch80 = _default_heldout_states(80, 1, {}, 64)
        self.assertEqual(len(ch80), 64)
        # Exclude the single all-ones state and weight-79 states; verify upper 16 bits have both 0s and 1s
        non_high = [st for st in ch80 if sum(st) < 79]
        self.assertGreaterEqual(len(non_high), 32)
        upper_ones = sum(sum(st[:16]) for st in non_high)
        self.assertGreater(upper_ones, 0)
        self.assertLess(upper_ones, len(non_high) * 16)


if __name__ == "__main__":
    unittest.main()
