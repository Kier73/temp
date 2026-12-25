"""Tests for Active L* Quotient Inquiry -> Zero-SGD Analytic Q16 Handwriting -> Drift Self-Improvement."""
from __future__ import annotations

import ast
import pathlib
import unittest

from tempsynth.handwrite_ai import (
    OUTCOME_ACCEPTED,
    OUTCOME_REFUSED_CONFLICT,
    OUTCOME_REFUSED_REFUTED,
    ActiveLStarQuotientLearner,
    BlackBoxStatefulWorld,
    HandwriteAIError,
    handwrite_q16_automaton_network,
    run_drift_self_improvement_cycle,
)
from tempsynth.lowering import execute_tiled_vdna_artifact, lower_q16_to_vdna_tiled
from tempsynth.q16 import Q16_SCALE, assert_zero_float_json, canonical_zero_float_json
from tempsynth.rtl_lowering import lower_q16_to_verilog


class TestHandwriteAI(unittest.TestCase):
    def test_handwrite_ai_module_strict_ast_zero_float_purity(self) -> None:
        path = pathlib.Path(__file__).resolve().parents[1] / "tempsynth" / "handwrite_ai.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename="handwrite_ai.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
                self.fail(f"handwrite_ai.py:{node.lineno} contains float literal {node.value!r}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                self.fail(f"handwrite_ai.py:{node.lineno} contains true division '/'")
            if isinstance(node, ast.Name) and node.id == "float":
                self.fail(f"handwrite_ai.py:{node.lineno} references float")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [alias.name for alias in node.names]
                if mod == "math" or "math" in names:
                    self.fail(f"handwrite_ai.py:{node.lineno} imports math")

    def test_active_lstar_learns_minimal_quotient_and_handwrites_exact_q16_vdna_rtl(self) -> None:
        # 6-state redundant controller that collapses to a 3-state minimal quotient (mod 3 counter + alarm)
        actions = ("inc", "reset")

        def step(s: int, a: str) -> int:
            return 0 if a == "reset" else (s + 1) % 6

        def obs(s: int) -> tuple[int, int]:
            # Only depends on s % 3 (so states {0,3}, {1,4}, {2,5} are observationally bisimilar!)
            r = s % 3
            return (r, 1 if r == 2 else 0)

        world = BlackBoxStatefulWorld(actions, 0, step, obs)
        learner = ActiveLStarQuotientLearner(actions)
        quot = learner.learn_exact(world.query, probe_depth=4)
        self.assertEqual(quot.state_count, 3)
        self.assertTrue(quot.verify_minimality())

        hw = handwrite_q16_automaton_network(quot, name="mod3_alarm_handwritten")
        self.assertTrue(hw.exhaustive_transitions_verified)
        assert_zero_float_json(canonical_zero_float_json(hw.to_receipt_dict()))

        # Verify 100% exact trajectory match across all words up to length 5
        from itertools import product

        for length in range(6):
            for word in product(actions, repeat=length):
                _, obs_hw = hw.run_word_q16(word)
                self.assertEqual(obs_hw, world.query(word))

        # Lower handwritten Q16Network directly to vDNA-Lang tiled strands AND zero-float Verilog-2001 RTL!
        vdna_tiled = lower_q16_to_vdna_tiled(hw.network, ecc_rs32_28=True)
        self.assertGreater(len(vdna_tiled.tiles), 0)
        # Execute live vDNA tiled ribosome on EVERY (state, action) input when vdna_ref is present!
        try:
            import vdna_ref  # type: ignore[import-not-found]
        except ImportError:
            vdna_ref = None
        if vdna_ref is not None:
            for q in range(quot.state_count):
                st_vec = [Q16_SCALE if i == q else 0 for i in range(quot.state_count)]
                for a_idx in range(quot.action_count):
                    act_vec = [Q16_SCALE if i == a_idx else 0 for i in range(quot.action_count)]
                    inp = tuple(st_vec + act_vec)
                    self.assertEqual(
                        execute_tiled_vdna_artifact(vdna_tiled, inp, vdna_ref.execute_strand),
                        hw.network.run_q16(inp),
                    )
        rtl = lower_q16_to_verilog(hw.network, module_name="mod3_alarm_tile")
        self.assertEqual(rtl.zero_float_audit["status"], "PASS")
        self.assertFalse(rtl.zero_float_audit["contains_float"])

    def test_outcome_sensitive_lts_preserves_refusal_reasons_matching_vlmath_theorem(self) -> None:
        # Mirrors VLMath.Core.BisimulationCompleteness counterexample:
        # States 0 and 1 have identical present observation (7,) and self-loop under fail-closed `runStep`,
        # EXCEPT action "commit" is REFUSED_REFUTED at state 0 vs REFUSED_CONFLICT at state 1!
        # Without outcome tags, a naive observer collapses 0 and 1 to 1 state;
        # WITH outcome tags (`outcome_tag_fn`), L* separates them into 2 exact states!
        actions = ("commit", "toggle")

        def step(s: int, a: str) -> int:
            return (1 - s) if a == "toggle" else s  # commit fails closed -> self-loop

        def obs(_s: int) -> tuple[int]:
            return (7,)

        def outcome_tag(s: int, a: str) -> int:
            if a == "toggle":
                return OUTCOME_ACCEPTED
            return OUTCOME_REFUSED_REFUTED if s == 0 else OUTCOME_REFUSED_CONFLICT

        naive_world = BlackBoxStatefulWorld(actions, 0, step, obs)
        l_naive = ActiveLStarQuotientLearner(actions)
        q_naive = l_naive.learn_exact(naive_world.query, probe_depth=3)
        self.assertEqual(q_naive.state_count, 1)  # Refusal distinction lost!

        outcome_world = BlackBoxStatefulWorld(actions, 0, step, obs, outcome_tag_fn=outcome_tag)
        l_out = ActiveLStarQuotientLearner(actions)
        q_out = l_out.learn_exact(outcome_world.query, probe_depth=3)
        self.assertEqual(q_out.state_count, 2)  # Exact outcome-sensitive bisimulation preserved!

        hw = handwrite_q16_automaton_network(q_out, name="outcome_sensitive_lts")
        _, obs0 = hw.run_word_q16(())
        _, obs1 = hw.run_word_q16(("toggle",))
        self.assertEqual(obs0, (7, OUTCOME_REFUSED_REFUTED, OUTCOME_ACCEPTED))
        self.assertEqual(obs1, (7, OUTCOME_REFUSED_CONFLICT, OUTCOME_ACCEPTED))

    def test_continuous_self_improving_world_drift_monotone_refinement(self) -> None:
        # World v1: 3-state lock controller (IDLE=0 --key--> ARMED=1 --go--> OPEN=2)
        # World v2 (DRIFT): hidden lockout state LOCKED=3 entered if wrong action "go" hits in IDLE,
        # requiring "reset" to recover!
        actions = ("key", "go", "reset")

        def step_v1(s: int, a: str) -> int:
            if a == "reset":
                return 0
            if s == 0 and a == "key":
                return 1
            if s == 1 and a == "go":
                return 2
            return s

        def obs_v1(s: int) -> tuple[int, int]:
            return (1 if s == 2 else 0, 0)

        def step_v2(s: int, a: str) -> int:
            if a == "reset":
                return 0
            if s == 0 and a == "go":
                return 3  # NEW hidden lockout state!
            if s == 3:
                return 3  # stays locked until reset!
            if s == 0 and a == "key":
                return 1
            if s == 1 and a == "go":
                return 2
            return s

        def obs_v2(s: int) -> tuple[int, int]:
            # Notice IDLE (0) and LOCKED (3) look IDENTICAL immediately (0, 0)!
            # Only future experiment `("key", "go")` separates IDLE -> OPEN from LOCKED -> LOCKED!
            return (1 if s == 2 else 0, 0)

        w1 = BlackBoxStatefulWorld(actions, 0, step_v1, obs_v1)
        w2 = BlackBoxStatefulWorld(actions, 0, step_v2, obs_v2)

        cycle = run_drift_self_improvement_cycle(w1, w2, probe_depth=4)
        self.assertEqual(cycle["v1"]["state_count"], 3)
        self.assertEqual(cycle["v2"]["state_count"], 4)
        self.assertTrue(cycle["v2"]["monotone_suffix_retention"])
        self.assertGreaterEqual(cycle["drift_detection"]["witness_length"], 2)
        self.assertFalse(cycle["contains_float"])

        # Verify v2 handwritten Q16Network accurately distinguishes hidden LOCKED state vs IDLE!
        hw2 = cycle["v2"]["handwritten"]
        self.assertEqual(hw2.run_word_q16(("key", "go"))[1], (1, 0))
        self.assertEqual(hw2.run_word_q16(("go", "key", "go"))[1], (0, 0))
        self.assertEqual(hw2.run_word_q16(("go", "reset", "key", "go"))[1], (1, 0))

    def test_fail_closed_invalid_obs_and_overflow(self) -> None:
        w_bad = BlackBoxStatefulWorld(("a",), 0, lambda s, a: s, lambda s: (40000,))
        learner = ActiveLStarQuotientLearner(("a",))
        with self.assertRaises(HandwriteAIError):
            learner.learn_exact(w_bad.query)

        # Float or bool in outcome_tag_fn MUST fail closed (no silent int() truncation!)
        w_float_tag = BlackBoxStatefulWorld(
            ("a",), 0, lambda s, a: s, lambda s: (1,), outcome_tag_fn=lambda s, a: 1.9,  # type: ignore[arg-type,return-value]
        )
        with self.assertRaises(HandwriteAIError):
            w_float_tag.query(())

        w_bool_tag = BlackBoxStatefulWorld(
            ("a",), 0, lambda s, a: s, lambda s: (1,), outcome_tag_fn=lambda s, a: True,  # type: ignore[arg-type,return-value]
        )
        with self.assertRaises(HandwriteAIError):
            w_bool_tag.query(())

        # Ragged observation dimensions across states MUST fail closed with HandwriteAIError (not IndexError)
        w_ragged = BlackBoxStatefulWorld(
            ("a",), 0, lambda s, a: 1 - s, lambda s: (1,) if s == 0 else (1, 2)
        )
        with self.assertRaises(HandwriteAIError):
            ActiveLStarQuotientLearner(("a",)).learn_exact(w_ragged.query, probe_depth=2)

    def test_large_32_state_8_action_boundary_observations_vdna_and_rtl(self) -> None:
        # Stress test |Q|=32, |Sigma|=8 with exact Q16 boundary observations (-32767, +32767)
        actions = tuple(f"a{i}" for i in range(8))

        def step32(s: int, a: str) -> int:
            return (s * 3 + int(a[1:]) + 1) % 32

        def obs32(s: int) -> tuple[int, int]:
            if s == 0:
                return (-32767, 32767)
            if s == 31:
                return (32767, -32767)
            return (s * 1000 - 15000, -s * 500)

        w32 = BlackBoxStatefulWorld(actions, 0, step32, obs32)
        q32 = ActiveLStarQuotientLearner(actions).learn_exact(w32.query, probe_depth=2)
        self.assertEqual(q32.state_count, 32)
        hw32 = handwrite_q16_automaton_network(q32, name="q32_a8_boundary")
        self.assertTrue(hw32.exhaustive_transitions_verified)
        rtl32 = lower_q16_to_verilog(hw32.network, module_name="q32_a8_tile")
        self.assertEqual(rtl32.zero_float_audit["status"], "PASS")
        vdna32 = lower_q16_to_vdna_tiled(hw32.network, ecc_rs32_28=True)
        self.assertGreater(len(vdna32.tiles), 0)
        try:
            import vdna_ref  # type: ignore[import-not-found]
        except ImportError:
            vdna_ref = None
        if vdna_ref is not None:
            for q in (0, 15, 31):
                st_vec = [Q16_SCALE if i == q else 0 for i in range(32)]
                for a_i in (0, 7):
                    act_vec = [Q16_SCALE if i == a_i else 0 for i in range(8)]
                    inp = tuple(st_vec + act_vec)
                    self.assertEqual(
                        execute_tiled_vdna_artifact(vdna32, inp, vdna_ref.execute_strand),
                        hw32.network.run_q16(inp),
                    )


if __name__ == "__main__":
    unittest.main()
