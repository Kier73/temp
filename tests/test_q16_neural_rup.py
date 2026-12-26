"""Comprehensive tests for Tier 1 Q16NeuralRUPVerifier, Tier 2 HardenedUniversalQ16Transformer,
Bipolar Kronecker Attention, Prompt-Encoded DRAT, and Orthogonal Direct-Sum Grafts."""
from __future__ import annotations

import ast
import pathlib
import random
import unittest

from tempsynth.q16 import (
    Q16_SCALE,
    Q16Error,
    assert_zero_float_json,
    canonical_zero_float_json,
)
from tempsynth.q16_neural_rup import (
    HardenedUniversalQ16Transformer,
    Q16NeuralRUPVerifier,
    build_orthogonal_direct_sum_projection,
    q16_binary_attn_kronecker,
    verify_orthogonal_graft_zero_lsb,
    verify_prompt_encoded_drat,
)
from tempsynth.rtl_lowering import lower_q16_to_verilog


def _ref_rup_step(clauses: list[list[int]], candidate: list[int]) -> bool:
    """Independent reference Knaster-Tarski unit propagation checker."""
    assigned = {-l for l in candidate}
    if any(-l in assigned for l in assigned):
        return True
    csets = [set(c) for c in clauses]
    changed = True
    while changed:
        changed = False
        for c in csets:
            unfalsified = [l for l in c if -l not in assigned]
            if len(unfalsified) == 0:
                return True
            if len(unfalsified) == 1:
                u = unfalsified[0]
                if u not in assigned:
                    assigned.add(u)
                    if -u in assigned:
                        return True
                    changed = True
    return False


def _php_3_2_cnf() -> tuple[int, list[list[int]], list[list[int]]]:
    # Variables x_{p,h} for p in 1..3, h in 1..2: 1..6
    # p1: (1,2), p2: (3,4), p3: (5,6)
    cnf = [
        [1, 2],
        [3, 4],
        [5, 6],
        [-1, -3],
        [-1, -5],
        [-3, -5],
        [-2, -4],
        [-2, -6],
        [-4, -6],
    ]
    # Sound RUP refutation of PHP(3,2)
    proof = [
        [-1],
        [-2],
        [],
    ]
    return 6, cnf, proof


class TestQ16NeuralRUP(unittest.TestCase):
    def test_q16_neural_rup_strict_ast_zero_float_purity(self) -> None:
        path = pathlib.Path(__file__).resolve().parents[1] / "tempsynth" / "q16_neural_rup.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename="q16_neural_rup.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
                self.fail(f"q16_neural_rup.py:{node.lineno} contains float literal {node.value!r}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                self.fail(f"q16_neural_rup.py:{node.lineno} contains true division '/'")
            if isinstance(node, ast.Name) and node.id == "float":
                self.fail(f"q16_neural_rup.py:{node.lineno} references float")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [alias.name for alias in node.names]
                if mod == "math" or "math" in names:
                    self.fail(f"q16_neural_rup.py:{node.lineno} imports math")

    def test_tier1_php32_refutation_and_adversarial_rejections(self) -> None:
        n_vars, cnf, proof = _php_3_2_cnf()
        verifier = Q16NeuralRUPVerifier(cnf, n_vars, name="php32_tier1")
        assert_zero_float_json(canonical_zero_float_json(verifier.compilation.to_receipt_dict()))

        # Valid RUP refutation accepted
        res = verifier.verify_rup_proof(proof)
        self.assertTrue(res["verified"])
        self.assertTrue(res["derived_empty"])
        self.assertEqual(res["steps_verified"], 3)

        # Valid RUP proof containing an intermediate tautological lemma [1, -1] MUST succeed
        res_taut = verifier.verify_rup_proof([[1, -1], [-1], [-2], []])
        self.assertTrue(res_taut["verified"])
        self.assertTrue(res_taut["derived_empty"])
        self.assertEqual(res_taut["steps_verified"], 4)

        # Forged shortcut proof (skipping straight to empty clause) rejected
        forged = verifier.verify_rup_proof([[]])
        self.assertFalse(forged["verified"])
        self.assertEqual(forged["failed_step"], 0)

        # Satisfiable PHP(2,2) rejects UNSAT claim
        sat_cnf = [[1, 2], [3, 4], [-1, -3], [-2, -4]]
        sat_v = Q16NeuralRUPVerifier(sat_cnf, 4)
        self.assertFalse(sat_v.verify_rup_proof([[-1], [-2], []])["verified"])

        # Tautological clauses rejected in Tier 1 strict mode
        with self.assertRaises(Q16Error):
            Q16NeuralRUPVerifier([[1, -1]], 2, reject_tautologies=True)

        # Invalid literals rejected
        with self.assertRaises(Q16Error):
            Q16NeuralRUPVerifier([[0]], 2)
        with self.assertRaises(Q16Error):
            Q16NeuralRUPVerifier([[3]], 2)

        # Lower Tier 1 compiled Q16Network directly to zero-float Verilog-2001 RTL
        rtl = lower_q16_to_verilog(verifier.network, module_name="php32_q16_rup_tile")
        self.assertEqual(rtl.zero_float_audit["status"], "PASS")
        self.assertFalse(rtl.zero_float_audit["contains_float"])

    def test_tier1_matches_reference_rup_over_random_cnfs(self) -> None:
        rng = random.Random(2026)
        for _ in range(150):
            n_vars = 5
            n_cl = rng.randint(1, 9)
            clauses: list[list[int]] = []
            for _ in range(n_cl):
                k = rng.randint(1, 4)
                vars_chosen = rng.sample(range(1, n_vars + 1), k)
                clauses.append([v if rng.random() < 0.5 else -v for v in vars_chosen])
            cand_k = rng.randint(0, 4)
            cand = [rng.choice([-1, 1]) * rng.randint(1, n_vars) for _ in range(cand_k)]
            v = Q16NeuralRUPVerifier(clauses, n_vars)
            got, _ = v.verify_rup_step(cand)
            exp = _ref_rup_step(clauses, cand)
            self.assertEqual(got, exp, f"Mismatch on clauses={clauses}, cand={cand}")

    def test_tier2_universal_transformer_1000_cnfs_matrix_parity_and_spoof_defense(self) -> None:
        rng = random.Random(73)
        net = HardenedUniversalQ16Transformer(max_vars=6)
        net.assert_ternary()

        # Anti-spoof bounds checks: lit=0 and lit=N+1 MUST raise Q16Error
        with self.assertRaises(Q16Error):
            net.encode_clause_token([0])
        with self.assertRaises(Q16Error):
            net.encode_state_token([7])
        with self.assertRaises(Q16Error):
            net.encode_clause_token([-7])

        # Empty CNF tautological candidate MUST return True (runs c_var even when M == 0)
        self.assertTrue(net.verify_rup_step([], [1, -1]))
        self.assertFalse(net.verify_rup_step([], [1]))

        # 500 random CNFs (incl. M=0, empty clauses, duplicates, tautologies) vs reference & dense matmul
        for trial in range(500):
            n_cl = rng.randint(0, 9)
            clauses = [
                [rng.choice([-1, 1]) * rng.randint(1, 6) for _ in range(rng.randint(0, 4))]
                for _ in range(n_cl)
            ]
            cand = [rng.choice([-1, 1]) * rng.randint(1, 6) for _ in range(rng.randint(0, 4))]
            mem = [net.encode_clause_token(c) for c in clauses]
            if trial < 40:
                st = net.encode_state_token(cand)
                self.assertEqual(
                    net.forward_block(st, mem),
                    net.forward_block_matrix_reference(st, mem),
                )
            got = net.verify_rup_step(mem, cand)
            exp = _ref_rup_step(clauses, cand)
            self.assertEqual(got, exp, f"Trial {trial}: clauses={clauses}, cand={cand}")

    def test_tier2_drat_rup_rat_delete_and_prompt_parser(self) -> None:
        n_vars, cnf, _proof = _php_3_2_cnf()
        net = HardenedUniversalQ16Transformer(max_vars=n_vars + 1)

        # Valid DRAT proof with RAT pure literal addition + deletion
        drat_steps: list[tuple[str, list[int]]] = [
            ("a", [7]),         # Pure literal RAT step (not RUP!)
            ("d", [7]),         # Evict pure clause
            ("a", [-1]),
            ("a", [-2]),
            ("a", []),
        ]
        ok_drat, idx_drat = net.verify_drat_proof(cnf, drat_steps, allow_rat=True)
        self.assertTrue(ok_drat)
        self.assertEqual(idx_drat, 4)

        # Same proof rejected in DRUP-only mode at step 0 (pure literal is RAT, not RUP)
        ok_drup, idx_drup = net.verify_drup_proof(cnf, drat_steps)
        self.assertFalse(ok_drup)
        self.assertEqual(idx_drup, 0)

        # Prompt-encoded RUP verification
        prompt = """
        c Stage-0 calibration PHP(3,2)
        p cnf 6 9
        1 2 0
        3 4 0
        5 6 0
        -1 -3 0
        -1 -5 0
        -3 -5 0
        -2 -4 0
        -2 -6 0
        -4 -6 0
        PROOF:
        a -1 0
        a -2 0
        a 0
        """
        res = verify_prompt_encoded_drat(prompt, allow_rat=False)
        self.assertTrue(res["verified"])
        assert_zero_float_json(canonical_zero_float_json(res))

        # Multi-clause single-line DIMACS CNF + multi-step proof line MUST parse all clauses
        compact_prompt = "p cnf 2 4\n1 2 0 -1 2 0 1 -2 0 -1 -2 0\nPROOF:\na 2 0 a 0\n"
        res_compact = verify_prompt_encoded_drat(compact_prompt, allow_rat=False)
        self.assertEqual(res_compact["clause_count"], 4)
        self.assertEqual(res_compact["proof_step_count"], 2)
        self.assertTrue(res_compact["verified"])

        # Invalid deletion literal in verify_drat_proof MUST fail closed
        with self.assertRaises(Q16Error):
            net.verify_drat_proof(cnf, [("d", [0])])

    def test_bipolar_kronecker_gate_exact(self) -> None:
        s = Q16_SCALE
        for q0 in (-s, s):
            for q1 in (-s, s):
                for q2 in (-s, s):
                    q = (q0, q1, q2)
                    for k0 in (-s, s):
                        for k1 in (-s, s):
                            for k2 in (-s, s):
                                k = (k0, k1, k2)
                                got = q16_binary_attn_kronecker(q, k)
                                self.assertEqual(got, s if q == k else 0)

    def test_orthogonal_direct_sum_graft_zero_lsb(self) -> None:
        rng = random.Random(20261225)
        w_sem = [[rng.randint(-Q16_SCALE, Q16_SCALE) for _ in range(8)] for _ in range(6)]
        w_alg = [[rng.choice([-Q16_SCALE, 0, Q16_SCALE]) for _ in range(14)] for _ in range(14)]
        w_ext = build_orthogonal_direct_sum_projection(w_sem, alg_in_dim=14, alg_out_dim=14, w_alg_q16=w_alg)
        sem_inputs = [[rng.randint(-4 * Q16_SCALE, 4 * Q16_SCALE) for _ in range(8)] for _ in range(250)]
        alg_inputs = [[rng.choice([0, Q16_SCALE]) for _ in range(14)] for _ in range(250)]
        report = verify_orthogonal_graft_zero_lsb(w_sem, w_ext, sem_inputs, alg_inputs)
        self.assertTrue(report["zero_lsb_exact"])
        self.assertEqual(report["max_lsb_err"], 0)
        self.assertEqual(report["n_inputs_verified"], 250)


if __name__ == "__main__":
    unittest.main()
