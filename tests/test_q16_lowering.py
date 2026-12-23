"""Comprehensive & adversarial tests for tempsynth zero-float Q16.16 backend and multi-target lowering."""
from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tempsynth import (
    Q16_SCALE,
    CandidateProposal,
    CEGISRun,
    ComponentSpec,
    CounterexampleGuidedEvolution,
    EvaluatorRegistry,
    ExperimentCase,
    Layer,
    LoweringError,
    ManualNetwork,
    ModelGraph,
    Port,
    Q16Error,
    Q16Layer,
    Q16Network,
    Q16SparseLayer,
    SparseLayer,
    SynthesisLab,
    SynthesisPolicy,
    assert_zero_float_json,
    canonical_zero_float_json,
    lower_q16_to_procedural_genome_cert,
    lower_q16_to_vdna,
    lower_q16_to_vlkc_affine_z32_spec,
    q16_activate,
    q16_add_sat,
    q16_from_rational,
    q16_mul_ceil_nat,
    q16_mul_tie_even,
    q16_network_from_manifest,
    quantize_manual_network_to_q16,
    register_core_evaluators,
)
from tempsynth.q16 import I32_MAX, I32_MIN

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent


def _load_vdna_ref():
    p = WORKSPACE_ROOT / "vDNA-Lang" / "reference" / "stage1" / "vdna_ref.py"
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_live_vdna_ref", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestQ16BackendAndLowering(unittest.TestCase):
    def test_q16_module_strict_ast_zero_float_purity(self) -> None:
        src = (REPO_ROOT / "tempsynth" / "q16.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="q16.py")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
                self.fail(f"q16.py:{node.lineno} contains float literal {node.value!r}")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                self.fail(f"q16.py:{node.lineno} contains true float division `/`")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], {"math", "cmath", "numpy", "scipy"})
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], {"math", "cmath", "numpy", "scipy"})
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {"float", "complex"})

    def test_q16_primitives_and_edge_cases(self) -> None:
        # Exact ties-to-even rounding: 0.5 -> 0 (even), 1.5 -> 2 (even), -1.5 -> -2 (even)
        self.assertEqual(q16_mul_tie_even(Q16_SCALE, Q16_SCALE), Q16_SCALE)
        self.assertEqual(q16_mul_tie_even(1, 32768), 0)
        self.assertEqual(q16_mul_tie_even(3, 32768), 2)
        self.assertEqual(q16_mul_tie_even(-3, 32768), -2)
        self.assertEqual(q16_from_rational(1, 2), 32768)
        self.assertEqual(q16_from_rational(-3, 4), -49152)

        # Saturation at int32 bounds
        i32_max = (1 << 31) - 1
        i32_min = -(1 << 31)
        self.assertEqual(q16_add_sat(i32_max, 1), i32_max)
        self.assertEqual(q16_add_sat(i32_min, -1), i32_min)

        # Branchless step at every boundary including extremes
        for x, exp in ((i32_min, 0), (-1, 0), (0, Q16_SCALE), (1, Q16_SCALE), (i32_max, Q16_SCALE)):
            self.assertEqual(q16_activate("step", x), exp)

        # pwl_tanh odd symmetry and exact saturation
        for x in (0, 16384, 32768, 65536, 98304, 200000):
            self.assertEqual(q16_activate("pwl_tanh", -x), -q16_activate("pwl_tanh", x))
        self.assertEqual(q16_activate("pwl_tanh", 32768), 32768)
        self.assertEqual(q16_activate("pwl_tanh", 98304), Q16_SCALE)
        self.assertEqual(q16_activate("pwl_tanh", 200000), Q16_SCALE)

        # Reject floats and bools fail-closed
        with self.assertRaises(Q16Error):
            Q16Layer(weights=((1.0,),), biases=(0,))  # type: ignore[arg-type]
        with self.assertRaises(Q16Error):
            Q16Layer(weights=((True,),), biases=(0,))  # type: ignore[arg-type]

        # Soundness of ceiling Q16 multiplication matching VLDGenomicAlgebra.lean
        for a in (0, 1, 17, 65536, 100000):
            for b in (0, 1, 29, 65536, 77777):
                self.assertLessEqual(a * b, q16_mul_ceil_nat(a, b) * Q16_SCALE)

    def test_quantize_xor_network_and_zonotope_bound(self) -> None:
        xor_float = ManualNetwork(
            input_size=2,
            layers=(
                Layer(weights=((1.0, 1.0), (1.0, 1.0)), biases=(-0.5, -1.5), activation="step"),
                SparseLayer(input_size=2, connections=(((0, 1.0), (1, -2.0)),), biases=(-0.5,), activation="step"),
            ),
            name="manual-xor",
        )
        xor_q16 = quantize_manual_network_to_q16(xor_float)
        man = xor_q16.manifest()
        assert_zero_float_json(canonical_zero_float_json(man))
        self.assertEqual(q16_network_from_manifest(man).fingerprint, xor_q16.fingerprint)

        for a in (0, 1):
            for b in (0, 1):
                out = xor_q16.run_q16((a * Q16_SCALE, b * Q16_SCALE))
                self.assertEqual(out, ((a ^ b) * Q16_SCALE,))

        # Continuous ReLU network zonotope soundness check under perturbation |dx| <= rho0
        relu_net = Q16Network(
            input_size=2,
            layers=(
                Q16Layer(weights=((Q16_SCALE, -32768), (49152, Q16_SCALE)), biases=(1000, -2000), activation="relu"),
                Q16Layer(weights=((32768, 65536),), biases=(500,), activation="hard_tanh"),
            ),
            name="relu-zono",
        )
        rho0 = 256
        zb = relu_net.certify_zonotope_bound(rho0)
        self.assertTrue(zb["continuous_lipschitz_valid"])
        base = relu_net.run_q16((20000, -15000))
        for da in (-rho0, rho0):
            for db in (-rho0, rho0):
                pert = relu_net.run_q16((20000 + da, -15000 + db))
                self.assertLessEqual(abs(pert[0] - base[0]), zb["final_rho_q16"])

    def test_zero_float_cegis_evolution_over_q16_networks(self) -> None:
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)

        def make_graph(w1: int, b1: int, name: str) -> ModelGraph:
            net = Q16Network(
                input_size=2,
                layers=(
                    Q16Layer(weights=((Q16_SCALE, Q16_SCALE), (Q16_SCALE, Q16_SCALE)), biases=(b1, -98304), activation="step"),
                    Q16Layer(weights=((Q16_SCALE, w1),), biases=(-32768,), activation="step"),
                ),
                name=name,
            )
            comp = ComponentSpec(
                component_id="xor_q16",
                evaluator_id="q16_network",
                evaluator_version="1",
                inputs=(Port("values_q16", "number_vector"),),
                output=Port("out_q16", "number_vector"),
                config={"model": net.manifest(), "model_fingerprint": net.fingerprint},
            )
            return ModelGraph((comp,), (), name=name)

        def xor_oracle(case: ExperimentCase):
            a, b = case.external_inputs["xor_q16"]["values_q16"]
            return [((1 if a >= 32768 else 0) ^ (1 if b >= 32768 else 0)) * Q16_SCALE]

        lab = SynthesisLab(registry, xor_oracle, oracle_id="q16.xor", oracle_version="1")
        cases = [
            ExperimentCase(f"c{a}{b}", {"xor_q16": {"values_q16": [a * Q16_SCALE, b * Q16_SCALE]}}, critical=True)
            for a in (0, 1)
            for b in (0, 1)
        ]
        # Start with buggy OR-like candidate (w1 = +Q16_SCALE instead of -2*Q16_SCALE)
        init_prop = CandidateProposal("init-or", make_graph(Q16_SCALE, -32768, "init-or"), "xor_q16", "initial")

        def propose(parent, counterexamples, rnd):
            self.assertGreater(len(counterexamples), 0)
            g = make_graph(-2 * Q16_SCALE, -32768, f"fixed-r{rnd}")
            return (CandidateProposal(f"cand-r{rnd}", g, "xor_q16", "fix inhibition", parent.graph.fingerprint),)

        cegis = CounterexampleGuidedEvolution(lab, propose, lambda p, r, rnd: (), max_rounds=3)
        run: CEGISRun = cegis.run("q16-xor-cegis", init_prop, cases, policy=SynthesisPolicy())
        self.assertTrue(run.verify())
        self.assertEqual(run.accepted_candidate_id, "cand-r1")
        # Full CEGIS receipt must be 100% zero-float!
        assert_zero_float_json(canonical_zero_float_json(run.to_dict()))

    def test_live_vdna_ribosome_bit_identical_lowering_and_rs_healing(self) -> None:
        vdna_ref = _load_vdna_ref()
        if vdna_ref is None:
            self.skipTest("vDNA-Lang sibling repo not present")

        # Test ALL 5 activations (linear, relu, step, hard_tanh, pwl_tanh) across dense + sparse multi-layer networks!
        nets = [
            Q16Network(
                input_size=2,
                layers=(
                    Q16Layer(weights=((Q16_SCALE, Q16_SCALE), (Q16_SCALE, Q16_SCALE)), biases=(-32768, -98304), activation="step"),
                    Q16SparseLayer(input_size=2, connections=(((0, Q16_SCALE), (1, -2 * Q16_SCALE)),), biases=(-32768,), activation="step"),
                ),
                name="xor-step-q16",
            ),
            Q16Network(
                input_size=3,
                layers=(
                    Q16Layer(
                        weights=((49152, -32768, 16384), (-65536, 98304, 32768), (32768, 32768, -49152)),
                        biases=(1234, -5678, 910),
                        activation="relu",
                    ),
                    Q16Layer(
                        weights=((65536, -32768, 16384), (-16384, 49152, 65536)),
                        biases=(-10000, 20000),
                        activation="pwl_tanh",
                    ),
                    Q16Layer(
                        weights=((49152, -65536),),
                        biases=(4096,),
                        activation="hard_tanh",
                    ),
                ),
                name="deep-pwl-tanh-q16",
            ),
            Q16Network(
                input_size=2,
                layers=(
                    Q16Layer(weights=((2 * Q16_SCALE, -Q16_SCALE), (Q16_SCALE, 3 * Q16_SCALE)), biases=(Q16_SCALE, -2 * Q16_SCALE), activation="linear"),
                ),
                name="affine-linear-q16",
            ),
        ]

        test_vectors = {
            "xor-step-q16": [(0, 0), (0, Q16_SCALE), (Q16_SCALE, 0), (Q16_SCALE, Q16_SCALE)],
            "deep-pwl-tanh-q16": [
                (0, 0, 0),
                (65536, -65536, 32768),
                (-98304, 131072, -16384),
                (200000, 150000, -200000),
            ],
            "affine-linear-q16": [(0, 0), (65536, 131072), (-32768, 98304)],
        }

        for net in nets:
            art = lower_q16_to_vdna(net, ecc_rs32_28=True, motif_id=42)
            assert_zero_float_json(canonical_zero_float_json(art.manifest()))
            # Round-trip quaternary ACGT .vdnat text through real vDNA-Lang codec
            decoded_bytes = vdna_ref.decode_vdnat(art.vdnat_text)
            self.assertEqual(decoded_bytes, art.strand_bytes)

            for vec in test_vectors[net.name]:
                expected = list(net.run_q16(vec))
                res = vdna_ref.execute_strand(art.strand_bytes, atp_budget=1_000_000, init_slots=list(vec))
                self.assertEqual(res.status, "OK", f"Ribosome failed on {net.name}: {res.fault_code}")
                self.assertEqual(res.stack, expected, f"0-LSB mismatch on {net.name} input {vec}")
                out_from_slots = [res.slots[s] for s in art.output_slots]
                self.assertEqual(out_from_slots, expected)

            # Adversarial RS(32,28) 2-byte corruption in payload must self-heal identically!
            corrupted = bytearray(art.strand_bytes)
            corrupted[64] ^= 0xAA
            corrupted[65] ^= 0x55
            res_healed = vdna_ref.execute_strand(
                bytes(corrupted), atp_budget=1_000_000, init_slots=list(test_vectors[net.name][1])
            )
            self.assertEqual(res_healed.status, "OK")
            self.assertEqual(res_healed.ecc_healed, 2)
            self.assertEqual(res_healed.stack, list(net.run_q16(test_vectors[net.name][1])))

        # Width > 16 fails closed cleanly
        wide_net = Q16Network(
            input_size=17,
            layers=(Q16Layer(weights=(tuple([Q16_SCALE] * 17),), biases=(0,), activation="linear"),),
            name="too-wide",
        )
        with self.assertRaises(LoweringError):
            lower_q16_to_vdna(wide_net)

        # Extreme INT32_MIN / INT32_MAX / negative half-way tie-to-even 0-LSB parity against live vDNA ribosome
        extreme_vals = (I32_MIN, I32_MIN + 1, -Q16_SCALE, -32768, -1, 0, 1, 32768, Q16_SCALE, I32_MAX - 1, I32_MAX)
        for act in ("linear", "relu", "step", "hard_tanh", "pwl_tanh"):
            enet = Q16Network(1, (Q16Layer(weights=((-32768,),), biases=(I32_MAX,), activation=act),), name=f"ext-{act}")
            eart = lower_q16_to_vdna(enet, ecc_rs32_28=False)
            for xv in extreme_vals:
                er = vdna_ref.execute_strand(eart.strand_bytes, atp_budget=1_000_000, init_slots=[xv])
                self.assertEqual(er.status, "OK")
                self.assertEqual(er.stack, list(enet.run_q16([xv])))

        # Invalid atp_bound (uint32 overflow / negative / bool / float) and ecc_rs32_28 fail closed
        tiny_net = Q16Network(1, (Q16Layer(((Q16_SCALE,),), (0,), activation="linear"),), name="tiny")
        for bad_atp in ((1 << 32) + 5, -1, True, 100.5):
            with self.assertRaises(LoweringError):
                lower_q16_to_vdna(tiny_net, atp_bound=bad_atp)  # type: ignore[arg-type]
        with self.assertRaises(LoweringError):
            lower_q16_to_vdna(tiny_net, ecc_rs32_28=1)  # type: ignore[arg-type]

        # Bool scalar rejected by quantize_manual_network_to_q16
        with self.assertRaises(LoweringError):
            quantize_manual_network_to_q16(ManualNetwork(1, (Layer(((True,),), (0.0,), activation="linear"),), name="b"))

    def test_vlkc_affine_z32_lowering_and_dual_audited_procedural_genome(self) -> None:
        # Exact square integer affine network lowers cleanly to VLKC affine_z32
        affine_net = Q16Network(
            input_size=2,
            layers=(
                Q16Layer(
                    weights=((Q16_SCALE, Q16_SCALE), (0, Q16_SCALE)),
                    biases=(3 * Q16_SCALE, 5 * Q16_SCALE),
                    activation="linear",
                ),
            ),
            name="affine-integrator",
        )
        spec = lower_q16_to_vlkc_affine_z32_spec(affine_net, capsule_id="temp.q16.affine", init_state_z32=(7, 13))
        self.assertEqual(spec["dim"], 3)
        self.assertEqual(spec["matrix"], [[1, 1, 3], [0, 1, 5], [0, 0, 1]])
        self.assertEqual(spec["values"], [7, 13, 1])

        # Non-linear network MUST fail closed for VLKC affine_z32 (honest wall!)
        nonlin = Q16Network(
            input_size=2,
            layers=(Q16Layer(weights=((Q16_SCALE, 0), (0, Q16_SCALE)), biases=(0, 0), activation="relu"),),
            name="nonlin",
        )
        with self.assertRaises(LoweringError):
            lower_q16_to_vlkc_affine_z32_spec(nonlin, capsule_id="bad")

        # Fractional weight MUST fail closed for VLKC affine_z32
        frac = Q16Network(
            input_size=2,
            layers=(Q16Layer(weights=((32768, 0), (0, Q16_SCALE)), biases=(0, 0), activation="linear"),),
            name="frac",
        )
        with self.assertRaises(LoweringError):
            lower_q16_to_vlkc_affine_z32_spec(frac, capsule_id="bad-frac")

        # Empty/non-string capsule_id fails closed cleanly; arbitrary dim >= 5 now lowers cleanly (unwalled VLKC!)
        for bad_cid in ("", "   ", 123):
            with self.assertRaises(LoweringError):
                lower_q16_to_vlkc_affine_z32_spec(affine_net, capsule_id=bad_cid)  # type: ignore[arg-type]
        dim5_w = tuple(tuple(Q16_SCALE if i == j else 0 for j in range(5)) for i in range(5))
        dim5_net = Q16Network(5, (Q16Layer(weights=dim5_w, biases=(Q16_SCALE,) * 5, activation="linear"),), name="dim5")
        dim5_spec = lower_q16_to_vlkc_affine_z32_spec(dim5_net, capsule_id="unwalled-dim5", init_state_z32=(1, 2, 3, 4, 5))
        self.assertEqual(dim5_spec["dim"], 6)
        self.assertEqual(dim5_spec["values"], [1, 2, 3, 4, 5, 1])

        # Live integration with The Virtual Layer VLKC + dual zero-import auditors if sibling present
        vl_root = WORKSPACE_ROOT / "The Virtual Layer"
        if (vl_root / "python" / "vl" / "capsule.py").is_file():
            if str(vl_root / "python") not in sys.path:
                sys.path.insert(0, str(vl_root / "python"))
            from vl.capsule import KeyStateCapsule, verify_cross_interpreter_parity

            cap = KeyStateCapsule.from_affine_z32(
                capsule_id=spec["capsule_id"],
                values=spec["values"],
                matrix=spec["matrix"],
                origin=0,
                stride=1,
                tick=0,
            )
            parity = verify_cross_interpreter_parity(cap, 25, include_wasm=True)
            self.assertIn("python", parity["interpreters_verified"])
            # Cross-check 25-step VLKC jump against 25 iterative Q16Network evaluations!
            st = (7 * Q16_SCALE, 13 * Q16_SCALE)
            for _ in range(25):
                st = affine_net.run_q16(st)
            vlkc_vals = parity["next_capsule"]["state"]["values"]
            self.assertEqual(vlkc_vals[:2], [st[0] // Q16_SCALE, st[1] // Q16_SCALE])

            # Dual-audit emitted vl.procedural-model-genome.v1 on BOTH audit.py and audit.mjs!
            genome = lower_q16_to_procedural_genome_cert(affine_net, model_id="temp.q16.affine.v1")
            with tempfile.TemporaryDirectory() as td:
                gp = Path(td) / "genome.json"
                gp.write_text(canonical_zero_float_json(genome), encoding="ascii")
                p_py = subprocess.run(
                    [sys.executable, str(vl_root / "verifiers" / "audit.py"), "--bundle", str(gp)],
                    capture_output=True, text=True, check=True, timeout=20,
                )
                p_js = subprocess.run(
                    ["node", str(vl_root / "verifiers" / "audit.mjs"), "--bundle", str(gp)],
                    capture_output=True, text=True, check=True, timeout=20,
                )
                self.assertEqual(json.loads(p_py.stdout), json.loads(p_js.stdout))
                self.assertEqual(json.loads(p_py.stdout)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
