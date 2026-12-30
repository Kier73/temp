"""End-to-end Observation-to-Verified-Silicon Compiler tests (VLD E-Graph + Q16 + vDNA + WSL2 iverilog/vvp)."""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

import pytest

from tempsynth.observation_to_silicon import (
    DRIFT_TO_SILICON_SCHEMA,
    OBSERVATION_TO_SILICON_SCHEMA,
    IngestedInterpreter,
    ObservationToSiliconError,
    compile_interpreter_to_verified_silicon,
    compile_modular_stream_to_q16_network,
    run_drift_to_silicon_stress_test,
)
from tempsynth.q16 import assert_zero_float_json, canonical_zero_float_json

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
IE_ARTIFACTS_DIR = WORKSPACE_ROOT.joinpath("Intelligent-Emulation-main", "capabilities", "artifacts")


def test_observation_to_silicon_strict_ast_zero_float_purity() -> None:
    path = REPO_ROOT.joinpath("tempsynth", "observation_to_silicon.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename="observation_to_silicon.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            pytest.fail(f"observation_to_silicon.py:{node.lineno} contains float literal {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            pytest.fail(f"observation_to_silicon.py:{node.lineno} contains true division '/'")
        if isinstance(node, ast.Name) and node.id == "float":
            pytest.fail(f"observation_to_silicon.py:{node.lineno} references float")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", "") or ""
            names = [alias.name for alias in node.names]
            if mod == "math" or "math" in names:
                pytest.fail(f"observation_to_silicon.py:{node.lineno} imports math")


def test_tampered_interpreter_artifact_rejected_fail_closed() -> None:
    art_path = IE_ARTIFACTS_DIR.joinpath("hidden_mode_protocol.interpreter.json")
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifacts not present")
    raw = json.loads(art_path.read_text(encoding="utf-8"))
    ingested = IngestedInterpreter.from_dict(raw)
    assert ingested.system_id == "unfamiliar.hidden_mode_protocol"

    tampered = copy.deepcopy(raw)
    tampered["model_spec"]["transitions"]["q0"]["AUTH"]["output"] = "OK"
    with pytest.raises(ObservationToSiliconError, match="Tampered interpreter"):
        IngestedInterpreter.from_dict(tampered)


def test_compile_hidden_mode_protocol_to_verified_silicon_live_rtl_and_vdna() -> None:
    art_path = IE_ARTIFACTS_DIR.joinpath("hidden_mode_protocol.interpreter.json")
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifacts not present")

    bundle = compile_interpreter_to_verified_silicon(
        art_path,
        module_name="vl_hidden_mode_protocol_tile",
        simulate_wsl=True,
        verify_vdna=True,
        trace_count=32,
        trace_length=12,
        seed=73,
    )
    summary = bundle.to_summary_dict()
    assert_zero_float_json(canonical_zero_float_json(summary))
    assert summary["schema"] == OBSERVATION_TO_SILICON_SCHEMA
    assert summary["contains_float"] is False
    assert summary["egraph_optimization"]["audit_status"] == "VERIFIED"
    assert summary["egraph_optimization"]["post_dag_gates"] < summary["egraph_optimization"]["pre_dag_gates"]
    assert summary["egraph_optimization"]["post_tree_gates"] < summary["egraph_optimization"]["pre_tree_gates"]
    assert summary["egraph_optimization"]["total_proof_steps"] > 0
    assert summary["q16_network"]["continuous_lipschitz_valid"] is True
    assert summary["vdna_verification"]["mismatches"] == 0
    assert summary["vdna_verification"]["live_vdna_ref_executed"] is True
    assert summary["vdna_verification"]["rs_fault_healing_verified"] is True
    assert summary["rtl_verification"]["zero_float_audit_status"] == "PASS"
    assert summary["rtl_verification"]["compiler_warnings"] == 0
    assert summary["rtl_verification"]["mismatches"] == 0
    assert summary["rtl_verification"]["simulation_cycles"] >= 35 + 384


def test_compile_unknown_register_isa_to_verified_silicon_live_rtl_and_vdna() -> None:
    art_path = IE_ARTIFACTS_DIR.joinpath("unknown_isa.interpreter.json")
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifacts not present")

    bundle = compile_interpreter_to_verified_silicon(
        art_path,
        module_name="vl_unknown_isa_alu_tile",
        simulate_wsl=True,
        verify_vdna=True,
        trace_count=24,
        trace_length=12,
        seed=137,
    )
    summary = bundle.to_summary_dict()
    assert_zero_float_json(canonical_zero_float_json(summary))
    assert summary["model_kind"] == "register_isa"
    assert summary["egraph_optimization"]["audit_status"] == "VERIFIED"
    assert summary["egraph_optimization"]["post_dag_gates"] < summary["egraph_optimization"]["pre_dag_gates"]
    assert summary["egraph_optimization"]["post_tree_gates"] < summary["egraph_optimization"]["pre_tree_gates"]
    assert summary["egraph_optimization"]["cse_shared_gate_nodes"] >= 1
    assert summary["q16_network"]["continuous_lipschitz_valid"] is True
    assert summary["vdna_verification"]["mismatches"] == 0
    assert summary["vdna_verification"]["live_vdna_ref_executed"] is True
    assert summary["rtl_verification"]["zero_float_audit_status"] == "PASS"
    assert summary["rtl_verification"]["compiler_warnings"] == 0
    assert summary["rtl_verification"]["mismatches"] == 0
    assert summary["rtl_verification"]["vector_count"] >= 48 + 144


def test_compile_stream_checksum_mod251_to_verified_silicon_live_rtl_and_vdna() -> None:
    art_path = IE_ARTIFACTS_DIR.joinpath("stream_checksum.interpreter.json")
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifacts not present")

    bundle = compile_interpreter_to_verified_silicon(
        art_path,
        module_name="vl_stream_checksum_mod251_tile",
        simulate_wsl=True,
        verify_vdna=True,
        trace_count=24,
        trace_length=12,
        seed=251,
    )
    summary = bundle.to_summary_dict()
    assert_zero_float_json(canonical_zero_float_json(summary))
    assert summary["model_kind"] == "modular_stream"
    assert summary["egraph_optimization"]["audit_status"] == "VERIFIED"
    assert summary["egraph_optimization"]["post_dag_gates"] < summary["egraph_optimization"]["pre_dag_gates"]
    assert summary["q16_network"]["continuous_lipschitz_valid"] is True
    assert summary["vdna_verification"]["mismatches"] == 0
    assert summary["vdna_verification"]["live_vdna_ref_executed"] is True
    assert summary["rtl_verification"]["zero_float_audit_status"] == "PASS"
    assert summary["rtl_verification"]["compiler_warnings"] == 0
    assert summary["rtl_verification"]["mismatches"] == 0
    assert summary["baseline_comparison"]["binary_restoring_mod_stages"] == 6

    # Verify fail-closed synthesis boundary: modular stream exceeding Q16 headroom (y_max >= 16383) is rejected!
    raw = json.loads(art_path.read_text(encoding="utf-8"))
    raw["model_spec"]["phase_laws"][0]["input_weight"] = 100
    unsigned = {k: v for k, v in raw.items() if k != "interpreter_digest"}
    from tempsynth.observation_to_silicon import _ie_digest

    raw["interpreter_digest"] = _ie_digest(unsigned)
    overflow_interp = IngestedInterpreter.from_dict(raw)
    with pytest.raises(ObservationToSiliconError, match="SYNTHESIS_BOUNDARY_OVERFLOW"):
        compile_modular_stream_to_q16_network(overflow_interp)


def test_hard_drift_to_silicon_resynthesis_stress_test_live_iverilog() -> None:
    art_path = IE_ARTIFACTS_DIR.joinpath("hidden_mode_protocol.interpreter.json")
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifacts not present")

    report = run_drift_to_silicon_stress_test(art_path, simulate_wsl=True, verify_vdna=True)
    assert_zero_float_json(canonical_zero_float_json(report))
    assert report["schema"] == DRIFT_TO_SILICON_SCHEMA
    assert report["contains_float"] is False
    assert report["monotone_refinement"]["v1_states"] == 7
    assert report["monotone_refinement"]["v2_states"] == 8
    assert report["monotone_refinement"]["monotone_suffix_retention"] is True
    assert report["monotone_refinement"]["strict_suffix_growth"] is True
    assert report["v1_silicon"]["rtl_verification"]["mismatches"] == 0
    assert report["v2_silicon"]["rtl_verification"]["mismatches"] == 0
    assert report["v2_silicon"]["egraph_optimization"]["audit_status"] == "VERIFIED"
    assert report["v2_silicon"]["egraph_optimization"]["post_dag_gates"] < report["v2_silicon"]["egraph_optimization"]["pre_dag_gates"]
    assert report["drift_detection"]["rtl1_on_witness"] != report["drift_detection"]["v2_reference_on_witness"]
    assert report["drift_detection"]["rtl2_on_witness"] == report["drift_detection"]["v2_reference_on_witness"]
    assert report["drift_detection"]["rtl1_on_stealth_probe"] != report["drift_detection"]["v2_reference_on_stealth_probe"]
    assert report["drift_detection"]["rtl2_on_stealth_probe"] == report["drift_detection"]["v2_reference_on_stealth_probe"]


def test_cross_repo_capability_resolver_discovers_dag_and_executes_silicon_compiler() -> None:
    manifest = REPO_ROOT.joinpath("capabilities", "tempsynth.observation-to-verified-silicon.capability.json")
    vld_root = WORKSPACE_ROOT.joinpath("Virtual-Layer-Dynamics-main")
    vl_py = WORKSPACE_ROOT.joinpath("The Virtual Layer", "python")
    art_path = IE_ARTIFACTS_DIR.joinpath("stream_checksum.interpreter.json")
    if not (manifest.is_file() and vld_root.is_dir() and vl_py.is_dir() and art_path.is_file()):
        pytest.skip("Capability manifest or sibling repos not present")
    if str(vl_py) not in sys.path:
        sys.path.insert(0, str(vl_py))

    from vl.capability_protocol import CapabilityResolver, verify_execution_receipt

    resolver = CapabilityResolver(verify_artifacts=True, strict_keys=True)
    discovered = resolver.discover([vld_root, REPO_ROOT], strict=True)
    ids = {c.identity for c in discovered}
    assert {"vld.egraph-silicon-optimizer", "tempsynth.observation-to-verified-silicon"} <= ids
    assert not resolver.rejected_manifests

    dag = resolver.resolve_dependency_dag("tempsynth.observation-to-verified-silicon")
    assert [c.identity for c in dag] == [
        "vld.egraph-silicon-optimizer",
        "tempsynth.observation-to-verified-silicon",
    ]

    receipt = resolver.execute(
        "tempsynth.observation-to-verified-silicon",
        {
            "artifact_path": str(art_path),
            "simulate_wsl": True,
            "trace_count": 10,
            "trace_length": 10,
            "verify_vdna": True,
        },
    )
    assert verify_execution_receipt(receipt) is True
    assert receipt.output["rtl_verification"]["mismatches"] == 0
    assert receipt.output["egraph_optimization"]["audit_status"] == "VERIFIED"
