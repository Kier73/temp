"""Translate IFS capability-frontier evidence into bounded TEMP build proposals."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

INPUT_SCHEMA = "vl.capability-frontier-snapshot.v1"
OUTPUT_SCHEMA = "tempsynth.capability-frontier-opportunities.v1"

NEXT_ACTIONS = {
    "N0": "Define the smallest typed contract and implement a minimal executable slice.",
    "N1": "Convert the planned behavior into an explicit contract and falsifiable acceptance test.",
    "N2": "Trace the existing callable into its intended execution path and add an integration test.",
    "N3": "Add independent verification, held-out cases, and explicit negative controls.",
    "N4": "Expand the declared operating envelope one measured boundary at a time.",
    "N5": "Resolve the named dependency or implement a narrow adapter with an explicit refusal path.",
}

def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def load_frontier_snapshot(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"unsupported capability-frontier schema: {data.get('schema') if isinstance(data, dict) else type(data).__name__}")
    if not isinstance(data.get("items"), list):
        raise ValueError("capability-frontier items must be a list")
    if not isinstance(data.get("snapshot_sha256"), str) or len(data["snapshot_sha256"]) != 64:
        raise ValueError("capability-frontier snapshot digest is missing or malformed")
    payload = {key: value for key, value in data.items() if key != "snapshot_sha256"}
    if _digest(payload) != data["snapshot_sha256"]:
        raise ValueError("capability-frontier snapshot digest mismatch")
    return data

def form_build_opportunities(snapshot: dict[str, Any]) -> dict[str, Any]:
    if snapshot.get("schema") != INPUT_SCHEMA or not isinstance(snapshot.get("items"), list):
        raise ValueError("invalid capability-frontier snapshot")
    opportunities = []
    seen = set()
    for item in snapshot["items"]:
        if not isinstance(item, dict) or item.get("schema") != "vl.capability-frontier-item.v1":
            raise ValueError("malformed capability-frontier item")
        stage = item.get("stage")
        if stage not in NEXT_ACTIONS:
            raise ValueError(f"unsupported frontier stage: {stage!r}")
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or len(item_id) != 64:
            raise ValueError("frontier item identity must be a SHA-256 digest")
        if item_id in seen:
            continue
        seen.add(item_id)
        callables = item.get("file_callables", [])
        if not isinstance(callables, list) or any(not isinstance(name, str) for name in callables):
            raise ValueError("nearby_callables must be a list of strings")
        action = NEXT_ACTIONS[stage]
        if stage == "N2" and not callables:
            action = "Locate the intended implementation or record the missing provider before wiring the path."
        opportunity = {
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": _digest({"frontier_item_id": item_id, "stage": stage}),
            "frontier_item_id": item_id,
            "repository": item.get("repository"),
            "source": {
                "path": item.get("path"),
                "line": item.get("line"),
                "repository_revision": item.get("repository_revision"),
                "source_sha256": item.get("source_sha256"),
            },
            "stage": stage,
            "markers": item.get("markers", []),
            "evidence_excerpt": item.get("excerpt", ""),
            "file_callables": sorted(set(callables)),
            "proposed_next_action": action,
            "evidence_status": "DISCOVERY_ONLY",
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
        }
        opportunities.append(opportunity)
    opportunities.sort(key=lambda x: (str(x.get("repository")), str(x["source"].get("path")), int(x["source"].get("line") or 0), x["opportunity_id"]))
    result = {
        "schema": OUTPUT_SCHEMA,
        "source_snapshot_sha256": snapshot["snapshot_sha256"],
        "source_revision": snapshot.get("source_revision"),
        "opportunity_count": len(opportunities),
        "stage_counts": {stage: sum(1 for x in opportunities if x["stage"] == stage) for stage in NEXT_ACTIONS},
        "opportunities": opportunities,
        "promotion_policy": "Discovery proposals are not executable capabilities and cannot be promoted without source review and independent tests.",
    }
    result["result_sha256"] = _digest(result)
    return result


def form_quarantine_opportunities(graph_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Translate graph quarantine and dependency failures into evidence-bound proposals."""
    if not isinstance(graph_snapshot, dict) or graph_snapshot.get("schema") != "kier73.ecosystem-capability-graph.v1":
        raise ValueError("unsupported ecosystem capability graph schema")
    records = graph_snapshot.get("quarantined", [])
    if not isinstance(records, list):
        raise ValueError("graph quarantine register must be a list")
    proposals = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("malformed graph quarantine record")
        path, reason = record.get("path"), record.get("reason")
        if not isinstance(path, str) or not isinstance(reason, str):
            raise ValueError("quarantine record must retain path and reason")
        low = reason.lower()
        if "float" in low:
            stage, action = "N5", "Replace the float-bearing wire representation with an exact integer or rational contract while preserving semantics; rerun zero-float audits."
        elif "intention" in low:
            stage, action = "N1", "Normalize the intention description into the canonical structured intention view without changing the source envelope."
        elif "contract" in low or "media_type" in low or "schema" in low:
            stage, action = "N1", "Adapt the source contract dialect into a typed canonical view, retaining its original schema and digest."
        elif "entrypoint" in low:
            stage, action = "N2", "Separate callable, CLI, and data artifacts; bind only callable artifacts to execution."
        else:
            stage, action = "N3", "Inspect the exact validation failure and add a source-specific adapter with a negative test."
        identity = _digest({"path": path, "reason": reason, "graph_snapshot": graph_snapshot.get("snapshot_digest")})
        proposals.append({
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": identity,
            "frontier_item_id": None,
            "repository": None,
            "source": {"path": path, "line": None, "source_sha256": None},
            "stage": stage,
            "markers": ["capability_graph_quarantine"],
            "evidence_excerpt": reason,
            "file_callables": [],
            "proposed_next_action": action,
            "evidence_status": "DISCOVERY_ONLY",
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
            "graph_snapshot_digest": graph_snapshot.get("snapshot_digest"),
        })
    strict = graph_snapshot.get("strict_discovery", {})
    dependency_error = strict.get("dependency_error") if isinstance(strict, dict) else None
    if isinstance(dependency_error, str) and dependency_error:
        identity = _digest({"dependency_error": dependency_error, "graph_snapshot": graph_snapshot.get("snapshot_digest")})
        proposals.append({
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": identity,
            "frontier_item_id": None,
            "repository": None,
            "source": {"path": None, "line": None, "source_sha256": None},
            "stage": "N5",
            "markers": ["dependency_closure_failure"],
            "evidence_excerpt": dependency_error,
            "file_callables": [],
            "proposed_next_action": "Resolve the exact provider identity, version, and digest before retrying dependency closure.",
            "evidence_status": "DISCOVERY_ONLY",
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
            "graph_snapshot_digest": graph_snapshot.get("snapshot_digest"),
        })
    proposals.sort(key=lambda x: x["opportunity_id"])
    result = {
        "schema": OUTPUT_SCHEMA,
        "source_graph_snapshot_digest": graph_snapshot.get("snapshot_digest"),
        "opportunity_count": len(proposals),
        "opportunities": proposals,
        "promotion_policy": "Quarantine-derived proposals are diagnostic leads, not permission to weaken validation.",
    }
    result["result_sha256"] = _digest(result)
    return result

def write_opportunities(snapshot_path: Path, output_path: Path) -> dict[str, Any]:
    snapshot = load_frontier_snapshot(snapshot_path)
    result = form_build_opportunities(snapshot)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return result

def form_contract_graph_opportunities(graph: dict[str, Any]) -> dict[str, Any]:
    """Turn contract adapter refusals and compatible edges into explicit TEMP proposals."""
    if not isinstance(graph, dict) or graph.get("schema") != "vl.capability-contract-compatibility-graph.v1":
        raise ValueError("unsupported capability contract compatibility graph schema")
    opportunities = []
    for refusal in graph.get("refused", []):
        manifest = refusal.get("manifest") if isinstance(refusal, dict) else None
        reason = refusal.get("reason") if isinstance(refusal, dict) else None
        if not isinstance(reason, str):
            continue
        low = reason.lower()
        if "float" in low or "number" in low:
            stage, action = "N5", "Translate the field to an exact integer/rational wire contract and prove unit/scale preservation."
        elif "entrypoint" in low or "artifact" in low:
            stage, action = "N2", "Separate callable, CLI, and data artifact roles, then bind the callable to an independent test."
        elif "intention" in low:
            stage, action = "N1", "Normalize the intention description while preserving source envelope identity and digest."
        else:
            stage, action = "N1", "Add a lossless, source-specific contract dialect mapping and a negative compatibility test."
        identity = _digest({"reason": reason, "manifest": manifest})
        opportunities.append({
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": identity,
            "stage": stage,
            "repository": manifest.get("repository") if isinstance(manifest, dict) else None,
            "source": manifest,
            "evidence_excerpt": reason,
            "proposed_next_action": action,
            "evidence_status": "ADAPTER_REFUSAL",
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
        })
    for edge in graph.get("edges", []):
        if not isinstance(edge, dict):
            continue
        identity = _digest({"edge": edge, "graph_sha256": graph.get("graph_sha256")})
        opportunities.append({
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": identity,
            "stage": "N2",
            "repository": edge.get("provider_repository"),
            "source": {
                "provider_manifest": edge.get("provider_manifest"),
                "consumer_manifest": edge.get("consumer_manifest"),
            },
            "evidence_excerpt": f"Contract-compatible edge: {edge.get('provider_identity')} -> {edge.get('consumer_identity')}",
            "proposed_next_action": "Build a minimal composition harness, bind exact artifact digests, and independently test payload and invariant preservation.",
            "evidence_status": "CONTRACT_COMPATIBLE_ONLY",
            "execution_verified": False,
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
        })
    for binding in graph.get("artifact_bindings", []):
        if not isinstance(binding, dict) or binding.get("status") in {"BOUND", "BOUND_SUPPORT_ARTIFACT", "BOUND_MODULE_CALLABLE"}:
            continue
        status = binding.get("status", "UNKNOWN")
        if status in {"DIGEST_MISMATCH", "CALLABLE_NOT_FOUND", "MODULE_PATH_MISMATCH", "ARTIFACT_TOO_LARGE_TO_HASH"}:
            stage = "N3"
            action = "Reconcile the declared artifact path, SHA-256, module identity, and callable name; use bounded streaming verification or an independent artifact receipt for large payloads."
        elif status in {"PATH_NOT_FOUND_OR_ESCAPE", "PATH_NOT_FILE", "ARTIFACT_READ_ERROR", "AMBIGUOUS_NESTED_PATH"}:
            stage = "N5"
            action = "Resolve the missing or escaping artifact path and bind the exact source file before composition."
        else:
            stage = "N1"
            action = "Complete the artifact declaration with a valid relative path, digest, and role-specific entrypoint."
        identity = _digest({"binding": binding, "graph_sha256": graph.get("graph_sha256")})
        opportunities.append({
            "schema": "tempsynth.capability-frontier-opportunity.v1",
            "opportunity_id": identity,
            "stage": stage,
            "repository": binding.get("repository"),
            "source": {
                "manifest_path": binding.get("manifest_path"),
                "artifact_path": binding.get("path"),
                "identity": binding.get("identity"),
                "source_revision": binding.get("source_revision"),
                "path_resolution_base": binding.get("path_resolution_base"),
                "artifact_index": binding.get("artifact_index"),
            },
            "evidence_excerpt": f"Artifact binding {status}: expected {binding.get('expected_sha256')}, observed {binding.get('observed_sha256')}",
            "proposed_next_action": action,
            "evidence_status": "ARTIFACT_BINDING_FAILURE",
            "requires_source_review": True,
            "requires_independent_acceptance_test": True,
        })
    opportunities.sort(key=lambda x: x["opportunity_id"])
    result = {
        "schema": OUTPUT_SCHEMA,
        "source_graph_sha256": graph.get("graph_sha256"),
        "opportunity_count": len(opportunities),
        "opportunities": opportunities,
        "promotion_policy": "A compatible contract edge is a build hypothesis, never proof of executable composition.",
    }
    result["result_sha256"] = _digest(result)
    return result


def write_contract_graph_opportunities(graph_path: Path, output_path: Path) -> dict[str, Any]:
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    result = form_contract_graph_opportunities(graph)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return result

