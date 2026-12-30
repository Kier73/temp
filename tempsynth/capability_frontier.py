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
        callables = item.get("nearby_callables", [])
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
