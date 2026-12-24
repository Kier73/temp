"""Bounded live-source experiment; persist receipts, not acquired source bodies."""
from __future__ import annotations

import json
import os
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource
from tempsynth.external import (
    ExternalIOError, InterpreterRegistry, InterpreterSpec, interpret,
    register_core_interpreters, snapshot_from_range_observation, value_digest,
)
from tempsynth.epistemics import EvidenceLink, StructuralClaim
from tempsynth.planning import execute_interpreter_plan, search_interpreter_plans



ARXIV_URL = (
    "https://export.arxiv.org/api/query?"
    + urllib.parse.urlencode({
        "search_query": "all:world model",
        "start": 0,
        "max_results": 20,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
)
ATOM = "{http://www.w3.org/2005/Atom}"


def _register_atom_interpreter(registry):
    def parse_feed(text, config):
        if config != {}:
            raise ExternalIOError("Atom metadata interpreter takes no configuration")
        root = ET.fromstring(text)
        entries = []
        for entry in root.findall(f"{ATOM}entry")[:20]:
            def child(name):
                node = entry.find(f"{ATOM}{name}")
                return (node.text or "").strip() if node is not None else ""
            entries.append({
                "id": child("id"),
                "title": " ".join(child("title").split()),
                "published": child("published"),
                "authors": [
                    (node.findtext(f"{ATOM}name") or "").strip()
                    for node in entry.findall(f"{ATOM}author")
                ],
                "categories": sorted({
                    term for node in entry.findall(f"{ATOM}category")
                    if (term := node.get("term"))
                }),
                "abstract_characters": len(child("summary")),
            })
        return {
            "feed_updated": (root.findtext(f"{ATOM}updated") or "").strip(),
            "entries": entries,
        }

    registry.register(
        InterpreterSpec("atom.feed.metadata", "1", "text", "json"),
        parse_feed,
    )


def main():
    remote = RemoteHTTPSource(
        ARXIV_URL,
        allowed_hosts={"export.arxiv.org"},
        budget=ResourceBudget(
            max_bytes=2_000_000, max_total_bytes=2_000_000,
            max_requests=2, max_memory_bytes=2_000_000,
            timeout_seconds=60,
        ),
    )
    observation = remote.read_range(0, 2_000_000)
    descriptor = remote.cached_descriptor
    if descriptor is None:
        raise ExternalIOError("FileVisor did not produce a source descriptor")
    if observation.scope != "complete-object":
        raise ExternalIOError("live feed exceeded the bounded full-object observation; refusing partial XML parse")
    source = snapshot_from_range_observation(
        ARXIV_URL, descriptor.revision_id,
        descriptor.media_type or "application/atom+xml", observation,
        revision_strength=descriptor.revision_strength,
    )
    registry = InterpreterRegistry()
    register_core_interpreters(registry)
    _register_atom_interpreter(registry)
    plan_search = search_interpreter_plans(
        registry, "bytes", "json", max_depth=4,
        max_plans=8, max_expansions=128,
    )
    selected_plan = plan_search.plans[0]
    result = execute_interpreter_plan(source, selected_plan, registry)
    feed = result.value
    entries = feed["entries"]
    categories = sorted({
        category for entry in entries for category in entry["categories"]
    })
    # These are explicit observations of parser output, not semantic truths.
    evidence = EvidenceLink(
        source_fingerprint=source.reference.fingerprint,
        interpretation_fingerprint=result.fingerprint,
        observation_digest=value_digest(feed),
        locator="atom.feed.entries",
    )
    claims = (
        StructuralClaim(
            proposition={
                "kind": "measurement", "name": "parsed_entry_count",
                "value": len(entries),
            },
            status="observed",
            evidence=(evidence,),
            limitations=(
                "Count is over deterministic parser output.",
                "No independent source-level semantic validation is claimed.",
            ),
        ),
        StructuralClaim(
            proposition={
                "kind": "measurement", "name": "distinct_category_count",
                "value": len(categories),
            },
            status="observed",
            evidence=(evidence,),
            limitations=(
                "Categories are extracted Atom category terms.",
                "No semantic equivalence between category labels is inferred.",
            ),
        ),
    )
    receipt = {
        "schema": "tempsynth.external-interpreter-cycle.v1",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "locator": source.reference.locator,
            "revision": source.reference.revision,
            "sha256": source.reference.sha256,
            "byte_length": source.reference.byte_length,
            "media_type": source.reference.media_type,
            "scope": source.reference.scope,
            "fingerprint": source.reference.fingerprint,
            "content_fingerprint": source.reference.content_fingerprint,
            "revision_strength": source.reference.revision_strength,
            "revision_strength": descriptor.revision_strength,
            "observed_object_size": descriptor.size,
        },
        "interpretation_fingerprint": result.fingerprint,
        "composition_search": {
            "registry_fingerprint": plan_search.registry_fingerprint,
            "search_fingerprint": plan_search.fingerprint,
            "candidate_plans": len(plan_search.plans),
            "expansions": plan_search.expansions,
            "truncated": plan_search.truncated,
            "selected_plan": selected_plan.to_dict(),
        },
        "epistemic_claims": [
            {
                "claim_fingerprint": item.fingerprint,
                "identity_fingerprint": item.identity_fingerprint,
                "status": item.status,
                "proposition": dict(item.proposition),
                "evidence_fingerprints": [link.fingerprint for link in item.evidence],
                "limitations": list(item.limitations),
            } for item in claims
        ],
        "interpreter_receipts": [
            {
                "index": item.index,
                "interpreter_fingerprint": item.interpreter_fingerprint,
                "input_sha256": item.input_sha256,
                "output_sha256": item.output_sha256,
            } for item in result.receipts
        ],
        "measurements": {
            "records_interpreted": len(entries),
            "unique_categories": len(categories),
            "unique_authors": len({
                author for entry in entries for author in entry["authors"]
            }),
            "retained_source_body_bytes": 0,
            "transient_source_bytes": len(source.payload),
            "transport_requests": remote.request_count,
            "transport_bytes_transferred": remote.bytes_transferred,
            "range_reads": remote.range_read_count,
        },
        "category_terms": categories,
        "epistemic_status": "live_source_observation_and_deterministic_parse; not semantic_validation",
    }
    Path("external-interpreter-receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# External interpreter cycle\n\n")
            stream.write(f"- Source digest: `{source.reference.sha256}`\n")
            stream.write(f"- Records interpreted: {len(entries)}\n")
            stream.write(f"- Unique categories: {len(categories)}\n")
            stream.write("- Retained source-body bytes: 0\n")
            stream.write("- Status: deterministic extraction; no semantic claim.\n")
    print(json.dumps(receipt["measurements"], sort_keys=True))


if __name__ == "__main__":
    main()
