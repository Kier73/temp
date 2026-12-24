"""Live one-read active acquisition through FileVisor.

The two hypotheses and likelihoods are an explicit demonstration model, not
learned or calibrated probabilities. The workflow tests whether a bounded
information-gain plan can select and acquire one source region, then bind the
interpreted outcome to the exact source address and byte observation.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from filevisor.contracts import ResourceBudget
from filevisor.http_range import RemoteHTTPSource
from tempsynth.acquisition import (
    AcquisitionBudget, AcquisitionQuery, apply_acquisition_observation,
    select_next_acquisition,
)
from tempsynth.epistemics import EvidenceLink, StructuralClaim
from tempsynth.external import (
    snapshot_from_range_observation, source_address_from_descriptor,
)


SOURCE_URL = (
    "https://export.arxiv.org/api/query?"
    "search_query=all%3Aworld+model&start=0&max_results=20"
    "&sortBy=submittedDate&sortOrder=descending"
)
HYPOTHESES = ("atom_feed", "not_atom_feed")
PRIOR = (0.5, 0.5)


def _queries(address):
    size = address.object_size
    prefix_length = min(256, size) if size is not None else 256
    if prefix_length < 1:
        raise ValueError("source has no readable bytes")
    queries = [
        AcquisitionQuery(
            query_id="root-prefix",
            source_address_fingerprint=address.fingerprint,
            locator=address.locator,
            byte_start=0,
            byte_length=prefix_length,
            hypotheses=HYPOTHESES,
            prior=PRIOR,
            outcomes=("atom_root", "other"),
            likelihoods=((0.98, 0.05), (0.02, 0.95)),
            predictor_id="declared-atom-prefix-likelihoods",
            predictor_version="1",
        )
    ]
    if size is not None and size >= 64:
        queries.append(AcquisitionQuery(
            query_id="feed-closing-tag",
            source_address_fingerprint=address.fingerprint,
            locator=address.locator,
            byte_start=size - 64,
            byte_length=64,
            hypotheses=HYPOTHESES,
            prior=PRIOR,
            outcomes=("feed_close", "other"),
            likelihoods=((0.85, 0.10), (0.15, 0.90)),
            predictor_id="declared-atom-suffix-likelihoods",
            predictor_version="1",
        ))
    return tuple(queries)


def main():
    remote = RemoteHTTPSource(
        SOURCE_URL,
        allowed_hosts={"export.arxiv.org"},
        budget=ResourceBudget(
            max_bytes=256,
            max_total_bytes=256,
            max_requests=2,
            max_memory_bytes=256,
            timeout_seconds=60,
        ),
    )
    descriptor = remote.describe()
    address = source_address_from_descriptor(SOURCE_URL, descriptor)
    candidates = _queries(address)
    budget = AcquisitionBudget(max_bytes=256, max_candidates=8)
    plan = select_next_acquisition(candidates, budget)
    selected = next(item for item in candidates if item.query_id == plan.query_id)

    observation = remote.read_range(plan.byte_start, plan.byte_length)
    if observation.revision_id != descriptor.revision_id:
        raise RuntimeError("FileVisor observation revision differs from described source")
    source = snapshot_from_range_observation(
        SOURCE_URL,
        descriptor.revision_id,
        descriptor.media_type or "application/octet-stream",
        observation,
        revision_strength=descriptor.revision_strength,
    )
    if source.reference.address_fingerprint != address.fingerprint:
        raise RuntimeError("acquired range does not bind to the planned source address")

    raw = observation.data.lower()
    if selected.query_id == "feed-closing-tag":
        outcome = "feed_close" if b"</feed>" in raw else "other"
    else:
        outcome = "atom_root" if b"<feed" in raw and b"xmlns" in raw else "other"

    observation_digest = hashlib.sha256(observation.data).hexdigest()
    acquisition_receipt = apply_acquisition_observation(
        plan,
        selected,
        source_address_fingerprint=address.fingerprint,
        observation_digest=observation_digest,
        observed_outcome=outcome,
    )
    evidence = EvidenceLink(
        source_fingerprint=source.reference.fingerprint,
        interpretation_fingerprint=plan.fingerprint,
        observation_digest=observation_digest,
        locator=f"bytes:{observation.start}-{observation.end}",
    )
    claim = StructuralClaim(
        proposition={
            "kind": "active_observation_outcome",
            "query_id": selected.query_id,
            "outcome": outcome,
        },
        status="observed",
        evidence=(evidence,),
        limitations=(
            "Hypothesis likelihoods were declared for this experiment and are not calibrated.",
            "A byte marker is not a complete proof of Atom semantic conformance.",
            "Unknown revision strength prevents durable validator-based revalidation.",
        ),
    )
    metrics = {
        "candidate_queries": len(candidates),
        "selected_query": plan.query_id,
        "predicted_information_gain_bits": plan.predicted_information_gain_bits,
        "information_gain_per_byte": plan.information_gain_per_byte,
        "actual_outcome": outcome,
        "posterior": dict(acquisition_receipt.posterior),
        "bytes_requested": plan.byte_length,
        "bytes_observed": len(observation.data),
        "transport_bytes_transferred": remote.bytes_transferred,
        "transport_requests": remote.request_count,
        "range_reads": remote.range_read_count,
        "revision_strength": descriptor.revision_strength,
        "retained_raw_source_bytes": 0,
    }
    receipt = {
        "schema": "tempsynth.active-acquisition-cycle.v1",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "source_address": {
            "locator": address.locator,
            "revision": address.revision,
            "revision_strength": address.revision_strength,
            "object_size": address.object_size,
            "fingerprint": address.fingerprint,
        },
        "plan": plan.to_dict(),
        "acquisition_receipt": acquisition_receipt.to_dict(),
        "observed_claim": {
            "claim_fingerprint": claim.fingerprint,
            "status": claim.status,
            "proposition": dict(claim.proposition),
            "evidence_fingerprint": evidence.fingerprint,
            "limitations": list(claim.limitations),
        },
        "observation": {
            "start": observation.start,
            "end": observation.end,
            "total_length": observation.total_length,
            "sha256": observation_digest,
        },
        "measurements": metrics,
        "epistemic_status": "observed_marker_with_predicted_likelihoods; not semantic_verification",
    }
    Path("active-acquisition-receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# Active acquisition cycle\n\n")
            stream.write(f"- Selected query: `{plan.query_id}`\n")
            stream.write(f"- Predicted information gain: {plan.predicted_information_gain_bits:.6f} bits\n")
            stream.write(f"- Observed outcome: `{outcome}`\n")
            stream.write(f"- Bytes transferred: {remote.bytes_transferred}\n")
            stream.write(f"- Revision strength: `{descriptor.revision_strength}`\n")
            stream.write("- Status: observed marker; likelihoods are declared predictions, not calibration.\n")
    print(json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
