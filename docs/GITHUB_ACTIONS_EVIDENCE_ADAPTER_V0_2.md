# GitHub Actions evidence adapter v0.2

The reference validator in `tempsynth.run_evidence` defines the receipt
contract. `tempsynth.github_actions_evidence.evidence_from_github_actions`
adapts GitHub's run and jobs API payloads into that contract without making
network requests.

## Input boundary

The caller supplies:
- one completed workflow-run object from GitHub's Actions API;
- the complete observed job list for that run (including the requested attempt);
- optional exact dependency pins established by the workflow or caller.

The adapter maps repository full name, head SHA, workflow path and ID, run ID
and attempt, event, branch, conclusion, timestamps, job IDs/names/conclusions,
and runner identity. It checks run association and completion state. GitHub's
workflow-run payload exposes `updated_at`; the adapter records that as the
terminal update timestamp in the contract's `completed_at` slot. It is not a
per-step timestamp or a claim of exact process termination time.

## Refusal conditions

A zero-job run is an orchestration anomaly, not a run receipt. Incomplete runs,
incomplete jobs, null conclusions, missing runner identity, mismatched run IDs,
and missing provenance are rejected. The caller should retain the original
GitHub payload and API URLs for diagnosis rather than manufacturing a partial
receipt.

## Deliberate limits

This version does not fetch GitHub data, infer dependency pins, download
artifacts, or calculate artifact digests. Artifact metadata is not an artifact
hash. It does not replace GitHub's run identity or E-CPU's committed execution
and recovery ledger. The receipt fingerprint protects the canonical record
from silent alteration; it does not prove the run's claims or independence.
