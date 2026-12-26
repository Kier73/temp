# Cross-repository run evidence contract v0.1

## Purpose

Provide a common, content-addressed description of what a GitHub Actions run
actually executed, which source revision it tested, which upstream revisions
it consumed, and which artifacts it emitted.

This is an **evidence interchange format**, not a new execution ledger. E-CPU
retains authority over committed operations, retry identity, receiver
authorization, transport rebinding and durable effects. GitHub remains the
authority for workflow/run/job identities. TEMP only validates and adapts
records for research and cross-repository comparison.

## Record identity

The Python reference implementation is `tempsynth.run_evidence`.
A record uses schema identifier
`virtual-layer.repository-run-evidence.v1`. Its fingerprint is SHA-256 over
the canonical serialized `to_dict()` value. The fingerprint is not included
inside that value, avoiding self-reference.

Required provenance includes:

- repository full name and exact 40-character commit SHA;
- workflow path and workflow ID;
- run ID and attempt number (reruns are distinct attempts);
- event, branch, conclusion, and timezone-aware start/completion times;
- at least one observed job, including its GitHub job ID, name, conclusion,
  and runner/environment label;
- exact upstream repository commit pins where applicable;
- artifact names, byte sizes and SHA-256 digests where artifacts are retained.

## Interpretation rules

1. A workflow conclusion is an execution result, not a truth claim.
2. A successful job establishes only that its declared checks completed
   successfully under the recorded environment and revision.
3. A failed run remains useful evidence. Preserve the failure and its exact
   attempt rather than overwriting it with a later rerun.
4. A workflow with zero observed jobs is not admitted as complete run evidence.
   It may be retained separately as an orchestration/configuration anomaly.
5. A dependency pin records the revision actually consumed, not merely the
   repository's current default branch.
6. Missing artifacts, unknown dependencies, or incomplete job inventories
   must remain explicitly unknown; never synthesize values.
7. Independent verification and promotion are separate from receipt creation.
   A receipt digest proves record integrity, not correctness or independence.

## Cross-repository use

A consumer can compare dependency pins with upstream commit identities,
invalidate only affected dependent evidence, and preserve unrelated successful
results. A later E-CPU adapter may associate the receipt with its own committed
execution identity, but this v0.1 contract does not replace that authority.

## Status

Experimental specification and standard-library reference validator. The
record does not fetch GitHub data or claim to prove a run was authentic; the
collector must obtain fields from GitHub's API and retain source URLs and
artifact bytes or digests under the relevant repository's policy.
