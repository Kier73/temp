# Execution context and evidence receipts v0.1

## Purpose

A graph fingerprint identifies model structure and configuration, but it does not identify what a particular run was intended to measure or which source/Ground revision it operated on. ExecutionContext supplies those run-level identities.

## Contract

ExecutionContext v1 contains:
- zero or more source references, each with source ID, revision, asserted SHA-256 digest, scope and provenance;
- one Ground identity with ID, revision and digest;
- one Intention identity with ID, revision, task description, declared action alphabet and required predicates;
- a resource budget with a maximum result-byte count.

Source references, actions and required predicates are canonically sorted. Duplicate source IDs, duplicate actions/predicates, malformed digests, negative revisions and invalid budgets are rejected. The context fingerprint is the SHA-256 digest of its canonical manifest.

Every ComponentReceipt now includes the context digest alongside the component fingerprint, evaluator ID/version, input digest and output digest. GraphExecution retains the complete context manifest. A run without an explicit context is marked unbound with a null context digest; the runtime does not silently invent an Intention or source identity.

The context's maximum result-byte budget caps the caller-supplied graph result budget. The graph's own component/edge bounds remain independent.

## Integrity boundary

The context records declared identities; it does not authenticate remote sources, prove that a Ground interpretation is correct, or validate that an Intention is ethically or operationally authorized. The source digest is format-checked but cannot be recomputed without the source bytes. Source acquisition and revision pinning remain the responsibility of the source adapter (for example FileVisor / PIX-008).

## Relationship to E-CPU and Structural Vision

This provides the run-level identity layer needed to align TEMP receipts with Structural Vision's Source / Representation / Ground / Intention / Realization / Outcome / Receipt separation and E-CPU's content-addressed execution ledger. The next stage is a resumable graph checkpoint: already committed pure component outputs should be delivered again without re-running their evaluators, but only when graph, context, dependency outputs and evaluator identities still match.