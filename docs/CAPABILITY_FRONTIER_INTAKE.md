# Capability Frontier Intake — TEMP

**Status:** implemented experimental consumer; standard-library test suite and model demonstrations passed in GitHub Actions on 2026-12-30.

## Purpose

TEMP consumes a source-anchored capability-frontier snapshot produced by In-Formation-Space and turns each finding into a bounded build proposal. It does not treat a text match as proof that a capability is absent, and it does not promote proposals into executable capabilities.

## Input contract

The bridge accepts only vl.capability-frontier-snapshot.v1 snapshots. It checks the canonical SHA-256 snapshot digest before using any item. Each item must retain:

- stable source item ID;
- repository, path, and line;
- exact source-file SHA-256;
- N0–N5 stage;
- matched marker and excerpt;
- callable inventory from the source file.

Malformed items, unsupported stages, and digest mismatches fail closed.

## Proposal mapping

| Stage | TEMP proposal |
|---|---|
| N0 | Define the smallest typed contract and implement a minimal executable slice. |
| N1 | Convert the plan into a contract and falsifiable acceptance test. |
| N2 | Trace an existing callable into the intended path and add integration coverage. |
| N3 | Add independent verification, held-out cases, and negative controls. |
| N4 | Expand the operating envelope one measured boundary at a time. |
| N5 | Resolve the named dependency or implement a narrow adapter with an explicit refusal path. |

Every proposal remains DISCOVERY_ONLY, requires source review, and requires an independent acceptance test.

## Implementation

- tempsynth/capability_frontier.py validates the snapshot and creates deterministic proposal records.
- tests/test_capability_frontier.py covers stage-to-action mapping, deterministic de-duplication, digest tampering, and valid snapshot loading.

## Current boundary

The bridge currently translates findings into proposals; it does not automatically inspect arbitrary source implementations, prove semantic equivalence, open pull requests, or execute generated changes. Cross-repository provider matching remains a separate next step and must use implementation-bound capability envelopes and independent receipts, not lexical similarity alone.

## Graph quarantine intake

TEMP also exposes form_quarantine_opportunities for the strict IFS capability-graph snapshot. It turns each exact quarantine reason and dependency-closure failure into a source-bound diagnostic proposal. Float-bearing envelopes receive a zero-float remediation proposal; contract dialect mismatches receive a typed adapter proposal; CLI/data entrypoint mismatches receive artifact-role separation; missing providers receive a dependency-closure proposal. These remain DISCOVERY_ONLY and explicitly prohibit weakening validation.

## Contract compatibility graph intake

TEMP's form_contract_graph_opportunities consumes the IFS adapter graph. It preserves adapter refusals as repair proposals, turns CONTRACT_COMPATIBLE_ONLY edges into minimal composition-test proposals, and turns missing/mismatched artifact bindings into source-path, digest, or callable repair tasks. It never marks an edge execution-verified; source review, exact artifact binding, and independent payload/invariant tests are required.

The bridge also provides a file-based intake function so local agents can consume CAPABILITY_CONTRACT_GRAPH.json directly and produce deterministic proposal JSON without copying graph records into code.

## Next experiment

Join frontier items to the verified capability graph by repository, source revision, declared artifact path, and envelope identity. Use exact matches to identify:
1. a declared callable whose described integration seam is not wired;
2. a capability dependency that is unavailable or quarantined;
3. a capability with a narrow verified envelope and a concrete adjacent test target.

Emit a composition hypothesis only when the typed input/output contracts and required invariants compose. Preserve every unmatched or ambiguous item as unresolved evidence.
