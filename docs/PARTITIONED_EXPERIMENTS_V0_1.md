# Source-bound partitioned experiments v0.1

## Purpose

A synthesis result is only meaningful relative to its source data, Ground, Intention, and evaluation split. TEMP now models train, validation, and challenge as three separately fingerprinted partitions.

Each partition carries:
- a unique partition ID and fixed purpose;
- its own ExecutionContext, including source references and their revisions/digests;
- the shared Ground identity;
- the shared Intention identity;
- a non-empty, uniquely identified set of ExperimentCase inputs.

The combined ExperimentDataset digest covers all partition manifests and cases.

## Leakage checks

Dataset construction rejects:
- duplicate partition IDs;
- case IDs reused across partitions;
- byte-identical canonical input payloads across partitions;
- a different Ground identity in one partition;
- a different Intention identity in one partition.

Different source references are permitted across splits and are retained in each partition's own context digest. This makes the provenance of each split inspectable.

These checks catch exact duplicate inputs, not semantically equivalent or near-duplicate examples. Domain-specific leakage checks remain necessary for images, documents, time series, transformed examples and overlapping source windows.

## Promotion protocol

PartitionedSynthesisLab executes the same immutable candidate proposals against each partition and the same independently supplied reference oracle.

- Train: diagnostic only. Training accuracy is recorded but cannot reject or promote a candidate.
- Validation: held-out acceptance gate under the declared SynthesisPolicy.
- Challenge: independent adversarial acceptance gate under the same policy.

A candidate is eligible only when both validation and challenge reports are accepted. A high training score cannot override a validation or challenge failure. Candidate identities are checked across all three runs.

Eligible candidates are ranked deterministically by validation accuracy, challenge accuracy, component count, connection count, graph fingerprint and candidate ID. This is still report-level selection, not automatic production deployment.

## Run receipt

The combined report binds:
- dataset fingerprint;
- oracle ID and version;
- policy;
- each partition run digest;
- per-candidate train/validation/challenge accuracy;
- validation and challenge critical-failure counts;
- rejection reasons and promoted candidate ID.

Verification checks all three child synthesis-run digests and the combined run digest.

## Limits and next work

- No automatic semantic deduplication or near-duplicate detection yet.
- No time-series forward-chaining or group-aware split generator yet.
- No hidden labels are embedded in ExperimentCase; expected values remain with the independent oracle.
- The same oracle implementation is used across splits, so its correctness and independence still require separate review.
- Candidate search must be restricted to training data and declared validation policy; challenge results should be used as a final admission gate and not repeatedly tuned against.

Next: derive intention-relative challenge cases from Structural Vision / In-Formation-Space distinguishing witnesses and action-availability evidence. Preserve source references and do not convert inferred labels into observations.
