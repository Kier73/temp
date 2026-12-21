# Structural Vision finite-Ground bridge v0.1

## Purpose

Transfer exact finite transition Grounds from Structural Vision into TEMP's partial-action observer challenge pipeline without introducing a runtime dependency between repositories.

## Conversion

`structural_vision_finite_ground(document, pairs)` consumes the public FiniteGroundDocument-shaped interface:
- ordered finite states and actions;
- total deterministic transition rows;
- structured per-state outputs;
- DataGround SourceRef and GroundSpec identities;
- DataGround and LensView content digests.

It emits a TEMP partial-observer system and a provenance envelope. Structural Vision's total action alphabet is represented as enabled in every state. Exact rational observation values are encoded as numerator/denominator records; binary floats and unsupported objects are refused rather than rounded.

## Context-bound challenge admission

`structural_vision_challenge_partition` requires the caller's TEMP ExecutionContext to bind the exact Structural Vision source ID, revision and content digest, plus Ground ID, revision and specification digest. Only then are declared state-pair challenges converted through the existing partial-observer challenge adapter.

This preserves the source/Ground boundary. The bridge does not infer state pairs, decide which projections are useful, or claim that a witness identifies the cause of a candidate failure.

## Verification

The resulting challenge cases are still evaluated by TEMP's independent SynthesisLab oracle. The observer witness evaluator remains replay-verified and separately regression-tested against pair-BFS. The bridge itself is dependency-injected and uses only the public Structural Vision object contract; TEMP does not import Structural Vision.

## Limitations

- v0.1 supports finite total deterministic Grounds; partial action availability must be represented directly using TEMP's partial-observer schema.
- The caller declares state pairs and supplies an ExecutionContext matching the exact source and Ground.
- Weighted-residual coordinates and stream residuals are not silently treated as finite state observations. A future bridge should carry their own exact measurement and epistemic contracts rather than collapsing them into arbitrary scalar labels.

## TEMP ExecutionContext identity projection

TEMP's current ExecutionContext v1 requires integer revisions and fixed source-reference field names. The bridge therefore preserves the original Structural Vision SourceRef and GroundRef verbatim in its envelope, while requiring callers to bind deterministic projected identities in TEMP context: source ID `sv:{source_id}@{source_revision}`, source revision `0`, source digest equal to the original content digest; Ground ID `sv:{ground_id}@{ground_revision}`, Ground revision `0`, Ground digest equal to the original Ground specification digest. The original textual revisions remain available in the envelope and are included in the projected IDs, so this compatibility mapping is reversible and cannot silently conflate distinct revisions.
