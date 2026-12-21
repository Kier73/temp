# Verified adaptive-token model v0.1

## Purpose

Accept intention-bound adaptive tokens as inspectable model inputs without treating their aggregate features as a replacement for the original source observations.

## PIX-009 contract admitted

The adapter accepts the PIX-009 pixel.adaptive-token.v1 body plus its token_digest. It recomputes two independent SHA-256 identities:
- token_id hashes the identity body: source ID/revision/digest, Ground, Intention/revision, modality, token kind, frame, sequence interval, ordered member unit IDs, and parent token ID;
- token_digest hashes the complete token body, including every evidence reference, frame digest, feature, position, event flag, complexity, novelty, resolution count and estimated byte count.

It also checks member/evidence/frame-digest array alignment, unique member IDs, finite numeric features, unit-interval complexity/novelty, valid sequence order, and exact resolution-unit count. A token with a changed feature or Intention cannot be silently accepted under its old identity.

## Relational projection

Verified tokens are projected into facts for:
- adaptive-token: source/Ground/Intention identity, modality, kind, frame and sequence scope, complexity, novelty and resource estimate;
- token-member: ordered member index, unit ID, source evidence reference and source-frame digest;
- token-feature and token-position: exact finite numeric values as hexadecimal float lexemes;
- token-event: declared event flags;
- token-parent: explicit refinement lineage.

The model graph can then apply symbolic rules to verified token facts. The included example derives inspection requirements from event flags and preserves the exact source units covered by each token.

## Source relationship and evidence boundary

This adapter is a strict compatibility layer for the PIX-009 contract in In-Formation-Space, not an assertion that the PIX-009 scheduler, native ABI or end-to-end pipeline is already certified. The PIX-009 report identifies its integrated verification as in progress. TEMP verifies the individual token artifact's identity and schema; it does not independently prove that the source observation, tokenizer, lane execution, or upstream intention was truthful.

The token is a measurement request with member witnesses, not an invertible replacement for the source. Refinement requires the original ordered units and evidence references. The adapter does not reconstruct them from aggregate features.

## Next integration

Once PIX-009's pinned integration suite passes, connect its IntentionSpec, LaneSpec, ScheduleDecision, LaneObservation, SufficiencyReceipt and conflict states as versioned model components. Preserve the distinction between OBSERVED, VERIFIED, HYPOTHESIS, AMBIGUOUS, FAILED and CONFLICT. In particular, a hypothesis lane or associative hint must never satisfy a task predicate without an independent admitted witness.