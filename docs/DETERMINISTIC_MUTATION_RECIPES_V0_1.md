# Deterministic failure-signature mutation recipes v0.1

## Purpose

The CEGIS controller accepts an external proposal generator. This module supplies a small deterministic option: select researcher-declared structural edits from typed, observable properties of failed case receipts.

## Contract

A `FailureSignature` currently records two facts only:
- whether the failed case was marked critical;
- whether the candidate produced no digest-bearing output.

A `MutationRecipe` binds one exact signature to a stable recipe ID and a non-empty sequence of existing declarative structural mutations. The planner sorts recipes by ID, selects only signatures present in the counterexample archive, and delegates graph construction to `apply_structural_mutations`. Candidate IDs and parent graph fingerprints are deterministic.

## Important epistemic boundary

These signatures do **not** identify the component responsible for a failure. Criticality is experiment metadata; missing output is an execution outcome. Neither establishes a causal diagnosis. Recipe-to-signature mappings are explicit engineering hypotheses supplied by the caller, not learned causal laws. Every proposed graph must still be evaluated by the independent SynthesisLab oracle and existing policy gates.

## Safety and budgets

- No candidate code is generated, imported or executed.
- Every mutation remains a typed data object.
- ModelGraph validation remains authoritative for graph shape and port compatibility.
- Recipe count and mutations per recipe are bounded.
- Parent lineage is carried into every proposal.
- No matching recipe means no proposal; the planner does not improvise.

## Tests

Regression tests cover signature classification, deterministic candidate identity, exact parent lineage, no-match behavior, duplicate recipe IDs and budget validation.

## Next

The next useful refinement is richer typed failure evidence that can safely localize a failed relation or observer distinction. Structural Vision and partial-observer witnesses should be introduced as independently sourced challenge evidence, not guessed from the current two-field signature.
