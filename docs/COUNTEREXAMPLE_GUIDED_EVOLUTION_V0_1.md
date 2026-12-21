# Counterexample-guided structural evolution v0.1

## Goal

Turn TEMP's one-step structural mutation operators into a bounded iterative research loop. A failed candidate should produce inspectable counterexample receipts; a proposal generator may use those receipts to construct a child graph; a challenge generator may add new adversarial cases. Every candidate remains a declarative ModelGraph and every output is checked by the independent SynthesisLab oracle.

## Loop

1. Evaluate the exact initial proposal against the initial cases.
2. Preserve every failed case as a Counterexample containing candidate identity, case ID, input digest, reference digest, observed digest, criticality and round.
3. If no candidate passes policy, invoke the externally supplied proposal generator with the selected parent, accumulated counterexamples and round index.
4. Require every child to bind the current parent graph fingerprint. Reject duplicate IDs, orphan lineage, and resubmission of the parent graph.
5. Evaluate the complete candidate batch through SynthesisLab. Verify each run receipt.
6. Invoke the challenge generator and append only fresh, uniquely identified ExperimentCases. Expected outputs remain with the independent oracle.
7. Select the next parent deterministically by accuracy, critical failures, graph size and graph fingerprint.
8. Stop on acceptance, generator exhaustion, or a declared finite budget.

## Evidence and trust boundaries

- The controller orchestrates callbacks; it does not execute model-generated source code.
- Proposal generation is researcher/application supplied and must emit validated CandidateProposal values.
- Challenge generation emits inputs only. The reference oracle determines expected outputs independently.
- Counterexample records preserve digests and provenance links; they do not copy expected labels into model inputs.
- A successful SynthesisRun is required before acceptance.
- The trace digest binds round summaries and child run digests. Verification rechecks the trace and every child run.
- This is bounded search, not autonomous open-ended learning or a proof of generalization.

## Budgets

The controller has explicit upper bounds for rounds, proposals per round and total cases. Exceeding a proposal budget is an error; reaching the case budget terminates without promotion. There is no implicit retry loop.

## Known limitations

- v0.1 does not persist the controller's in-flight state to E-CPU's durable ledger.
- The controller uses one fixed policy and oracle version for a run.
- Candidate mutation strategy remains external; the controller does not invent arbitrary graph operators.
- The counterexample archive is in-memory within the returned run trace.
- Candidate ranking is deterministic but not yet Pareto-based across measured runtime costs.
- Challenge cases are generated after a failed round and are applied to subsequent rounds; earlier reports are not retroactively rewritten.

## Next stages

1. Persist per-round proposal, evaluation, counterexample and challenge-generation receipts using E-CPU's existing committed-operation authority.
2. Add deterministic mutation recipes that map failure signatures to typed graph edits while preserving exact parent lineage.
3. Connect finite-observer distinguishing witnesses and Structural Vision residual-localized probes as challenge generators.
4. Add Pareto-aware parent selection using measured benchmark receipts, never inferred costs.
5. Add group/time-aware partition policies and semantic leakage checks before applying the loop to real datasets.
6. Compare against a non-evolving baseline and a random-mutation baseline under identical case budgets.
