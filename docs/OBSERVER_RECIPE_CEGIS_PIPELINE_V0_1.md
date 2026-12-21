# Observer and recipe CEGIS pipeline v0.1

## Purpose

Connect existing finite partial-action observer evidence and deterministic mutation recipes directly to the bounded counterexample-guided evolution controller.

## Adapters

- `RecipeProposalSource` adapts `DeterministicMutationPlanner` to the CEGIS proposal-generator contract. It consumes the accumulated counterexample archive and preserves the planner's declarative mutations, deterministic candidate IDs, and parent graph fingerprints.
- `ObserverChallengeSource` adapts declared partial-observer systems to the CEGIS challenge-generator contract. It uses `partial_observer_challenge_partition`, preserving the supplied ExecutionContext and emitting critical cases for each declared state pair. Case IDs are namespaced by round and candidate to avoid collisions when multiple candidates are challenged against the same observer system.

## Evidence and trust boundaries

Observer systems are explicit inputs, not inferred from a candidate's output. Their source/Ground/Intention identities are carried by the CEGIS run's ExecutionContext. The observer witness component and its independent pair-BFS regression remain the witness implementation boundary; the external SynthesisLab oracle still determines candidate correctness.

The adapter does not claim that a witness explains a model failure or localizes a responsible component. It supplies additional exact challenge obligations. Challenge generation is bounded per candidate, and the outer CEGIS controller enforces its total-case budget.

## Example wiring

```python
proposal_source = RecipeProposalSource(planner)
challenge_source = ObserverChallengeSource(context, observer_specs)
controller = CounterexampleGuidedEvolution(
    lab, proposal_source, challenge_source,
    max_rounds=4, max_candidates_per_round=16,
    max_total_cases=512,
)
run = controller.run(task_id, initial, initial_cases, context=context)
assert run.verify()
```

## Tests

Regression tests check direct callback compatibility, deterministic candidate-specific challenge IDs, source-bound observer input retention, and rejection of candidate/report mismatches.
