# Partial-action finite observer v0.1

## Motivation

The original TEMP finite observer assumes a total action alphabet: every action is available in every state. Real interfaces and computational environments are partial. A button may be disabled, a route unavailable, or an operation not admitted until an earlier observation changes the surviving hypothesis set.

This implementation transfers the central PIX-013 insight from In-Formation-Space: an action may be selected only when every currently possible state admits it. Availability is evidence, not merely an execution detail.

## Model contract

The \`tempsynth.partial-observer.v1\` schema declares:
- finite states and action names;
- one source-grounded observation value per state;
- an explicit enabled-action set per state;
- exactly one transition row for every enabled state/action pair;
- candidate states and state pairs for witness generation.

Disabled actions have no transition row. The validator rejects both a transition for a disabled action and a missing transition for an enabled action.

## Exact quotient

The initial partition groups states by both current observation and enabled-action set. Refinement then separates states whose corresponding enabled actions lead to different successor classes.

Two states are observationally equivalent exactly when:
1. their current observations match;
2. their enabled-action sets match;
3. each commonly enabled action leads to equivalent successor states.

The quotient is computed by deterministic partition refinement and replay-checked before the result is returned.

## Distinguishing witnesses

Breadth-first search returns a shortest witness:
- \`kind=observation\`: an action word reaches different observation digests;
- \`kind=availability\`: after an action prefix, an action is enabled in one state and disabled in the other;
- \`null\`: no distinguishing witness exists in the declared finite model.

Availability witnesses are important: the environment may distinguish two otherwise visually identical states by exposing different enabledness.

## All-survivor admission

\`common_enabled_actions(spec, candidate_states)\` returns the intersection of enabled-action sets across every surviving candidate state. It deliberately refuses an action that is available in only some hypotheses. After a reveal narrows the candidate set, a previously unavailable action may become safe to dispatch.

## PIX-013 transfer fixture

The executable fixture models four initially visually identical hypotheses:
- target present, moving left;
- target present, moving right;
- target absent, latent left label;
- target absent, latent right label.

Initially, only Reveal is enabled for every candidate. After reveal, the present pair admits Step; the absent pair admits no direction-revealing action. The exact witnesses show:
- present direction: \`reveal → step\`;
- absent direction: no witness within the complete declared system.

The fixture also includes a pair with identical frame observations but different Step availability, producing an immediate availability witness.

This is a finite synthetic model. It does not claim general web-action semantics or authenticated dispatch authority.

## Composition

\`register_partial_observer_evaluator\` registers a fixed evaluator ID in TEMP's allow-listed registry. The graph receives data-only system specifications and emits quotient results. No artifact-supplied code is executed.

## Limits

- Enabledness is assumed to be accurately supplied by the observer; it is not independently authenticated here.
- The model is finite and total only over each state's explicitly enabled action set.
- No probabilistic action success or partial observation noise is represented.
- A witness is relative to the declared action alphabet and finite transition model.
- This is a model/observer utility, not an external action executor.

## Next steps

1. Connect PIX-013-style observation returns to source/Ground/Intention-bound DatasetPartition cases.
2. Add action lifecycle states (suggested, admitted, dispatched, accepted, executed, observed, verified) as separate evidence, not one Boolean.
3. Use Structural Vision's residual-localized observation refinement to select the next probe while retaining source-member provenance.
4. Feed shortest distinguishing witnesses into the challenge partition and test model evolution against them.
