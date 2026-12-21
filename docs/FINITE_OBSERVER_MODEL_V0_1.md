# Finite future-observation model v0.1

## Mathematical object

A finite observer system consists of a finite state set S, a finite action alphabet A, a total deterministic transition function δ:S×A→S, and an observation map o:S→O. Two states are equivalent when their present observations and all future observations agree under every finite action word.

The implementation begins with equality of present observations, then repeatedly refines each state partition by the tuple of successor classes under the declared action alphabet. It terminates when the number of equivalence classes no longer increases. The resulting quotient is replay-checked against its own transition table.

For selected state pairs, breadth-first search explores the product transition system and returns a shortest action word whose resulting observations differ. A null witness means no distinguishing word exists in the declared finite system; an empty word means the present observations already differ.

## Intention-relative observation

The same transition universe can be evaluated under different action alphabets. Removing an action can merge states that would otherwise become distinguishable. The model reports both the quotient over the full finite universe and the number of equivalence classes among explicitly named candidate states.

The included PIX-010-inspired fixture demonstrates:
- current view: one candidate class;
- presence inspection with reveal: two candidate classes;
- trajectory tracking with tick and reveal: three candidate classes;
- present versus absent: shortest witness reveal;
- opposite present-target trajectories: shortest witness tick, reveal;
- absent states with different hidden controller labels: no distinguishing word in the declared system.

These are exact results for the supplied finite transition table, action alphabet and observation map. The hidden state labels are never passed to the observation map as visible features.

## Cross-repository source alignment

The quotient/refinement design follows Structural Vision src/structural_vision/quotient.py at source blob 0625e7d1c258cbdae6a5eada2667ab87073491de. The task-relative action and tokenization experiment follows In-Formation-Space PIX-010, reports/PIXEL_PREDICTIVE_ADAPTIVE_VISUAL_LANGUAGE_V0_01.md, which reports a verified 64-state finite world and separate current-view, presence-inspection and trajectory-tracking Intentions.

TEMP's implementation accepts canonical JSON observation values and string state/action labels, bounds the finite state/action product, sorts labels for deterministic output, validates a total transition table, and emits the quotient and shortest witnesses as a model-graph component.

## Limits

This is not a learned visual model, planner, or source acquisition mechanism. It proves only the finite transition-congruence property of the supplied model. Real applications still need an independently justified state abstraction, permitted action set, source-bound observations, and execution receipts. A finite quotient cannot recover hidden information that no permitted observation or action reveals.