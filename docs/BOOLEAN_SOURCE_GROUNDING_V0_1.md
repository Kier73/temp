# Revision-pinned active Boolean source grounding

## Purpose

This stage connects bounded active Boolean interpreter synthesis to a real
revision-addressed byte source without retaining a complete source copy.
TEMP chooses the next input state by disagreement among remaining candidate
functions, requests only that state's output row, and binds the observation
to a FileVisor-compatible source revision and range digest.

## Wire contract

The experiment defines a small, explicit table format:

- bytes 0..6: `TBOOL1\0` magic;
- byte 7: input/output dimension, restricted to 1..8;
- remaining bytes: one output bit-mask for each input state;
- row order: lexicographic binary order over input states;
- output bit order: least-significant bit first.

For dimension `d`, the exact object size is `8 + 2^d` bytes. The adapter
rejects malformed headers, unexpected object sizes, range-coordinate drift,
content-digest mismatches, source revision changes, and output bits outside
the declared dimension.

## Active acquisition and verification

1. Describe the source and capture its revision identity.
2. Read and validate the fixed eight-byte header.
3. Observe the all-zero state as the initial training example.
4. Enumerate a bounded declarative Boolean grammar.
5. Choose each next state by maximum disagreement among remaining candidate
   functions, with deterministic tie-breaking inherited from the synthesizer.
6. Read only the selected one-byte row and retain its digest and source
   revision, not the source body.
7. Stop training only when every output coordinate has one candidate within
   the declared grammar and search budget.
8. Acquire every unobserved state as a held-out challenge and compare it with
   the synthesized model.

The returned envelope records the source address, grammar fingerprint,
candidate counts, model, training observations, held-out observations, and
limitations. It retains zero raw source bytes.

## Validation

The fake range-source tests exercise the complete adapter and synthesis path:
nonlinear target recovery, six training observations, two held-out states,
revision drift, digest mismatch, malformed headers, exact object sizing, and
out-of-dimension output bits.

The tests do not claim that a fake source proves remote transport behavior.
The live FileVisor transport is independently covered by its own range and
revision tests; the next integration step is a live, revision-pinned table
fixture with a retained receipt.

## Epistemic boundary

A unique model means unique only within the declared grammar, node bound,
expression cap, and finite input domain. Held-out success proves agreement on
the remaining states of that finite table, not generalization to unseen
dimensions or arbitrary systems. The source's reported revision strength is
preserved without being upgraded by a content hash.


## Counterexample-guided grammar expansion

The adaptive entry point, `synthesize_boolean_source_adaptive`, extends the
fixed-grammar experiment. It accepts an explicit finite ladder of grammar
budgets. Each stage reuses the same revision-pinned source and all previously
acquired observations. If an observation leaves a stage with no consistent
candidate, that stage is recorded as **refuted** and the next declared grammar
budget is tried. A stage is accepted only when one candidate remains per
output; the remaining finite-domain states are then acquired as held-out
challenges.

The resulting evidence envelope records the ordered grammar fingerprints,
budgets, observation counts, candidate counts, and stage outcomes. This makes
representational failure useful data: it identifies which bounded model class
was insufficient, rather than silently widening the grammar or discarding the
counterexample.

The ladder is deliberately explicit and bounded. It does not prove that the
final grammar is complete, that the source is stationary beyond its declared
revision, or that the model generalizes outside the finite input domain.


### Held-out counterexamples also drive refinement

A uniquely identified candidate is not assumed correct merely because the
candidate set has size one. The adaptive synthesizer now challenges that
candidate with the next unobserved source state. If the prediction fails, the
mismatching observation is retained as a counterexample and promoted into the
fitting set. Earlier matching challenges from the same stage are also promoted,
so no acquired observation is discarded. The current grammar is then refit;
if it has no consistent candidate, the next declared grammar stage is tried.

Only challenges from the final accepted stage remain labelled held out. The
stage history distinguishes training-time refutation from refutation by a
held-out counterexample. This makes model-class error an input to the next
learning step, rather than a terminal exception.
