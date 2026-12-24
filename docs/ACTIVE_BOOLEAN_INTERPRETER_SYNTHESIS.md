# Active Boolean interpreter synthesis

## Research question

Can an interpreter be constructed from external observations without assuming
a domain-specific model family such as affine or polynomial dynamics?

This experiment starts from a bounded operational grammar rather than a
preselected mathematical model:

- input-bit references;
- constants 0 and 1;
- NOT;
- AND;
- OR;
- XOR.

Candidates are immutable data-only expression trees. A trusted evaluator
interprets these trees. No candidate source code is generated or executed.

## Representation

Each output coordinate is represented by a Boolean AST:

- `var(index)`
- `const(value)`
- `not(expression)`
- `and(left, right)`
- `or(left, right)`
- `xor(left, right)`

The expression library is enumerated by increasing AST node count. Equivalent
expressions are deduplicated by their complete truth-table signature over the
bounded input domain. The library records its grammar, size limit, truncation
status, and fingerprint.

The current implementation supports dimensions 1 through 8 and a bounded
node/expression budget. A model is unique only relative to this explicit
grammar and search budget.

## Active observation

Given observations of input states and their output vectors:

1. Filter the expression library independently for each output coordinate.
2. For each unobserved state, calculate the binary entropy of candidate
   predictions for every output coordinate.
3. Sum those entropies to estimate how discriminating the query would be.
4. Select the state with maximum disagreement, with deterministic tie-breaking.
5. Acquire its actual output from an independent source and update the
   candidate sets.
6. Stop when each output coordinate has one remaining truth-table function,
   or report ambiguity/no consistent model.

This is exact candidate elimination within the bounded library, not a learned
probability model. The entropy score measures disagreement among current
candidates; it is not a calibrated probability of an outcome.

## Controlled nonlinear target

The unit tests use an independently specified nonlinear transition:

```text
next[0] = x[0] XOR (x[1] AND x[2])
next[1] = x[1] XOR x[0]
next[2] = NOT x[2]
```

With a library of at most 5 AST nodes and the four operators above, the active
query policy identifies the three output functions after six observations
from the eight-state input domain. The remaining states provide held-out
challenge cases.

The minimal expression node counts are 5, 3, and 2 respectively. The first
output requires a nonlinear AND term, so this experiment does not assume an
affine or polynomial model family.

## Current validation boundary

- The expression grammar and evaluator are deterministic and bounded.
- The active query policy is tested against an independent reference function.
- The identified model is tested on an unobserved state.
- Candidate expressions are data-only ASTs.
- Search truncation is explicit; no claim is made outside the enumerated
  grammar or input domain.

This is currently a library and unit-test milestone. It is not yet connected
to a remote FileVisor source or to Intelligent Emulation's Genome compiler.
Those are the next integration stages.

## Next stages

1. Store the nonlinear transition table as a remote, revision-pinned source and
   acquire the range index and selected records through FileVisor.
2. Replace the in-memory oracle in the demonstration with a source-bound
   observation adapter; preserve each query's range digest and revision.
3. Export a verified Boolean model envelope containing ASTs, grammar/library
   fingerprint, training evidence, and an independent held-out verification
   receipt.
4. Extend Intelligent Emulation's allowlisted Genome primitives with
   invariant-checked AND/NOT (and OR if needed), then compile the AST without
   executing imported code.
5. Exhaustively compare the compiled genome over the finite input domain.
6. Repeat on a larger state dimension and a different source modality; report
   search coverage, observation cost, model size, and challenge accuracy.
