# Dependency-aware evidence freshness v0.3

`tempsynth.dependency_freshness.assess_evidence_freshness` compares a
content-addressed run receipt with an explicit map of expected repository
revisions.

## Three-valued result

- **current**: every recorded repository revision matches the caller-selected
  target revision.
- **stale**: at least one recorded revision differs from the selected target.
- **unknown**: no mismatch is known, but one or more target revisions were not
  supplied.

A known mismatch takes precedence over missing targets. The assessment names
the exact repositories responsible for stale and unknown status.

## Important boundary

The caller selects the branch or ref and supplies its exact commit SHA. This
module does not silently equate a repository's default branch with every
dependency's intended revision. It does not fetch GitHub, schedule workflows,
delete receipts, or rewrite execution history. A stale receipt remains
valuable historical evidence; it is merely no longer current relative to the
selected target set.

This is direct dependency checking, not yet transitive graph propagation.
A future coordinator can propagate invalidation by comparing each affected
repository's resulting commit and dependency pins. E-CPU remains the authority
for committed execution and recovery identity.
