# Change-scope-aware evidence freshness v0.4

The per-workflow repository evidence snapshot v4 distinguishes a run's source revision from the current default-branch revision, then classifies the paths changed between them. A different commit SHA is no longer sufficient by itself to conclude that an execution receipt is stale.

## Comparison contract

For each distinct (repository, run commit, current default-branch commit) tuple, the read-only coordinator requests GitHub's compare endpoint once and reuses that result for workflows sharing the same source revision.

A comparison is complete only when:

- GitHub reports the run commit as the ancestor of the current branch;
- the merge-base SHA equals the recorded run commit; and
- the changed-file inventory is present, well-formed, and below the API's 300-file response ceiling.

A diverged history, missing file inventory, truncated response, or API failure is **unknown**, never silently treated as current. A known invalidating path still makes the receipt **stale** even if the remainder of the file inventory is incomplete. Incomplete inventories are also counted as coverage warnings, so a proven stale status does not conceal the fact that additional changed paths may be unobserved.

## Path scopes

| Scope | Examples | Invalidates execution evidence? |
|---|---|---|
| implementation | mailcpu/, src/, scripts/, examples/, source files | Yes |
| tests | tests/, test modules, conftest.py | Yes |
| workflows | .github/workflows/, .github/actions/ | Yes |
| dependencies | pyproject.toml, lockfiles, requirements, package manifests | Yes |
| documentation | docs/, Markdown, README, release notes | No |
| generated | reports, artifacts, outputs, generated results | No |
| other | Any path not safely classified above | Yes, conservatively |

Documentation-only and generated-output-only commits can preserve an execution receipt's applicability. They do not rewrite its source SHA or claim that the run occurred at current HEAD. The exact source SHA, target SHA, changed paths, scope list, and classification reason remain attached to the assessment.

## Three-valued status

- **current**: comparison is complete, no invalidating scope changed, and all explicitly declared dependency pins match their selected target revisions.
- **stale**: at least one implementation, test, workflow, dependency, or unclassified path changed, or a declared dependency pin mismatches.
- **unknown**: no invalidating change is proven, but comparison history/files or a declared dependency target cannot be established.

Known stale evidence takes precedence over unknown evidence. Receipts are never deleted or rewritten; stale receipts remain useful historical execution data.

## Boundaries

The coordinator is read-only. It does not dispatch other repositories' workflows, alter branches, or turn a successful workflow into proof that a proposition is true. It records execution evidence and a conservative applicability assessment. E-CPU remains authoritative for committed execution and recovery identity.
