# Per-workflow repository evidence coordinator v0.5

## Purpose

Collect a bounded observation of GitHub Actions activity across selected
repositories, selecting the latest completed run **per workflow**, not merely
one run per repository. This prevents an unrelated successful workflow from
hiding a failure or zero-job orchestration anomaly in another workflow.

The collector remains read-only with respect to source repositories. It does
not dispatch workflows, create issues, change settings, or write commits.

## Collection procedure

For each configured `owner/name` target, the collector:

1. Reads repository metadata and selects its declared default branch.
2. Reads that branch's exact commit SHA.
3. Lists up to 100 recent workflow runs for that branch.
4. Groups completed runs by `workflow_id`, selecting the first completed
   run for each workflow in GitHub's newest-first response ordering.
5. Retrieves each selected run's complete job inventory.
6. Converts structurally complete runs into content-addressed TEMP receipts.
7. Assesses each receipt against the selected default-branch revision.
8. Preserves malformed, zero-job, missing-run, and incomplete-page cases as
   explicit anomalies or coverage warnings.

The run's commit and the branch's current commit are recorded separately.
A run on an older commit can therefore be valid historical evidence but stale
relative to the current default branch.

## Snapshot format

Schema: `virtual-layer.repository-evidence-snapshot.v2`.

Each repository record contains:

- selected default branch and exact commit SHA;
- run-page coverage metadata;
- one workflow record per observed workflow with a completed run;
- run metadata, receipt, freshness assessment, or anomaly;
- repository-level collection anomalies and coverage warnings;
- source API URLs for provenance.

Top-level counts distinguish repositories, workflows, valid receipts,
anomalies, truncated-page warnings, and current/stale/unknown receipts.

## Evidence boundaries

- A zero-job run is an orchestration anomaly, never a benchmark receipt.
- A failed workflow is still a valid execution receipt if its job inventory is
  complete. Execution failure and evidence-collection failure are different.
- The job endpoint's `total_count` must equal the returned number of jobs.
  Truncated job inventories are rejected.
- A missing runner identity or incomplete job prevents receipt creation.
- The workflow-runs endpoint is bounded to at most 100 items. If
  `total_count` exceeds the returned page, the snapshot records a coverage
  warning. Older workflows may not be represented in that cycle.
- No completed runs in the requested page is recorded as
  `no_completed_runs_observed`; it is not proof that no historical run exists.
- API, parsing, and validation errors are isolated per repository or workflow.
  A complete snapshot with anomalies remains a successful collection artifact.
- Collection is not an atomic multi-repository transaction. A branch can move
  while repositories are being sampled; each recorded SHA is the revision
  observed when that repository's branch endpoint was read.
- The coordinator selects the latest completed run per workflow. Its own
  currently executing collection run is not eligible until a later cycle.
- Dependency pins are not yet inferred from workflow files. Freshness checks
  therefore compare each receipt's own repository revision only.
- Artifact metadata is not treated as artifact content. No digest is claimed
  unless artifact bytes are actually acquired and hashed.

## Initial targets

The initial target manifest covers E-CPU, Intelligent-Emulation,
In-Formation-Space, VL-MATH, Virtual-Layer-Dynamics, Structural-Vision,
FileVisor, and TEMP.

## Running locally

```sh
python scripts/collect_repository_evidence.py \
  --output repository-evidence-snapshot.json
```

Set `GITHUB_TOKEN` or `GH_TOKEN` for authenticated GitHub API access.
Never place a token in the snapshot or commit it.

## Scheduled workflow

The workflow runs hourly, on manual dispatch, and after relevant coordinator
or evidence-contract changes land on `main`. It uploads each snapshot as a
90-day workflow artifact. This is an observation cadence, not an execution
trigger for the repositories being observed.

## Next extensions

1. Add explicit dependency manifests and compare declared dependency pins
   between the run revision and the selected target revision.
2. Distinguish generated publication commits from source/test changes when
   proposing selective evidence invalidation.
3. Retain multi-cycle snapshots and detect workflow-level health transitions.
4. Add artifact acquisition and SHA-256 verification for selected artifacts.
5. Add a dependency-directed experiment proposal layer. Proposal output must
   remain advisory until a separately governed executor exists.

E-CPU remains the authority for committed execution and recovery identity.
TEMP provides normalized evidence and coordination, not a competing ledger.
