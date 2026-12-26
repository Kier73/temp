# Read-only repository evidence coordinator v0.4

## Purpose

Collect a bounded, reproducible observation of recent GitHub Actions activity
across selected repositories. The collector is deliberately read-only with
respect to the source repositories: it does not dispatch workflows, create
issues, change settings, or write commits.

## Collection procedure

For each configured `owner/name` target, the collector:

1. Reads repository metadata and selects its declared default branch.
2. Reads that branch's exact commit SHA.
3. Lists a bounded page of recent workflow runs for that branch.
4. Selects the first completed run in GitHub's returned ordering.
5. Retrieves the run's jobs and adapts the observed payload into the TEMP
   repository-run evidence contract.
6. Assesses freshness against the selected default-branch revision.
7. Emits either a validated receipt or an explicit anomaly.

The run's commit and the branch's current commit are recorded separately.
A run on an older commit can therefore be valid historical evidence but stale
relative to the current default branch.

## Evidence boundaries

- A zero-job run is an orchestration anomaly, never a benchmark receipt.
- The job endpoint's `total_count` must equal the number of returned jobs.
  Truncated or incomplete pages are rejected rather than admitted as receipts.
- Default-branch commit identifiers are validated as full lowercase Git SHAs.
- No completed run in the requested page is recorded as
  `no_completed_run_observed`; it is not proof that no historical run exists.
- API, parsing, and validation errors are isolated per repository. A complete
  snapshot is still a successful collection artifact even if every repository
  is anomalous; this preserves failure evidence for review.
- Collection is not an atomic multi-repository transaction. A branch can move
  while repositories are being sampled; each recorded SHA is the revision
  observed when that repository's branch endpoint was read.
- A missing runner identity or incomplete job prevents receipt creation.
- Only the latest completed run on the selected default branch is normalized
  in v0.4. This is a bounded sample, not a complete audit history.
- Dependency pins are not inferred from workflow text in this version.
  Freshness therefore checks the receipt's own repository revision only.
- Artifact metadata is not treated as artifact content. No digest is claimed
  unless bytes are actually acquired and hashed.
- GitHub's `updated_at` value is recorded as a terminal update timestamp,
  not an exact process termination instant.

## Snapshot format

The JSON snapshot includes:

- schema and capture timestamp;
- deterministic content fingerprint;
- selected repository default branches and exact commit SHAs;
- run metadata and job counts;
- content-addressed receipts where validation succeeds;
- three-state freshness assessments;
- per-repository anomaly classification and source API URLs.

The fingerprint is computed over the snapshot before the fingerprint field is
added. JSON serialization sorts keys for stable review.

## Running locally

```sh
python scripts/collect_repository_evidence.py \
  --output repository-evidence-snapshot.json
```

Set `GITHUB_TOKEN` or `GH_TOKEN` to use authenticated GitHub API access.
For public repositories, unauthenticated read access may work within GitHub's
lower rate limit. Never place a token in the snapshot or commit it.

## Scheduled workflow

The workflow runs hourly and on manual dispatch. It uploads the snapshot as a
90-day workflow artifact. The schedule is an observation cadence, not an
execution trigger for the repositories being observed.

## Next extensions

1. Add explicit dependency manifests whose revisions are extracted from
   declared checkout inputs rather than inferred from branch heads.
2. Retain multiple recent runs and compare receipt freshness over time.
3. Add artifact acquisition and SHA-256 verification for selected artifacts.
4. Add a dependency-directed experiment proposal layer. Proposal output must
   remain advisory until a separate, explicitly governed executor exists.

E-CPU remains the authority for committed execution and recovery identity.
TEMP provides normalized evidence and coordination, not a competing ledger.
