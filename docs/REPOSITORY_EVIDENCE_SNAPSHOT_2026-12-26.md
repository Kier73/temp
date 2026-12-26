# 23-repository GitHub Actions evidence snapshot — 2026-12-26

**Collector:** TEMP `repository-evidence-coordination.yml`  
**Run:** [#51982086162](https://github.com/Kier73/temp/actions/runs/51982086162)  
**Artifact:** [repository-evidence-snapshot-51982086162-1](https://github.com/Kier73/temp/actions/runs/51982086162/artifacts/17925128445)  
**Artifact SHA-256:** `bc63fef6cbe4459d9bb3cc05ee66fceac21cc2257b69fcc09eeaaf9e0ecbaec2`  
**Snapshot fingerprint:** `92e839b08bf0db6062860fd09c3d4cc37a9a7aeeb036fad6f0552a819fc02280`

## 1. Collection result

**Collection status: successful — all 23 target repositories collected.**

| Measure | Result |
|---|---:|
| Repositories | 23 |
| Workflow definitions | 533 |
| Completed-run receipts | 398 |
| Current receipts | 52 |
| Stale receipts | 346 |
| Unknown freshness | 0 |
| Coverage warnings | 0 |
| Anomalies | 135 |
| Collector result | Success |

The collector completed successfully in approximately 6 minutes 22 seconds. The evidence artifact is retained for 90 days. Freshness is measured against the current default-branch revision: a stale receipt means the recorded run did not test the current head, not necessarily that the workflow is broken.

### Anomaly composition

| Anomaly | Count | Interpretation |
|---|---:|---|
| No completed run observed | 133 | Workflow definition exists, but the collector found no completed run to receipt |
| Invalid run evidence | 1 | Run metadata did not satisfy the collector's evidence contract |
| Zero-job run | 1 | A run record existed without any job evidence |

No repository inventory or coverage warning was emitted. Two repositories—Virtual-Layer-Observer and V.I.P—currently expose no GitHub Actions workflow definitions. Their source experiments remain relevant and can be tested from the TEMP integration workflow or given dedicated CI later.

## 2. Workflow inventory by repository

| Repository | Workflows | Receipts | Current receipts | Failures in latest completed evidence | No-run workflows |
|---|---:|---:|---:|---:|---:|
| The-Virtual-Layer | 1 | 1 | 0 | 0 | 0 |
| E-CPU | 123 | 55 | 5 | 12 | 68 |
| R-CPU | 2 | 2 | 2 | 0 | 0 |
| VL-K | 4 | 4 | 3 | 1 | 0 |
| VL-I | 63 | 51 | 8 | 0 | 12 |
| VL-64 | 35 | 32 | 13 | 1 | 3 |
| Virtual-Ground-Interpreter | 3 | 3 | 1 | 0 | 0 |
| vDNA-Lang | 1 | 1 | 1 | 0 | 0 |
| VLD-Genomic-Algebra | 1 | 1 | 1 | 0 | 0 |
| Virtual-Layer-Observer | 0 | 0 | 0 | 0 | 0 |
| V.I.P | 0 | 0 | 0 | 0 | 0 |
| FileVisor | 2 | 2 | 1 | 0 | 0 |
| Structural-Vision | 4 | 4 | 3 | 0 | 0 |
| Algosolve | 1 | 1 | 1 | 0 | 0 |
| I_Star | 1 | 1 | 1 | 0 | 0 |
| S.A.V.C.E | 1 | 1 | 1 | 0 | 0 |
| In-Formation-Space | 240 | 211 | 0 | 27 | 27 |
| Navigable-Compute | 8 | 7 | 6 | 0 | 1 |
| Virtual-Layer-Dynamics | 1 | 1 | 1 | 0 | 0 |
| P-NP | 30 | 8 | 1 | 1 | 22 |
| VL-Math | 2 | 2 | 2 | 0 | 0 |
| temp | 6 | 6 | 1 | 0 | 0 |
| Intelligent-Emulation | 4 | 4 | 0 | 0 | 0 |
| **Total** | **533** | **398** | **52** | **42** | **133** |

The table's failure column counts failed latest completed run records, including stale evidence and two current failures. Two IFS run records were not counted as completed-run receipts because they lacked valid job evidence. The totals therefore describe workflow definitions, receipt coverage and run outcomes separately.

## 3. Current failures requiring attention

Only two failed receipts are current against their repository's default-branch head.

### 3.1 E-CPU — `verify`

- Workflow run: [#51869841326](https://github.com/Kier73/E-CPU/actions/runs/51869841326)
- Commit: `cfe6e035`
- The focused VM-fleet verification step passed.
- The broad conformance checks failed with 1,859 findings: 1,251 docstring findings, 532 invariant-registry findings and 76 broken-link findings.
- The open E-CPU PRs #270 and #272 address narrower runtime/model dependency regressions; neither should be treated as a complete resolution of this broader conformance debt.
- PR #270's dedicated CPU model-orbit job passed, but the overall PR had other failing checks.

**Model-development implication:** keep the E-CPU execution and recovery interfaces in the integration architecture, but gate any claim of a fully green E-CPU substrate on the broader verification matrix. Do not let documentation/conformance findings obscure the fact that specific model-orbit and runtime paths have independent passing evidence.

### 3.2 VL-64 — generic byte-fabric live Internet step

- Workflow run: [#51669224238](https://github.com/Kier73/VL-64/actions/runs/51669224238)
- Commit: `0828895b`
- The general byte contracts, host capability discovery, local JSON, HTML and opaque-binary observations passed.
- The live pinned GitHub raw-file read returned HTTP 503. The receipt records `HTTP response not accepted: 503`; the failure is an upstream transient response, not a byte-contract mismatch.
- A separate rerun was canceled by the workflow's concurrency policy, so it did not establish whether the upstream 503 was transient.
- Follow-on PR [#48](https://github.com/Kier73/VL-64/pull/48) added three bounded attempts for idempotent HTTPS GETs, capped backoff, retry metadata and tests that permanent 404s are not retried. It preserved host allowlisting, public-address checks, no redirects, byte limits and content-range validation. All required VL-64 checks passed and the PR was merged.

**Model-development implication:** FileVisor/VL-64 remain valuable external information adapters. Transient acquisition failure must remain distinguishable from source refusal, malformed evidence and model failure.

## 4. Stale failures are not current failures

There are 40 additional failure receipts whose run commits are stale relative to current default-branch heads:
- E-CPU: 11
- VL-K: 1
- In-Formation-Space: 27
- P-NP: 1

Most of these failures date from November 2026. They should be triaged by dependency relevance and whether the affected capability is still active, not blindly rerun or treated as current regressions.

In-Formation-Space's 240 workflow definitions dominate the historical inventory. It has 186 successful and 27 failed completed-run records, 27 workflows with no completed run, plus one invalid-run and one zero-job anomaly. Its hourly repository-exchange workflow was independently observed succeeding, but the snapshot correctly marks its receipt stale when its tested commit differs from the latest default-branch head.

## 5. Current successful evidence relevant to model construction

The snapshot identifies current successful workflows for:
- VL-I: eight current model/interpreter/shape workflows, including the original pretrained execution and observed-only generative morphology experiments.
- VL-64: current model-ground, active-observation, goal-directed navigation, sparse multi-field and temporal/finite-state experiments; the byte-fabric live Internet failure is isolated to one job.
- E-CPU: current INTERNET-005/006/007 continuity and intention-ingress workflows, alongside the separate broad `verify` failure.
- Structural-Vision: current Python CI, Lean CI and VL-core native conformance.
- VLD-Genomic-Algebra, vDNA-Lang, I_Star, S.A.V.C.E, Algosolve, Navigable-Compute, Virtual-Layer-Dynamics and VL-Math: current successful CI or research workflows.
- FileVisor: current test workflow.
- R-CPU, VL-K, VGI and P-NP: current successful substrate/research evidence.

The detailed per-workflow run IDs and receipts are in the linked immutable artifact.

## 6. Consequences for the autonomous multimodal programme

1. The 23-repository focus set is now monitored by the existing TEMP coordinator; no second collector is needed.
2. There are 533 workflow definitions, but only 52 current receipts. The integration must prioritize fresh evidence and relevant capability paths, not workflow count.
3. The largest workflow clusters are In-Formation-Space (240), E-CPU (123), VL-I (63), VL-64 (35) and P-NP (30). These are likely to dominate cross-repository dependency and evidence maintenance.
4. Virtual-Layer-Observer and V.I.P have no Actions workflows; TEMP should temporarily provide central test coverage for their deterministic observer and morphogenesis modules.
5. E-CPU's model-orbit path has positive evidence, but its broader conformance gate remains red.
6. VL-64's live acquisition failure is a transient 503 and is being addressed with bounded retries.
7. The coordinator completed within its 10-minute timeout, but at approximately 6m22s. Keep the timeout margin under observation and consider bounded concurrency if workflow inventory grows substantially.
8. Next implementation should proceed with a source-bound training corpus manifest and a CPU model-training vertical slice, using the pretrained VL-I/VLD-GA paths and VLO/Structural-Vision observation adapters as distinct experts rather than forcing them into one monolithic model.

## 7. Change history

- TEMP PR #54 expanded the coordinator from 8 to 23 repositories, added this programme's initial capability census and a regression test asserting 23 unique targets. It was merged after the TEMP test workflow passed.
- VLD-Genomic-Algebra PR #1 added deterministic tests for its CPU integer Tier-2 trainer; it was merged after the full VLD CI passed.
- VL-64 PR #48 is merged with bounded retries for transient HTTP failures. FileVisor PR #5 is also merged with request-budgeted retries and retry counts in observation receipts; TEMP consumer workflows are being repinned to that FileVisor revision.


## 8. Candidate-evidence calibration from the repository exchange

The hourly exchange artifact proposed five `workflow_dependency_pin_observed` relations from FileVisor to E-CPU, In-Formation-Space, Structural-Vision, VL-64 and VL-I, all pointing to `.github/workflows/tests.yml`.

Direct inspection of each repository's current `.github/workflows` tree found that this path does not exist in those five repositories. These records therefore did not survive path-level verification and were not used for dependency updates. By contrast, TEMP's `tests.yml` and `active-acquisition-cycle.yml` were inspected directly and their FileVisor pins were updated to the merged retry-capable revision.

This is a concrete example of the distinction the model programme must preserve:

- lexical/static exchange candidates are hypotheses;
- repository-tree and source-revision checks establish whether a path or dependency actually exists;
- runtime tests establish whether the dependency works;
- only independently verified outcomes should become positive training labels.

The exchange network remains useful for discovering candidate relationships, but candidate counts must never be interpreted as verified integrations.


## 9. First CPU meta-policy training result

The BENCH-01F workflow was activated by In-Formation-Space PR #462. Its first post-activation run is [#51984672902](https://github.com/Kier73/In-Formation-Space/actions/runs/51984672902), with a preserved Linux/Python 3.11 result artifact [bench01f-Linux-py3.11](https://github.com/Kier73/In-Formation-Space/actions/runs/51984672902/artifacts/17926401021).

This is a real CPU-only policy-training and held-out-admission experiment over 12 source-pinned 3-SAT instances, split into four training, four validation and four untouched final instances. The run completed its source verification and evaluation, but **did not admit a learned policy**:

- Candidate rule set: empty.
- Admission: `REJECTED`.
- Validation direct baseline: 489.807 ms.
- Validation selected route: 490.719 ms.
- Training plus observation cost: 1,791.484 ms.
- Verified net gain after training cost: -1,792.396 ms.
- Untouched final direct baseline: 779.138 ms.
- Untouched final selected route: 780.031 ms.

The independent CDCL baseline solved the four final instances in approximately 222.1 ms total, materially faster than the direct route. That suggests the next compute-routing experiment should include CDCL as an explicit expert rather than restrict the candidate space to formed-versus-direct execution.

The negative result is useful: the verifier correctly refused to promote a policy that did not improve held-out performance, and the training overhead is not amortized by this small workload. The next experiment should expand workload diversity, compare more operation families, and separately measure one-time training cost versus amortized repeated-use cost. The policy must remain unpromoted until it beats the strongest relevant baseline on untouched cases.

The first matrix run also exposed a Windows-only reporting-shell issue: the policy training itself completed, but the JSON summary heredoc was interpreted by PowerShell. PR [#463](https://github.com/Kier73/In-Formation-Space/pull/463) sets that summary step to Bash and is undergoing a full four-platform rerun.


## 10. First successful per-epoch CPU language-model training

In-Formation-Space PRs [#464](https://github.com/Kier73/In-Formation-Space/pull/464) and [#465](https://github.com/Kier73/In-Formation-Space/pull/465) connected the hourly repository-exchange artifact to TEMP's pinned byte n-gram trainer. The first end-to-end run, [#51987118487](https://github.com/Kier73/In-Formation-Space/actions/runs/51987118487), completed all three jobs successfully: exchange tests, 23-repository acquisition/exchange, and CPU model training.

The model artifact is [exchange-byte-lm-51987118487-1](https://github.com/Kier73/In-Formation-Space/actions/runs/51987118487/artifacts/17927452614), 129,103 bytes compressed, with a 30-day retention window. It contains two candidate checkpoints, two promoted checkpoints, a corpus manifest and a training receipt.

### Dataset boundary

- 23 public repository observations and 506 directed exchange messages.
- README corpus: 15 training, 4 validation and 4 challenge repositories.
- Exchange corpus: 210 training, 12 validation and 12 challenge messages. Only edges whose source and recipient both belong to the same partition are included; cross-partition edges are excluded.
- External paper abstracts are not used.
- Lexical exchange relations remain explicitly candidate-only and are not treated as verified semantic labels.
- Challenge data is not used to select model order; it is used only as a promotion guard.

### Results

| Corpus | Selected order | Validation bits/token | Unigram validation | Validation gain | Challenge bits/token | Promotion |
|---|---:|---:|---:|---:|---:|---|
| README | 2 | 3.5081 | 5.0031 | 29.9% | 3.9201 | ACCEPTED |
| Exchange | 3 | 2.5859 | 5.3072 | 51.3% | 2.3239 | ACCEPTED |

Both selected models also improved on their untouched challenge partitions relative to their unigram baselines. Candidate and promoted fingerprints match because both candidates passed the declared promotion policy.

This establishes a real, reproducible CPU autoregressive language-model component trained from the connected repository network. It is a statistical byte sequence model, not a neural Transformer and not evidence of general language understanding. The two corpora also show different useful context orders: README text selected order 2, while generated repository communication selected order 3.

### Current limitation and next stage

Each hourly run retrains from the current exchange snapshot. It does not yet perform incremental optimizer-state continuation or replay across prior epochs. The model artifacts are retained as Actions artifacts, not yet a durable model registry. Next work should add explicit model lineage and replay/checkpoint continuity, then extend the typed corpus with Structural Vision observations and Virtual Layer Observer audio/video packets.
