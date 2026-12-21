# Structural model evolution and measured Pareto selection v0.1

## Purpose

TEMP can now generate bounded structural variants of manually authored ModelGraphs and compare accepted candidates across multiple objectives. The initial operator set is deliberately conservative: add an explicitly specified component, remove a disconnected terminal component, or rewire an existing edge while preserving its destination port.

No candidate-supplied code is executed. Every mutation rebuilds a fresh ModelGraph, so the existing DAG, type, uniqueness, cycle and component-budget validators remain the admission boundary.

## Structural operators

- AddComponent: adds one explicit ComponentSpec and a declared set of edges. The component's evaluator must already be present in the trusted EvaluatorRegistry when the candidate is evaluated.
- RemoveComponent: removes only a terminal component with no downstream dependents; it cannot remove the candidate's declared output.
- RewireConnection: replaces an existing edge while retaining the same target component and target port. ModelGraph then checks that the new source exists, output/input types match, and the resulting graph remains acyclic.

Each result is a CandidateProposal with a deterministic ID, explicit rationale, and parent graph fingerprint. The first implementation emits one-step variants from a common parent. A later stage can compose operators by using an accepted intermediate proposal as the next parent, making every step visible in the lineage.

## Pareto objectives

The frontier uses eight exact objectives:
1. higher independent-oracle accuracy (maximize);
2. fewer components (minimize);
3. fewer connections (minimize);
4. smaller serialized graph artifact (minimize; a deterministic artifact-size proxy, not resident memory);
5. lower measured inference latency in nanoseconds (minimize);
6. lower measured peak memory in bytes (minimize);
7. higher measured task-relevant information retention in parts per million (maximize);
8. lower measured recovery cost in bytes (minimize).

Dominance is exact integer comparison: candidate A dominates B only when A is no worse in every objective and strictly better in at least one. Incomparable trade-offs remain on the frontier. There is no hidden weighted sum and no arbitrary exchange rate between milliseconds, bytes and accuracy.

## Measurement contract

ResourceMeasurement values are supplied by an external benchmark harness and include:
- unique candidate and measurement IDs;
- environment SHA-256 digest;
- measurement method/version label;
- latency_ns;
- peak_memory_bytes;
- information_retained_ppm;
- recovery_cost_bytes.

TEMP does not fabricate missing measurements. Candidates without a measurement are explicitly listed as excluded from the frontier. The environment digest and method must be retained when comparing runs. For latency and peak memory, a later harness should specify warm-up, repetition count, aggregation statistic, process isolation, hardware/runtime identity and input batch. For recovery cost, it should include checkpoint serialization, durable commit and restore/replay work under a fixed fault scenario. Information retention must be computed against a declared task-relevant source/observation reference, not a subjective score.

## Executable benchmark harness

`tempsynth.benchmark_candidate` runs a fixed suite with declared warm-ups and repetitions. It records median end-to-end suite latency using `perf_counter_ns`, maximum Python-traced allocation peak using `tracemalloc`, and the serialized byte length of the final execution checkpoint. It fingerprints the Python implementation/version, platform, machine, method, case IDs and graph identity into the environment record.

The harness requires a task-specific information-retention callback. The demo computes pairwise distinction retention over an explicitly declared finite input set: among pairs that the independent task reference distinguishes, it measures the fraction the candidate output also distinguishes. This is not a universal information-theoretic measure; it is a concrete intention-relative metric for that fixture. Other tasks should supply a more appropriate source-grounded retention measure.

Latency is host- and interpreter-dependent. Tracemalloc measures Python-traced allocations, not total process RSS or accelerator memory. Checkpoint byte length is a serialization-size measure, not recovery time or storage-device latency. The current harness therefore records these narrow operational measures and does not overstate them.

## Evidence and authority

Only accepted CandidateReports enter the frontier by default. Reports must match the exact proposal fingerprint and graph fingerprint. Accuracy is still limited to the declared cases and independent oracle. The Pareto frontier is a decision aid, not automatic production promotion.

The resource measurements are separate records and their provenance is fingerprinted into each Pareto point. This prevents deterministic graph structure from being confused with measured runtime behavior.

## Current limitations

- No automatic component-template invention or arbitrary topology search.
- No mutation of executable source, Python functions or hidden weights.
- No removal of connected components in one operation; rewire dependent components first.
- No parallel or multi-step mutation planner yet.
- No train/validation/challenge partition enforcement yet.
- No native hardware benchmark harness yet.
- No claim of generalization beyond the tested oracle cases.
- No claim that serialized artifact bytes equal runtime memory consumption.

## Next steps

1. Add intention-bound train/validation/challenge partitions with source and dataset digests.
2. Add multi-step mutation plans with explicit intermediate lineage and counterexample-guided pruning.
3. Build a benchmark harness that measures latency, peak memory and checkpoint/recovery cost under a declared environment.
4. Derive Structural Vision challenge cases from intention-relative distinguishing witnesses and action availability, retaining source provenance.
5. Add a V.I.P genome adapter only after the exact five-gate contract and proof/provenance semantics are inspected and mapped without weakening its certification boundary.
6. Connect long-running experiments to E-CPU's existing operation ledger and native recovery checkpoint rather than introducing a competing authority.
