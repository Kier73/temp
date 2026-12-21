# Model synthesis laboratory v0.1

## Purpose

TEMP now has a first deterministic orchestration layer for model construction proposals. It separates the roles that are often collapsed into one agent: architecture proposal, artifact building, adversarial challenge, independent verification, measurement, and promotion.

This is a bounded experiment runner, not an autonomous general-purpose AI scientist and not a training system.

## Roles and implementation

| Role | v0.1 responsibility | Authority |
|---|---|---|
| Architect | Supplies explicit CandidateProposal values containing a ModelGraph, output component, rationale and optional parent graph identity. | Proposes only. |
| Builder | Round-trips the graph through its strict canonical artifact loader and checks that identity is unchanged. | Rejects malformed or identity-changing artifacts. |
| Adversary | Supplies a fixed, declared suite of ordinary and critical challenge cases. | Does not alter the oracle or promote candidates. |
| Verifier | Compares each candidate output with a separately supplied reference function and records input, reference, output and execution-receipt digests. | Checks only the declared cases and oracle contract. |
| Evaluator | Computes exact weighted accuracy in integer parts per million, critical failures, component count and result-byte totals. | Reports measurements; no self-certification. |
| Curator | Applies policy thresholds and deterministic ranking. | Promotes only an accepted proposal. |

The SynthesisLab receives an explicit versioned oracle identity and callable. The callable is intentionally not serialized or imported from a candidate artifact. Its implementation and test data remain the experiment owner's responsibility. For high-assurance experiments, the oracle should be a separately maintained implementation, not a copy of the candidate evaluator.

## Experiment contract

An ExperimentCase binds a unique case ID, JSON external inputs, positive integer weight and critical flag. The expected output is computed by the reference oracle for each candidate run. Candidate inputs and oracle outputs are canonicalized before hashing.

Each case receipt records:
- input digest;
- reference output digest;
- observed output digest, when execution succeeds;
- exact-match result and criticality;
- weight and graph result-byte count;
- digest of the component execution receipts;
- explicit runtime error, if execution fails.

Candidate accuracy is floor(weighted_correct * 1,000,000 / weighted_total). Critical failures are counted independently of aggregate accuracy. A candidate is eligible only if it satisfies the minimum accuracy, critical-failure budget and graph-size policy. If a baseline is supplied, the candidate must also achieve the declared minimum improvement over that baseline.

Eligible candidates are ranked by higher accuracy, then fewer components, lower total result bytes, graph fingerprint and candidate ID. The tie-break sequence is deterministic.

The complete run has a content digest and a verify() method. This is an integrity check on the report bytes, not a cryptographic signature or proof that the oracle is correct.

## Bounded candidate enumeration

The companion tempsynth.search module adds a finite Cartesian search over researcher-declared component configuration keys and JSON values. It validates every target and key, rejects duplicate dimensions and values, computes total search cardinality before work, and refuses grids exceeding the explicit candidate budget. Each generated graph increments the affected component revisions, gets a deterministic candidate ID, and records the seed graph fingerprint as its parent. The resulting proposals flow through the same Builder, Adversary, Verifier, Evaluator and Curator pipeline; enumeration itself never promotes a model.

This is finite parameter/configuration search, not learned optimization. It provides an inspectable baseline for later topology and operator mutations.

## What v0.1 does not do

- It does not generate candidates automatically.
- It does not mutate weights, train parameters or perform gradient descent.
- It does not execute candidate-supplied Python, plugins or generated code.
- It does not establish generalization beyond the supplied cases.
- It does not make timing claims; runtime latency is deliberately omitted from deterministic receipts.
- It does not grant the Curator authority to change production models. Promotion is a report-level selection only.
- It does not yet persist runs to E-CPU's execution ledger or FileVisor.

## Cross-repository lineage

- Structural Vision and In-Formation-Space supply source-linked observations, adaptive tokens, active measurement and observer-relative distinctions. These can become candidate input adapters and challenge generators; they must not be converted into ungrounded labels.
- Intelligent Emulation and Virtual-Ground-Interpreter supply executable state models, invariants, bytecode semantics and independent reference execution. These are promising candidate/reference pairs.
- E-CPU supplies the correct recovery boundary: a committed operation is distinct from delivery, and replay must return the committed result without repeating effects. TEMP currently creates deterministic evaluation receipts; durable atomic ledger integration is a later adapter, not a competing ledger.
- R-CPU and VL-K supply exact transition and reversible-operator model families. Approximate numeric execution must remain labelled as such.
- VL-64 supplies compact Ground discovery and measured state-navigation operators.
- vDNA-Lang and VLD-Genomic-Algebra suggest a future declarative model genome; it must compile into ordinary inspectable ModelGraph artifacts.
- The formal-math repositories can contribute operators only after theorem assumptions and verification status are attached to their component contracts.

## Next stage

1. Add bounded architecture mutations over explicitly declared component/evaluator templates.
2. Add held-out and adversarial partitions with dataset/source digests and leakage checks.
3. Add Pareto evaluation over accuracy, complexity, memory and measured latency.
4. Add append-only experiment receipts and checkpoint/replay integration through E-CPU's existing authority.
5. Add reference-model adapters from Intelligent Emulation and finite Ground models.
6. Keep candidate generation, execution, verification and promotion separate, with every boundary represented in the report.
