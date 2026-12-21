# TEMP research and build plan

## Mission

Build a reproducible environment in which models can be designed from explicit mathematical, structural, and domain knowledge; evaluated against declared tasks; composed from specialized components; and progressively synthesized by agents under independent verification.

The strategic measure is not parameter count. It is useful, verified capability gained per unit of construction, inference, and maintenance cost.

## Operating rules

- Label each result as **proved**, **tested**, **measured**, **hypothesized**, or **unverified**.
- Separate architecture identity from runtime environment and evaluation results.
- Preserve exact inputs, task definitions, seeds, parameter manifests, and evaluator versions.
- Never let a model certify its own correctness. Construction and verification are separate roles.
- Prefer the smallest model that meets a task's declared acceptance criteria.
- Retain a conventional implementation as a comparison baseline when useful.
- Do not call a model trained unless an explicit training procedure actually changed parameters.

## Stages

### Stage 0 — Transparent construction substrate
- [x] Explicit dense and sparse layers and parameter manifests.
- [x] Deterministic forward execution and known-answer XOR circuit.
- [x] Canonical content fingerprints.
- [x] Strict artifact serialization, fingerprint-checked loading, and tamper tests.
- [x] Variable-order byte-context probabilities with uniform residual mass.
- [x] Sequential bits-per-byte evaluation and byte-predictor tests.
- [x] CI workflow for tests and executable demonstrations.

**Evidence:** CI passed 30 tests covering dense/sparse execution, artifact round trips and tamper rejection, byte prediction, relational inference, and all executable demonstrations.

### Stage 1 — Model families built without training
1. **Logic/circuit models:** manually wired Boolean functions, finite-state transitions, reversible transformations. (Dense and sparse XOR examples implemented.)
2. **Relational models:** typed entities, role bindings, compositional rules, graph traversal and constraint propagation. (Initial Horn-style forward-chaining model implemented and validated.)
3. **Predictive models:** explicit context tables, n-gram/variable-order predictors, hand-specified priors, residual/error models. (Initial byte-context model implemented.)
4. **Structural/visual models:** consume typed structural tokens and region relations rather than committing to grayscale-only representations. (Provenance-preserving Observation-to-facts adapter and relational composition implemented; active-attention adapter now added and awaiting CI.)
5. **Mathematical models:** compile exact identities, finite-state laws, recurrences, and verified operators into executable components.
6. **Byte/sequence models:** byte-level prediction and compression experiments with identical corpora and bit/byte accounting.
7. **Finite observer models:** exact finite transition congruence, intention-specific action alphabets, future-observation quotients and shortest distinguishing witnesses. (Initial exact model implemented; CI pending.)

Each family must ship with a minimal model, task fixtures, a reference implementation, metrics, and ablations.

### Stage 2 — Compositional model system
- [x] Give each component a typed input/output contract.
- [x] Compose components as a directed acyclic graph (DAG).
- [x] Track component fingerprints, evaluator versions, and per-component input/output digests.
- [x] Add bounded execution and traceable intermediate results.
- [x] Strictly serialize and fingerprint-check graph artifacts.
- [ ] Add lazy evaluation and memoization keyed by exact input and model identity.
- [x] Add content-addressed resumable execution checkpoints with dependency-closed validation and committed-operation replay.
- [ ] Add cancellation and parallel scheduling.
- [ ] Connect checkpoint snapshots to the E-CPU/FileVisor OperationLedger for durable atomic persistence and crash recovery.
- [x] Bind graph runs to explicit source, Ground, Intention and resource-budget context identities.
- [ ] Keep numerical execution distinct from symbolic proofs and structural evidence.

**Initial implementation:** see COMPOSITION_ENGINE_V0_1.md. It composes dense/sparse neural, relational, and byte-context model families through explicit adapters. The structural observation adapter extends this graph to source-linked visual evidence. Active attention and adaptive-token verification are implemented and validated. The finite-observer quotient is implemented and validated. Execution-context binding now attaches source/Ground/Intention identity to component receipts. Content-addressed checkpoints preserve committed component outputs and resume without re-executing them. The checkpoint callback commits after each component, and replay validates graph/context identity, dependency closure, input/output digests and evaluator versions.

### Stage 3 — Model synthesis agents
- **Architect:** proposes candidate structures and parameter assignments.
- **Domain analyst:** supplies constraints, invariants, and candidate operators.
- **Builder:** materializes a candidate from a declarative specification.
- **Adversary:** searches for counterexamples and distribution shifts.
- **Verifier:** independently checks contracts and known-answer cases.
- **Evaluator:** measures quality, latency, memory, and cost.
- **Curator:** promotes only candidates whose evidence meets the task gate.

Agents may propose; only deterministic validators and explicit promotion policy admit.

### Stage 4 — Prediction-driven refinement without assuming gradients
- Maintain a held-out stream and a rolling error ledger.
- Attribute errors to components and contexts.
- Generate bounded candidate edits: rule addition, weight change, topology change, expert routing, or memory update.
- Evaluate candidates on frozen validation data and fresh challenge data.
- Accept a change only when the declared objective improves without violating invariants.
- Preserve every accepted model revision and its parent identity.

This is search/engineering, not automatically gradient learning. Compare against trained baselines where meaningful.

### Stage 5 — Scaling and external comparisons
- Reproduce byte-level and small language-model tasks before scaling.
- Use exact train/validation/test splits and publish corpus hashes.
- Report bits per byte, perplexity only where mathematically appropriate, accuracy, calibration, throughput, memory, construction time, and inference cost.
- Compare against simple baselines (frequency, n-gram, PPM-style, gzip/zstd where relevant) and a conventional trained model.
- Never compare scores across different corpora, tokenization, leakage conditions, or evaluation protocols.

## Immediate next tasks

1. Add strict relational artifact serialization and typed input/output contracts.
2. Add a declarative model graph for composing neural, symbolic, and predictive components.
3. Add structural-token classifiers using provenance-aware feature sets from In-Formation-Space and Structural-Vision.
4. Add a common benchmark runner with deterministic fixtures and JSON reports.
5. Add content-addressed evaluation receipts and resumable experiment checkpoints aligned with E-CPU.
6. Add adversarial tests and independent reference implementations.

## Research questions

- Which useful capabilities can be encoded compactly as exact structure rather than fitted parameters?
- When does a manually authored prior plus a small adaptive residual outperform a larger generic model?
- Can role/relation composition produce novel but verifiable measurements?
- Can structural observations be compressed into tokens that preserve task-relevant information?
- How much of model design can be converted into a finite search over typed operators and constraints?
- What is the cost/quality frontier for explicit construction versus conventional training?

## Non-goals and guardrails

- No claim that a manually wired toy network scales directly to a 100M-parameter language model.
- No synthetic benchmark presented as real-world generalization.
- No hidden mutation of model weights.
- No model-generated proof accepted without independent checking.
- No unbounded agent loop or autonomous promotion without evaluation gates.
