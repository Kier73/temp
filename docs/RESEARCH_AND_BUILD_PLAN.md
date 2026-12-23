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
- [x] Interchange TEMP execution checkpoints with E-CPU's content-addressed DAG snapshots, preserving committed results and dependency closure.
- [x] Interchange full and partial TEMP execution checkpoints with E-CPU's actual content-addressed DAG snapshot and restore API (PR #18 merged; 146 distinct tests passed).
- [ ] Connect a concrete pending TEMP computation to E-CPU's native retry event and durable receiver checkpoint; preserve E-CPU route/authority/transport checks.
- [x] Export TEMP graph structure to E-CPU's Neural Graph IR and verify actual DAG projection in cross-repository CI (PR #16 merged; 132 tests passed against pinned E-CPU revision).
- [ ] Bind TEMP component commit receipts to E-CPU's existing durable execution/recovery authority; do not introduce a competing ledger.
- [x] Bind graph runs to explicit source, Ground, Intention and resource-budget context identities.
- [x] Extend finite observer models to partial action availability, with enabled-action sets treated as observable evidence and action dispatch restricted to the intersection across all surviving hypotheses.
- [ ] Keep numerical execution distinct from symbolic proofs and structural evidence.

**Initial implementation:** see COMPOSITION_ENGINE_V0_1.md. It composes dense/sparse neural, relational, and byte-context model families through explicit adapters. The structural observation adapter extends this graph to source-linked visual evidence. Active attention and adaptive-token verification are implemented and validated. The finite-observer quotient is implemented and validated. Execution-context binding now attaches source/Ground/Intention identity to component receipts. Content-addressed checkpoints preserve committed component outputs and resume without re-executing them. The checkpoint callback commits after each component, and replay validates graph/context identity, dependency closure, input/output digests and evaluator versions.

### Stage 3 — Model synthesis agents
- [x] Architect: explicit candidate proposals bind graph, target output, rationale and parent identity.
- [x] Builder: strict graph artifact round-trip before execution.
- [x] Adversary: fixed, declared ordinary and critical challenge cases.
- [x] Verifier: compare graph outputs against a separately supplied, versioned reference oracle.
- [x] Evaluator: exact weighted accuracy in integer ppm, critical failures, component count, result bytes and per-case receipts.
- [x] Curator: deterministic policy gates and ranking; promotion is report-level only.
- [ ] Domain analyst: typed invariant/operator libraries and domain-specific candidate constraints.
- [x] Automatic bounded architecture mutation over explicit component add/remove/rewire operators, with parent fingerprints and graph validation.
- [x] Exact multi-objective Pareto frontier over accuracy, graph complexity, artifact size, measured latency, peak memory, information retention and recovery cost; missing measurements remain excluded.

Initial implementation: see MODEL_SYNTHESIS_LAB_V0_1.md. v0.1 evaluates explicit graph proposals and bounded, researcher-declared configuration grids; structural evolution v0.1 adds explicit component-add, terminal-component-remove and edge-rewire operators. Pareto analysis uses independent-oracle reports and separately supplied resource measurements. It does not train or generate candidate code. Candidate code is never imported or executed from artifacts.

#Structural evolution implementation: see STRUCTURAL_MODEL_EVOLUTION_V0_1.md. The first operator set is one-step and declarative; resource measurements are not inferred or fabricated. Missing measurement records exclude candidates from the frontier.

Observer challenge integration: the pair-witness adapter now converts finite observer distinctions into critical, source-bound ExperimentCases. A separately implemented pair-BFS reference is used in regression to verify the component; the external oracle remains independent and caller-supplied. See PARTIAL_ACTION_OBSERVER_V0_1.md.

### Stage 3.7 — Counterexample-guided structural evolution
- [x] Orchestrate bounded rounds of declarative candidate proposals.
- [x] Preserve failed cases as digest-bound counterexample records.
- [x] Require exact parent graph lineage for every evolved child.
- [x] Expand subsequent rounds with fresh adversarial challenge cases.
- [x] Verify every independent-oracle run and bind the complete multi-round trace.
- [ ] Persist in-flight round state through E-CPU's existing committed-operation authority.

Implementation: see COUNTEREXAMPLE_GUIDED_EVOLUTION_V0_1.md. PR #23 merged; latest CI passed 188 standard-suite tests (7 skipped), seven pinned Intelligent Emulation integration tests, and all demonstrations. Proposal and challenge generators remain externally supplied; model-generated code is never executed. This is bounded structural search, not a claim of general learning.

## Stage 4 — Prediction-driven refinement without assuming gradients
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

Partitioned experiment implementation: see PARTITIONED_EXPERIMENTS_V0_1.md. The train partition is diagnostic; both validation and challenge must pass the independent-oracle policy before a candidate is eligible. The current leakage guard catches exact input duplicates and reused case IDs, not semantic near-duplicates.

## Immediate next tasks

1. [x] Add bounded Cartesian-grid candidate mutations over explicitly declared component configuration values; reject over-budget spaces before enumeration.
2. Add separate train/validation/challenge partitions with dataset and source digests.
3. [x] Add exact benchmark receipts and a Pareto frontier over accuracy, graph complexity, artifact size, measured latency, peak memory, information retention and recovery cost. Resource measurements remain external and provenance-bound.
4. Integrate E-CPU's existing committed-operation ledger for durable, replay-safe experiment recovery rather than creating a competing authority ledger.
5. Build independent reference adapters from Intelligent Emulation and finite Ground models.
6. Compile verified mathematical operators and vDNA-style declarative genomes into inspectable graph artifacts.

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

### Stage 3.8 — Deterministic mutation recipes
- [x] Add typed failure signatures using only receipt-supported facts (criticality and missing versus mismatched output).
- [x] Bind explicit, caller-authored signatures to declarative structural mutation recipes.
- [x] Emit deterministic candidate IDs and exact parent lineage under recipe and mutation budgets.
- [x] Preserve the epistemic boundary: signatures are not causal component attribution; independent oracle evaluation remains mandatory.

Implementation: see DETERMINISTIC_MUTATION_RECIPES_V0_1.md. Recipe selection is deterministic and intentionally conservative; no matching recipe yields no proposal.


### Stage 3.9 — Observer/recipe CEGIS integration
- [x] Adapt deterministic mutation recipes to the CEGIS proposal callback.
- [x] Adapt exact partial-observer witness partitions to candidate-specific challenge generation.
- [x] Preserve source/Ground/Intention context and avoid challenge-ID collisions across candidates and rounds.
- [x] Enforce per-candidate adapter budgets alongside the controller's total-case budget.
- [ ] Add structural-vision-derived challenge evidence and typed localization only where independent provenance supports it.

Implementation: see OBSERVER_RECIPE_CEGIS_PIPELINE_V0_1.md. The adapter supplies explicit challenge obligations; it does not claim causal diagnosis or replace the independent SynthesisLab oracle.


### Stage 3.10 — Structural Vision finite-Ground interchange
- [x] Convert Structural Vision finite deterministic Grounds into TEMP observer-system envelopes without a runtime cross-repo import.
- [x] Preserve SourceRef, GroundRef, DataGround and LensView identities.
- [x] Encode exact rational observation values without float coercion.
- [x] Require exact source and Ground identity matches before producing challenge partitions.
- [ ] Extend interchange to intention-specific projections, partial-action Grounds and weighted-residual certificates with explicit epistemic status.

Implementation: see STRUCTURAL_VISION_GROUND_BRIDGE_V0_1.md. The bridge transfers declared state-pair obligations; it does not invent causal explanations or certify candidate correctness.


### Stage 3.11 — External-data-first interpreter substrate

- [x] Separate external source identity from transient observed bytes.
- [x] Bind observations to source revision, byte-range scope, content digest and length.
- [x] Compose typed interpreter operations with deterministic per-step receipts.
- [x] Reuse FileVisor's admitted, revision-pinned range transport instead of duplicating network security policy.
- [x] Separate read capability from explicit compare-and-swap write capability.
- [x] Add a bounded live external metadata observation workflow; retain receipts and measurements, not the acquired source body.
- [ ] Add source-neutral navigation/query adapters for FileVisor virtual handles and Structural Vision DataGrounds.
- [ ] Add interpreter composition search, coverage accounting and counterexample-driven operation refinement.
- [ ] Retain only validated structural abstractions and resumable inquiry state across runs; test recovery after the source changes.
- [ ] Add cross-source relation formation with independent challenge verification.

Implementation: `EXTERNAL_INTERPRETER_ARCHITECTURE_V0_1.md`. The initial live workflow is a bounded arXiv Atom metadata observation. It is an integration probe, not a general external-reality interpreter or a semantic discovery benchmark. It refuses partial feed observations and does not execute source content.
