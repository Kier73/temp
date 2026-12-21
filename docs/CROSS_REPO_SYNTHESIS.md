# Cross-repository synthesis for TEMP

This document records design transfers, not claims that TEMP already integrates the source repositories.

## In-Formation-Space and Structural-Vision
**Transfer:** treat observations as structured, typed tokens and preserve the distinction between source information and derived features. Use multi-field and relational representations, not only raw grayscale values. Predictive observation should be action/task-conditioned: retain information that changes a decision, and measure what is discarded.

**TEMP consequence:** future visual models should accept token/region graphs with source identity, feature provenance, and explicit uncertainty. A derived token must not be described as newly observed source information.

## Intelligent-Emulation and Virtual-Ground-Interpreter
**Transfer:** models should be executable constructions with explicit semantics, typed operators, and inspectable state transitions. A candidate architecture can be represented as a finite graph and evaluated under declared constraints.

**TEMP consequence:** the synthesis engine should search over bounded architecture spaces, produce a deterministic candidate manifest, and compare its execution against an independent reference.

## E-CPU
**Transfer:** distinguish committed computation from delivery/replay; use append-only evidence and checkpoints; retain dependency identities; resume from verified results rather than blindly repeating expensive work.

**TEMP consequence:** model evaluation runs should eventually use content-addressed task IDs, immutable result receipts, and resumable experiment checkpoints. TEMP must not create a competing authority ledger if later integrated into E-CPU; it should adapt to the existing execution/recovery authorities.

## R-CPU
**Transfer:** explore state-transition models and reversible instruction-like transformations as a model family. Preserve exactness where possible; floating-point approximations must be identified as such.

**TEMP consequence:** reversible circuits and finite-state transition systems become explicit model families, not cryptographic claims.

## VL-I, VL-K, VL-64 and The Virtual Layer
**Transfer:** model capabilities as composable roles, typed operators, and invariant-preserving transitions. Separate the abstract contract from a particular execution host.

**TEMP consequence:** define stable component contracts and allow different execution backends only when parity is independently tested.

## vDNA-Lang and VLD-Genomic-Algebra
**Transfer:** investigate compact generative descriptions and reusable structural programs. The key opportunity is a program-like model genome whose operators have typed semantics and can be recombined.

**TEMP consequence:** later candidate genomes should compile into ordinary inspectable model artifacts; compilation and evaluation must be deterministic.

## Virtual-Layer-Observer
**Transfer:** distinguish what a system observes from what it infers, and make measurements first-class evidence.

**TEMP consequence:** every model report should separate raw observations, derived features, predictions, and evaluator judgments.

## Algosolve and formal-math
**Transfer:** exact mathematical structure can become executable utility when the preconditions and proof boundary are preserved.

**TEMP consequence:** verified identities and recurrence operators may be compiled into model components, but only within the exact supported domain and assumptions.

## TEMP synthesis implementation

The first tempsynth.synthesis implementation now makes the proposal/admission boundary executable: Architect proposals are explicit graph artifacts; Builder round-trips canonical artifacts; Adversary cases include critical challenges; Verifier compares against a separately supplied reference; Evaluator emits exact weighted metrics and per-case receipts; Curator applies deterministic gates. This is still a finite-case experiment runner, not an autonomous model-building agent. See MODEL_SYNTHESIS_LAB_V0_1.md.

## Bounded model search and source-system boundaries

The new tempsynth.search module enumerates finite Cartesian grids of explicitly declared component configuration values. This is intentionally narrower than the inverse architecture search in E-CPU IPS-002, which searches a finite relation palette and keeps hypothetical construction separate from native route qualification. TEMP likewise treats generated candidates as proposals only; execution and promotion remain separate gates. Intelligent Emulation's EmulationGenome offers a complementary data-only, allow-listed primitive language with declarative invariants; a future adapter should preserve its schema and use the IE interpreter as an independent reference rather than copy semantics casually. V.I.P's fixed-point certification and Merkle provenance provide a future model-genome verification target, not a reason to pretend TEMP's current float-capable graph format is zero-float certified.

## TEMP to E-CPU graph interoperability

TEMP now exports ModelGraph artifacts into the IFS Neural Graph IR consumed by E-CPU's neural_graph_bridge. This reuses E-CPU's content-addressed ComputationNode and NavigableComputationDAG for dependency scheduling while preserving the distinction that DAG projection does not perform model arithmetic. The exporter pins source provenance and labels its verification as structural-only. CI checks the actual E-CPU bridge at a fixed commit. See TEMP's ECpu Neural Graph bridge document.

## TEMP and Intelligent Emulation Genome interoperability

TEMP now wraps Intelligent Emulation's data-only EmulationGenome schema as a ModelGraph component. Intelligent Emulation retains ownership of its primitive language, invariant semantics and trusted interpreter; TEMP injects those trusted callbacks through its evaluator registry and verifies the Genome identity and receipt chain. CI exercises the actual pinned IE interpreter, including committed and invariant-rejected transitions. This avoids copying or silently forking Genome semantics. See INTELLIGENT_EMULATION_GENOME_BRIDGE_V0_1.md.

## TEMP / E-CPU committed checkpoint interchange

TEMP ExecutionCheckpoint values can now be projected into E-CPU's content-addressed ComputationNode / NavigableComputationDAG format. E-CPU commits each result only when dependencies are committed; TEMP restoration verifies the original graph, evaluator and component receipts. This is deliberately not a full navigable Transit checkpoint: E-CPU still owns retry identity, receiver authorization, live route resolution, transport rebinding and durable effect/commit semantics. See ECPU_CHECKPOINT_INTERCHANGE_V0_1.md.

## Shared architectural invariant

**Proposal is not admission.** A generator or agent proposes a model; a deterministic builder validates the schema; an independent verifier checks semantics and invariants; an evaluator measures task performance; a curator applies promotion policy. Each stage emits a distinct record.

## Source pointers

- [In-Formation-Space](https://github.com/Kier73/In-Formation-Space)
- [Structural-Vision](https://github.com/Kier73/Structural-Vision)
- [Intelligent-Emulation](https://github.com/Kier73/Intelligent-Emulation)
- [E-CPU](https://github.com/Kier73/E-CPU)
- [R-CPU](https://github.com/Kier73/R-CPU)
- [VL-I](https://github.com/Kier73/VL-I)
- [VL-K](https://github.com/Kier73/VL-K)
- [VL-64](https://github.com/Kier73/VL-64)
- [The-Virtual-Layer](https://github.com/Kier73/The-Virtual-Layer)
- [Virtual-Ground-Interpreter](https://github.com/Kier73/Virtual-Ground-Interpreter)
- [vDNA-Lang](https://github.com/Kier73/vDNA-Lang)
- [VLD-Genomic-Algebra](https://github.com/Kier73/VLD-Genomic-Algebra)
- [Virtual-Layer-Observer](https://github.com/Kier73/Virtual-Layer-Observer)
- [Algosolve](https://github.com/Kier73/Algosolve)
- [formal-math](https://github.com/Kier73/math)


## Structural evolution and held-out evaluation

TEMP now has bounded declarative add/remove/rewire architecture operators with parent lineage and a measured eight-objective Pareto frontier. Runtime measurements carry environment/method identity; missing measurements are excluded. A separate partitioned evaluator binds train, validation and challenge sets to source/Ground/Intention identities, rejects exact cross-split duplicates, and allows only validation + challenge to gate admission. See STRUCTURAL_MODEL_EVOLUTION_V0_1.md and PARTITIONED_EXPERIMENTS_V0_1.md.


## Partial-action observer transfer from In-Formation-Space PIX-013

TEMP now represents state-dependent action availability explicitly. The exact quotient includes enabled-action sets, and candidate actions are restricted to the intersection of actions admitted by all surviving hypotheses. Shortest witnesses can identify either a changed observation or an enabledness difference. The PIX-013-inspired finite fixture requires reveal then step to distinguish present-target direction, while absent-target direction remains unresolved. See PARTIAL_ACTION_OBSERVER_V0_1.md. This is a model of admitted actions, not an action executor or authority system.


## Witness-driven challenge evaluation

Partial-action observer state pairs can now become source/Ground/Intention-bound critical cases in TEMP's challenge partition. A typed graph component emits the shortest observation/availability witness; regression compares it against a separately implemented pair-BFS oracle. This connects Structural Vision / In-Formation-Space's intention-relative distinctions to TEMP's held-out candidate admission without turning model predictions into source evidence. See PARTIAL_ACTION_OBSERVER_V0_1.md.


## Counterexample-guided structural evolution

TEMP now has a bounded multi-round controller that turns failed case receipts into counterexample evidence, asks an external declarative proposal generator for lineaged child graphs, and allows an external challenge generator to expand future rounds. Synthesis reports and the aggregate trace are digest-verified; all candidate outputs are checked against the independent oracle. This connects observer-generated distinctions to iterative architecture search while preserving explicit budgets and the no-self-certification boundary. See COUNTEREXAMPLE_GUIDED_EVOLUTION_V0_1.md.
