# TEMP build log

## 2026-12-21 — Initial construction substrate

- Initialized the previously empty repository.
- Added a manually parameterized feed-forward network with deterministic evaluation and canonical fingerprints.
- Added a hand-wired XOR model and known-answer truth-table tests.
- Added a variable-order byte-context predictor with explicit probabilities, uniform residual mass, longest-context backoff, and bits-per-byte evaluation.
- Added strict JSON model artifact serialization and fingerprint-checked loading.
- Added unit tests and a GitHub Actions workflow.
- Added the research roadmap and cross-repository synthesis notes.
- Added true sparse-layer execution, dense/sparse behavioral parity, and sparse artifact round-trip tests.
- Added a deterministic relational rule engine with variable unification, fixed-point inference, bounded rounds, and derivation traces.
- Validated all three model families in CI: 30 tests passed, including every example; validation PR #3 merged.

### Evidence status

- The first CI execution ran 14 tests successfully; its example-launch step exposed a Python module-path issue in the workflow.
- The workflow was corrected to invoke examples as modules.
- Artifact round-trip and tamper-detection tests were added after that first run.
- Full CI confirmation of the corrected workflow and artifact tests is pending this validation pull request.

### Boundaries

The byte predictor uses illustrative, manually specified probabilities. It is not trained, is not a benchmark result, and makes no claim about natural-language generalization.


## 2026-12-21 — Evidence-gated model synthesis laboratory

- Added tempsynth.synthesis: explicit candidate proposals, canonical graph rebuilding, fixed challenge cases, independent versioned reference oracle, per-case content-addressed receipts, exact weighted accuracy in ppm, critical-case gates, baseline improvement policy, deterministic curator ranking, and content-digested synthesis reports.
- Added 12 synthesis tests covering exact promotion, critical counterexamples, accuracy thresholds, baseline comparisons, graph round trips, provenance receipts, evaluator failures, duplicate identities and invalid policy.
- Added examples.synthesis_lab and included it in GitHub Actions.
- The first implementation does not train, mutate parameters, generate candidate code or make claims beyond its supplied finite cases. CI result is pending.


## 2026-12-21 — Bounded candidate search

- Added tempsynth.search with explicit ConfigMutation dimensions and deterministic Cartesian enumeration. Every candidate is a new canonical ModelGraph with incremented component revisions, a stable candidate ID, and parent graph fingerprint.
- Search cardinality is computed before generation; oversized grids are rejected rather than silently truncated or partially explored.
- Expanded the synthesis demonstration to generate affine candidates from a declared scale grid, then submit the complete candidate set to the independent-oracle Curator pipeline.
- Added 11 tests for complete enumeration, determinism, parent lineage, artifact round trips, invalid dimensions/values and budget rejection. CI passed 132 tests, including the actual E-CPU graph projection integration and all demonstrations; PR #16 merged.


## 2026-12-21 — E-CPU Neural Graph interoperability

- Added tempsynth.ecpu_bridge.export_neural_graph to map typed ModelGraph components, evaluator identities, configuration, component fingerprints, ports and edges into In-Formation-Space Neural Graph IR.
- Export requires a pinned source repository and exact Git commit SHA. The emitted verification claim is structural-only; no semantic correctness or execution authority is implied.
- Added integration tests against E-CPU mailcpu.neural_graph_bridge.compile_neural_graph_dag at pinned E-CPU revision f01dcd0f1969c51b86b7955f16d9e6778ee59fc0. CI passed 139 distinct tests across the standard suite and separately isolated Intelligent Emulation integration tests; all demonstrations passed; PR #17 merged.


## 2026-12-21 — Intelligent Emulation Genome adapter

- Added tempsynth.emulation_bridge: wraps an intelligent_emulation.genome.v1 data artifact as a typed ModelGraph component and registers a fixed evaluator ID through caller-injected trusted loader/compiler/runner callbacks.
- The adapter verifies canonical Genome identity, compiled implementation digest, final state digest, per-step receipt digests, receipt predecessor chain, contract identity, revision continuity and final-state agreement. It preserves invariant rejection as an uncommitted result.
- CI now checks out Intelligent Emulation at pinned revision 5ec16a05e0b0536609f05f8a75e0d945a72691b2 and tests against its actual Genome compiler and kernel. CI passed 146 distinct tests and all demonstrations, including full/partial E-CPU DAG checkpoint interchange, tamper rejection and evaluator-free replay; PR #18 merged.


## 2026-12-21 — TEMP / E-CPU checkpoint interchange

- Added tempsynth.ecpu_checkpoint_bridge to project TEMP component specs and committed outputs into E-CPU ComputationNode and NavigableComputationDAG snapshots, then restore TEMP ExecutionCheckpoint from a verified E-CPU snapshot.
- The projection binds graph/context identity, component/evaluator revisions, dependencies, config digests, output ports and original TEMP receipts. Full and partial dependency-closed commits are preserved.
- Added seven cross-repository tests against the actual pinned E-CPU DAG implementation, including full/partial round trips, evaluator-free replay, unbound contexts and tamper rejection. CI validation pending.
- This is DAG interchange only; E-CPU's receiver, route, retry, transport and durable checkpoint authority remain separate.


## 2026-12-21 — Structural evolution and measured Pareto frontier (PR #19)

- Added declarative component addition, safe terminal removal and typed edge rewiring. Every candidate is rebuilt through ModelGraph validation and records parent graph identity.
- Added exact eight-objective Pareto dominance: oracle accuracy, component/edge counts, graph artifact size, measured latency, Python-traced peak allocations, intention-relative information retention and checkpoint bytes.
- Added benchmark_candidate with warm-ups/repetitions, median suite latency, tracemalloc peak, serialized checkpoint size and environment fingerprint. Information retention is supplied by a task-specific oracle; the demo measures pairwise distinction preservation.
- CI passed 163 standard-suite tests (7 skipped in base discovery) plus 7 pinned IE integration tests; all demonstrations passed. PR #19 merged.

## 2026-12-21 — Source-bound partitioned evaluation (PR #20)

- Added immutable train/validation/challenge partitions bound to source references, Ground and Intention identity. Exact duplicate case IDs and input payloads across partitions are rejected.
- Added PartitionedSynthesisLab: training metrics are diagnostic only; validation and challenge independently gate admission. Combined run digest binds all three partition runs.
- An overfit demonstration succeeds on train and validation but fails the held-out challenge and is not promoted.
- CI passed 173 standard-suite tests (7 skipped in base discovery) plus 7 pinned IE integration tests; all demonstrations passed. PR #20 merged.


## 2026-12-21 — Partial-action future observer (PR #21)

- Added tempsynth.partial_observer.v1 with per-state enabled-action sets and transition rows only for enabled actions.
- Exact partition refinement preserves present observation, action availability and successor classes. Breadth-first witnesses distinguish either observations or enabledness; absent direction remains unresolved where no admitted action can expose it.
- Added common_enabled_actions, which restricts dispatch to the intersection across all surviving hypotheses, plus an allow-listed graph evaluator.
- CI passed 183 standard-suite tests (7 skipped in base discovery) plus 7 pinned Intelligent Emulation integration tests; all demonstrations passed. PR #21 merged.


## 2026-12-21 — Observer witness challenge generation (PR #22)

- Added a typed partial-observer pair-witness component and an adapter that turns declared state pairs into critical DatasetPartition cases bound to source/Ground/Intention context.
- Evaluated the component through SynthesisLab against a separately implemented pair-BFS oracle; all witness outputs, including unresolved pairs, matched.
- CI passed 184 standard-suite tests (7 skipped in base discovery) plus 7 pinned Intelligent Emulation integration tests; all demonstrations passed. PR #22 merged.


## 2026-12-21 — Bounded counterexample-guided evolution (PR #23)

- Added a finite CEGIS controller over declarative CandidateProposal graphs.
- Failed case receipts become digest-bound counterexamples; child proposals must bind the selected parent's graph fingerprint.
- External challenge generators may add fresh cases for subsequent rounds; all expected outputs remain with the independent SynthesisLab oracle.
- Every child SynthesisRun and the combined evolution trace are verified. Explicit round, candidate and case budgets prevent unbounded search.
- CI passed 188 standard-suite tests (7 skipped in base discovery) plus 7 pinned Intelligent Emulation integration tests; all demonstrations passed. PR #23 merged.


## 2026-12-21 — Deterministic failure-signature mutation recipes

- Added a typed FailureSignature over receipt-supported criticality and missing-versus-mismatched output evidence.
- Added caller-declared MutationRecipe values and a deterministic planner that emits bounded, declarative structural proposals with exact parent lineage.
- Added tests for classification, deterministic IDs, lineage, no-match behavior, duplicate IDs and budget checks.
- Explicitly documented that these coarse signatures are not causal attribution; all proposals still require independent-oracle evaluation.
- CI validation pending.


## 2026-12-21 — Observer/recipe CEGIS pipeline

- Added RecipeProposalSource to connect deterministic failure-signature mutation planning directly to bounded CEGIS.
- Added ObserverChallengeSource to turn declared partial-observer systems into candidate/round-namespaced critical challenge cases.
- Retained ExecutionContext source/Ground/Intention binding and delegated observer witness construction to the existing exact partial-observer challenge partition.
- Added tests for callback compatibility, deterministic IDs, source-bound evidence and candidate/report identity checks.
- CI validation pending.


## 2026-12-21 — Structural Vision finite-Ground bridge

- Added dependency-free conversion from Structural Vision FiniteGroundDocument-shaped objects to TEMP partial-observer systems.
- Preserved source, Ground, DataGround and LensView identities in a provenance envelope.
- Added exact rational serialization and refusal of unsupported values rather than lossy float conversion.
- Added context-gated challenge partition creation that rejects source or Ground revision mismatches.
- Added tests for conversion, exact provenance, challenge generation and invalid bindings.
- CI validation pending.

- Compatibility detail: TEMP ExecutionContext v1 uses integer revision fields. The bridge retains original Structural Vision textual revisions in the envelope and uses reversible revision-qualified projected IDs with the original content/specification digests in TEMP context.
- CI passed after correcting the source/Ground identity projection: 201 standard-library tests passed with 7 skipped; pinned Intelligent Emulation interoperability tests and demonstrations passed.


## 2026-12-24 — Counterexample-guided grammar expansion

Added `synthesize_boolean_source_adaptive`, a bounded grammar-ladder
synthesizer. It retains observations across model classes, records a grammar
stage as refuted when a real source observation leaves no consistent candidate,
and advances only to the next explicitly declared grammar budget. The accepted
stage must uniquely identify each output before the remaining finite-domain
states are challenged. The evidence envelope preserves grammar fingerprints,
budgets, observation counts, candidate counts and stage outcomes.

The nonlinear two-bit regression fixture demonstrates a three-node grammar
being refuted and a five-node budget identifying the target. A second
interoperability test exercises FileVisor's actual `RemoteHTTPSource` parser
with deterministic HTTP responses, including strong ETag `If-Match` range
reads, then performs TEMP adaptive synthesis. The Intelligent Emulation bridge
continues to independently validate the resulting envelope and compile it into
invariant-gated Genome execution.

This is a bounded counterexample-guided model-class expansion experiment, not
an unrestricted self-modifying learner. The source remains revision-pinned;
the grammar ladder and observation budgets are explicit; finite-domain
coverage is not generalized beyond its declared domain.


## 2026-12-24 — Live FileVisor source grounding and held-out model-class refutation

A separate `workflow_dispatch` / commit-triggered probe now exercises the
actual FileVisor `RemoteHTTPSource` against an immutable public GitHub raw
object. The successful hosted run
[51674564962](https://github.com/Kier73/temp/actions/runs/51674564962)
used real DNS/TLS, HEAD discovery, nine bounded byte-range reads, and a strong
ETag revision pin. It transferred 12 source bytes over 10 HTTP requests
(one HEAD plus nine ranges).

The three-bit nonlinear target first produced a unique but incorrect
three-node model. The next held-out observation refuted it; TEMP retained that
counterexample, expanded to the five-node grammar, and then passed the
remaining held-out challenge. Final evidence recorded seven fitting
observations and one held-out observation, with all eight finite-domain states
covered. The grammar history distinguishes the rejected stage from the
accepted stage.

This is a real hosted FileVisor-to-TEMP read path, not a mocked transport.
It establishes a revision-pinned finite transition observation from a public
Internet source. It does not establish generalization outside the declared
three-bit domain or arbitrary remote-system emulation.
