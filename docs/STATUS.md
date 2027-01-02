# TEMP Milestone Inventory and Verification Status

This document preserves the detailed milestone inventory, repository map, and verification history migrated from the root README. See [Build Log](BUILD_LOG.md) and [Discovery Log: Silicon](../DISCOVERY_LOG_SILICON.md).

## First Milestone: Deterministic Manual Models and External-First Substrate

- Explicit dense and sparse layer dimensions, weights, biases, and activation functions.
- Deterministic forward evaluation using only the Python standard library.
- Canonical model manifests and SHA-256 architecture/parameter fingerprints.
- Strict deterministic JSON artifact serialization with fingerprint-checked loading.
- Manually wired dense and sparse XOR circuit (`examples/manual_xor.py`).
- Relational taxonomy model composing transitivity and property inheritance.
- Manually authored variable-order byte-context probability model (`examples/manual_byte_predictor.py`).
- Compositional relational rule model with deterministic forward chaining and derivation traces.
- Typed, bounded model-composition DAG with strict artifacts, versioned evaluators, and per-component content-addressed receipts.
- Provenance-preserving Structural Vision observation tokenizer composing with relational inference.
- External-data-first interpreter substrate: source-addressed observations, typed interpreter composition, per-step source-bound receipts, and explicit compare-and-swap write capabilities.
- FileVisor range-observation adapter reusing FileVisor's bounded, revision-pinned transport.
- Source-linked epistemic claim records separating observations, inferences, predictions, challenges, verification, refutation, and unknowns so parser output cannot certify itself.
- Bounded typed interpreter composition search discovering admissible operation paths from declared input kind to target kind, bound to an exact registry fingerprint.
- Separation of source-revision confidence from stable content identity, including explicit handling for sources without stable version validators.
- Budgeted active-observation selection via expected information gain per byte with source-address-bound posterior update receipts and a live FileVisor-backed one-read experiment.
- Bridge from Structural Vision replay-verified exact acquisition selections to FileVisor range plans preserving algebraic optimality scope and revision-strength limits.
- Remote end-to-end polynomial acquisition experiment: fetch revision-pinned range index and transition source through FileVisor, construct a unique finite-field model from selected ranges, predict a withheld transition, and verify against a separately acquired observation.
- Verified model handoff to Intelligent Emulation compiling affine $\mathrm{GF}(2)$ models into trusted XOR genome primitives checked over the full finite state space.
- Bounded active Boolean interpreter synthesizer searching a declarative NOT/AND/OR/XOR grammar and selecting observations by candidate disagreement.
- Explicit source-revision-scoped write capabilities and durable CAS write coordinator integrated with FileVisor's prepare/commit/publish ledger and `LocalFileCASAddressSpace`.
- Remote revision-addressability probe for immutable GitHub raw URLs recording validator strength and range-read safety.
- Bridge from Structural Vision attention rankings and byte provenance to probabilistic acquisition queries keeping residual ranking separate from calibrated outcome likelihoods.
- Source-compatible active-attention selector for follow-up observations from residual and uncertainty evidence.
- Strict PIX-009 AdaptiveToken verifier preserving source-member witnesses and composing verified tokens with relational reasoning.
- Exact finite future-observation quotient model computing intention-relative state classes and shortest distinguishing action words.
- Source/Ground/Intention-bound execution contexts included in every component receipt with budget enforcement.
- Content-addressed execution checkpoints resuming committed graph components without re-running evaluators.
- Deterministic model-synthesis laboratory separating Architect, Builder, Adversary, Verifier, Evaluator, and Curator roles with independent-oracle case receipts and explicit promotion gates.
- Exact finite observer for partial action availability with all-survivor action admission, shortest future-observation witnesses, challenge partition generation, and explicit unresolved cases.
- Source/Ground/Intention-bound train, validation, and challenge partitions with cross-split leakage rejection.
- Bounded Cartesian-grid search over declared component configuration values with deterministic candidate identities, parent lineage, and hard enumeration budgets.
- Provenance-pinned exporter from TEMP `ModelGraph` to In-Formation-Space Neural Graph IR tested against E-CPU's DAG projection.
- Safe data-only Intelligent Emulation Genome adapter with trusted evaluator callbacks and receipt-chain verification.
- TEMP-to-E-CPU checkpoint interchange adapter mapping committed component results into E-CPU DAG commits and restoring them with receipt and dependency validation.
- Sequential bits-per-byte evaluation with uniform residual probability mass.
- Observation-to-verified-silicon pipeline (`tempsynth/observation_to_silicon.py`, `tempsynth/rtl_lowering.py`, `capabilities/tempsynth.observation-to-verified-silicon.capability.json`) emitting Verilog-2001 RTL and zero-float receipts.

## Detailed File Map

- `docs/RESEARCH_AND_BUILD_PLAN.md`: staged research and implementation roadmap.
- `docs/EXTERNAL_INTERPRETER_ARCHITECTURE_V0_1.md`: external-first interpreter architecture and experiment protocol.
- `docs/CROSS_REPO_SYNTHESIS.md`: transferable design insights and boundaries.
- `tempsynth/epistemics.py`: source-grounded claim/evidence records and challenge-bound adjudication.
- `tempsynth/planning.py`: bounded interpreter composition search and registry-bound plan execution.
- `tempsynth/acquisition.py`: information-gain next-observation planning and posterior updates.
- `tempsynth/structural_acquisition_bridge.py`: verified Structural Vision acquisition selections to FileVisor range plans.
- `tempsynth/observation_to_silicon.py` & `tempsynth/rtl_lowering.py`: active Boolean synthesis, e-graph optimization handoff, Q16.16/Verilog-2001 lowering, and capability envelope exporter.
- `examples/polynomial_active_acquisition_cycle.py`, `examples/active_acquisition_cycle.py`, `examples/remote_revision_probe.py`, `examples/intelligent_emulation_polynomial_interop.py`, `examples/structural_attention_acquisition_demo.py`, `examples/manual_xor.py`, `examples/manual_byte_predictor.py`, `examples/external_interpreter_demo.py`.
- `fixtures/polynomial_transitions.jsonl` & `fixtures/polynomial_transition_index.json`: controlled range-addressable transition fixtures.

## Live Verification Record (2027-01-02)

- `python -m pytest --ignore=tests/test_observation_to_silicon.py -q`: `397 passed, 21 skipped, 10 subtests passed` (`EXIT 0`, zero manual `PYTHONPATH`, includes sibling FileVisor bridge tests).
- `python -m pytest tests/test_observation_to_silicon.py -q`: `7 passed` (`EXIT 0`, live observation-to-silicon end-to-end suite).
- `python -m examples.manual_xor`: `EXIT 0` (`model=manual-xor`, `parameters=9`, exact 4-case XOR output).
- `capabilities/tempsynth.observation-to-verified-silicon.capability.json`: dual-validated under `vl.capability_conformance audit` (`EXIT 0`, zero-float wire, LF).
