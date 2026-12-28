# TEMP — Transparent Engineered Model Prototypes

TEMP is the experimental workshop for **manually constructed, structurally specified models**.

The goal is not to claim that hand-authored weights replace gradient-based training. The goal is to make model construction inspectable, composable, testable, reproducible, and progressively automatable under independent verification.

## First milestone: deterministic manual models

The initial implementation provides:
- Explicit dense and sparse layer dimensions, weights, biases, and activation functions.
- Deterministic forward evaluation using only the Python standard library.
- Canonical model manifests and SHA-256 architecture/parameter fingerprints.
- Strict, deterministic JSON artifact serialization with fingerprint-checked loading.
- A manually wired dense and sparse XOR circuit as a known-answer demonstration.
- A relational taxonomy model that composes transitivity and property inheritance.
- A manually authored variable-order byte-context probability model.
- A compositional relational rule model with deterministic forward chaining and derivation traces.
- A typed, bounded model-composition DAG with strict artifacts, versioned evaluators, and per-component content-addressed receipts.
- A provenance-preserving Structural Vision observation tokenizer that composes directly with relational inference.
- An external-data-first interpreter substrate: source-addressed observations, typed interpreter composition, per-step source-bound receipts, and explicit compare-and-swap write capabilities.
- A FileVisor range-observation adapter that reuses FileVisor's bounded, revision-pinned transport rather than duplicating remote I/O policy.
- Source-linked epistemic claim records that distinguish observations, inferences, predictions, challenges, verification, refutation, and unknowns without allowing parser output to certify itself.
- Bounded typed interpreter composition search that discovers admissible operation paths from a declared input kind to a target kind, bound to an exact registry fingerprint.
- Separate source-revision confidence from stable content identity, including explicit handling for sources with no stable version validator.
- Budgeted active-observation selection using expected information gain per byte, with source-address-bound posterior update receipts and a live FileVisor-backed one-read experiment.
- A bridge from Structural Vision's replay-verified exact acquisition selections to FileVisor range plans, preserving algebraic optimality scope and revision-strength limits.
- A remote end-to-end polynomial acquisition experiment: fetch a revision-pinned range index and transition source through FileVisor, construct a unique finite-field model from selected ranges, predict a withheld transition, and verify it against a separately acquired observation.
- A verified model handoff to Intelligent Emulation, where the affine GF(2) model is compiled into trusted XOR genome primitives and checked over the complete finite state space.
- A bounded active Boolean interpreter synthesizer that searches a declarative NOT/AND/OR/XOR grammar and selects new observations by candidate disagreement rather than assuming a polynomial model family.
- Explicit source-revision-scoped write capabilities and a durable CAS write coordinator integrated with FileVisor's prepare/commit/publish operation ledger and local atomic writable address space.
- A remote revision-addressability probe for immutable GitHub raw URLs, recording validator strength and whether FileVisor can safely perform multiple bounded range reads.
- A bridge from Structural Vision's attention rankings and byte provenance to probabilistic acquisition queries, binding the exact source revision and keeping residual/uncertainty ranking separate from calibrated outcome likelihoods.
- A source-compatible active-attention selector for ranking follow-up observations from residual and uncertainty evidence.
- A strict PIX-009 AdaptiveToken verifier that preserves source-member witnesses and composes verified adaptive tokens with relational reasoning.
- An exact finite future-observation quotient model that computes intention-relative state classes and shortest distinguishing action words.
- Source/Ground/Intention-bound execution contexts whose fingerprints are included in every component receipt and whose budgets constrain graph execution.
- Content-addressed execution checkpoints that resume committed graph components without re-running their evaluators.
- A deterministic model-synthesis laboratory separating Architect, Builder, Adversary, Verifier, Evaluator and Curator roles, with independent-oracle case receipts and explicit promotion gates.
- An exact finite observer for partial action availability, with all-survivor action admission, shortest future-observation witnesses, source-bound challenge partition generation and explicit unresolved cases.
- Source/Ground/Intention-bound train, validation and challenge partitions with cross-split case/input leakage rejection; training is diagnostic while validation and challenge jointly gate promotion.
- Bounded Cartesian-grid search over explicitly declared component configuration values, with deterministic candidate identities, parent lineage and hard enumeration budgets.
- A provenance-pinned exporter from TEMP ModelGraph to the In-Formation-Space Neural Graph IR, tested against E-CPU's actual DAG projection at a pinned source revision.
- A safe data-only Intelligent Emulation Genome adapter, with trusted callbacks injected through the evaluator registry and receipt-chain verification.
- A TEMP-to-E-CPU checkpoint interchange adapter that maps committed component results into E-CPU's actual DAG commits and restores them with receipt and dependency validation.
- Sequential bits-per-byte evaluation with uniform residual probability mass.
- Tests for behavior, dimensions, activations, normalization, finite values, and identity stability.
- GitHub Actions CI for tests and executable demonstrations.

## Quick start

```bash
python -m unittest discover -s tests -v
python examples/manual_xor.py
python examples/manual_byte_predictor.py
python -m examples.external_interpreter_demo
```

Python 3.10+; no numerical framework or third-party runtime dependency required.

## Repository-exchange byte language model

The exchange trainer consumes the role-aware `kier73.repository-exchange/0.3` artifact. The current federation contains **28 peers and 756 directed messages**.

The deterministic split is deliberately asymmetric:

- **Train (15):** established Virtual Layer implementation repositories.
- **Validation (4):** Navigable-Compute, Virtual-Layer-Dynamics, P-NP and VL-MATH.
- **Challenge (9):** the six existing challenge peers plus OpenAI/math, formal-math and REA. Formal Papers was already challenge-only.

All four external research/capability repositories are challenge-only. Their repository role, upstream identity, fork status and declared SPDX license are preserved in README and directed-message prefixes. This lets the byte model encounter the new resource classes without training on them or using them for validation-based order selection.

The corpus includes repository README excerpts and explicitly lexical-candidate exchange messages only. It does **not** include full paper abstracts, formal proof source files, or REA analysis records. External material remains unverified; lexical overlap is never promoted to a verified label. The challenge partition is a guard, not a training set or a proof of semantic transfer.

## Design principles

1. **Structure before scale.** Start with small models whose mechanisms can be understood exactly.
2. **Manual means explicit.** Every initial parameter is authored or generated by a declared deterministic rule.
3. **Composition over monoliths.** Models should be reusable components with explicit interfaces.
4. **Evidence before claims.** A passing unit test proves only the tested behavior, not general intelligence or benchmark superiority.
5. **Prediction as a first-class operation.** Measure prediction quality, calibration where applicable, cost, and failure modes.
6. **Provenance and recovery.** Model identity, inputs, outputs, and later checkpoints must be reproducible and content-addressed.
7. **No hidden training.** The first milestone contains no optimizer, gradient descent, or learned parameter updates.

## Repository map

- `docs/RESEARCH_AND_BUILD_PLAN.md` — staged research and implementation roadmap.
- `docs/EXTERNAL_INTERPRETER_ARCHITECTURE_V0_1.md` — external-first interpreter architecture and experiment protocol.
- `tempsynth/epistemics.py` — source-grounded claim/evidence records and challenge-bound adjudication.
- `tempsynth/planning.py` — bounded interpreter composition search and registry-bound plan execution.
- `tempsynth/acquisition.py` — information-gain-driven next-observation planning, Structural Vision attention/provenance adaptation, and evidence-bound posterior updates.
- `tempsynth/structural_acquisition_bridge.py` — maps verified Structural Vision acquisition selections to bounded FileVisor range reads.
- `examples/polynomial_active_acquisition_cycle.py` — end-to-end model construction and held-out challenge through FileVisor.
- `examples/remote_revision_probe.py` and `.github/workflows/remote-revision-addressability-probe.yml` — probe remote ETag/revision semantics and bounded range support.
- `examples/intelligent_emulation_polynomial_interop.py` — import the verified model into Intelligent Emulation and exhaustively compare its genome execution with the declared polynomial.
- `fixtures/polynomial_transitions.jsonl` and `fixtures/polynomial_transition_index.json` — controlled range-addressable transition source and sidecar index.
- `examples/active_acquisition_cycle.py` and `.github/workflows/active-acquisition-cycle.yml` — live one-range selection and acquisition through pinned FileVisor transport.
- `examples/structural_attention_acquisition_demo.py` — Structural Vision byte-window attention and provenance feeding TEMP's information-gain selector.
- `docs/CROSS_REPO_SYNTHESIS.md` — transferable design insights and boundaries.
- `tempsynth/` — dependency-free model construction library.
- `examples/` — executable manually specified models.
- `tests/` — behavioral and invariant tests.

## Current status

**Current stage:** manual model families, typed composition, Structural Vision / adaptive-token adapters, intention-relative finite observation, source/Ground/Intention execution contexts, resumable graph checkpoints, and the first evidence-gated synthesis laboratory, and the external-first interpreter substrate. CI verifies the synthesis laboratory, the E-CPU Neural Graph IR projection, and the Intelligent Emulation Genome adapter against pinned upstream implementations. The latest combined run passed 146 distinct tests and all demonstrations, including full/partial checkpoint round trips through E-CPU's actual DAG implementation. 
