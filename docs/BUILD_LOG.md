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
