# Typed model composition v0.1

## Purpose

The composition engine connects independently constructed model families without copying their implementations into one monolith. A graph describes components, typed ports, connections, evaluator identities and immutable configuration. Evaluators are explicitly registered by identifier and version; an artifact never names an import path or executable code.

## Contract

- Graphs are directed acyclic graphs with bounded component and edge counts.
- Each component declares named input ports, one output port, a versioned evaluator, a revision, and canonical JSON configuration.
- Every connection must reference existing components and ports, and source/output and target/input value types must match exactly.
- Each input port has at most one graph connection. Unconnected inputs must be supplied explicitly at execution.
- Connected inputs cannot be overridden by external values.
- Values are finite canonical JSON under a small explicit type algebra: json, number, number_vector, text, boolean, facts.
- Evaluators are allow-listed pure functions registered by exact identifier and version. No dynamic imports or arbitrary code execution occur.
- Execution is deterministic in stable topological order and emits per-component receipts binding component fingerprint, evaluator version, input digest, and output digest.
- Graph artifacts are strict-schema JSON with a recomputed SHA-256 identity. Unknown fields, schema changes, and tampering are rejected.
- Result byte budgets are enforced. This first version is synchronous and in-memory; it does not yet provide persistent caching, cancellation, parallel scheduling, or crash recovery.

## Existing model-family adapters

The reference adapter registry currently exposes:
- manual_network@1: explicitly parameterized dense or sparse feed-forward network.
- relational_model@1: deterministic Horn-style inference with derivation traces.
- context_byte_model@1: variable-order byte-context prediction evaluated in bits per byte.

The examples/composed_model_families.py fixture runs all three model families through one graph and produces component-level evidence receipts. The components currently run as independent branches; this is a composition-runtime conformance demonstration, not yet a multimodal learned fusion model.

## Ecosystem alignment

The design follows Structural Vision's accepted composition-by-contract decision and its separation of source, representation, Ground, intention, realization, outcome and receipt identities. It also adopts E-CPU's bounded content-addressed DAG discipline. The next bridge is a versioned adapter for Structural Vision's Observation / ObservationUnit / Relationship objects that preserves source identity and observation scope rather than flattening them into untraceable feature vectors.

Relevant source designs:
- Structural Vision: docs/ecosystem/architecture.md and docs/ecosystem/decisions/0001-compose-by-contract.md.
- E-CPU: mailcpu/computation_dag.py and docs/PARTITIONED_BINARY_FRONTIER_EXECUTION.md.
- In-Formation-Space: experiments/pixel_token_dynamics/README.md (PIX-002), which already composes chromatic, relational, temporal and intervention-aware operators across repositories.

## Evidence boundary

Unit tests establish the finite contracts and examples for this implementation. They do not establish scalability, concurrency safety, fault-tolerant execution, arbitrary Structural Vision interoperability, or general intelligence. Evaluator purity is a documented adapter requirement, not something this Python runtime can prove.

## Validation log

The first CI attempt exposed an overly restrictive evaluator-version identifier check: numeric version labels such as `1` were rejected. The validator now has a separate version-label grammar that admits numeric and semantic version strings. The corrected branch revision is awaiting a fresh CI run.
