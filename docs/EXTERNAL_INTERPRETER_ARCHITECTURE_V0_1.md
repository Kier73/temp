# External interpreter substrate v0.1

## Objective

Test an intelligence architecture whose persistent capability is primarily its
ability to address, observe, interpret, compose, verify, and act on information
held by external systems. TEMP should not require a fixed domain corpus or a
central registry of facts to begin operating.

This is not "no prior structure". A bootstrap grammar is necessary:
- address and read a source;
- bind observations to source revision and content digest;
- transform typed representations through explicit interpreters;
- compare, verify, and preserve derived invariants;
- write only through an explicit capability and expected-revision check.

## Separation of concerns

1. **External address spaces** own source data and its persistence.
2. **I/O adapters** navigate and acquire bounded observations. A source locator
   is supplied at the point of inquiry; the interpreter registry is not a
   catalogue of world contents.
3. **Interpreter registry** contains executable operations and typed contracts,
   not source documents. Runtime callbacks are injected; artifacts never load
   arbitrary code.
4. **Interpretation receipts** bind every operation to the exact source
   revision, source digest, input digest, output digest, and interpreter identity.
5. **Structural memory** may retain verified relations, invariants, interpreter
   definitions, and receipts. The final interpreted value remains transient
   unless a caller deliberately persists it.
6. **Write capabilities** are separate from read capabilities. A write requires
   an explicit writer and expected revision, making stale writes detectable.

## First implementation

`tempsynth.external` adds:
- `snapshot_from_range_observation`: adapts FileVisor's verified range observations
  into TEMP source snapshots without reimplementing network transport.
- `SourceRef` / `SourceSnapshot`: source identity is separate from transient
  bytes; payload digest and byte length are verified.
- `InterpreterRegistry`: injected operations with typed input/output kinds.
- strict UTF-8 and JSON interpreters as minimal bootstrap operations.
- `interpret`: deterministic, source-bound per-step receipts.
- `write_external`: explicit compare-and-swap write interface and receipt.

No learned model weights, safetensor registry, domain corpus, or automatic
knowledge base is required by this substrate. The first interpreters are
small deterministic transducers, not evidence of general intelligence.

Remote transport is deliberately delegated to FileVisor rather than duplicated
inside TEMP. The scheduled workflow pins FileVisor's `RemoteHTTPSource`,
which performs public-IP resolution and pinning, explicit host admission,
redirect rejection, byte-range validation, revision checks, and resource
budgeting. TEMP consumes the verified observation and focuses on interpretation.

## Iterative research protocol

Each scheduled Actions cycle should:
1. fetch bounded external observations through FileVisor's admitted range transport;
2. interpret them using the current typed operation graph;
3. emit source and per-step digests, coverage, uncertainty, and resource data;
4. compare candidate interpreter compositions against frozen independent
   challenge cases and a prior baseline;
5. retain only evidence and structural improvements, not the fetched corpus;
6. propose the next smallest interpreter extension from observed failures;
7. admit code changes only through tests, independent verification, and review.

An Actions cycle is an experiment, not a self-authorizing code mutation. It may
update a data-only evidence ledger, but it must not execute code discovered in
external sources or promote its own unverified interpreter.

## Research hypotheses

- A small, typed interpreter grammar can be reused across heterogeneous sources.
- Structural memory and source-addressable evidence may provide better
  persistence efficiency than copying all encountered content.
- Cross-source relations can be discovered by composing interpreters rather
  than by maintaining a global fact registry.

These remain hypotheses until evaluated on held-out, changing external sources.
