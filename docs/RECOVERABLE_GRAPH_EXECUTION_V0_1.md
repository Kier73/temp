# Recoverable graph execution v0.1

## Purpose

Model composition is useful only if an interrupted run can resume without silently repeating committed work or accepting stale outputs under changed dependencies. This stage borrows E-CPU's separation between operation commitment and result delivery.

## Checkpoint artifact

ExecutionCheckpoint v1 binds:
- graph fingerprint;
- execution-context digest (or explicit null for unbound runs);
- completed component outputs;
- each component receipt: component fingerprint, evaluator ID/version, context digest, input digest, output digest and output.

The checkpoint itself has a canonical SHA-256 fingerprint and a strict serialized artifact schema. Loading rejects unknown fields, unsupported schema, tampering, duplicate receipts, mismatched output/receipt sets, malformed digests and output digest disagreement.

## Resume rules

Before reusing a committed component, the graph runtime verifies:
1. the checkpoint belongs to the exact graph and execution context;
2. every committed component still has the same component and evaluator identity;
3. the checkpoint is dependency-closed: all graph predecessors of a committed node are also committed;
4. caller-supplied external inputs reproduce the exact committed input digest;
5. the committed output satisfies the component output type and matches its output digest.

Only then is the old result delivered without resolving or invoking that evaluator. Uncommitted components execute normally. A full checkpoint can therefore be replayed with an empty evaluator registry; a partial checkpoint can resume after its committed prefix/branch.

## Commit callback

ModelGraph.execute accepts a checkpoint_sink callback. After each newly completed component, it constructs a dependency-closed checkpoint snapshot and passes it to the callback. A caller can atomically persist the serialized checkpoint to a durable store or E-CPU OperationLedger. If the callback fails, the graph run fails visibly; the evaluator may already have run, so evaluators must be pure or idempotent under their declared component/input identity.

This reference implementation does not itself connect to FileVisor or E-CPU storage, provide cross-process locks, or claim exactly-once execution for arbitrary side effects. It provides the content-addressed checkpoint contract and replay semantics that a durable ledger adapter can own.

## Tests

The suite simulates interruption after the first component commit, resumes from that checkpoint, verifies the first evaluator is not called again, and checks that remaining nodes execute normally. It also covers full replay with no evaluators, checkpoint round trips, graph/context/input mismatches, non-dependency-closed checkpoints and output tampering.