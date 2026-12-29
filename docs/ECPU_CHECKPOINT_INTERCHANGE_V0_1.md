# TEMP execution checkpoint ↔ E-CPU DAG interchange v0.1

## Purpose

TEMP's ExecutionCheckpoint and E-CPU's NavigableComputationDAG both represent committed computation, but they own different contracts. This adapter maps TEMP's committed model-component outputs into E-CPU's content-addressed DAG commit format and reconstructs the TEMP checkpoint from a verified E-CPU snapshot.

It reuses E-CPU's existing CommittedComputationResult and dependency-closed commit semantics. It does not create a second persistent operation ledger.

## Projection

Each TEMP component becomes one E-CPU ComputationNode:
- node ID = component ID;
- revision = component revision;
- operation = evaluator ID;
- resource = tempsynth.model-component;
- dependencies = upstream component IDs;
- payload = graph/context identity, component fingerprint, evaluator version, revision, config digest and output-port contract.

The node context digest is a domain-separated projection digest over the TEMP graph fingerprint and original execution-context digest. It is not presented as a replacement for the original source/Ground/Intention identity, which is also retained in the node payload.

Each committed TEMP component becomes one E-CPU DAG result commit containing the exact component output and ComponentReceipt. Only dependency-closed outputs can be committed. E-CPU enforces readiness and result identity; its snapshot digest covers both graph and commit state.

## Restoration

Import requires the original ModelGraph and E-CPU's trusted from_snapshot implementation. It verifies:
1. projection envelope digest and schema;
2. exact graph fingerprint;
3. E-CPU DAG snapshot integrity and structural digest;
4. exact node set, revisions, evaluator IDs, dependencies, projection context and payloads;
5. committed result schema;
6. component receipt identity, evaluator/context identity and output digest;
7. dependency closure of the committed set;
8. reconstructed TEMP checkpoint fingerprint.

The restored checkpoint can then be passed to ModelGraph.execute. A complete checkpoint can replay without resolving any evaluator; a partial checkpoint resumes only uncommitted components.

## Authority boundary

This is computation-state interchange, not a full E-CPU navigable receiver checkpoint. It does not construct a Transit session, route catalogue, receiver capability set, requester channels or retry event. It does not authorize effects or claim that an operation has been durably committed in an external service.

E-CPU's NavigableComputationCheckpoint has additional coupled requirements: exact retry identity, non-authoritative saved route evidence, empty replacement transports, current receiver authorization and live route re-resolution. Those remain owned by E-CPU and must be satisfied by its native capture/restore path.

## Cross-repository test

CI uses E-CPU's actual ComputationNode and NavigableComputationDAG classes at pinned revision e9e8442fb83421fc0ee111825f3929b68865d868 (the exact revision in `.github/workflows/tests.yml`). The DAG implementation blob is unchanged at the historical documentation revision `f01dcd0f1969c51b86b7955f16d9e6778ee59fc0`, the CI-pinned revision `e9e8442fb83421fc0ee111825f3929b68865d868`, and E-CPU main observed on 2026-12-29. Tests cover full and partial checkpoint round trips, evaluator-free replay, unbound execution contexts, graph mismatch and tampered snapshot rejection.

## Next step

Bind a TEMP checkpoint to a real E-CPU retry event only when a concrete E-CPU computation operation is pending. That adapter must create the exact ready node expected by E-CPU's native checkpoint validator and must leave route qualification, receiver authority, transport rebinding and durable commit with E-CPU.
