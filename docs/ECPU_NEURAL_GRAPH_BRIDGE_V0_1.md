# TEMP to E-CPU Neural Graph bridge v0.1

## Purpose

TEMP's typed ModelGraph and E-CPU's Neural Graph DAG bridge describe compatible but distinct layers. This adapter exports a TEMP graph into the In-Formation-Space Neural Graph IR accepted by E-CPU's mailcpu.neural_graph_bridge.compile_neural_graph_dag.

The E-CPU bridge then projects operation dependencies into content-addressed ComputationNode values and a NavigableComputationDAG. It does not execute neural arithmetic or fetch tensor payloads. TEMP's export therefore preserves the graph as an inspectable computation plan, not as an executed model.

## Mapping

| TEMP | Neural Graph IR |
|---|---|
| ModelGraph fingerprint and name | source graph fingerprint and name |
| ComponentSpec | operation |
| evaluator_id | operator |
| evaluator_version and component revision | operation attributes |
| component config | operation attributes.config |
| component fingerprint | operation provenance |
| unconnected component input port | graph input plus graph_input edge |
| Connection | operation_output to operation_input edge |
| terminal component output | graph output plus operation_output edge |
| Port value type | dtype and shape descriptor |

Supported TEMP port types are mapped to simple dtype/shape descriptors. Variable-length values use the explicit dynamic shape marker. No tensors are emitted: current component configuration remains in operation attributes. A future tensor-reference adapter can separate large weights into external tensor artifacts without changing the operation graph.

## Provenance and verification boundary

The caller must provide the exact source repository and pinned 40-character Git commit SHA. The exporter refuses branch names or unpinned revisions.

The emitted verification status is passed only for the structural ModelGraph contract already checked by TEMP: known endpoints, acyclicity, unique input ports and compatible port types. Its scope is explicitly structural-only. It does not certify evaluator semantics, trained-model correctness, source authenticity or benchmark performance.

The completeness claim is limited to all declared component ports, connections and terminal outputs represented in the export. It does not claim that the model's domain knowledge or behavior is complete.

## Cross-repository integration test

CI checks out E-CPU at commit f01dcd0f1969c51b86b7955f16d9e6778ee59fc0 and passes the exported graph to its actual compile_neural_graph_dag implementation. The integration test verifies that E-CPU accepts the graph, reconstructs the two-operation dependency DAG, preserves typed input bindings and component provenance, and reports that no execution or tensor loading occurred.

This pins the tested contract revision rather than depending on a moving E-CPU main branch. When the E-CPU bridge contract changes, update the pinned revision and resolve any schema differences explicitly.

## Safety and non-goals

- The exporter emits data-only JSON. It does not serialize Python handlers or import evaluator code.
- E-CPU's DAG is a dependency scheduler, not an arithmetic engine.
- Projection does not imply route qualification, receiver authority, execution permission or durable commit.
- A digest establishes content identity, not authenticity.
- No remote tensor reads are initiated and no model weights are copied outside the component config.
- This adapter does not yet translate TEMP ExecutionCheckpoint values into E-CPU's navigable computation checkpoint. That is a separate recovery adapter with stronger route, receiver and transport requirements.

## Next step

A follow-on adapter can bind TEMP component commit receipts to E-CPU's existing computation-result and recovery machinery. It must preserve E-CPU's distinction between committed semantic results and transport delivery, and it must not create a competing operation ledger inside TEMP.
