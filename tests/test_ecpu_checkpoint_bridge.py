import copy
import unittest

from tempsynth import (
    ComponentSpec, Connection, ECPUCheckpointBridgeError,
    EvaluatorRegistry, ExecutionContext, ModelGraph, Port,
    export_execution_checkpoint, import_execution_checkpoint,
)

try:
    from mailcpu.computation_dag import ComputationNode, NavigableComputationDAG
except ImportError:
    ComputationNode = NavigableComputationDAG = None


def build_graph():
    a = ComponentSpec(
        "a", "double", "1", (Port("value", "number"),),
        Port("value", "number"), {},
    )
    b = ComponentSpec(
        "b", "double", "1", (Port("value", "number"),),
        Port("value", "number"), {},
    )
    join = ComponentSpec(
        "join", "sum", "1",
        (Port("left", "number"), Port("right", "number")),
        Port("result", "number"), {},
    )
    return ModelGraph(
        (a, b, join),
        (Connection("a", "join", "left"), Connection("b", "join", "right")),
        name="temp-ecpu-checkpoint-bridge",
    )


def build_registry():
    registry = EvaluatorRegistry()
    registry.register("double", "1", lambda config, inputs: inputs["value"] * 2)
    registry.register("sum", "1", lambda config, inputs: inputs["left"] + inputs["right"])
    return registry


def context():
    return ExecutionContext(
        source_refs=({
            "source_id": "fixture://ecpu-checkpoint", "revision": 1,
            "digest": "c" * 64, "scope": "synthetic",
            "provenance": "unit-test",
        },),
        ground={"ground_id": "numeric-ground", "revision": 1, "digest": "d" * 64},
        intention={
            "intention_id": "combine", "revision": 1,
            "task": "double and combine inputs",
            "actions": ["evaluate"], "required_predicates": ["result"],
        },
        resource_budget={"max_result_bytes": 10000},
    )


@unittest.skipIf(NavigableComputationDAG is None, "E-CPU checkout is not on PYTHONPATH")
class ECPUCheckpointBridgeTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()
        self.inputs = {"a": {"value": 2}, "b": {"value": 3}}
        self.context = context()
        self.snapshots = []
        self.execution = self.graph.execute(
            self.inputs, build_registry(), context=self.context,
            checkpoint_sink=self.snapshots.append,
        )

    def export(self, checkpoint):
        return export_execution_checkpoint(
            self.graph, checkpoint,
            computation_node_factory=ComputationNode,
            dag_factory=NavigableComputationDAG,
        )

    def restore(self, envelope):
        return import_execution_checkpoint(
            self.graph, envelope,
            dag_from_snapshot=NavigableComputationDAG.from_snapshot,
        )

    def test_full_checkpoint_round_trip_through_real_ecpu_dag(self):
        checkpoint = self.execution.checkpoint()
        envelope = self.export(checkpoint)
        restored = self.restore(envelope)
        self.assertEqual(restored.fingerprint, checkpoint.fingerprint)
        self.assertEqual(restored.outputs, checkpoint.outputs)
        dag = NavigableComputationDAG.from_snapshot(envelope["dag_snapshot"])
        self.assertTrue(dag.is_complete)
        self.assertEqual(set(dag.committed_nodes), {"a", "b", "join"})

    def test_partial_checkpoint_preserves_committed_frontier(self):
        checkpoint = self.snapshots[0]
        envelope = self.export(checkpoint)
        restored = self.restore(envelope)
        self.assertEqual(restored.fingerprint, checkpoint.fingerprint)
        self.assertEqual(restored.outputs, checkpoint.outputs)
        dag = NavigableComputationDAG.from_snapshot(envelope["dag_snapshot"])
        self.assertEqual(set(dag.committed_nodes), set(checkpoint.outputs))
        self.assertGreater(len(dag.ready_nodes()), 0)

    def test_full_restored_checkpoint_replays_without_evaluators(self):
        checkpoint = self.execution.checkpoint()
        restored = self.restore(self.export(checkpoint))
        replayed = self.graph.execute(
            self.inputs, EvaluatorRegistry(), context=self.context,
            checkpoint=restored,
        )
        self.assertEqual(replayed.outputs, self.execution.outputs)
        self.assertEqual(replayed.manifest(), self.execution.manifest())

    def test_rejects_projection_digest_tampering(self):
        envelope = self.export(self.execution.checkpoint())
        tampered = copy.deepcopy(envelope)
        tampered["execution_context_digest"] = "e" * 64
        with self.assertRaises(ECPUCheckpointBridgeError):
            self.restore(tampered)

    def test_rejects_other_graph(self):
        envelope = self.export(self.execution.checkpoint())
        changed = ModelGraph((
            ComponentSpec(
                "a", "double", "2", (Port("value", "number"),),
                Port("value", "number"), {},
            ),
        ), name="different-graph")
        with self.assertRaises(ECPUCheckpointBridgeError):
            import_execution_checkpoint(
                changed, envelope,
                dag_from_snapshot=NavigableComputationDAG.from_snapshot,
            )

    def test_rejects_tampered_ecpu_dag_snapshot(self):
        envelope = self.export(self.execution.checkpoint())
        tampered = copy.deepcopy(envelope)
        tampered["dag_snapshot"]["state"]["commits"][0]["result"]["output"] = 999
        body = {key: tampered[key] for key in tampered if key != "projection_digest"}
        from tempsynth.composition import digest
        tampered["projection_digest"] = digest(body)
        with self.assertRaises(ECPUCheckpointBridgeError):
            self.restore(tampered)

    def test_unbound_execution_context_round_trips_explicitly(self):
        unbound = self.graph.execute(self.inputs, build_registry()).checkpoint()
        restored = self.restore(self.export(unbound))
        self.assertIsNone(restored.context_digest)
        self.assertEqual(restored.fingerprint, unbound.fingerprint)


if __name__ == "__main__":
    unittest.main()
