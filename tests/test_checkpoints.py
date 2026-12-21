import json
import unittest

from tempsynth.composition import (
    ComponentReceipt, ComponentSpec, CompositionError, Connection,
    EvaluatorRegistry, ExecutionCheckpoint, ExecutionContext, ModelGraph,
    Port, digest,
)


def make_context(task="recoverable model execution"):
    return ExecutionContext(
        source_refs=({
            "source_id": "source://fixture/1", "revision": 1,
            "digest": "0" * 64, "scope": "synthetic-fixture",
            "provenance": "deterministic-test",
        },),
        ground={"ground_id": "test-ground", "revision": 1, "digest": "1" * 64},
        intention={
            "intention_id": "test-intention", "revision": 1, "task": task,
            "actions": ["inspect"], "required_predicates": ["recovery"],
        },
        resource_budget={"max_result_bytes": 10000},
    )


def build_graph():
    a = ComponentSpec(
        "a", "double", "1", (Port("value", "number"),), Port("value", "number"), {},
    )
    b = ComponentSpec(
        "b", "double", "1", (Port("value", "number"),), Port("value", "number"), {},
    )
    join = ComponentSpec(
        "join", "sum", "1",
        (Port("left", "number"), Port("right", "number")),
        Port("result", "number"), {},
    )
    return ModelGraph(
        (a, b, join),
        (Connection("a", "join", "left"), Connection("b", "join", "right")),
        name="recoverable-two-branch-model",
    )


def registry_with_counts(counts):
    registry = EvaluatorRegistry()

    def double(config, inputs):
        counts["double"] = counts.get("double", 0) + 1
        return inputs["value"] * 2

    def add(config, inputs):
        counts["sum"] = counts.get("sum", 0) + 1
        return inputs["left"] + inputs["right"]

    registry.register("double", "1", double)
    registry.register("sum", "1", add)
    return registry


class ExecutionCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()
        self.inputs = {"a": {"value": 2}, "b": {"value": 3}}
        self.context = make_context()

    def test_checkpoint_sink_commits_after_each_component(self):
        snapshots = []
        counts = {}
        result = self.graph.execute(
            self.inputs, registry_with_counts(counts), context=self.context,
            checkpoint_sink=snapshots.append,
        )
        self.assertEqual(len(snapshots), 3)
        self.assertEqual([set(item.outputs) for item in snapshots], [
            {"a"}, {"a", "b"}, {"a", "b", "join"},
        ])
        self.assertEqual(result.outputs["join"], 10)
        self.assertEqual(counts, {"double": 2, "sum": 1})

    def test_resume_skips_already_committed_component(self):
        snapshots = []
        self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
            checkpoint_sink=snapshots.append,
        )
        resumed_counts = {}
        resumed = self.graph.execute(
            self.inputs, registry_with_counts(resumed_counts),
            context=self.context, checkpoint=snapshots[0],
        )
        self.assertEqual(resumed.outputs["join"], 10)
        self.assertEqual(resumed_counts, {"double": 1, "sum": 1})
        self.assertEqual([r.component_id for r in resumed.receipts], ["a", "b", "join"])

    def test_full_checkpoint_replays_without_any_evaluator(self):
        original = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        )
        checkpoint = ExecutionCheckpoint.deserialize(original.checkpoint().serialize())
        resumed = self.graph.execute(
            self.inputs, EvaluatorRegistry(), context=self.context,
            checkpoint=checkpoint,
        )
        self.assertEqual(resumed.outputs, original.outputs)
        self.assertEqual(resumed.manifest(), original.manifest())

    def test_checkpoint_round_trip_preserves_fingerprint(self):
        result = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        )
        checkpoint = result.checkpoint()
        restored = ExecutionCheckpoint.deserialize(checkpoint.serialize())
        self.assertEqual(checkpoint.fingerprint, restored.fingerprint)

    def test_rejects_tampered_checkpoint_output(self):
        result = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        )
        document = json.loads(result.checkpoint().serialize())
        document["checkpoint"]["outputs"]["a"] = 999
        with self.assertRaises(CompositionError):
            ExecutionCheckpoint.deserialize(json.dumps(document).encode())

    def test_rejects_checkpoint_from_another_graph(self):
        checkpoint = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        ).checkpoint()
        changed = ModelGraph((
            ComponentSpec(
                "a", "double", "2", (Port("value", "number"),),
                Port("value", "number"), {},
            ),
        ), name="different-graph")
        with self.assertRaises(CompositionError):
            changed.execute({"a": {"value": 2}}, EvaluatorRegistry(), context=self.context, checkpoint=checkpoint)

    def test_rejects_context_mismatch(self):
        checkpoint = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        ).checkpoint()
        with self.assertRaises(CompositionError):
            self.graph.execute(
                self.inputs, EvaluatorRegistry(), context=make_context("different task"),
                checkpoint=checkpoint,
            )

    def test_rejects_changed_external_input(self):
        checkpoint = self.graph.execute(
            self.inputs, registry_with_counts({}), context=self.context,
        ).checkpoint()
        changed = {"a": {"value": 99}, "b": {"value": 3}}
        with self.assertRaises(CompositionError):
            self.graph.execute(
                changed, EvaluatorRegistry(), context=self.context,
                checkpoint=checkpoint,
            )

    def test_rejects_non_dependency_closed_checkpoint(self):
        join = self.graph._by_id["join"]
        receipt = ComponentReceipt(
            component_id="join",
            component_fingerprint=join.fingerprint,
            evaluator_id="sum",
            evaluator_version="1",
            context_digest=self.context.fingerprint,
            input_digest=digest({"left": 4, "right": 6}),
            output_digest=digest(10),
            output=10,
        )
        checkpoint = ExecutionCheckpoint(
            graph_fingerprint=self.graph.fingerprint,
            context_digest=self.context.fingerprint,
            outputs={"join": 10},
            receipts=(receipt,),
        )
        with self.assertRaises(CompositionError):
            self.graph.execute(
                self.inputs, EvaluatorRegistry(), context=self.context,
                checkpoint=checkpoint,
            )

    def test_rejects_checkpoint_with_wrong_output_receipt(self):
        component = self.graph._by_id["a"]
        receipt = ComponentReceipt(
            component_id="a",
            component_fingerprint=component.fingerprint,
            evaluator_id="double",
            evaluator_version="1",
            context_digest=self.context.fingerprint,
            input_digest=digest({"value": 2}),
            output_digest=digest(999),
            output=999,
        )
        with self.assertRaises(CompositionError):
            ExecutionCheckpoint(
                graph_fingerprint=self.graph.fingerprint,
                context_digest=self.context.fingerprint,
                outputs={"a": 4},
                receipts=(receipt,),
            )

    def test_checkpoint_callback_must_be_callable(self):
        with self.assertRaises(CompositionError):
            self.graph.execute(self.inputs, registry_with_counts({}), checkpoint_sink=42)


if __name__ == "__main__":
    unittest.main()
