import unittest

from tempsynth.composition import (
    ComponentSpec, CompositionError, EvaluatorRegistry, ExecutionContext,
    ModelGraph, Port,
)


def make_context(**changes):
    source = {
        "source_id": "https://example.test/object",
        "revision": 4,
        "digest": "0" * 64,
        "scope": "complete remote range",
        "provenance": "FileVisorRangeStream/PIX-008",
    }
    ground = {"ground_id": "visual-ground-v1", "revision": 2, "digest": "1" * 64}
    intention = {
        "intention_id": "inspect-scene",
        "revision": 3,
        "task": "derive reachability and select uncertain units",
        "actions": ["reveal", "tick"],
        "required_predicates": ["attention", "reachability"],
    }
    budget = {"max_result_bytes": 1000}
    return ExecutionContext(
        source_refs=tuple(changes.get("source_refs", [source])),
        ground=changes.get("ground", ground),
        intention=changes.get("intention", intention),
        resource_budget=changes.get("resource_budget", budget),
    )


def simple_graph():
    component = ComponentSpec(
        "double", "double", "1",
        (Port("value", "number"),), Port("result", "number"), {},
    )
    return ModelGraph((component,))


def simple_registry():
    registry = EvaluatorRegistry()
    registry.register("double", "1", lambda config, inputs: inputs["value"] * 2)
    return registry


class ExecutionContextTests(unittest.TestCase):
    def test_context_fingerprint_is_canonical(self):
        first = make_context()
        source = dict(first.source_refs[0])
        intention = dict(first.intention)
        intention["actions"] = list(reversed(intention["actions"]))
        intention["required_predicates"] = list(reversed(intention["required_predicates"]))
        second = make_context(source_refs=[source], intention=intention)
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_source_ref_order_does_not_change_identity(self):
        first_source = {
            "source_id": "source-a", "revision": 1, "digest": "a" * 64,
            "scope": "range-a", "provenance": "source-provider-a",
        }
        second_source = {
            "source_id": "source-b", "revision": 2, "digest": "b" * 64,
            "scope": "range-b", "provenance": "source-provider-b",
        }
        first = make_context(source_refs=[first_source, second_source])
        second = make_context(source_refs=[second_source, first_source])
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_graph_receipts_bind_context_digest(self):
        context = make_context()
        result = simple_graph().execute(
            {"double": {"value": 5}}, simple_registry(), context=context,
        )
        self.assertEqual(result.context_digest, context.fingerprint)
        self.assertEqual(result.receipts[0].context_digest, context.fingerprint)
        self.assertEqual(result.context, context.to_dict())
        self.assertEqual(result.outputs["double"], 10)

    def test_different_intentions_produce_different_execution_contexts(self):
        first = make_context()
        intention = dict(first.intention)
        intention["intention_id"] = "inspect-presence"
        second = make_context(intention=intention)
        graph = simple_graph()
        self.assertEqual(graph.fingerprint, simple_graph().fingerprint)
        self.assertNotEqual(first.fingerprint, second.fingerprint)

    def test_context_resource_budget_caps_graph_results(self):
        context = make_context(resource_budget={"max_result_bytes": 1})
        with self.assertRaises(CompositionError):
            simple_graph().execute(
                {"double": {"value": 5}}, simple_registry(), context=context,
            )

    def test_rejects_invalid_source_digest(self):
        source = {
            "source_id": "source", "revision": 1, "digest": "bad",
            "scope": "complete", "provenance": "provider",
        }
        with self.assertRaises(CompositionError):
            make_context(source_refs=[source])

    def test_rejects_duplicate_source_ids(self):
        source = {
            "source_id": "source", "revision": 1, "digest": "0" * 64,
            "scope": "complete", "provenance": "provider",
        }
        with self.assertRaises(CompositionError):
            make_context(source_refs=[source, source])

    def test_rejects_duplicate_intention_actions(self):
        context = make_context()
        intention = dict(context.intention, actions=["tick", "tick"])
        with self.assertRaises(CompositionError):
            make_context(intention=intention)

    def test_unbound_runs_are_explicit(self):
        result = simple_graph().execute(
            {"double": {"value": 5}}, simple_registry(),
        )
        self.assertIsNone(result.context_digest)
        self.assertIsNone(result.receipts[0].context_digest)

    def test_execution_manifest_contains_context_and_receipts(self):
        context = make_context()
        result = simple_graph().execute(
            {"double": {"value": 5}}, simple_registry(), context=context,
        )
        manifest = result.manifest()
        self.assertEqual(manifest["context_digest"], context.fingerprint)
        self.assertEqual(manifest["context"], context.to_dict())
        self.assertEqual(manifest["receipts"][0]["context_digest"], context.fingerprint)


if __name__ == "__main__":
    unittest.main()
