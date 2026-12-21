import json
import unittest

from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import (
    ComponentSpec, CompositionError, Connection, EvaluatorRegistry,
    ModelGraph, Port, canonical_bytes,
)
from examples.manual_xor import build_xor
from examples.manual_byte_predictor import build_model as build_byte_model
from examples.manual_relational_model import build_model as build_relational_model


class ModelGraphTests(unittest.TestCase):
    def setUp(self):
        self.registry = EvaluatorRegistry()
        self.registry.register(
            "sum", "1",
            lambda config, inputs: inputs["left"] + inputs["right"],
        )
        self.registry.register(
            "double", "1",
            lambda config, inputs: inputs["value"] * 2,
        )

    def build_graph(self):
        first = ComponentSpec(
            "sum_node", "sum", "1",
            (Port("left", "number"), Port("right", "number")),
            Port("value", "number"), {},
        )
        second = ComponentSpec(
            "double_node", "double", "1",
            (Port("value", "number"),), Port("result", "number"), {},
        )
        return ModelGraph(
            (second, first),
            (Connection("sum_node", "double_node", "value"),),
            name="sum-then-double",
        )

    def test_executes_typed_dag_in_dependency_order(self):
        graph = self.build_graph()
        result = graph.execute({"sum_node": {"left": 2, "right": 3}}, self.registry)
        self.assertEqual(result.outputs["double_node"], 10)
        self.assertEqual([r.component_id for r in result.receipts], ["sum_node", "double_node"])

    def test_execution_receipts_bind_inputs_and_outputs(self):
        graph = self.build_graph()
        result = graph.execute({"sum_node": {"left": 2, "right": 3}}, self.registry)
        receipt = result.receipts[0]
        self.assertEqual(receipt.output_digest, __import__("hashlib").sha256(b"5").hexdigest())
        self.assertEqual(len(receipt.input_digest), 64)
        self.assertEqual(receipt.component_fingerprint, graph.components[1].fingerprint)

    def test_graph_identity_and_execution_are_deterministic(self):
        graph = self.build_graph()
        result_a = graph.execute({"sum_node": {"left": 2, "right": 3}}, self.registry)
        result_b = graph.execute({"sum_node": {"left": 2, "right": 3}}, self.registry)
        self.assertEqual(graph.fingerprint, self.build_graph().fingerprint)
        self.assertEqual(result_a.manifest(), result_b.manifest())

    def test_round_trip_preserves_graph_identity(self):
        graph = self.build_graph()
        restored = ModelGraph.deserialize(graph.serialize())
        self.assertEqual(graph.fingerprint, restored.fingerprint)

    def test_rejects_tampered_graph_artifact(self):
        document = json.loads(self.build_graph().serialize())
        document["graph"]["components"][0]["config"]["injected"] = True
        with self.assertRaises(CompositionError):
            ModelGraph.deserialize(canonical_bytes(document))

    def test_rejects_port_type_mismatch(self):
        source = ComponentSpec("source", "double", "1", (Port("value", "number"),), Port("out", "text"), {})
        target = ComponentSpec("target", "double", "1", (Port("value", "number"),), Port("out", "number"), {})
        with self.assertRaises(CompositionError):
            ModelGraph((source, target), (Connection("source", "target", "value"),))

    def test_rejects_cycles(self):
        a = ComponentSpec("a", "double", "1", (Port("value", "number"),), Port("out", "number"), {})
        b = ComponentSpec("b", "double", "1", (Port("value", "number"),), Port("out", "number"), {})
        with self.assertRaises(CompositionError):
            ModelGraph((a, b), (Connection("a", "b", "value"), Connection("b", "a", "value")))

    def test_rejects_multiple_sources_for_one_input(self):
        a = ComponentSpec("a", "double", "1", (Port("value", "number"),), Port("out", "number"), {})
        b = ComponentSpec("b", "double", "1", (Port("value", "number"),), Port("out", "number"), {})
        c = ComponentSpec("c", "sum", "1", (Port("left", "number"), Port("right", "number")), Port("out", "number"), {})
        with self.assertRaises(CompositionError):
            ModelGraph((a, b, c), (Connection("a", "c", "left"), Connection("b", "c", "left")))

    def test_rejects_external_override_of_connected_port(self):
        graph = self.build_graph()
        with self.assertRaises(CompositionError):
            graph.execute({"sum_node": {"left": 1, "right": 2}, "double_node": {"value": 99}}, self.registry)

    def test_rejects_missing_external_input(self):
        with self.assertRaises(CompositionError):
            self.build_graph().execute({"sum_node": {"left": 1}}, self.registry)

    def test_rejects_unknown_evaluator_version(self):
        registry = EvaluatorRegistry()
        with self.assertRaises(CompositionError):
            self.build_graph().execute({"sum_node": {"left": 1, "right": 2}}, registry)

    def test_rejects_wrong_output_type(self):
        registry = EvaluatorRegistry()
        registry.register("sum", "1", lambda config, inputs: "not a number")
        registry.register("double", "1", lambda config, inputs: 1)
        with self.assertRaises(CompositionError):
            self.build_graph().execute({"sum_node": {"left": 1, "right": 2}}, registry)

    def test_enforces_result_budget(self):
        graph = self.build_graph()
        with self.assertRaises(CompositionError):
            graph.execute({"sum_node": {"left": 2, "right": 3}}, self.registry, max_result_bytes=1)

    def test_rejects_non_finite_values(self):
        with self.assertRaises(CompositionError):
            canonical_bytes({"bad": float("nan")})


class ModelFamilyAdapterTests(unittest.TestCase):
    def test_existing_model_families_execute_inside_one_graph(self):
        network = build_xor()
        relation_model = build_relational_model()
        byte_model = build_byte_model()
        components = (
            ComponentSpec(
                "xor", "manual_network", "1",
                (Port("values", "number_vector"),), Port("prediction", "number_vector"),
                {"model": network.manifest(), "model_fingerprint": network.fingerprint},
            ),
            ComponentSpec(
                "relations", "relational_model", "1",
                (Port("facts", "facts"),), Port("inference", "json"),
                {"model": relation_model.manifest(), "model_fingerprint": relation_model.fingerprint, "max_rounds": 100},
            ),
            ComponentSpec(
                "byte_score", "context_byte_model", "1",
                (Port("data_hex", "text"),), Port("bits_per_byte", "number"),
                {"model": byte_model.manifest(), "model_fingerprint": byte_model.fingerprint},
            ),
        )
        graph = ModelGraph(components, name="three-model-family-smoke-test")
        registry = EvaluatorRegistry()
        register_core_evaluators(registry)
        result = graph.execute({
            "xor": {"values": [1, 0]},
            "relations": {"facts": [
                {"relation": "isa", "terms": ["robin", "bird"]},
                {"relation": "isa", "terms": ["bird", "animal"]},
                {"relation": "has-property", "terms": ["animal", "breathes"]},
            ]},
            "byte_score": {"data_hex": b"the time".hex()},
        }, registry)
        self.assertEqual(result.outputs["xor"], [1.0])
        inferred = result.outputs["relations"]["facts"]
        self.assertIn({"relation": "has-property", "terms": ["robin", "breathes"]}, inferred)
        self.assertGreater(result.outputs["byte_score"], 0.0)
        self.assertEqual(len(result.receipts), 3)


if __name__ == "__main__":
    unittest.main()
