import unittest

from tempsynth import (
    ComponentSpec, Connection, ECPUBridgeExportError, ModelGraph, Port,
    export_neural_graph,
)

try:
    from mailcpu.neural_graph_bridge import compile_neural_graph_dag
except ImportError:
    compile_neural_graph_dag = None


SOURCE_REVISION = "f01dcd0f1969c51b86b7955f16d9e6778ee59fc0"


def build_graph():
    first = ComponentSpec(
        "source", "affine", "1",
        (Port("x", "number"),), Port("value", "number"),
        {"scale": 2, "bias": 1},
    )
    second = ComponentSpec(
        "finish", "threshold", "3",
        (Port("value", "number"), Port("offset", "number")),
        Port("accepted", "boolean"),
        {"threshold": 5},
    )
    return ModelGraph(
        (first, second),
        (Connection("source", "finish", "value"),),
        name="temp-to-ecpu-bridge",
    )


@unittest.skipIf(compile_neural_graph_dag is None, "E-CPU checkout is not on PYTHONPATH")
class ECPUNeuralGraphBridgeTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()
        self.document = export_neural_graph(
            self.graph,
            source_repository="Kier73/temp",
            source_revision=SOURCE_REVISION,
            license_id=None,
        )

    def test_e_cpu_accepts_exported_graph_and_projects_dependency_dag(self):
        projection = compile_neural_graph_dag(self.document)
        self.assertEqual(projection.graph_digest, __import__(
            "hashlib"
        ).sha256(__import__("json").dumps(
            self.document, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")).hexdigest())
        self.assertEqual(len(projection.dag.nodes), 2)
        self.assertEqual(projection.dependency_edge_count, 1)
        self.assertEqual(projection.manifest()["execution_performed"], False)
        self.assertEqual(projection.manifest()["tensor_payload_bytes_included"], 0)

    def test_projection_preserves_component_provenance_and_configuration(self):
        projection = compile_neural_graph_dag(self.document)
        node = next(item for item in projection.dag.nodes if item.node_id == "source")
        self.assertEqual(node.payload["operation"]["operator"], "affine")
        self.assertEqual(node.payload["operation"]["attributes"]["config"], {
            "scale": 2, "bias": 1,
        })
        self.assertEqual(
            node.payload["operation"]["provenance"]["component_fingerprint"],
            self.graph.components[0].fingerprint,
        )
        self.assertEqual(node.dependencies, ())

    def test_projection_preserves_typed_graph_inputs_and_outputs(self):
        projection = compile_neural_graph_dag(self.document)
        nodes = {node.node_id: node for node in projection.dag.nodes}
        finish = nodes["finish"]
        self.assertEqual(len(finish.payload["input_bindings"]), 2)
        bindings = finish.payload["input_bindings"]
        self.assertEqual(
            sum(item["source"]["kind"] == "graph_input" for item in bindings), 1,
        )
        self.assertEqual(
            sum(item["source"]["kind"] == "operation_output" for item in bindings), 1,
        )
        self.assertEqual(len(self.document["outputs"]), 1)
        self.assertEqual(self.document["outputs"][0]["dtype"], "boolean")

    def test_export_is_deterministic(self):
        again = export_neural_graph(
            self.graph,
            source_repository="Kier73/temp",
            source_revision=SOURCE_REVISION,
        )
        self.assertEqual(self.document, again)

    def test_rejects_unpinned_source_revision(self):
        with self.assertRaises(ECPUBridgeExportError):
            export_neural_graph(
                self.graph, source_repository="Kier73/temp",
                source_revision="main",
            )

    def test_rejects_missing_source_repository(self):
        with self.assertRaises(ECPUBridgeExportError):
            export_neural_graph(
                self.graph, source_repository="",
                source_revision=SOURCE_REVISION,
            )


if __name__ == "__main__":
    unittest.main()
