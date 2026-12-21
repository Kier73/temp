"""Compose the three manually authored TEMP model families in one graph."""
from tempsynth.adapters import register_core_evaluators
from tempsynth.composition import ComponentSpec, EvaluatorRegistry, ModelGraph, Port
from examples.manual_xor import build_xor
from examples.manual_byte_predictor import build_model as build_byte_model
from examples.manual_relational_model import build_model as build_relational_model


def build_graph() -> ModelGraph:
    network = build_xor()
    relations = build_relational_model()
    byte_model = build_byte_model()
    return ModelGraph((
        ComponentSpec(
            "xor_circuit", "manual_network", "1",
            (Port("values", "number_vector"),), Port("prediction", "number_vector"),
            {"model": network.manifest(), "model_fingerprint": network.fingerprint},
        ),
        ComponentSpec(
            "relational_reasoner", "relational_model", "1",
            (Port("facts", "facts"),), Port("inference", "json"),
            {"model": relations.manifest(), "model_fingerprint": relations.fingerprint, "max_rounds": 100},
        ),
        ComponentSpec(
            "byte_predictor", "context_byte_model", "1",
            (Port("data_hex", "text"),), Port("bits_per_byte", "number"),
            {"model": byte_model.manifest(), "model_fingerprint": byte_model.fingerprint},
        ),
    ), name="three-family-manual-model-composition")


if __name__ == "__main__":
    registry = EvaluatorRegistry()
    register_core_evaluators(registry)
    result = build_graph().execute({
        "xor_circuit": {"values": [1, 0]},
        "relational_reasoner": {"facts": [
            {"relation": "isa", "terms": ["robin", "bird"]},
            {"relation": "isa", "terms": ["bird", "animal"]},
            {"relation": "has-property", "terms": ["animal", "breathes"]},
        ]},
        "byte_predictor": {"data_hex": b"the time".hex()},
    }, registry)
    print(f"graph_sha256={result.graph_fingerprint}")
    for receipt in result.receipts:
        print(f"{receipt.component_id}: output_sha256={receipt.output_digest}")
    print(f"xor_prediction={result.outputs['xor_circuit']}")
    print(f"relational_facts={len(result.outputs['relational_reasoner']['facts'])}")
    print(f"byte_bits_per_byte={result.outputs['byte_predictor']:.4f}")
