"""Adapters that expose existing TEMP model families to the composition runtime."""
from __future__ import annotations

from typing import Any, Mapping

from .composition import CompositionError, EvaluatorRegistry
from .network import Layer, ManualNetwork, SparseLayer
from .relations import Atom, RelationalModel, Rule
from .sequence import ContextByteModel
from .structural import register_structural_observation_evaluator
from .attention import register_attention_evaluator
from .adaptive import register_adaptive_token_evaluator
from .finite_observer import register_finite_observer_evaluator
from .q16 import register_q16_evaluators


def _network_from_manifest(spec: Mapping[str, Any]) -> ManualNetwork:
    if set(spec) != {"schema", "name", "input_size", "layers"} or spec["schema"] != "tempsynth.manual-network.v1":
        raise CompositionError("invalid embedded manual-network manifest")
    layers = []
    for item in spec["layers"]:
        if item.get("kind", "dense") == "sparse":
            layers.append(SparseLayer(
                input_size=int(item["input_size"]),
                connections=tuple(
                    tuple((int(index), float(weight)) for index, weight in row)
                    for row in item["connections"]
                ),
                biases=tuple(float(value) for value in item["biases"]),
                activation=item["activation"],
            ))
        else:
            layers.append(Layer(
                weights=tuple(tuple(float(value) for value in row) for row in item["weights"]),
                biases=tuple(float(value) for value in item["biases"]),
                activation=item["activation"],
            ))
    return ManualNetwork(
        input_size=int(spec["input_size"]),
        layers=tuple(layers),
        name=str(spec["name"]),
    )


def _relational_from_manifest(spec: Mapping[str, Any]) -> RelationalModel:
    if set(spec) != {"schema", "name", "rules"} or spec["schema"] != "tempsynth.relational-model.v1":
        raise CompositionError("invalid embedded relational-model manifest")

    def atom(value: Mapping[str, Any]) -> Atom:
        if set(value) != {"relation", "terms"}:
            raise CompositionError("invalid atom manifest")
        return Atom(value["relation"], tuple(value["terms"]))

    rules = []
    for item in spec["rules"]:
        if set(item) != {"rule_id", "premises", "conclusion"}:
            raise CompositionError("invalid rule manifest")
        rules.append(Rule(
            item["rule_id"],
            tuple(atom(value) for value in item["premises"]),
            atom(item["conclusion"]),
        ))
    return RelationalModel(tuple(rules), name=spec["name"])


def _byte_model_from_manifest(spec: Mapping[str, Any]) -> ContextByteModel:
    if set(spec) != {"schema", "contexts", "residual_policy"}:
        raise CompositionError("invalid embedded byte-model manifest")
    if spec["residual_policy"] != "uniform_over_unspecified_byte_values":
        raise CompositionError("unsupported byte-model residual policy")
    probabilities = {}
    for item in spec["contexts"]:
        if set(item) != {"context_hex", "probabilities"}:
            raise CompositionError("invalid byte context manifest")
        probabilities[bytes.fromhex(item["context_hex"])] = {
            int(symbol): float(probability)
            for symbol, probability in item["probabilities"]
        }
    return ContextByteModel.from_probabilities(probabilities)


def register_core_evaluators(registry: EvaluatorRegistry) -> None:
    """Register pure, versioned adapters for all three current model families."""

    def manual_network(config: Mapping[str, Any], inputs: Mapping[str, Any]):
        if set(config) != {"model", "model_fingerprint"} or set(inputs) != {"values"}:
            raise CompositionError("manual-network adapter contract mismatch")
        model = _network_from_manifest(config["model"])
        if model.fingerprint != config["model_fingerprint"]:
            raise CompositionError("embedded network fingerprint mismatch")
        return list(model.run(inputs["values"]))

    def relational_model(config: Mapping[str, Any], inputs: Mapping[str, Any]):
        if set(config) != {"model", "model_fingerprint", "max_rounds"} or set(inputs) != {"facts"}:
            raise CompositionError("relational adapter contract mismatch")
        model = _relational_from_manifest(config["model"])
        if model.fingerprint != config["model_fingerprint"]:
            raise CompositionError("embedded relational fingerprint mismatch")
        initial = tuple(Atom(item["relation"], tuple(item["terms"])) for item in inputs["facts"])
        facts, derivations = model.infer(initial, max_rounds=int(config["max_rounds"]))
        return {
            "facts": [
                {"relation": fact.relation, "terms": list(fact.terms)}
                for fact in facts
            ],
            "derivations": [
                {
                    "fact": {"relation": proof.fact.relation, "terms": list(proof.fact.terms)},
                    "rule_id": proof.rule_id,
                    "premises": [
                        {"relation": premise.relation, "terms": list(premise.terms)}
                        for premise in proof.premises
                    ],
                }
                for proof in derivations
            ],
        }

    def context_byte_model(config: Mapping[str, Any], inputs: Mapping[str, Any]):
        if set(config) != {"model", "model_fingerprint"} or set(inputs) != {"data_hex"}:
            raise CompositionError("byte-model adapter contract mismatch")
        model = _byte_model_from_manifest(config["model"])
        if model.fingerprint != config["model_fingerprint"]:
            raise CompositionError("embedded byte-model fingerprint mismatch")
        return model.bits_per_byte(bytes.fromhex(inputs["data_hex"]))

    registry.register("manual_network", "1", manual_network)
    registry.register("relational_model", "1", relational_model)
    registry.register("context_byte_model", "1", context_byte_model)
    register_structural_observation_evaluator(registry)
    register_attention_evaluator(registry)
    register_adaptive_token_evaluator(registry)
    register_finite_observer_evaluator(registry)
    register_q16_evaluators(registry)
