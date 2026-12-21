"""Loss-explicit tokenization of Structural Vision observation records.

This adapter mirrors the modality-neutral Observation / ObservationUnit /
Relationship contract without importing or copying the Structural Vision
package. It preserves source identity, provenance, feature values and typed
relationships as relational facts. Numeric values use exact float.hex()
lexemes; no feature quantization or hidden pooling occurs.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

from .composition import CompositionError


_HEX_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


class StructuralTokenError(CompositionError):
    """Observation evidence does not satisfy the structural token contract."""


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise StructuralTokenError(f"{label} must be non-empty text")
    return value


def _number_lexeme(value: Any, label: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StructuralTokenError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise StructuralTokenError(f"{label} must be finite")
    return number.hex()


def _json_lexeme(value: Any) -> str:
    from .composition import canonical_bytes
    return canonical_bytes(value).decode("utf-8")


def observation_to_facts(
    source_ref: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Compile a Structural Vision-shaped observation into provenance-bearing facts."""
    if not isinstance(source_ref, Mapping) or set(source_ref) != {
        "source_id", "revision", "digest", "scope", "provenance"
    }:
        raise StructuralTokenError("source_ref fields do not match the v1 contract")
    source_id = _required_text(source_ref["source_id"], "source_ref.source_id")
    revision = _required_text(source_ref["revision"], "source_ref.revision")
    digest = _required_text(source_ref["digest"], "source_ref.digest")
    if _HEX_DIGEST.fullmatch(digest) is None:
        raise StructuralTokenError("source_ref.digest must be lowercase SHA-256 hex")
    scope = _required_text(source_ref["scope"], "source_ref.scope")
    acquisition = _required_text(source_ref["provenance"], "source_ref.provenance")

    if not isinstance(observation, Mapping):
        raise StructuralTokenError("observation must be an object")
    required = {"source_id", "modality", "units", "relationships"}
    optional = {"metadata"}
    if not required.issubset(observation) or set(observation) - required - optional:
        raise StructuralTokenError("observation fields do not match the supported contract")
    if observation["source_id"] != source_id:
        raise StructuralTokenError("source_ref and observation source IDs differ")
    modality = _required_text(observation["modality"], "observation.modality")
    units = observation["units"]
    relationships = observation["relationships"]
    if not isinstance(units, list) or not isinstance(relationships, list):
        raise StructuralTokenError("units and relationships must be arrays")

    facts: set[tuple[str, tuple[str, ...]]] = {
        ("source-evidence", (source_id, revision, digest, scope, acquisition)),
        ("observation-modality", (source_id, modality)),
    }
    unit_ids: set[str] = set()
    for unit in units:
        if not isinstance(unit, Mapping):
            raise StructuralTokenError("each observation unit must be an object")
        required_unit = {"id", "modality", "kind", "features", "position", "provenance", "metadata"}
        if set(unit) != required_unit:
            raise StructuralTokenError("observation unit fields do not match the supported contract")
        unit_id = _required_text(unit["id"], "unit.id")
        unit_modality = _required_text(unit["modality"], "unit.modality")
        kind = _required_text(unit["kind"], "unit.kind")
        if unit_id in unit_ids:
            raise StructuralTokenError("observation unit IDs must be unique")
        unit_ids.add(unit_id)
        facts.add(("unit", (unit_id, unit_modality, kind)))

        for field_name in ("features", "position"):
            values = unit[field_name]
            if not isinstance(values, Mapping):
                raise StructuralTokenError(f"unit.{field_name} must be an object")
            for key, value in values.items():
                feature_name = _required_text(key, f"unit.{field_name} key")
                lexeme = _number_lexeme(value, f"unit.{field_name}.{feature_name}")
                relation = "feature" if field_name == "features" else "position"
                facts.add((relation, (unit_id, feature_name, lexeme)))

        provenance = unit["provenance"]
        if not isinstance(provenance, Mapping):
            raise StructuralTokenError("unit.provenance must be an object")
        if set(provenance) != {"source", "locator", "byte_start", "byte_end"}:
            raise StructuralTokenError("unit provenance fields do not match the supported contract")
        provenance_source = _required_text(provenance["source"], "provenance.source")
        locator = provenance["locator"] if provenance["locator"] is not None else "<none>"
        if not isinstance(locator, str):
            raise StructuralTokenError("provenance.locator must be text or null")
        facts.add(("origin", (unit_id, provenance_source, locator)))
        start, end = provenance["byte_start"], provenance["byte_end"]
        if start is not None or end is not None:
            if start is not None and (
                not isinstance(start, int) or isinstance(start, bool) or start < 0
            ):
                raise StructuralTokenError("provenance byte_start must be a non-negative integer or null")
            if end is not None and (
                not isinstance(end, int) or isinstance(end, bool) or end < 0
            ):
                raise StructuralTokenError("provenance byte_end must be a non-negative integer or null")
            if start is not None and end is not None and end < start:
                raise StructuralTokenError("provenance byte_end must not precede byte_start")
            facts.add(("byte-range", (
                unit_id, str(start) if start is not None else "<none>",
                str(end) if end is not None else "<none>",
            )))

        metadata = unit["metadata"]
        if not isinstance(metadata, Mapping):
            raise StructuralTokenError("unit.metadata must be an object")
        for key, value in metadata.items():
            metadata_key = _required_text(key, "metadata key")
            facts.add(("unit-metadata", (unit_id, metadata_key, _json_lexeme(value))))

    for relationship in relationships:
        if not isinstance(relationship, Mapping) or set(relationship) != {
            "source_id", "target_id", "kind", "weight"
        }:
            raise StructuralTokenError("relationship fields do not match the supported contract")
        source = _required_text(relationship["source_id"], "relationship.source_id")
        target = _required_text(relationship["target_id"], "relationship.target_id")
        kind = _required_text(relationship["kind"], "relationship.kind")
        if source not in unit_ids or target not in unit_ids:
            raise StructuralTokenError("relationship endpoints must refer to observed units")
        weight = _number_lexeme(relationship["weight"], "relationship.weight")
        facts.add(("relationship", (source, kind, target, weight)))
        facts.add(("linked", (source, target)))

    metadata = observation.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise StructuralTokenError("observation.metadata must be an object")
    for key, value in metadata.items():
        metadata_key = _required_text(key, "observation metadata key")
        facts.add(("observation-metadata", (source_id, metadata_key, _json_lexeme(value))))

    return [
        {"relation": relation, "terms": list(terms)}
        for relation, terms in sorted(facts)
    ]


def register_structural_observation_evaluator(registry) -> None:
    """Register a pure adapter from source-linked observations to structural facts."""
    def tokenize(config, inputs):
        if config != {"schema": "structural-vision-observation.v1"}:
            raise StructuralTokenError("unsupported structural observation adapter config")
        if set(inputs) != {"source_ref", "observation"}:
            raise StructuralTokenError("structural observation adapter input mismatch")
        return observation_to_facts(inputs["source_ref"], inputs["observation"])

    registry.register("structural_observation", "1", tokenize)
