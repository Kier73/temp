"""Strict adapter for PIX-009 intention-bound AdaptiveToken records.

The adapter admits only tokens whose identity and full-content digests
recompute exactly. It preserves the source witnesses and does not treat
token-level aggregates as an invertible substitute for member observations.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

from .composition import CompositionError, digest


_SHA = re.compile(r"[0-9a-f]{64}\Z")
_BODY_FIELDS = {
    "schema", "token_id", "source_id", "source_revision", "source_revision_id",
    "ground_version", "intention_id", "intention_revision", "modality",
    "token_kind", "frame_index", "first_sequence", "last_sequence",
    "unit_ids", "evidence_refs", "frame_digests", "features", "position",
    "event_flags", "complexity", "novelty", "resolution_units",
    "estimated_bytes", "parent_token_id",
}


class AdaptiveTokenError(CompositionError):
    """An adaptive token is malformed, unverified, or loses source witnesses."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise AdaptiveTokenError(f"{label} must be non-empty text")
    return value


def _integer(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AdaptiveTokenError(f"{label} must be a non-negative integer")
    return value


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise AdaptiveTokenError(f"{label} must be lowercase SHA-256 hex")
    return value


def _unit_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdaptiveTokenError(f"{label} must be a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise AdaptiveTokenError(f"{label} must be a finite number in [0, 1]")
    return result


def _numeric_mapping(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise AdaptiveTokenError(f"{label} must be an object")
    result = {}
    for key, raw in value.items():
        _text(key, f"{label} key")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise AdaptiveTokenError(f"{label} values must be numeric")
        number = float(raw)
        if not math.isfinite(number):
            raise AdaptiveTokenError(f"{label} values must be finite")
        result[key] = number
    return dict(sorted(result.items()))


def verify_adaptive_token(token: Mapping[str, Any]) -> dict[str, Any]:
    """Validate PIX-009 token invariants and recompute both declared digests."""
    if not isinstance(token, Mapping) or set(token) != _BODY_FIELDS | {"token_digest"}:
        raise AdaptiveTokenError("adaptive token fields do not match pixel.adaptive-token.v1")
    if token["schema"] != "pixel.adaptive-token.v1":
        raise AdaptiveTokenError("unsupported adaptive token schema")

    token_id = _sha(token["token_id"], "token_id")
    token_digest = _sha(token["token_digest"], "token_digest")
    source_id = _text(token["source_id"], "source_id")
    source_revision = _integer(token["source_revision"], "source_revision")
    source_revision_id = _sha(token["source_revision_id"], "source_revision_id")
    ground_version = _text(token["ground_version"], "ground_version")
    intention_id = _text(token["intention_id"], "intention_id")
    intention_revision = _integer(token["intention_revision"], "intention_revision")
    modality = _text(token["modality"], "modality")
    token_kind = _text(token["token_kind"], "token_kind")
    frame_index = _integer(token["frame_index"], "frame_index")
    first_sequence = _integer(token["first_sequence"], "first_sequence")
    last_sequence = _integer(token["last_sequence"], "last_sequence")
    if last_sequence < first_sequence:
        raise AdaptiveTokenError("last_sequence cannot precede first_sequence")

    unit_ids = token["unit_ids"]
    evidence_refs = token["evidence_refs"]
    frame_digests = token["frame_digests"]
    if not all(isinstance(value, list) for value in (unit_ids, evidence_refs, frame_digests)):
        raise AdaptiveTokenError("unit_ids, evidence_refs and frame_digests must be arrays")
    if not unit_ids or len(unit_ids) != len(evidence_refs) or len(unit_ids) != len(frame_digests):
        raise AdaptiveTokenError("source witness arrays must be non-empty and aligned")
    unit_ids = [_text(value, "unit_id") for value in unit_ids]
    evidence_refs = [_text(value, "evidence_ref") for value in evidence_refs]
    frame_digests = [_sha(value, "frame_digest") for value in frame_digests]
    if len(unit_ids) != len(set(unit_ids)):
        raise AdaptiveTokenError("unit_ids must be unique")
    for sequence_name, sequence in (("unit_ids", unit_ids), ("evidence_refs", evidence_refs), ("frame_digests", frame_digests)):
        if len(sequence) > 1_000_000:
            raise AdaptiveTokenError(f"{sequence_name} exceeds its item bound")

    features = _numeric_mapping(token["features"], "features")
    position = _numeric_mapping(token["position"], "position")
    flags = token["event_flags"]
    if not isinstance(flags, list):
        raise AdaptiveTokenError("event_flags must be an array")
    flags = [_text(flag, "event_flag") for flag in flags]
    if flags != sorted(set(flags)):
        raise AdaptiveTokenError("event_flags must be sorted and unique")

    complexity = _unit_float(token["complexity"], "complexity")
    novelty = _unit_float(token["novelty"], "novelty")
    resolution_units = _integer(token["resolution_units"], "resolution_units")
    estimated_bytes = _integer(token["estimated_bytes"], "estimated_bytes")
    if resolution_units != len(unit_ids):
        raise AdaptiveTokenError("resolution_units must equal the number of member units")
    parent = token["parent_token_id"]
    if parent is not None:
        parent = _text(parent, "parent_token_id")

    body = {key: token[key] for key in _BODY_FIELDS}
    body["features"] = features
    body["position"] = position
    identity_body = {
        "schema": "pixel.adaptive-token-identity.v1",
        "source_id": source_id,
        "source_revision": source_revision,
        "source_revision_id": source_revision_id,
        "ground_version": ground_version,
        "intention_id": intention_id,
        "intention_revision": intention_revision,
        "modality": modality,
        "token_kind": token_kind,
        "frame_index": frame_index,
        "first_sequence": first_sequence,
        "last_sequence": last_sequence,
        "unit_ids": unit_ids,
        "parent_token_id": parent,
    }
    if digest(identity_body) != token_id:
        raise AdaptiveTokenError("adaptive token identity digest mismatch")
    if digest(body) != token_digest:
        raise AdaptiveTokenError("adaptive token content digest mismatch")

    return {**body, "token_digest": token_digest}


def adaptive_token_to_facts(token: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Verify a token and expose its source witnesses as deterministic facts."""
    value = verify_adaptive_token(token)
    token_id = value["token_id"]
    facts: set[tuple[str, tuple[str, ...]]] = {
        ("adaptive-token", (
            token_id, value["source_id"], str(value["source_revision"]),
            value["source_revision_id"], value["ground_version"],
            value["intention_id"], str(value["intention_revision"]),
            value["modality"], value["token_kind"], str(value["frame_index"]),
            str(value["first_sequence"]), str(value["last_sequence"]),
            float(value["complexity"]).hex(), float(value["novelty"]).hex(),
            str(value["resolution_units"]), str(value["estimated_bytes"]),
        )),
    }
    for index, (unit_id, evidence_ref, frame_digest) in enumerate(zip(
        value["unit_ids"], value["evidence_refs"], value["frame_digests"]
    )):
        facts.add(("token-member", (token_id, str(index), unit_id, evidence_ref, frame_digest)))
    for name, number in value["features"].items():
        facts.add(("token-feature", (token_id, name, float(number).hex())))
    for name, number in value["position"].items():
        facts.add(("token-position", (token_id, name, float(number).hex())))
    for flag in value["event_flags"]:
        facts.add(("token-event", (token_id, flag)))
    if value["parent_token_id"] is not None:
        facts.add(("token-parent", (token_id, value["parent_token_id"])))
    return [
        {"relation": relation, "terms": list(terms)}
        for relation, terms in sorted(facts)
    ]


def register_adaptive_token_evaluator(registry) -> None:
    """Register strict PIX-009 AdaptiveToken verification and token-fact projection."""
    def evaluate(config, inputs):
        if config != {"schema": "pixel.adaptive-token.v1"} or set(inputs) != {"tokens"}:
            raise AdaptiveTokenError("adaptive-token adapter contract mismatch")
        if not isinstance(inputs["tokens"], list):
            raise AdaptiveTokenError("tokens must be an array")
        facts = set()
        for token in inputs["tokens"]:
            for fact in adaptive_token_to_facts(token):
                facts.add((fact["relation"], tuple(fact["terms"])))
        return [
            {"relation": relation, "terms": list(terms)}
            for relation, terms in sorted(facts)
        ]

    registry.register("adaptive_token", "1", evaluate)
