"""Dependency-free interchange for Structural Vision finite Grounds.

The bridge consumes the public object contract of Structural-Vision's
FiniteGroundDocument but does not import that repository at runtime. Exact
rational observations are encoded as numerator/denominator records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .composition import ExecutionContext, digest
from .partial_observer import partial_observer_challenge_partition


class StructuralVisionBridgeError(ValueError):
    """Invalid Structural Vision finite-ground interchange."""


def _json_exact(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, Fraction):
        return {
            "type": "rational",
            "numerator": str(value.numerator),
            "denominator": str(value.denominator),
        }
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise StructuralVisionBridgeError("observation mapping keys must be strings")
        return {key: _json_exact(item) for key, item in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_json_exact(item) for item in value]
    raise StructuralVisionBridgeError(
        f"unsupported Structural Vision observation value: {type(value).__name__}"
    )


@dataclass(frozen=True)
class StructuralVisionGroundEnvelope:
    schema: str
    observer_system: Mapping[str, Any]
    source_ref: Mapping[str, Any]
    ground_ref: Mapping[str, Any]
    data_ground_digest: str
    lens_view_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "observer_system": dict(self.observer_system),
            "source_ref": dict(self.source_ref),
            "ground_ref": dict(self.ground_ref),
            "data_ground_digest": self.data_ground_digest,
            "lens_view_digest": self.lens_view_digest,
        }


def structural_vision_finite_ground(
    document: Any,
    pairs: Sequence[Sequence[str]],
) -> StructuralVisionGroundEnvelope:
    """Convert a Structural-Vision FiniteGroundDocument into a TEMP observer envelope."""
    required = ("states", "actions", "transitions", "outputs", "data_ground", "ground", "lens_view")
    if any(not hasattr(document, name) for name in required):
        raise StructuralVisionBridgeError("document is not a FiniteGroundDocument-compatible value")
    states = tuple(document.states)
    actions = tuple(document.actions)
    if not states or len(states) > 256 or not actions or len(actions) > 32:
        raise StructuralVisionBridgeError("finite Ground exceeds supported state/action bounds")
    if any(type(item) is not str or not item for item in states + actions):
        raise StructuralVisionBridgeError("state and action labels must be non-empty strings")
    if len(set(states)) != len(states) or len(set(actions)) != len(actions):
        raise StructuralVisionBridgeError("state and action labels must be unique")
    if not isinstance(pairs, (tuple, list)) or not pairs or len(pairs) > 4096:
        raise StructuralVisionBridgeError("pairs must be a non-empty bounded sequence")

    transitions = []
    enabled = {}
    observations = {}
    for state in states:
        row = document.transitions.get(state)
        output = document.outputs.get(state)
        if not isinstance(row, Mapping) or set(row) != set(actions):
            raise StructuralVisionBridgeError("Structural Vision transition rows must be total")
        if not isinstance(output, Mapping):
            raise StructuralVisionBridgeError("every state must have a structured observation")
        enabled[state] = list(actions)
        observations[state] = _json_exact(output)
        for action in actions:
            target = row[action]
            if target not in states:
                raise StructuralVisionBridgeError("transition target is outside the declared Ground")
            transitions.append({"state": state, "action": action, "next_state": target})

    normalized_pairs = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise StructuralVisionBridgeError("each pair must contain two state labels")
        left, right = pair
        if left not in states or right not in states or left == right:
            raise StructuralVisionBridgeError("pair must name two distinct declared states")
        normalized_pairs.append([left, right])
    if len({tuple(pair) for pair in normalized_pairs}) != len(normalized_pairs):
        raise StructuralVisionBridgeError("state pairs must be unique")

    source = document.data_ground.source
    ground = document.ground
    source_ref = source.to_dict()
    ground_ref = ground.ref.to_dict()
    observer_spec = {
        "schema": "tempsynth.partial-observer.v1",
        "system_id": f"sv:{ground.ground_id}:{ground.revision}",
        "states": list(states),
        "actions": list(actions),
        "transitions": transitions,
        "observations": observations,
        "enabled_actions": enabled,
        "candidate_states": list(states),
        "pairs": normalized_pairs,
    }
    return StructuralVisionGroundEnvelope(
        schema="tempsynth.structural-vision-ground.v1",
        observer_system=observer_spec,
        source_ref=source_ref,
        ground_ref=ground_ref,
        data_ground_digest=document.data_ground.digest,
        lens_view_digest=document.lens_view.digest,
    )


def structural_vision_challenge_partition(
    partition_id: str,
    context: ExecutionContext,
    envelope: StructuralVisionGroundEnvelope,
):
    """Create observer challenge cases only when ExecutionContext binds the exact SV source/Ground."""
    if not isinstance(context, ExecutionContext) or not isinstance(envelope, StructuralVisionGroundEnvelope):
        raise StructuralVisionBridgeError("context and StructuralVisionGroundEnvelope are required")
    source = dict(envelope.source_ref)
    ground = dict(envelope.ground_ref)
    source_matches = any(
        item.get("source_id") == f"sv:{source.get('source_id')}@{source.get('revision')}"
        and item.get("revision") == 0
        and item.get("digest") == source.get("content_digest")
        for item in context.source_refs
    )
    context_ground = dict(context.ground)
    ground_matches = (
        context_ground.get("ground_id") == f"sv:{ground.get('ground_id')}@{ground.get('revision')}"
        and context_ground.get("revision") == 0
        and context_ground.get("digest") == ground.get("spec_digest")
    )
    if not source_matches or not ground_matches:
        raise StructuralVisionBridgeError("ExecutionContext does not bind the exact Structural Vision source and Ground")
    return partial_observer_challenge_partition(
        partition_id, context, envelope.observer_system,
    )


__all__ = [
    "StructuralVisionBridgeError", "StructuralVisionGroundEnvelope",
    "structural_vision_finite_ground", "structural_vision_challenge_partition",
]
