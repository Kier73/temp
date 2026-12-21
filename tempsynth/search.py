"""Bounded, explicit parameter-grid search over ModelGraph configurations.

Search dimensions are supplied by a researcher or domain analyst. TEMP does not
invent code, infer hidden parameter spaces, or perform gradient updates.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
import math
from typing import Any, Mapping, Sequence

from .composition import ComponentSpec, ModelGraph, canonical_bytes
from .synthesis import CandidateProposal, SynthesisError


class SearchError(ValueError):
    """Invalid or over-budget finite model search space."""


@dataclass(frozen=True)
class ConfigMutation:
    component_id: str
    config_key: str
    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id:
            raise SearchError("component_id must be non-empty text")
        if not isinstance(self.config_key, str) or not self.config_key:
            raise SearchError("config_key must be non-empty text")
        if not isinstance(self.values, (tuple, list)) or not self.values:
            raise SearchError("mutation values must be a non-empty sequence")
        try:
            normalized = json.loads(canonical_bytes(list(self.values)))
        except Exception as exc:
            raise SearchError(f"mutation values must be canonical JSON: {exc}") from exc
        encoded = [canonical_bytes(value) for value in normalized]
        if len(encoded) != len(set(encoded)):
            raise SearchError("mutation values must be unique")
        object.__setattr__(self, "values", tuple(normalized))


def enumerate_candidates(
    base: CandidateProposal,
    mutations: Sequence[ConfigMutation],
    *,
    candidate_prefix: str = "grid",
    max_candidates: int = 64,
) -> tuple[CandidateProposal, ...]:
    """Enumerate the complete finite Cartesian grid, or reject it before work."""
    if not isinstance(base, CandidateProposal):
        raise SearchError("base must be a CandidateProposal")
    if not isinstance(mutations, (tuple, list)) or not mutations:
        raise SearchError("at least one ConfigMutation is required")
    if any(not isinstance(item, ConfigMutation) for item in mutations):
        raise SearchError("mutations must contain only ConfigMutation values")
    if not isinstance(candidate_prefix, str) or not candidate_prefix.strip():
        raise SearchError("candidate_prefix must be non-empty text")
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or not 1 <= max_candidates <= 4096:
        raise SearchError("max_candidates must be between 1 and 4096")

    dimensions = tuple(mutations)
    keys = [(item.component_id, item.config_key) for item in dimensions]
    if len(keys) != len(set(keys)):
        raise SearchError("each component/config key may appear only once")

    components_by_id = {item.component_id: item for item in base.graph.components}
    for mutation in dimensions:
        component = components_by_id.get(mutation.component_id)
        if component is None:
            raise SearchError(f"unknown component in mutation: {mutation.component_id}")
        if mutation.config_key not in component.config:
            raise SearchError(
                f"unknown config key {mutation.config_key!r} on {mutation.component_id}"
            )

    candidate_count = math.prod(len(item.values) for item in dimensions)
    if candidate_count > max_candidates:
        raise SearchError(
            f"finite grid has {candidate_count} candidates, exceeding budget {max_candidates}"
        )

    results = []
    for index, selected in enumerate(product(*(item.values for item in dimensions)), start=1):
        configs: dict[str, dict[str, Any]] = {
            component.component_id: dict(component.config)
            for component in base.graph.components
        }
        changes = []
        for mutation, value in zip(dimensions, selected):
            configs[mutation.component_id][mutation.config_key] = value
            changes.append({
                "component_id": mutation.component_id,
                "config_key": mutation.config_key,
                "value": value,
            })
        components = tuple(
            ComponentSpec(
                component_id=component.component_id,
                evaluator_id=component.evaluator_id,
                evaluator_version=component.evaluator_version,
                inputs=component.inputs,
                output=component.output,
                config=configs[component.component_id],
                revision=component.revision + 1,
            )
            for component in base.graph.components
        )
        graph = ModelGraph(
            components,
            base.graph.connections,
            name=f"search-{base.graph.fingerprint[:12]}-{index:04d}",
        )
        rationale = (
            "Bounded explicit configuration grid: "
            + json.dumps(changes, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        )
        results.append(CandidateProposal(
            candidate_id=f"{candidate_prefix}-{index:04d}",
            graph=graph,
            output_component=base.output_component,
            rationale=rationale,
            parent_graph_fingerprint=base.graph.fingerprint,
        ))
    return tuple(results)


__all__ = ["SearchError", "ConfigMutation", "enumerate_candidates"]
