"""Bounded structural model evolution and measured Pareto selection.

Mutations are declarative data, never executable candidate code. Every evolved
graph is rebuilt through ModelGraph validation and retains its parent identity.
Resource measurements are explicit external observations, not inferred from
graph size or silently mixed with estimates.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping, Sequence

from .composition import (
    ComponentSpec, Connection, ModelGraph, canonical_bytes, digest,
)
from .synthesis import CandidateProposal, CandidateReport, SynthesisError


class EvolutionError(ValueError):
    """Invalid structural mutation, resource measurement or Pareto frontier."""


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvolutionError(f"{label} must be non-empty text")
    return value


@dataclass(frozen=True)
class AddComponent:
    component: ComponentSpec
    connections: tuple[Connection, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.component, ComponentSpec):
            raise EvolutionError("added component must be a ComponentSpec")
        if not isinstance(self.connections, (tuple, list)) or any(
            not isinstance(item, Connection) for item in self.connections
        ):
            raise EvolutionError("added component connections must be Connection values")
        object.__setattr__(self, "connections", tuple(self.connections))


@dataclass(frozen=True)
class RemoveComponent:
    component_id: str

    def __post_init__(self) -> None:
        _nonempty(self.component_id, "component_id")


@dataclass(frozen=True)
class RewireConnection:
    old: Connection
    new: Connection

    def __post_init__(self) -> None:
        if not isinstance(self.old, Connection) or not isinstance(self.new, Connection):
            raise EvolutionError("rewire requires old and new Connection values")
        if self.old.target_component != self.new.target_component or self.old.target_port != self.new.target_port:
            raise EvolutionError("rewire must preserve the target component and port")


StructuralMutation = AddComponent | RemoveComponent | RewireConnection


def apply_structural_mutations(
    base: CandidateProposal,
    mutations: Sequence[StructuralMutation],
    *,
    candidate_prefix: str = "evolved",
    max_mutations: int = 16,
) -> tuple[CandidateProposal, ...]:
    """Apply each mutation independently to the same parent graph.

    This first operator set deliberately creates one-step variants. Multi-step
    search is composed by explicitly chaining returned proposals, retaining
    each intermediate graph as a parent in the lineage.
    """
    if not isinstance(base, CandidateProposal):
        raise EvolutionError("base must be a CandidateProposal")
    if not isinstance(mutations, (tuple, list)) or not mutations:
        raise EvolutionError("at least one structural mutation is required")
    if not isinstance(max_mutations, int) or isinstance(max_mutations, bool) or not 1 <= max_mutations <= 256:
        raise EvolutionError("max_mutations must be between 1 and 256")
    if len(mutations) > max_mutations:
        raise EvolutionError("structural mutation count exceeds budget")
    if any(not isinstance(item, (AddComponent, RemoveComponent, RewireConnection)) for item in mutations):
        raise EvolutionError("unsupported structural mutation type")
    _nonempty(candidate_prefix, "candidate_prefix")

    results = []
    for index, mutation in enumerate(mutations, start=1):
        components = {item.component_id: item for item in base.graph.components}
        edges = set(base.graph.connections)

        if isinstance(mutation, AddComponent):
            component = mutation.component
            if component.component_id in components:
                raise EvolutionError(f"component already exists: {component.component_id}")
            components[component.component_id] = component
            edges.update(mutation.connections)
        elif isinstance(mutation, RemoveComponent):
            component_id = mutation.component_id
            if component_id not in components:
                raise EvolutionError(f"unknown component: {component_id}")
            if component_id == base.output_component:
                raise EvolutionError("cannot remove the candidate output component")
            dependents = sorted(
                edge.target_component for edge in edges
                if edge.source_component == component_id
            )
            if dependents:
                raise EvolutionError(
                    "cannot remove a component with downstream dependents; rewire them first"
                )
            del components[component_id]
            edges = {
                edge for edge in edges
                if edge.source_component != component_id and edge.target_component != component_id
            }
        else:
            if mutation.old not in edges:
                raise EvolutionError("rewire source edge is not present in parent graph")
            if mutation.new.source_component not in components:
                raise EvolutionError("rewire target source component does not exist")
            edges.remove(mutation.old)
            if mutation.new in edges:
                raise EvolutionError("rewire would duplicate an existing edge")
            edges.add(mutation.new)

        try:
            graph = ModelGraph(
                tuple(components[key] for key in sorted(components)),
                tuple(sorted(edges)),
                name=f"evolution-{base.graph.fingerprint[:12]}-{index:04d}",
            )
        except Exception as exc:
            raise EvolutionError(f"mutation produced an invalid model graph: {exc}") from exc

        results.append(CandidateProposal(
            candidate_id=f"{candidate_prefix}-{index:04d}",
            graph=graph,
            output_component=base.output_component,
            rationale=f"Declarative structural mutation {type(mutation).__name__}: {mutation!r}",
            parent_graph_fingerprint=base.graph.fingerprint,
        ))
    return tuple(results)


@dataclass(frozen=True)
class ResourceMeasurement:
    """External measurement record; all quantities have explicit units."""

    candidate_id: str
    measurement_id: str
    environment_digest: str
    method: str
    latency_ns: int
    peak_memory_bytes: int
    information_retained_ppm: int
    recovery_cost_bytes: int

    def __post_init__(self) -> None:
        for field in ("candidate_id", "measurement_id", "method"):
            _nonempty(getattr(self, field), field)
        if not isinstance(self.environment_digest, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.environment_digest
        ) is None:
            raise EvolutionError("environment_digest must be lowercase SHA-256 hex")
        for field in ("latency_ns", "peak_memory_bytes", "recovery_cost_bytes"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise EvolutionError(f"{field} must be a non-negative integer")
        value = self.information_retained_ppm
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 1_000_000:
            raise EvolutionError("information_retained_ppm must be between 0 and 1,000,000")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "measurement_id": self.measurement_id,
            "environment_digest": self.environment_digest,
            "method": self.method,
            "latency_ns": self.latency_ns,
            "peak_memory_bytes": self.peak_memory_bytes,
            "information_retained_ppm": self.information_retained_ppm,
            "recovery_cost_bytes": self.recovery_cost_bytes,
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.to_dict())


@dataclass(frozen=True)
class ParetoPoint:
    candidate_id: str
    graph_fingerprint: str
    accuracy_ppm: int
    component_count: int
    connection_count: int
    graph_artifact_bytes: int
    latency_ns: int
    peak_memory_bytes: int
    information_retained_ppm: int
    recovery_cost_bytes: int
    measurement_fingerprint: str

    def objectives(self) -> tuple[int, ...]:
        # All dimensions are represented as costs to minimize; the two
        # maximize objectives are negated without lossy float conversion.
        return (
            -self.accuracy_ppm,
            self.component_count,
            self.connection_count,
            self.graph_artifact_bytes,
            self.latency_ns,
            self.peak_memory_bytes,
            -self.information_retained_ppm,
            self.recovery_cost_bytes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "graph_fingerprint": self.graph_fingerprint,
            "accuracy_ppm": self.accuracy_ppm,
            "component_count": self.component_count,
            "connection_count": self.connection_count,
            "graph_artifact_bytes": self.graph_artifact_bytes,
            "latency_ns": self.latency_ns,
            "peak_memory_bytes": self.peak_memory_bytes,
            "information_retained_ppm": self.information_retained_ppm,
            "recovery_cost_bytes": self.recovery_cost_bytes,
            "measurement_fingerprint": self.measurement_fingerprint,
        }


@dataclass(frozen=True)
class ParetoFrontier:
    schema: str
    points: tuple[ParetoPoint, ...]
    dominated_candidate_ids: tuple[str, ...]
    excluded_candidate_ids: tuple[str, ...]
    frontier_digest: str

    def body(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "points": [item.to_dict() for item in self.points],
            "dominated_candidate_ids": list(self.dominated_candidate_ids),
            "excluded_candidate_ids": list(self.excluded_candidate_ids),
        }

    def verify(self) -> bool:
        return self.frontier_digest == digest(self.body())

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "frontier_digest": self.frontier_digest}


def dominates(left: ParetoPoint, right: ParetoPoint) -> bool:
    """True iff left is no worse in every objective and strictly better in one."""
    a, b = left.objectives(), right.objectives()
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def build_pareto_frontier(
    reports: Sequence[CandidateReport],
    proposals: Sequence[CandidateProposal],
    measurements: Sequence[ResourceMeasurement],
    *,
    require_accepted: bool = True,
) -> ParetoFrontier:
    """Build an exact multi-objective frontier from verified reports + measured costs.

    Accuracy and component results come from CandidateReport; latency, memory,
    information retention and recovery cost must come from an explicit external
    measurement. Graph artifact bytes are a deterministic size proxy, not RAM.
    """
    if not isinstance(reports, (tuple, list)) or not reports:
        raise EvolutionError("at least one candidate report is required")
    if not isinstance(proposals, (tuple, list)) or not proposals:
        raise EvolutionError("at least one candidate proposal is required")
    if not isinstance(measurements, (tuple, list)) or not measurements:
        raise EvolutionError("at least one resource measurement is required")
    if type(require_accepted) is not bool:
        raise EvolutionError("require_accepted must be boolean")

    proposal_map = {item.candidate_id: item for item in proposals}
    report_map = {item.candidate_id: item for item in reports}
    measurement_map = {item.candidate_id: item for item in measurements}
    if len(proposal_map) != len(proposals) or len(report_map) != len(reports) or len(measurement_map) != len(measurements):
        raise EvolutionError("candidate IDs must be unique within each input collection")
    if set(report_map) != set(proposal_map):
        raise EvolutionError("reports and proposals must cover exactly the same candidate IDs")
    if set(measurement_map) - set(proposal_map):
        raise EvolutionError("resource measurement references an unknown candidate")

    points = []
    excluded = []
    for candidate_id in sorted(proposal_map):
        proposal = proposal_map[candidate_id]
        report = report_map[candidate_id]
        measurement = measurement_map.get(candidate_id)
        if report.graph_fingerprint != proposal.graph.fingerprint:
            raise EvolutionError(f"report graph identity mismatch for {candidate_id}")
        if report.candidate_fingerprint != proposal.fingerprint:
            raise EvolutionError(f"report proposal identity mismatch for {candidate_id}")
        if not report.accepted and require_accepted:
            excluded.append(candidate_id)
            continue
        if measurement is None:
            excluded.append(candidate_id)
            continue
        if measurement.candidate_id != candidate_id:
            raise EvolutionError("measurement candidate identity mismatch")
        points.append(ParetoPoint(
            candidate_id=candidate_id,
            graph_fingerprint=proposal.graph.fingerprint,
            accuracy_ppm=report.accuracy_ppm,
            component_count=len(proposal.graph.components),
            connection_count=len(proposal.graph.connections),
            graph_artifact_bytes=len(proposal.graph.serialize()),
            latency_ns=measurement.latency_ns,
            peak_memory_bytes=measurement.peak_memory_bytes,
            information_retained_ppm=measurement.information_retained_ppm,
            recovery_cost_bytes=measurement.recovery_cost_bytes,
            measurement_fingerprint=measurement.fingerprint,
        ))

    frontier = []
    dominated_ids = []
    for point in points:
        if any(dominates(other, point) for other in points if other.candidate_id != point.candidate_id):
            dominated_ids.append(point.candidate_id)
        else:
            frontier.append(point)
    frontier.sort(key=lambda item: (item.objectives(), item.candidate_id))
    body = {
        "schema": "tempsynth.pareto-frontier.v1",
        "points": [item.to_dict() for item in frontier],
        "dominated_candidate_ids": sorted(dominated_ids),
        "excluded_candidate_ids": sorted(excluded),
    }
    return ParetoFrontier(
        schema=body["schema"],
        points=tuple(frontier),
        dominated_candidate_ids=tuple(body["dominated_candidate_ids"]),
        excluded_candidate_ids=tuple(body["excluded_candidate_ids"]),
        frontier_digest=digest(body),
    )


__all__ = [
    "EvolutionError", "AddComponent", "RemoveComponent", "RewireConnection",
    "ResourceMeasurement", "ParetoPoint", "ParetoFrontier", "dominates",
    "apply_structural_mutations", "build_pareto_frontier",
]
