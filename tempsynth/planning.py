"""Bounded search over trusted typed interpreter operations.

Search composes registered operation specifications only. It never imports,
executes, or evaluates code discovered in external source material.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from .external import (
    ExternalIOError, Interpretation, InterpreterRegistry, SourceSnapshot,
    interpret, value_digest,
)


_HEX = re.compile(r"[0-9a-f]{64}\\Z")


class InterpreterPlanningError(ExternalIOError):
    """A composition query or planned execution violates its contract."""


@dataclass(frozen=True)
class InterpreterPlan:
    start_kind: str
    end_kind: str
    steps: tuple[tuple[str, str], ...]
    registry_fingerprint: str

    def __post_init__(self) -> None:
        for label, value in (
            ("start_kind", self.start_kind),
            ("end_kind", self.end_kind),
            ("registry_fingerprint", self.registry_fingerprint),
        ):
            if not isinstance(value, str) or not value.strip():
                raise InterpreterPlanningError(f"{label} must be non-empty text")
        if _HEX.fullmatch(self.registry_fingerprint) is None:
            raise InterpreterPlanningError("registry_fingerprint must be SHA-256 hex")
        if not isinstance(self.steps, (tuple, list)) or not self.steps:
            raise InterpreterPlanningError("an interpreter plan requires at least one step")
        normalized = []
        for item in self.steps:
            if (not isinstance(item, (tuple, list)) or len(item) != 2 or
                    not all(isinstance(part, str) and part for part in item) or
                    _HEX.fullmatch(item[1]) is None):
                raise InterpreterPlanningError("each step must bind an ID and SHA-256 spec fingerprint")
            normalized.append((item[0], item[1]))
        if len({item[0] for item in normalized}) != len(normalized):
            raise InterpreterPlanningError("a plan cannot reuse an interpreter")
        object.__setattr__(self, "steps", tuple(normalized))

    def body(self) -> dict:
        return {
            "schema": "tempsynth.interpreter-plan.v1",
            "start_kind": self.start_kind,
            "end_kind": self.end_kind,
            "steps": [{"interpreter_id": key, "spec_fingerprint": fp}
                      for key, fp in self.steps],
            "registry_fingerprint": self.registry_fingerprint,
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.body())

    def to_dict(self) -> dict:
        return {**self.body(), "plan_fingerprint": self.fingerprint}


@dataclass(frozen=True)
class InterpreterPlanSearch:
    start_kind: str
    target_kind: str
    registry_fingerprint: str
    plans: tuple[InterpreterPlan, ...]
    expansions: int
    truncated: bool

    def __post_init__(self) -> None:
        if not self.plans:
            raise InterpreterPlanningError("search result must contain at least one plan")
        if any(not isinstance(item, InterpreterPlan) for item in self.plans):
            raise InterpreterPlanningError("plans must be InterpreterPlan values")
        object.__setattr__(self, "plans", tuple(self.plans))

    def body(self) -> dict:
        return {
            "schema": "tempsynth.interpreter-plan-search.v1",
            "start_kind": self.start_kind,
            "target_kind": self.target_kind,
            "registry_fingerprint": self.registry_fingerprint,
            "expansions": self.expansions,
            "truncated": self.truncated,
            "plans": [item.to_dict() for item in self.plans],
        }

    @property
    def fingerprint(self) -> str:
        return value_digest(self.body())

    def to_dict(self) -> dict:
        return {**self.body(), "search_fingerprint": self.fingerprint}


def search_interpreter_plans(
    registry: InterpreterRegistry,
    start_kind: str,
    target_kind: str,
    *,
    max_depth: int = 6,
    max_plans: int = 32,
    max_expansions: int = 512,
    allowed_interpreters: Sequence[str] | None = None,
) -> InterpreterPlanSearch:
    """Enumerate deterministic bounded paths through trusted typed operations."""
    if not isinstance(registry, InterpreterRegistry):
        raise InterpreterPlanningError("registry must be an InterpreterRegistry")
    for label, value in (("start_kind", start_kind), ("target_kind", target_kind)):
        if not isinstance(value, str) or not value.strip():
            raise InterpreterPlanningError(f"{label} must be non-empty text")
    if start_kind == target_kind:
        raise InterpreterPlanningError("start and target kinds must differ")
    for label, value, maximum in (
        ("max_depth", max_depth, 16),
        ("max_plans", max_plans, 128),
        ("max_expansions", max_expansions, 4096),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
            raise InterpreterPlanningError(f"{label} must be in [1, {maximum}]")

    specs = registry.specifications()
    # The first planner version composes only operations whose configuration is explicit and empty.
    specs = tuple(item for item in specs if item.config_contract == "empty")
    if allowed_interpreters is not None:
        if (not isinstance(allowed_interpreters, (tuple, list)) or
                any(not isinstance(item, str) or not item for item in allowed_interpreters)):
            raise InterpreterPlanningError("allowed_interpreters must be interpreter IDs")
        if len(set(allowed_interpreters)) != len(allowed_interpreters):
            raise InterpreterPlanningError("allowed interpreter IDs must be unique")
        allowed = set(allowed_interpreters)
        unknown = allowed - {item.interpreter_id for item in specs}
        if unknown:
            raise InterpreterPlanningError(f"unknown allowed interpreters: {sorted(unknown)}")
        specs = tuple(item for item in specs if item.interpreter_id in allowed)

    registry_fingerprint = registry.fingerprint
    plans: list[InterpreterPlan] = []
    expansions = 0
    truncated = False

    def walk(kind: str, steps: tuple[tuple[str, str], ...], used: frozenset[str]) -> None:
        nonlocal expansions, truncated
        if kind == target_kind and steps:
            if len(plans) >= max_plans:
                truncated = True
                return
            plans.append(InterpreterPlan(
                start_kind, target_kind, steps, registry_fingerprint,
            ))
            return
        if len(steps) >= max_depth or truncated:
            return
        for spec in specs:
            if spec.input_kind != kind or spec.interpreter_id in used:
                continue
            if expansions >= max_expansions:
                truncated = True
                return
            expansions += 1
            walk(
                spec.output_kind,
                steps + ((spec.interpreter_id, spec.fingerprint),),
                used | {spec.interpreter_id},
            )
            if truncated:
                return

    walk(start_kind, (), frozenset())
    plans.sort(key=lambda item: (len(item.steps), tuple(step[0] for step in item.steps)))
    if not plans:
        raise InterpreterPlanningError(
            f"no registered interpreter path from {start_kind} to {target_kind}"
        )
    return InterpreterPlanSearch(
        start_kind, target_kind, registry_fingerprint,
        tuple(plans), expansions, truncated,
    )


def execute_interpreter_plan(
    snapshot: SourceSnapshot,
    plan: InterpreterPlan,
    registry: InterpreterRegistry,
) -> Interpretation:
    """Execute only the exact trusted registry snapshot used to construct a plan."""
    if not isinstance(snapshot, SourceSnapshot) or not isinstance(plan, InterpreterPlan):
        raise InterpreterPlanningError("snapshot and InterpreterPlan are required")
    if not isinstance(registry, InterpreterRegistry):
        raise InterpreterPlanningError("registry must be an InterpreterRegistry")
    if plan.registry_fingerprint != registry.fingerprint:
        raise InterpreterPlanningError("interpreter registry changed after planning")
    if plan.start_kind != "bytes":
        raise InterpreterPlanningError("SourceSnapshot execution must begin with bytes")
    chain = []
    current_kind = plan.start_kind
    for interpreter_id, expected_fingerprint in plan.steps:
        spec, _ = registry.resolve(interpreter_id)
        if spec.fingerprint != expected_fingerprint or spec.input_kind != current_kind:
            raise InterpreterPlanningError("planned operation contract no longer matches registry")
        chain.append((interpreter_id, {}))
        current_kind = spec.output_kind
    if current_kind != plan.end_kind:
        raise InterpreterPlanningError("planned path does not terminate at declared output kind")
    return interpret(snapshot, tuple(chain), registry)


__all__ = [
    "InterpreterPlanningError", "InterpreterPlan", "InterpreterPlanSearch",
    "search_interpreter_plans", "execute_interpreter_plan",
]
