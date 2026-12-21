"""Deterministic, evidence-gated synthesis of manually proposed model graphs.

This module orchestrates distinct Architect/Builder/Adversary/Verifier/
Evaluator/Curator responsibilities. It does not train parameters or execute
model-generated code. Proposals are explicit ModelGraph artifacts; the
independent reference is supplied by the experiment owner.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Mapping, Sequence

from .composition import (
    CompositionError,
    ExecutionContext,
    EvaluatorRegistry,
    ModelGraph,
    canonical_bytes,
    digest,
)


class SynthesisError(ValueError):
    """Invalid synthesis proposal, task, policy, or experiment."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SynthesisError(f"{label} must be non-empty text")
    return value


def _positive_int(value: Any, label: str, *, allow_zero: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SynthesisError(f"{label} must be an integer")
    if value < (0 if allow_zero else 1):
        raise SynthesisError(f"{label} is outside its allowed range")
    return value


@dataclass(frozen=True)
class ExperimentCase:
    """A source/task-bound input fixture; expected output comes from the oracle."""

    case_id: str
    external_inputs: Mapping[str, Mapping[str, Any]]
    weight: int = 1
    critical: bool = False

    def __post_init__(self) -> None:
        _text(self.case_id, "case_id")
        _positive_int(self.weight, "case weight")
        if type(self.critical) is not bool:
            raise SynthesisError("critical must be a boolean")
        if not isinstance(self.external_inputs, Mapping):
            raise SynthesisError("external_inputs must be an object")
        try:
            normalized = json.loads(canonical_bytes(self.external_inputs))
        except CompositionError as exc:
            raise SynthesisError(f"invalid case inputs: {exc}") from exc
        if not isinstance(normalized, dict):
            raise SynthesisError("external_inputs must be an object")
        for component_id, ports in normalized.items():
            if not isinstance(component_id, str) or not isinstance(ports, dict):
                raise SynthesisError("case inputs must map component IDs to port objects")
        object.__setattr__(self, "external_inputs", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "external_inputs": self.external_inputs,
            "weight": self.weight,
            "critical": self.critical,
        }


@dataclass(frozen=True)
class CandidateProposal:
    """An Architect's explicit graph proposal; no implicit parameter mutation."""

    candidate_id: str
    graph: ModelGraph
    output_component: str
    rationale: str
    parent_graph_fingerprint: str | None = None

    def __post_init__(self) -> None:
        _text(self.candidate_id, "candidate_id")
        _text(self.output_component, "output_component")
        _text(self.rationale, "rationale")
        if not isinstance(self.graph, ModelGraph):
            raise SynthesisError("candidate graph must be a ModelGraph")
        component_ids = {item["component_id"] for item in self.graph.manifest()["components"]}
        if self.output_component not in component_ids:
            raise SynthesisError("candidate output_component is not in its graph")
        if self.parent_graph_fingerprint is not None and (
            not isinstance(self.parent_graph_fingerprint, str)
            or len(self.parent_graph_fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in self.parent_graph_fingerprint)
        ):
            raise SynthesisError("parent_graph_fingerprint must be lowercase SHA-256 hex")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "graph_fingerprint": self.graph.fingerprint,
            "graph": self.graph.manifest(),
            "output_component": self.output_component,
            "rationale": self.rationale,
            "parent_graph_fingerprint": self.parent_graph_fingerprint,
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.to_dict())


@dataclass(frozen=True)
class SynthesisPolicy:
    min_accuracy_ppm: int = 1_000_000
    max_critical_failures: int = 0
    min_improvement_ppm: int = 0
    max_components: int = 256
    max_result_bytes: int = 1_000_000

    def __post_init__(self) -> None:
        for name in ("min_accuracy_ppm", "max_critical_failures", "min_improvement_ppm"):
            _positive_int(getattr(self, name), name, allow_zero=True)
        if self.min_accuracy_ppm > 1_000_000 or self.min_improvement_ppm > 1_000_000:
            raise SynthesisError("accuracy thresholds cannot exceed 1,000,000 ppm")
        _positive_int(self.max_components, "max_components")
        _positive_int(self.max_result_bytes, "max_result_bytes")

    def to_dict(self) -> dict[str, int]:
        return {
            "min_accuracy_ppm": self.min_accuracy_ppm,
            "max_critical_failures": self.max_critical_failures,
            "min_improvement_ppm": self.min_improvement_ppm,
            "max_components": self.max_components,
            "max_result_bytes": self.max_result_bytes,
        }


@dataclass(frozen=True)
class CaseReceipt:
    case_id: str
    input_digest: str
    reference_digest: str
    observed_digest: str | None
    correct: bool
    critical: bool
    weight: int
    result_bytes: int
    execution_receipt_digest: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "input_digest": self.input_digest,
            "reference_digest": self.reference_digest,
            "observed_digest": self.observed_digest,
            "correct": self.correct,
            "critical": self.critical,
            "weight": self.weight,
            "result_bytes": self.result_bytes,
            "execution_receipt_digest": self.execution_receipt_digest,
            "error": self.error,
        }


@dataclass(frozen=True)
class CandidateReport:
    candidate_id: str
    candidate_fingerprint: str
    graph_fingerprint: str
    output_component: str
    case_count: int
    weighted_correct: int
    weighted_total: int
    accuracy_ppm: int
    critical_failures: int
    component_count: int
    total_result_bytes: int
    cases: tuple[CaseReceipt, ...]
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_fingerprint": self.candidate_fingerprint,
            "graph_fingerprint": self.graph_fingerprint,
            "output_component": self.output_component,
            "case_count": self.case_count,
            "weighted_correct": self.weighted_correct,
            "weighted_total": self.weighted_total,
            "accuracy_ppm": self.accuracy_ppm,
            "critical_failures": self.critical_failures,
            "component_count": self.component_count,
            "total_result_bytes": self.total_result_bytes,
            "cases": [item.to_dict() for item in self.cases],
            "accepted": self.accepted,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class SynthesisRun:
    task_id: str
    oracle_id: str
    oracle_version: str
    context_digest: str | None
    policy: SynthesisPolicy
    baseline: CandidateReport | None
    reports: tuple[CandidateReport, ...]
    promoted_candidate_id: str | None
    run_digest: str

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.synthesis-run.v1",
            "task_id": self.task_id,
            "oracle_id": self.oracle_id,
            "oracle_version": self.oracle_version,
            "context_digest": self.context_digest,
            "policy": self.policy.to_dict(),
            "baseline": self.baseline.to_dict() if self.baseline else None,
            "reports": [item.to_dict() for item in self.reports],
            "promoted_candidate_id": self.promoted_candidate_id,
        }

    def verify(self) -> bool:
        return self.run_digest == digest(self.body())

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "run_digest": self.run_digest}


ReferenceOracle = Callable[[ExperimentCase], Any]


class SynthesisLab:
    """Runs the six-role synthesis protocol with deterministic admission gates."""

    def __init__(
        self,
        evaluators: EvaluatorRegistry,
        reference: ReferenceOracle,
        *,
        oracle_id: str,
        oracle_version: str,
    ) -> None:
        if not isinstance(evaluators, EvaluatorRegistry):
            raise SynthesisError("evaluators must be an EvaluatorRegistry")
        if not callable(reference):
            raise SynthesisError("reference must be a callable independent oracle")
        self.evaluators = evaluators
        self.reference = reference
        self.oracle_id = _text(oracle_id, "oracle_id")
        self.oracle_version = _text(oracle_version, "oracle_version")

    def _evaluate(
        self,
        proposal: CandidateProposal,
        cases: Sequence[ExperimentCase],
        policy: SynthesisPolicy,
        context: ExecutionContext | None,
    ) -> CandidateReport:
        # Builder: deserialize the canonical artifact before admitting execution.
        graph = ModelGraph.deserialize(proposal.graph.serialize())
        if graph.fingerprint != proposal.graph.fingerprint:
            raise SynthesisError("builder round-trip changed graph identity")
        component_count = len(graph.components)
        receipts: list[CaseReceipt] = []
        weighted_correct = 0
        weighted_total = sum(case.weight for case in cases)
        critical_failures = 0
        total_result_bytes = 0

        # Adversary/Verifier/Evaluator: run every declared challenge case and
        # compare against an independent, versioned oracle.
        for case in cases:
            expected = self.reference(case)
            reference_digest = digest(expected)
            observed_digest = None
            execution_receipt_digest = None
            result_bytes = 0
            error = None
            correct = False
            try:
                execution = graph.execute(
                    case.external_inputs,
                    self.evaluators,
                    max_result_bytes=policy.max_result_bytes,
                    context=context,
                )
                observed = execution.outputs[proposal.output_component]
                observed_digest = digest(observed)
                execution_receipt_digest = digest({
                    "graph_fingerprint": execution.graph_fingerprint,
                    "context_digest": execution.context_digest,
                    "receipts": [item.to_dict() for item in execution.receipts],
                })
                result_bytes = execution.result_bytes
                correct = canonical_bytes(observed) == canonical_bytes(expected)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            if correct:
                weighted_correct += case.weight
            if case.critical and not correct:
                critical_failures += 1
            total_result_bytes += result_bytes
            receipts.append(CaseReceipt(
                case_id=case.case_id,
                input_digest=digest(case.external_inputs),
                reference_digest=reference_digest,
                observed_digest=observed_digest,
                correct=correct,
                critical=case.critical,
                weight=case.weight,
                result_bytes=result_bytes,
                execution_receipt_digest=execution_receipt_digest,
                error=error,
            ))

        accuracy_ppm = (weighted_correct * 1_000_000) // weighted_total
        reasons = []
        if component_count > policy.max_components:
            reasons.append("component_count_exceeds_policy")
        if accuracy_ppm < policy.min_accuracy_ppm:
            reasons.append("accuracy_below_threshold")
        if critical_failures > policy.max_critical_failures:
            reasons.append("critical_failure_budget_exceeded")
        return CandidateReport(
            candidate_id=proposal.candidate_id,
            candidate_fingerprint=proposal.fingerprint,
            graph_fingerprint=graph.fingerprint,
            output_component=proposal.output_component,
            case_count=len(cases),
            weighted_correct=weighted_correct,
            weighted_total=weighted_total,
            accuracy_ppm=accuracy_ppm,
            critical_failures=critical_failures,
            component_count=component_count,
            total_result_bytes=total_result_bytes,
            cases=tuple(receipts),
            accepted=not reasons,
            rejection_reasons=tuple(reasons),
        )

    def run(
        self,
        task_id: str,
        cases: Sequence[ExperimentCase],
        proposals: Sequence[CandidateProposal],
        *,
        policy: SynthesisPolicy | None = None,
        baseline: CandidateProposal | None = None,
        context: ExecutionContext | None = None,
    ) -> SynthesisRun:
        _text(task_id, "task_id")
        policy = policy or SynthesisPolicy()
        if not isinstance(policy, SynthesisPolicy):
            raise SynthesisError("policy must be a SynthesisPolicy")
        if context is not None and not isinstance(context, ExecutionContext):
            raise SynthesisError("context must be an ExecutionContext or null")
        cases = tuple(cases)
        proposals = tuple(proposals)
        if not cases:
            raise SynthesisError("at least one experiment case is required")
        if any(not isinstance(case, ExperimentCase) for case in cases):
            raise SynthesisError("all cases must be ExperimentCase values")
        case_ids = [case.case_id for case in cases]
        if len(case_ids) != len(set(case_ids)):
            raise SynthesisError("experiment case IDs must be unique")
        if not proposals:
            raise SynthesisError("at least one candidate proposal is required")
        if any(not isinstance(item, CandidateProposal) for item in proposals):
            raise SynthesisError("all proposals must be CandidateProposal values")
        candidate_ids = [item.candidate_id for item in proposals]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise SynthesisError("candidate IDs must be unique")
        if baseline is not None and not isinstance(baseline, CandidateProposal):
            raise SynthesisError("baseline must be a CandidateProposal or null")

        baseline_report = (
            self._evaluate(baseline, cases, policy, context) if baseline is not None else None
        )
        reports = []
        for proposal in sorted(proposals, key=lambda item: item.candidate_id):
            report = self._evaluate(proposal, cases, policy, context)
            if baseline_report is not None:
                required = baseline_report.accuracy_ppm + policy.min_improvement_ppm
                if report.accuracy_ppm < required:
                    report = CandidateReport(
                        **{
                            **report.__dict__,
                            "accepted": False,
                            "rejection_reasons": report.rejection_reasons + (
                                "insufficient_improvement_over_baseline",
                            ),
                        }
                    )
            reports.append(report)

        # Curator: deterministic ordering, with complexity as the tie-breaker.
        eligible = [item for item in reports if item.accepted]
        eligible.sort(key=lambda item: (
            -item.accuracy_ppm,
            item.component_count,
            item.total_result_bytes,
            item.graph_fingerprint,
            item.candidate_id,
        ))
        promoted = eligible[0].candidate_id if eligible else None
        provisional = SynthesisRun(
            task_id=task_id,
            oracle_id=self.oracle_id,
            oracle_version=self.oracle_version,
            context_digest=context.fingerprint if context is not None else None,
            policy=policy,
            baseline=baseline_report,
            reports=tuple(reports),
            promoted_candidate_id=promoted,
            run_digest="",
        )
        return SynthesisRun(
            task_id=provisional.task_id,
            oracle_id=provisional.oracle_id,
            oracle_version=provisional.oracle_version,
            context_digest=provisional.context_digest,
            policy=provisional.policy,
            baseline=provisional.baseline,
            reports=provisional.reports,
            promoted_candidate_id=provisional.promoted_candidate_id,
            run_digest=digest(provisional.body()),
        )


__all__ = [
    "SynthesisError", "ExperimentCase", "CandidateProposal",
    "SynthesisPolicy", "CaseReceipt", "CandidateReport",
    "SynthesisRun", "SynthesisLab",
]
