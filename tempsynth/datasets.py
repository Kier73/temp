"""Source/Ground/Intention-bound train, validation and challenge partitions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .composition import ExecutionContext, canonical_bytes, digest
from .synthesis import (
    CandidateProposal, CandidateReport, SynthesisError, SynthesisLab, SynthesisPolicy,
    ExperimentCase,
)


class DatasetError(ValueError):
    """Invalid partitioned experiment dataset or evaluation lineage."""


_PURPOSES = ("train", "validation", "challenge")


@dataclass(frozen=True)
class DatasetPartition:
    partition_id: str
    purpose: str
    context: ExecutionContext
    cases: tuple[ExperimentCase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.partition_id, str) or not self.partition_id.strip():
            raise DatasetError("partition_id must be non-empty text")
        if self.purpose not in _PURPOSES:
            raise DatasetError(f"purpose must be one of {_PURPOSES}")
        if not isinstance(self.context, ExecutionContext):
            raise DatasetError("partition requires a source/Ground/Intention ExecutionContext")
        if not self.context.source_refs:
            raise DatasetError("each partition must bind at least one immutable source reference")
        if not isinstance(self.cases, (tuple, list)) or not self.cases:
            raise DatasetError("each partition must contain at least one case")
        if any(not isinstance(case, ExperimentCase) for case in self.cases):
            raise DatasetError("partition cases must be ExperimentCase values")
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise DatasetError("case IDs must be unique within a partition")
        object.__setattr__(self, "cases", tuple(self.cases))

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.dataset-partition.v1",
            "partition_id": self.partition_id,
            "purpose": self.purpose,
            "context": self.context.to_dict(),
            "context_digest": self.context.fingerprint,
            "cases": [case.to_dict() for case in self.cases],
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.body())


@dataclass(frozen=True)
class ExperimentDataset:
    train: DatasetPartition
    validation: DatasetPartition
    challenge: DatasetPartition

    def __post_init__(self) -> None:
        parts = (self.train, self.validation, self.challenge)
        if any(not isinstance(part, DatasetPartition) for part in parts):
            raise DatasetError("train, validation and challenge must be DatasetPartition values")
        if tuple(part.purpose for part in parts) != _PURPOSES:
            raise DatasetError("partitions must be supplied in train, validation, challenge order")
        if len({part.partition_id for part in parts}) != 3:
            raise DatasetError("partition IDs must be unique")

        # All partitions must describe the same Ground and Intention. Sources
        # may differ, because split membership is itself source provenance.
        first = self.train.context
        for part in (self.validation, self.challenge):
            context = part.context
            if canonical_bytes(dict(context.ground)) != canonical_bytes(dict(first.ground)):
                raise DatasetError("all partitions must bind the same Ground identity")
            if canonical_bytes(dict(context.intention)) != canonical_bytes(dict(first.intention)):
                raise DatasetError("all partitions must bind the same Intention identity")

        seen_ids: dict[str, str] = {}
        seen_inputs: dict[str, str] = {}
        for part in parts:
            for case in part.cases:
                prior = seen_ids.get(case.case_id)
                if prior is not None:
                    raise DatasetError(
                        f"case ID leakage across {prior} and {part.purpose}: {case.case_id}"
                    )
                seen_ids[case.case_id] = part.purpose
                input_digest = digest(case.external_inputs)
                prior = seen_inputs.get(input_digest)
                if prior is not None:
                    raise DatasetError(
                        f"identical input leakage across {prior} and {part.purpose}: {case.case_id}"
                    )
                seen_inputs[input_digest] = part.purpose

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.experiment-dataset.v1",
            "partitions": {
                "train": self.train.body(),
                "validation": self.validation.body(),
                "challenge": self.challenge.body(),
            },
        }

    @property
    def fingerprint(self) -> str:
        return digest(self.body())


@dataclass(frozen=True)
class PartitionedCandidateReport:
    candidate_id: str
    candidate_fingerprint: str
    train_accuracy_ppm: int
    validation_accuracy_ppm: int
    challenge_accuracy_ppm: int
    validation_critical_failures: int
    challenge_critical_failures: int
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_fingerprint": self.candidate_fingerprint,
            "train_accuracy_ppm": self.train_accuracy_ppm,
            "validation_accuracy_ppm": self.validation_accuracy_ppm,
            "challenge_accuracy_ppm": self.challenge_accuracy_ppm,
            "validation_critical_failures": self.validation_critical_failures,
            "challenge_critical_failures": self.challenge_critical_failures,
            "accepted": self.accepted,
            "rejection_reasons": list(self.rejection_reasons),
        }


@dataclass(frozen=True)
class PartitionedSynthesisRun:
    dataset_digest: str
    oracle_id: str
    oracle_version: str
    policy: SynthesisPolicy
    train_run: Any
    validation_run: Any
    challenge_run: Any
    candidates: tuple[PartitionedCandidateReport, ...]
    promoted_candidate_id: str | None
    run_digest: str

    def body(self) -> dict[str, Any]:
        return {
            "schema": "tempsynth.partitioned-synthesis-run.v1",
            "dataset_digest": self.dataset_digest,
            "oracle_id": self.oracle_id,
            "oracle_version": self.oracle_version,
            "policy": self.policy.to_dict(),
            "train_run_digest": self.train_run.run_digest,
            "validation_run_digest": self.validation_run.run_digest,
            "challenge_run_digest": self.challenge_run.run_digest,
            "candidates": [item.to_dict() for item in self.candidates],
            "promoted_candidate_id": self.promoted_candidate_id,
        }

    def verify(self) -> bool:
        return (
            self.train_run.verify()
            and self.validation_run.verify()
            and self.challenge_run.verify()
            and self.run_digest == digest(self.body())
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.body(), "run_digest": self.run_digest}


class PartitionedSynthesisLab:
    """Train is diagnostic; validation and challenge jointly gate admission."""

    def __init__(self, lab: SynthesisLab) -> None:
        if not isinstance(lab, SynthesisLab):
            raise DatasetError("lab must be a SynthesisLab")
        self.lab = lab

    def run(
        self,
        task_id: str,
        dataset: ExperimentDataset,
        proposals: Sequence[CandidateProposal],
        *,
        policy: SynthesisPolicy | None = None,
        baseline: CandidateProposal | None = None,
    ) -> PartitionedSynthesisRun:
        if not isinstance(dataset, ExperimentDataset):
            raise DatasetError("dataset must be an ExperimentDataset")
        if not isinstance(proposals, (tuple, list)) or not proposals:
            raise DatasetError("at least one CandidateProposal is required")
        policy = policy or SynthesisPolicy()
        if not isinstance(policy, SynthesisPolicy):
            raise DatasetError("policy must be a SynthesisPolicy")

        # Training metrics are retained for diagnosis but do not determine
        # promotion. The held-out validation and challenge partitions do.
        train_policy = SynthesisPolicy(
            min_accuracy_ppm=0,
            max_critical_failures=max(policy.max_critical_failures, len(dataset.train.cases)),
            min_improvement_ppm=0,
            max_components=policy.max_components,
            max_result_bytes=policy.max_result_bytes,
        )
        train_run = self.lab.run(
            f"{task_id}:train", dataset.train.cases, proposals,
            policy=train_policy, context=dataset.train.context,
        )
        validation_run = self.lab.run(
            f"{task_id}:validation", dataset.validation.cases, proposals,
            policy=policy, baseline=baseline, context=dataset.validation.context,
        )
        challenge_run = self.lab.run(
            f"{task_id}:challenge", dataset.challenge.cases, proposals,
            policy=policy, baseline=baseline, context=dataset.challenge.context,
        )

        train_reports = {item.candidate_id: item for item in train_run.reports}
        validation_reports = {item.candidate_id: item for item in validation_run.reports}
        challenge_reports = {item.candidate_id: item for item in challenge_run.reports}
        if not (
            set(train_reports) == set(validation_reports) == set(challenge_reports)
        ):
            raise DatasetError("candidate sets changed between partition evaluations")

        combined = []
        for candidate_id in sorted(train_reports):
            train = train_reports[candidate_id]
            validation = validation_reports[candidate_id]
            challenge = challenge_reports[candidate_id]
            if not (
                train.candidate_fingerprint
                == validation.candidate_fingerprint
                == challenge.candidate_fingerprint
            ):
                raise DatasetError("candidate identity changed between partitions")
            reasons = []
            if not validation.accepted:
                reasons.extend(f"validation:{item}" for item in validation.rejection_reasons)
            if not challenge.accepted:
                reasons.extend(f"challenge:{item}" for item in challenge.rejection_reasons)
            combined.append(PartitionedCandidateReport(
                candidate_id=candidate_id,
                candidate_fingerprint=train.candidate_fingerprint,
                train_accuracy_ppm=train.accuracy_ppm,
                validation_accuracy_ppm=validation.accuracy_ppm,
                challenge_accuracy_ppm=challenge.accuracy_ppm,
                validation_critical_failures=validation.critical_failures,
                challenge_critical_failures=challenge.critical_failures,
                accepted=not reasons,
                rejection_reasons=tuple(reasons),
            ))

        proposal_map = {item.candidate_id: item for item in proposals}
        eligible = [item for item in combined if item.accepted]
        eligible.sort(key=lambda item: (
            -item.validation_accuracy_ppm,
            -item.challenge_accuracy_ppm,
            len(proposal_map[item.candidate_id].graph.components),
            len(proposal_map[item.candidate_id].graph.connections),
            proposal_map[item.candidate_id].graph.fingerprint,
            item.candidate_id,
        ))
        promoted = eligible[0].candidate_id if eligible else None

        provisional = PartitionedSynthesisRun(
            dataset_digest=dataset.fingerprint,
            oracle_id=self.lab.oracle_id,
            oracle_version=self.lab.oracle_version,
            policy=policy,
            train_run=train_run,
            validation_run=validation_run,
            challenge_run=challenge_run,
            candidates=tuple(combined),
            promoted_candidate_id=promoted,
            run_digest="",
        )
        return PartitionedSynthesisRun(
            dataset_digest=provisional.dataset_digest,
            oracle_id=provisional.oracle_id,
            oracle_version=provisional.oracle_version,
            policy=provisional.policy,
            train_run=provisional.train_run,
            validation_run=provisional.validation_run,
            challenge_run=provisional.challenge_run,
            candidates=provisional.candidates,
            promoted_candidate_id=provisional.promoted_candidate_id,
            run_digest=digest(provisional.body()),
        )


__all__ = [
    "DatasetError", "DatasetPartition", "ExperimentDataset",
    "PartitionedCandidateReport", "PartitionedSynthesisRun",
    "PartitionedSynthesisLab",
]
