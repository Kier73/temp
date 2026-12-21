"""Bounded counterexample-guided structural evolution.

The controller orchestrates externally supplied declarative proposal and
challenge generators. It never executes model-generated code and never treats
a candidate's own output as its reference oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .composition import ExecutionContext, digest
from .synthesis import (
    CandidateProposal, CandidateReport, ExperimentCase, SynthesisLab,
    SynthesisPolicy, SynthesisRun,
)


class CEGISError(ValueError):
    """Invalid counterexample-guided evolution configuration or trace."""


@dataclass(frozen=True)
class Counterexample:
    candidate_id: str
    candidate_fingerprint: str
    case_id: str
    input_digest: str
    reference_digest: str
    observed_digest: str | None
    critical: bool
    round_index: int

    def to_dict(self):
        return {
            "candidate_id": self.candidate_id,
            "candidate_fingerprint": self.candidate_fingerprint,
            "case_id": self.case_id,
            "input_digest": self.input_digest,
            "reference_digest": self.reference_digest,
            "observed_digest": self.observed_digest,
            "critical": self.critical,
            "round_index": self.round_index,
        }


@dataclass(frozen=True)
class EvolutionRound:
    round_index: int
    parent_fingerprint: str
    proposals: tuple[CandidateProposal, ...]
    run: SynthesisRun
    counterexamples: tuple[Counterexample, ...]

    def to_dict(self):
        return {
            "round_index": self.round_index,
            "parent_fingerprint": self.parent_fingerprint,
            "candidate_ids": [item.candidate_id for item in self.proposals],
            "run_digest": self.run.run_digest,
            "counterexamples": [item.to_dict() for item in self.counterexamples],
        }


@dataclass(frozen=True)
class CEGISRun:
    schema: str
    task_id: str
    oracle_id: str
    oracle_version: str
    initial_candidate_fingerprint: str
    rounds: tuple[EvolutionRound, ...]
    accepted_candidate_id: str | None
    termination_reason: str
    trace_digest: str

    def body(self):
        return {
            "schema": self.schema,
            "task_id": self.task_id,
            "oracle_id": self.oracle_id,
            "oracle_version": self.oracle_version,
            "initial_candidate_fingerprint": self.initial_candidate_fingerprint,
            "rounds": [item.to_dict() for item in self.rounds],
            "accepted_candidate_id": self.accepted_candidate_id,
            "termination_reason": self.termination_reason,
        }

    def verify(self):
        if self.trace_digest != digest(self.body()):
            return False
        return all(item.run.verify() for item in self.rounds)

    def to_dict(self):
        return {**self.body(), "trace_digest": self.trace_digest}


ProposalGenerator = Callable[[CandidateProposal, tuple[Counterexample, ...], int], Sequence[CandidateProposal]]
ChallengeGenerator = Callable[[CandidateProposal, CandidateReport, int], Sequence[ExperimentCase]]


class CounterexampleGuidedEvolution:
    """Finite CEGIS loop over immutable graph proposals and independent oracles."""

    def __init__(
        self,
        lab: SynthesisLab,
        proposal_generator: ProposalGenerator,
        challenge_generator: ChallengeGenerator,
        *,
        max_rounds: int = 4,
        max_candidates_per_round: int = 16,
        max_total_cases: int = 512,
    ):
        if not isinstance(lab, SynthesisLab):
            raise CEGISError("lab must be a SynthesisLab")
        if not callable(proposal_generator) or not callable(challenge_generator):
            raise CEGISError("proposal and challenge generators must be callable")
        for name, value, maximum in (
            ("max_rounds", max_rounds, 32),
            ("max_candidates_per_round", max_candidates_per_round, 128),
            ("max_total_cases", max_total_cases, 10000),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
                raise CEGISError(f"{name} must be an integer in [1, {maximum}]")
        self.lab = lab
        self.proposal_generator = proposal_generator
        self.challenge_generator = challenge_generator
        self.max_rounds = max_rounds
        self.max_candidates_per_round = max_candidates_per_round
        self.max_total_cases = max_total_cases

    def run(
        self,
        task_id: str,
        initial: CandidateProposal,
        initial_cases: Sequence[ExperimentCase],
        *,
        policy: SynthesisPolicy | None = None,
        context: ExecutionContext | None = None,
    ) -> CEGISRun:
        if not isinstance(initial, CandidateProposal):
            raise CEGISError("initial must be a CandidateProposal")
        cases = tuple(initial_cases)
        if not cases or any(not isinstance(item, ExperimentCase) for item in cases):
            raise CEGISError("initial_cases must contain ExperimentCase values")
        if len({item.case_id for item in cases}) != len(cases):
            raise CEGISError("initial case IDs must be unique")
        policy = policy or SynthesisPolicy()
        parent = initial
        history = []
        archive = []
        total_cases = len(cases)
        accepted = None
        termination = "round_budget_exhausted"

        for round_index in range(self.max_rounds):
            if round_index == 0:
                proposals = (parent,)
            else:
                proposals = tuple(self.proposal_generator(
                    parent, tuple(archive), round_index
                ))
                if not proposals:
                    termination = "proposal_generator_exhausted"
                    break
                if len(proposals) > self.max_candidates_per_round:
                    raise CEGISError("candidate budget exceeded")
            if any(not isinstance(item, CandidateProposal) for item in proposals):
                raise CEGISError("proposal generator returned a non-proposal")
            ids = [item.candidate_id for item in proposals]
            if len(ids) != len(set(ids)):
                raise CEGISError("candidate IDs must be unique within a round")
            if round_index > 0:
                if any(item.graph.fingerprint == parent.graph.fingerprint for item in proposals):
                    raise CEGISError("evolution round must not resubmit its parent graph")
                if any(
                    item.parent_graph_fingerprint != parent.graph.fingerprint
                    for item in proposals
                ):
                    raise CEGISError("every child must bind the current parent graph fingerprint")
            elif proposals[0].fingerprint != initial.fingerprint:
                raise CEGISError("initial round must evaluate the exact initial proposal")

            run = self.lab.run(
                task_id, cases, proposals, policy=policy, context=context
            )
            if not run.verify():
                raise CEGISError("synthesis run receipt failed verification")
            round_failures = []
            for report in run.reports:
                for receipt in report.cases:
                    if not receipt.correct:
                        failure = Counterexample(
                            candidate_id=report.candidate_id,
                            candidate_fingerprint=report.candidate_fingerprint,
                            case_id=receipt.case_id,
                            input_digest=receipt.input_digest,
                            reference_digest=receipt.reference_digest,
                            observed_digest=receipt.observed_digest,
                            critical=receipt.critical,
                            round_index=round_index,
                        )
                        round_failures.append(failure)
                        archive.append(failure)

            history.append(EvolutionRound(
                round_index=round_index,
                parent_fingerprint=parent.graph.fingerprint,
                proposals=proposals,
                run=run,
                counterexamples=tuple(round_failures),
            ))
            if run.promoted_candidate_id is not None:
                accepted = run.promoted_candidate_id
                termination = "candidate_accepted"
                break

            # Expand the test set only from explicit adversarial challenge
            # generation. New cases are still checked by the independent oracle.
            generated = []
            for proposal in proposals:
                report = next(item for item in run.reports if item.candidate_id == proposal.candidate_id)
                generated.extend(self.challenge_generator(proposal, report, round_index))
            generated = tuple(generated)
            if any(not isinstance(item, ExperimentCase) for item in generated):
                raise CEGISError("challenge generator returned a non-case")
            known = {item.case_id for item in cases}
            fresh = tuple(item for item in generated if item.case_id not in known)
            if len({item.case_id for item in fresh}) != len(fresh):
                raise CEGISError("challenge generator produced duplicate case IDs")
            if total_cases + len(fresh) > self.max_total_cases:
                termination = "case_budget_exhausted"
                break
            total_cases += len(fresh)
            cases = cases + fresh
            # Continue from the best deterministic report, not an unverified
            # candidate. Ranking prioritizes accuracy, then smaller graphs.
            ranked = sorted(
                zip(proposals, run.reports),
                key=lambda pair: (
                    -pair[1].accuracy_ppm,
                    pair[1].critical_failures,
                    len(pair[0].graph.components),
                    len(pair[0].graph.connections),
                    pair[0].graph.fingerprint,
                    pair[0].candidate_id,
                ),
            )
            parent = ranked[0][0]

        provisional = CEGISRun(
            schema="tempsynth.cegis-run.v1",
            task_id=task_id,
            oracle_id=self.lab.oracle_id,
            oracle_version=self.lab.oracle_version,
            initial_candidate_fingerprint=initial.fingerprint,
            rounds=tuple(history),
            accepted_candidate_id=accepted,
            termination_reason=termination,
            trace_digest="",
        )
        return CEGISRun(
            schema=provisional.schema,
            task_id=provisional.task_id,
            oracle_id=provisional.oracle_id,
            oracle_version=provisional.oracle_version,
            initial_candidate_fingerprint=provisional.initial_candidate_fingerprint,
            rounds=provisional.rounds,
            accepted_candidate_id=provisional.accepted_candidate_id,
            termination_reason=provisional.termination_reason,
            trace_digest=digest(provisional.body()),
        )


__all__ = [
    "CEGISError", "Counterexample", "EvolutionRound", "CEGISRun",
    "CounterexampleGuidedEvolution",
]
