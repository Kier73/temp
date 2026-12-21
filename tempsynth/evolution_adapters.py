"""Reusable adapters connecting observer evidence and mutation recipes to CEGIS.

These adapters orchestrate existing verified primitives; they do not infer
causality, generate executable code, or replace the independent oracle.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from .cegis import Counterexample
from .composition import ExecutionContext
from .partial_observer import partial_observer_challenge_partition
from .recipes import DeterministicMutationPlanner
from .synthesis import CandidateProposal, CandidateReport, ExperimentCase


class EvolutionAdapterError(ValueError):
    """Invalid CEGIS adapter configuration or invocation."""


class RecipeProposalSource:
    """Adapt a deterministic mutation planner to the CEGIS proposal callback."""

    def __init__(self, planner: DeterministicMutationPlanner, *, max_mutations_per_recipe: int = 16):
        if not isinstance(planner, DeterministicMutationPlanner):
            raise EvolutionAdapterError("planner must be a DeterministicMutationPlanner")
        if not isinstance(max_mutations_per_recipe, int) or isinstance(max_mutations_per_recipe, bool) or not 1 <= max_mutations_per_recipe <= 128:
            raise EvolutionAdapterError("max_mutations_per_recipe must be in [1, 128]")
        self.planner = planner
        self.max_mutations_per_recipe = max_mutations_per_recipe

    def __call__(
        self,
        parent: CandidateProposal,
        counterexamples: tuple[Counterexample, ...],
        round_index: int,
    ) -> tuple[CandidateProposal, ...]:
        if not isinstance(parent, CandidateProposal):
            raise EvolutionAdapterError("parent must be a CandidateProposal")
        if not isinstance(round_index, int) or isinstance(round_index, bool) or round_index < 1:
            raise EvolutionAdapterError("recipe source is only valid after the initial round")
        return self.planner.propose(
            parent, counterexamples,
            max_mutations_per_recipe=self.max_mutations_per_recipe,
        )


class ObserverChallengeSource:
    """Adapt declared finite-observer systems into candidate-specific CEGIS cases.

    Every generated case is bound to the supplied ExecutionContext through the
    CEGIS run. Candidate-specific IDs permit multiple proposals to challenge
    against the same observer system without colliding in a round.
    """

    def __init__(
        self,
        context: ExecutionContext,
        systems: Sequence[Mapping],
        *,
        max_cases_per_candidate: int = 256,
    ):
        if not isinstance(context, ExecutionContext):
            raise EvolutionAdapterError("context must be an ExecutionContext")
        if not isinstance(systems, (tuple, list)) or not systems:
            raise EvolutionAdapterError("systems must be a non-empty sequence")
        if not isinstance(max_cases_per_candidate, int) or isinstance(max_cases_per_candidate, bool) or not 1 <= max_cases_per_candidate <= 2048:
            raise EvolutionAdapterError("max_cases_per_candidate must be in [1, 2048]")
        self.context = context
        self.systems = tuple(systems)
        self.max_cases_per_candidate = max_cases_per_candidate

    def __call__(
        self,
        proposal: CandidateProposal,
        report: CandidateReport,
        round_index: int,
    ) -> tuple[ExperimentCase, ...]:
        if not isinstance(proposal, CandidateProposal) or not isinstance(report, CandidateReport):
            raise EvolutionAdapterError("proposal and report have invalid types")
        if proposal.candidate_id != report.candidate_id:
            raise EvolutionAdapterError("candidate report does not belong to proposal")
        if not isinstance(round_index, int) or isinstance(round_index, bool) or round_index < 0:
            raise EvolutionAdapterError("round_index must be non-negative")
        cases = []
        for index, system in enumerate(self.systems):
            partition = partial_observer_challenge_partition(
                f"observer-{index}-{proposal.candidate_id}", self.context, system,
            )
            for case in partition.cases:
                cases.append(replace(
                    case,
                    case_id=f"r{round_index}:{proposal.candidate_id}:{case.case_id}",
                ))
                if len(cases) > self.max_cases_per_candidate:
                    raise EvolutionAdapterError("observer challenge case budget exceeded")
        return tuple(cases)


__all__ = [
    "EvolutionAdapterError", "RecipeProposalSource", "ObserverChallengeSource",
]
