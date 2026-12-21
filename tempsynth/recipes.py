"""Deterministic, declared mutation recipes selected by observable failure signatures.

A signature is descriptive, not causal attribution: case receipts do not identify
which component caused an error. Recipe authors explicitly bind signatures to
typed edits; all resulting graphs still pass ModelGraph validation and an
independent SynthesisLab oracle.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Sequence

from .cegis import Counterexample
from .evolution import StructuralMutation, apply_structural_mutations
from .synthesis import CandidateProposal


class RecipeError(ValueError):
    """Invalid failure signature or mutation recipe book."""


@dataclass(frozen=True, order=True)
class FailureSignature:
    critical: bool
    observed_missing: bool

    @classmethod
    def from_counterexample(cls, item: Counterexample) -> "FailureSignature":
        if not isinstance(item, Counterexample):
            raise RecipeError("expected a Counterexample")
        return cls(item.critical, item.observed_digest is None)

    @property
    def key(self) -> str:
        return ("critical" if self.critical else "ordinary") + (
            "-missing-output" if self.observed_missing else "-mismatched-output"
        )


@dataclass(frozen=True)
class MutationRecipe:
    recipe_id: str
    signature: FailureSignature
    mutations: tuple[StructuralMutation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.recipe_id, str) or re.fullmatch(r"[a-z][a-z0-9-]{0,47}", self.recipe_id) is None:
            raise RecipeError("recipe_id must be a lowercase stable identifier")
        if not isinstance(self.signature, FailureSignature):
            raise RecipeError("signature must be a FailureSignature")
        if not isinstance(self.mutations, (tuple, list)) or not self.mutations:
            raise RecipeError("each recipe must declare at least one mutation")
        object.__setattr__(self, "mutations", tuple(self.mutations))


class DeterministicMutationPlanner:
    """Select declared recipes from a counterexample archive; never infer causality."""

    def __init__(self, recipes: Sequence[MutationRecipe], *, max_recipes: int = 16):
        if not isinstance(recipes, (tuple, list)) or any(not isinstance(x, MutationRecipe) for x in recipes):
            raise RecipeError("recipes must be MutationRecipe values")
        if not isinstance(max_recipes, int) or isinstance(max_recipes, bool) or not 1 <= max_recipes <= 128:
            raise RecipeError("max_recipes must be in [1, 128]")
        ids = [item.recipe_id for item in recipes]
        if len(ids) != len(set(ids)):
            raise RecipeError("recipe IDs must be unique")
        if len(recipes) > max_recipes:
            raise RecipeError("recipe book exceeds budget")
        self.recipes = tuple(sorted(recipes, key=lambda item: item.recipe_id))

    def propose(
        self,
        parent: CandidateProposal,
        counterexamples: Iterable[Counterexample],
        *,
        max_mutations_per_recipe: int = 16,
    ) -> tuple[CandidateProposal, ...]:
        if not isinstance(parent, CandidateProposal):
            raise RecipeError("parent must be a CandidateProposal")
        failures = tuple(counterexamples)
        if any(not isinstance(item, Counterexample) for item in failures):
            raise RecipeError("counterexamples must contain Counterexample values")
        signatures = {FailureSignature.from_counterexample(item) for item in failures}
        selected = [item for item in self.recipes if item.signature in signatures]
        proposals = []
        for recipe in selected:
            proposals.extend(apply_structural_mutations(
                parent, recipe.mutations,
                candidate_prefix=f"recipe-{recipe.recipe_id}",
                max_mutations=max_mutations_per_recipe,
            ))
        return tuple(proposals)


__all__ = ["RecipeError", "FailureSignature", "MutationRecipe", "DeterministicMutationPlanner"]
