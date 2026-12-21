"""Deterministic forward-chaining models over typed relational facts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable


class RelationModelError(ValueError):
    """Invalid relational model or inference request."""


class InferenceLimitError(RelationModelError):
    """The declared forward-chaining round limit was exhausted."""


@dataclass(frozen=True, order=True)
class Atom:
    relation: str
    terms: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.relation or not self.terms:
            raise RelationModelError("atoms need a relation and at least one term")
        if any(not isinstance(term, str) or not term for term in self.terms):
            raise RelationModelError("atom terms must be non-empty strings")

    @property
    def is_ground(self) -> bool:
        return not any(term.startswith("$") for term in self.terms)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    premises: tuple[Atom, ...]
    conclusion: Atom

    def __post_init__(self) -> None:
        if not self.rule_id or not self.premises:
            raise RelationModelError("rules need an ID and at least one premise")
        bound = {
            term
            for premise in self.premises
            for term in premise.terms
            if term.startswith("$")
        }
        required = {
            term for term in self.conclusion.terms if term.startswith("$")
        }
        if not required.issubset(bound):
            raise RelationModelError("conclusion contains an unbound variable")


@dataclass(frozen=True)
class Derivation:
    fact: Atom
    rule_id: str
    premises: tuple[Atom, ...]


@dataclass(frozen=True)
class RelationalModel:
    rules: tuple[Rule, ...]
    name: str = "manual-relational-model"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise RelationModelError("model name must not be empty")
        ids = [rule.rule_id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise RelationModelError("rule IDs must be unique")

    def manifest(self) -> dict:
        def atom(a: Atom) -> dict:
            return {"relation": a.relation, "terms": list(a.terms)}
        return {
            "schema": "tempsynth.relational-model.v1",
            "name": self.name,
            "rules": [
                {
                    "rule_id": rule.rule_id,
                    "premises": [atom(a) for a in rule.premises],
                    "conclusion": atom(rule.conclusion),
                }
                for rule in sorted(self.rules, key=lambda item: item.rule_id)
            ],
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _unify(pattern: Atom, fact: Atom, substitution: dict[str, str]):
        if pattern.relation != fact.relation or len(pattern.terms) != len(fact.terms):
            return None
        result = dict(substitution)
        for wanted, actual in zip(pattern.terms, fact.terms):
            if wanted.startswith("$"):
                previous = result.get(wanted)
                if previous is not None and previous != actual:
                    return None
                result[wanted] = actual
            elif wanted != actual:
                return None
        return result

    @staticmethod
    def _instantiate(pattern: Atom, substitution: dict[str, str]) -> Atom:
        terms = tuple(
            substitution[term] if term.startswith("$") else term
            for term in pattern.terms
        )
        return Atom(pattern.relation, terms)

    def infer(
        self, initial_facts: Iterable[Atom], max_rounds: int = 100
    ) -> tuple[tuple[Atom, ...], tuple[Derivation, ...]]:
        if max_rounds < 1:
            raise RelationModelError("max_rounds must be positive")
        facts = set(initial_facts)
        if any(not fact.is_ground for fact in facts):
            raise RelationModelError("initial facts must be ground")
        derivations: dict[Atom, Derivation] = {}
        ordered_rules = tuple(sorted(self.rules, key=lambda item: item.rule_id))

        for _round in range(max_rounds):
            additions: dict[Atom, Derivation] = {}
            ordered_facts = tuple(sorted(facts))
            for rule in ordered_rules:
                states: list[tuple[dict[str, str], tuple[Atom, ...]]] = [({}, ())]
                for premise in rule.premises:
                    next_states = []
                    for substitution, used in states:
                        for fact in ordered_facts:
                            unified = self._unify(premise, fact, substitution)
                            if unified is not None:
                                next_states.append((unified, used + (fact,)))
                    states = next_states
                    if not states:
                        break
                for substitution, used in states:
                    conclusion = self._instantiate(rule.conclusion, substitution)
                    if conclusion not in facts and conclusion not in additions:
                        additions[conclusion] = Derivation(conclusion, rule.rule_id, used)
            if not additions:
                return tuple(sorted(facts)), tuple(
                    derivations[key] for key in sorted(derivations)
                )
            facts.update(additions)
            derivations.update(additions)
        # A final no-addition pass distinguishes convergence exactly at the limit.
        ordered_facts = tuple(sorted(facts))
        for rule in ordered_rules:
            states = [({}, ())]
            for premise in rule.premises:
                states = [
                    (unified, used + (fact,))
                    for substitution, used in states
                    for fact in ordered_facts
                    if (unified := self._unify(premise, fact, substitution)) is not None
                ]
            for substitution, _used in states:
                if self._instantiate(rule.conclusion, substitution) not in facts:
                    raise InferenceLimitError("forward chaining did not converge within max_rounds")
        return tuple(sorted(facts)), tuple(derivations[key] for key in sorted(derivations))
