"""Budgeted active observation selection using expected information gain.

Likelihoods are model predictions, not facts. The planner ranks proposed
observations; a trusted address-space adapter must still acquire and bind the
actual bytes, and the resulting outcome must be interpreted separately.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

from .attention import select_attention_targets
from .external import ExternalIOError, SourceAddress, value_digest


class AcquisitionError(ExternalIOError):
    """Invalid acquisition query, budget, plan, or observation receipt."""


_HEX = re.compile(r"[0-9a-f]{64}\Z")
_TOL = 1e-9


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise AcquisitionError(f"{label} must be non-empty text")
    return value


def _digest(value, label):
    if not isinstance(value, str) or _HEX.fullmatch(value) is None:
        raise AcquisitionError(f"{label} must be lowercase SHA-256 hex")
    return value


def _nonnegative(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AcquisitionError(f"{label} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise AcquisitionError(f"{label} must be a finite non-negative number")
    return number


def _probability(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AcquisitionError(f"{label} must be a probability")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise AcquisitionError(f"{label} must be finite and in [0, 1]")
    return number


def _entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p > 0.0)


@dataclass(frozen=True)
class AcquisitionQuery:
    """A proposed byte-range observation and its predicted hypothesis likelihoods."""

    query_id: str
    source_address_fingerprint: str
    locator: str
    byte_start: int
    byte_length: int
    hypotheses: tuple[str, ...]
    prior: tuple[float, ...]
    outcomes: tuple[str, ...]
    likelihoods: tuple[tuple[float, ...], ...]
    predictor_id: str
    predictor_version: str
    structural_observation_fingerprint: str | None = None
    attention_rank: int | None = None
    attention_priority: float | None = None

    def __post_init__(self):
        _text(self.query_id, "query_id")
        _digest(self.source_address_fingerprint, "source_address_fingerprint")
        _text(self.locator, "locator")
        _text(self.predictor_id, "predictor_id")
        _text(self.predictor_version, "predictor_version")
        if self.structural_observation_fingerprint is not None:
            _digest(self.structural_observation_fingerprint, "structural_observation_fingerprint")
        if self.attention_rank is not None and (
            not isinstance(self.attention_rank, int) or isinstance(self.attention_rank, bool)
            or self.attention_rank < 1
        ):
            raise AcquisitionError("attention_rank must be a positive integer or null")
        if self.attention_priority is not None:
            priority = _nonnegative(self.attention_priority, "attention_priority")
            object.__setattr__(self, "attention_priority", priority)
        for label, value in (("byte_start", self.byte_start), ("byte_length", self.byte_length)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise AcquisitionError(f"{label} must be an integer")
        if self.byte_start < 0 or self.byte_length < 1:
            raise AcquisitionError("byte range must have non-negative start and positive length")

        if not isinstance(self.hypotheses, (tuple, list)) or not 2 <= len(self.hypotheses) <= 32:
            raise AcquisitionError("queries require 2 to 32 hypotheses")
        hypotheses = tuple(_text(item, "hypothesis") for item in self.hypotheses)
        if len(set(hypotheses)) != len(hypotheses):
            raise AcquisitionError("hypothesis IDs must be unique")
        if not isinstance(self.prior, (tuple, list)) or len(self.prior) != len(hypotheses):
            raise AcquisitionError("prior must have one probability per hypothesis")
        prior = tuple(_probability(item, "prior probability") for item in self.prior)
        if not math.isclose(sum(prior), 1.0, rel_tol=0.0, abs_tol=_TOL):
            raise AcquisitionError("prior probabilities must sum to one")

        if not isinstance(self.outcomes, (tuple, list)) or not 2 <= len(self.outcomes) <= 32:
            raise AcquisitionError("queries require 2 to 32 possible outcomes")
        outcomes = tuple(_text(item, "outcome") for item in self.outcomes)
        if len(set(outcomes)) != len(outcomes):
            raise AcquisitionError("outcome IDs must be unique")
        if not isinstance(self.likelihoods, (tuple, list)) or len(self.likelihoods) != len(outcomes):
            raise AcquisitionError("likelihood matrix must have one row per outcome")
        rows = []
        for row in self.likelihoods:
            if not isinstance(row, (tuple, list)) or len(row) != len(hypotheses):
                raise AcquisitionError("each likelihood row must have one value per hypothesis")
            rows.append(tuple(_probability(item, "outcome likelihood") for item in row))
        for index, hypothesis in enumerate(hypotheses):
            total = sum(row[index] for row in rows)
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=_TOL):
                raise AcquisitionError(
                    f"outcome likelihoods for {hypothesis} must sum to one"
                )
        object.__setattr__(self, "hypotheses", hypotheses)
        object.__setattr__(self, "prior", prior)
        object.__setattr__(self, "outcomes", outcomes)
        object.__setattr__(self, "likelihoods", tuple(rows))

    def body(self):
        return {
            "schema": "tempsynth.acquisition-query.v1",
            "query_id": self.query_id,
            "source_address_fingerprint": self.source_address_fingerprint,
            "locator": self.locator,
            "byte_start": self.byte_start,
            "byte_length": self.byte_length,
            "hypotheses": list(self.hypotheses),
            "prior": list(self.prior),
            "outcomes": list(self.outcomes),
            "likelihoods": [list(row) for row in self.likelihoods],
            "predictor_id": self.predictor_id,
            "predictor_version": self.predictor_version,
            "structural_observation_fingerprint": self.structural_observation_fingerprint,
            "attention_rank": self.attention_rank,
            "attention_priority": self.attention_priority,
        }

    @property
    def fingerprint(self):
        return value_digest(self.body())

    def information_metrics(self):
        """Return prior entropy, expected posterior entropy, gain and outcome probabilities."""
        outcome_probabilities = []
        expected_posterior_entropy = 0.0
        for outcome_index, outcome in enumerate(self.outcomes):
            likelihood = self.likelihoods[outcome_index]
            probability = sum(
                prior * likelihood[index]
                for index, prior in enumerate(self.prior)
            )
            outcome_probabilities.append((outcome, probability))
            if probability <= 0.0:
                continue
            posterior = [
                self.prior[index] * likelihood[index] / probability
                for index in range(len(self.hypotheses))
            ]
            expected_posterior_entropy += probability * _entropy(posterior)
        prior_entropy = _entropy(self.prior)
        gain = max(0.0, prior_entropy - expected_posterior_entropy)
        return (
            prior_entropy, expected_posterior_entropy, gain,
            tuple(outcome_probabilities),
        )


@dataclass(frozen=True)
class AcquisitionBudget:
    max_bytes: int
    min_information_gain_bits: float = 0.0
    max_candidates: int = 64

    def __post_init__(self):
        if not isinstance(self.max_bytes, int) or isinstance(self.max_bytes, bool) or self.max_bytes < 1:
            raise AcquisitionError("max_bytes must be a positive integer")
        minimum = _nonnegative(self.min_information_gain_bits, "minimum information gain")
        if not isinstance(self.max_candidates, int) or isinstance(self.max_candidates, bool) or not 1 <= self.max_candidates <= 1024:
            raise AcquisitionError("max_candidates must be in [1, 1024]")
        object.__setattr__(self, "min_information_gain_bits", minimum)

    @property
    def fingerprint(self):
        return value_digest({
            "schema": "tempsynth.acquisition-budget.v1",
            "max_bytes": self.max_bytes,
            "min_information_gain_bits": self.min_information_gain_bits,
            "max_candidates": self.max_candidates,
        })


@dataclass(frozen=True)
class AcquisitionPlan:
    query_id: str
    query_fingerprint: str
    source_address_fingerprint: str
    locator: str
    byte_start: int
    byte_length: int
    predicted_information_gain_bits: float
    information_gain_per_byte: float
    prior_entropy_bits: float
    expected_posterior_entropy_bits: float
    outcome_probabilities: tuple[tuple[str, float], ...]
    predictor_id: str
    predictor_version: str
    budget_fingerprint: str
    attention_rank: int | None = None
    attention_priority: float | None = None
    structural_observation_fingerprint: str | None = None

    def body(self):
        return {
            "schema": "tempsynth.acquisition-plan.v1",
            "query_id": self.query_id,
            "query_fingerprint": self.query_fingerprint,
            "source_address_fingerprint": self.source_address_fingerprint,
            "locator": self.locator,
            "byte_start": self.byte_start,
            "byte_length": self.byte_length,
            "predicted_information_gain_bits": self.predicted_information_gain_bits,
            "information_gain_per_byte": self.information_gain_per_byte,
            "prior_entropy_bits": self.prior_entropy_bits,
            "expected_posterior_entropy_bits": self.expected_posterior_entropy_bits,
            "outcome_probabilities": [
                {"outcome": name, "probability": probability}
                for name, probability in self.outcome_probabilities
            ],
            "predictor_id": self.predictor_id,
            "predictor_version": self.predictor_version,
            "budget_fingerprint": self.budget_fingerprint,
            "attention_rank": self.attention_rank,
            "attention_priority": self.attention_priority,
            "structural_observation_fingerprint": self.structural_observation_fingerprint,
            "status": "predicted",
        }

    @property
    def fingerprint(self):
        return value_digest(self.body())

    def to_dict(self):
        return {**self.body(), "plan_fingerprint": self.fingerprint}


@dataclass(frozen=True)
class AcquisitionReceipt:
    plan_fingerprint: str
    query_fingerprint: str
    source_address_fingerprint: str
    observation_digest: str
    observed_outcome: str
    outcome_probability: float
    posterior: tuple[tuple[str, float], ...]

    def body(self):
        return {
            "schema": "tempsynth.acquisition-receipt.v1",
            "plan_fingerprint": self.plan_fingerprint,
            "query_fingerprint": self.query_fingerprint,
            "source_address_fingerprint": self.source_address_fingerprint,
            "observation_digest": self.observation_digest,
            "observed_outcome": self.observed_outcome,
            "outcome_probability": self.outcome_probability,
            "posterior": [
                {"hypothesis": name, "probability": probability}
                for name, probability in self.posterior
            ],
            "status": "observed_outcome_and_bayes_update",
        }

    @property
    def fingerprint(self):
        return value_digest(self.body())

    def to_dict(self):
        return {**self.body(), "receipt_fingerprint": self.fingerprint}



def structural_observation_fingerprint(
    observation: Any, source_address: SourceAddress, observation_revision: str,
) -> str:
    """Canonical identity for a Structural Vision observation and its source revision."""
    if not isinstance(source_address, SourceAddress):
        raise AcquisitionError("source_address must be a SourceAddress")
    _text(observation_revision, "observation_revision")
    if observation_revision != source_address.revision:
        raise AcquisitionError("observation revision differs from source address")
    units = getattr(observation, "units", None)
    relationships = getattr(observation, "relationships", ())
    if not isinstance(units, (tuple, list)):
        raise AcquisitionError("observation must expose a units sequence")
    normalized_units = []
    for unit in units:
        try:
            provenance = unit.provenance
            normalized_units.append({
                "id": unit.id,
                "modality": unit.modality,
                "kind": unit.kind,
                "features": dict(unit.features),
                "position": dict(unit.position),
                "provenance": {
                    "source": provenance.source,
                    "locator": provenance.locator,
                    "byte_start": provenance.byte_start,
                    "byte_end": provenance.byte_end,
                },
                "metadata": dict(unit.metadata),
            })
        except AttributeError as exc:
            raise AcquisitionError("observation unit does not satisfy the Structural Vision contract") from exc
    normalized_relationships = []
    for relation in relationships:
        try:
            normalized_relationships.append({
                "source_id": relation.source_id,
                "target_id": relation.target_id,
                "kind": relation.kind,
                "weight": relation.weight,
            })
        except AttributeError as exc:
            raise AcquisitionError("observation relationship does not satisfy the Structural Vision contract") from exc
    return value_digest({
        "schema": "tempsynth.structural-observation.v1",
        "source_address_fingerprint": source_address.fingerprint,
        "source_revision": observation_revision,
        "source_id": getattr(observation, "source_id", None),
        "modality": getattr(observation, "modality", None),
        "units": normalized_units,
        "relationships": normalized_relationships,
    })


def acquisition_queries_from_structural_observation(
    observation: Any,
    predictions: Sequence[Any],
    source_address: SourceAddress,
    hypothesis_models: Mapping[str, Mapping[str, Any]],
    *,
    observation_revision: str,
    top_k: int = 8,
    max_range_bytes: int = 1_048_576,
) -> tuple[AcquisitionQuery, ...]:
    """Convert Structural Vision attention targets into source-bound read queries.

    Observation provenance byte_end is interpreted as exclusive, matching
    Structural Vision's BytesAdapter contract. Likelihood models are supplied
    explicitly; residual and uncertainty scores do not fabricate probabilities.
    """
    if not isinstance(source_address, SourceAddress):
        raise AcquisitionError("source_address must be a SourceAddress")
    if not isinstance(hypothesis_models, Mapping):
        raise AcquisitionError("hypothesis_models must be a mapping")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 64:
        raise AcquisitionError("top_k must be in [1, 64]")
    if not isinstance(max_range_bytes, int) or isinstance(max_range_bytes, bool) or max_range_bytes < 1:
        raise AcquisitionError("max_range_bytes must be a positive integer")
    if not isinstance(predictions, (tuple, list)):
        raise AcquisitionError("predictions must be a sequence")

    normalized_predictions = []
    for item in predictions:
        if isinstance(item, Mapping):
            normalized_predictions.append({
                "target_id": item.get("target_id"),
                "residual": item.get("residual"),
                "uncertainty": item.get("uncertainty"),
            })
        else:
            try:
                normalized_predictions.append({
                    "target_id": item.target_id,
                    "residual": item.residual,
                    "uncertainty": item.uncertainty,
                })
            except AttributeError as exc:
                raise AcquisitionError("prediction does not satisfy the attention contract") from exc
    attention = select_attention_targets(normalized_predictions, top_k)
    unit_index = {
        item.id: item for item in getattr(observation, "units", ())
        if isinstance(getattr(item, "id", None), str)
    }
    observation_fingerprint = structural_observation_fingerprint(
        observation, source_address, observation_revision,
    )
    queries = []
    for target in attention["targets"]:
        unit_id = target["unit_id"]
        unit = unit_index.get(unit_id)
        if unit is None:
            raise AcquisitionError(f"attention target {unit_id} has no observation unit")
        provenance = unit.provenance
        if provenance.source != source_address.locator:
            raise AcquisitionError("observation provenance belongs to a different source address")
        start, end = provenance.byte_start, provenance.byte_end
        if (
            not isinstance(start, int) or isinstance(start, bool) or start < 0
            or not isinstance(end, int) or isinstance(end, bool) or end <= start
        ):
            raise AcquisitionError("attention target has no valid end-exclusive byte range")
        length = end - start
        if length > max_range_bytes:
            raise AcquisitionError("attention target range exceeds max_range_bytes")
        if source_address.object_size is not None and end > source_address.object_size:
            raise AcquisitionError("attention target range exceeds source size")
        model = hypothesis_models.get(unit_id)
        required = {
            "hypotheses", "prior", "outcomes", "likelihoods",
            "predictor_id", "predictor_version",
        }
        if not isinstance(model, Mapping) or set(model) != required:
            raise AcquisitionError(f"missing or malformed likelihood model for target {unit_id}")
        queries.append(AcquisitionQuery(
            query_id=unit_id,
            source_address_fingerprint=source_address.fingerprint,
            locator=source_address.locator,
            byte_start=start,
            byte_length=length,
            hypotheses=tuple(model["hypotheses"]),
            prior=tuple(model["prior"]),
            outcomes=tuple(model["outcomes"]),
            likelihoods=tuple(tuple(row) for row in model["likelihoods"]),
            predictor_id=model["predictor_id"],
            predictor_version=model["predictor_version"],
            structural_observation_fingerprint=observation_fingerprint,
            attention_rank=target["rank"],
            attention_priority=target["priority"],
        ))
    if queries:
        first = queries[0]
        if any(item.hypotheses != first.hypotheses or item.prior != first.prior for item in queries[1:]):
            raise AcquisitionError("selected likelihood models must share one hypothesis prior")
    return tuple(queries)


def select_next_acquisition(
    queries: Sequence[AcquisitionQuery],
    budget: AcquisitionBudget,
) -> AcquisitionPlan:
    """Select one next read by predicted information gain per byte.

    Only one query is selected because posterior updates after an observation
    should influence the next decision; batching would assume conditional
    independence and reuse stale beliefs.
    """
    if not isinstance(budget, AcquisitionBudget):
        raise AcquisitionError("budget must be an AcquisitionBudget")
    if not isinstance(queries, (tuple, list)) or not queries:
        raise AcquisitionError("at least one AcquisitionQuery is required")
    if len(queries) > budget.max_candidates:
        raise AcquisitionError("candidate query count exceeds budget")
    if any(not isinstance(item, AcquisitionQuery) for item in queries):
        raise AcquisitionError("queries must be AcquisitionQuery values")
    first = queries[0]
    if any(item.hypotheses != first.hypotheses or item.prior != first.prior for item in queries[1:]):
        raise AcquisitionError("candidate queries must share the same hypothesis prior")
    if len({item.query_id for item in queries}) != len(queries):
        raise AcquisitionError("query IDs must be unique")

    candidates = []
    for query in queries:
        prior_entropy, posterior_entropy, gain, outcome_probabilities = query.information_metrics()
        if query.byte_length > budget.max_bytes or gain < budget.min_information_gain_bits:
            continue
        candidates.append((
            gain / query.byte_length, gain, query.byte_length, query.query_id,
            query, prior_entropy, posterior_entropy, outcome_probabilities,
        ))
    if not candidates:
        raise AcquisitionError("no candidate satisfies the byte and information-gain budget")
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    score, gain, length, _, query, prior_entropy, posterior_entropy, outcome_probabilities = candidates[0]
    return AcquisitionPlan(
        query.query_id, query.fingerprint, query.source_address_fingerprint,
        query.locator, query.byte_start, query.byte_length,
        gain, score, prior_entropy, posterior_entropy, outcome_probabilities,
        query.predictor_id, query.predictor_version, budget.fingerprint,
        query.attention_rank, query.attention_priority,
        query.structural_observation_fingerprint,
    )


def apply_acquisition_observation(
    plan: AcquisitionPlan,
    query: AcquisitionQuery,
    *,
    source_address_fingerprint: str,
    observation_digest: str,
    observed_outcome: str,
) -> AcquisitionReceipt:
    """Bind an interpreted outcome to the planned source read and update beliefs."""
    if not isinstance(plan, AcquisitionPlan) or not isinstance(query, AcquisitionQuery):
        raise AcquisitionError("plan and query are required")
    if plan.query_fingerprint != query.fingerprint or plan.query_id != query.query_id:
        raise AcquisitionError("plan does not refer to this query")
    if plan.source_address_fingerprint != query.source_address_fingerprint or source_address_fingerprint != query.source_address_fingerprint:
        raise AcquisitionError("observed source revision differs from planned source")
    _digest(observation_digest, "observation_digest")
    _text(observed_outcome, "observed_outcome")
    if observed_outcome not in query.outcomes:
        raise AcquisitionError("observed outcome is outside the query's declared alphabet")
    index = query.outcomes.index(observed_outcome)
    likelihood = query.likelihoods[index]
    probability = sum(
        query.prior[h] * likelihood[h]
        for h in range(len(query.hypotheses))
    )
    if probability <= 0.0:
        raise AcquisitionError("observed outcome had zero predicted probability")
    posterior = tuple(
        (name, query.prior[h] * likelihood[h] / probability)
        for h, name in enumerate(query.hypotheses)
    )
    return AcquisitionReceipt(
        plan.fingerprint, query.fingerprint, query.source_address_fingerprint,
        observation_digest, observed_outcome, probability, posterior,
    )


__all__ = [
    "AcquisitionError", "AcquisitionQuery", "AcquisitionBudget",
    "AcquisitionPlan", "AcquisitionReceipt", "select_next_acquisition",
    "apply_acquisition_observation",
]
