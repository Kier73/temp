"""Revision-pinned Boolean transition acquisition through a FileVisor-like range source.

Wire format: eight-byte header (b"TBOOL1\\0" plus one dimension byte),
followed by one output-bit mask per input state in lexicographic binary order.
Only selected one-byte rows are acquired after the header; raw source bytes are
not retained in the returned model envelope.
"""
from __future__ import annotations

import itertools
from typing import Any

from .boolean_synthesis import (
    ActiveBooleanInterpreterSynthesizer,
    NoConsistentModelError,
    enumerate_boolean_expressions,
)
from .external import (
    ExternalIOError,
    snapshot_from_range_observation,
    source_address_from_descriptor,
    value_digest,
)

_MAGIC = bytes((84, 66, 79, 79, 76, 49, 0))
_HEADER_BYTES = 8


class BooleanSourceError(ValueError):
    """The source revision, wire format, or bounded observation is invalid."""


def _index(state: tuple[int, ...]) -> int:
    return int("".join(str(bit) for bit in state), 2)


class BooleanTransitionSource:
    """Read exact transition rows from a revision-pinned remote byte address."""

    def __init__(self, remote: Any, locator: str):
        self.remote = remote
        self.locator = locator
        try:
            self.descriptor = remote.describe()
            self.address = source_address_from_descriptor(locator, self.descriptor)
            header = self._read(0, _HEADER_BYTES)
        except (AttributeError, ExternalIOError) as exc:
            raise BooleanSourceError(f"source does not satisfy the bounded range contract: {exc}") from exc
        if len(header.payload) != _HEADER_BYTES or header.payload[:7] != _MAGIC:
            raise BooleanSourceError("source header is not the TBOOL1 wire format")
        self.dimension = header.payload[7]
        if not 1 <= self.dimension <= 8:
            raise BooleanSourceError("source dimension must be in [1, 8]")
        expected_size = _HEADER_BYTES + (1 << self.dimension)
        if self.address.object_size != expected_size:
            raise BooleanSourceError(
                f"source size must be exactly {expected_size} bytes for dimension {self.dimension}"
            )
        self.header_reference = header.reference

    def _read(self, start: int, length: int):
        try:
            observation = self.remote.read_range(start, length)
            if observation.revision_id != self.address.revision:
                raise BooleanSourceError("source revision changed during observation")
            if (
                observation.start != start
                or observation.end - observation.start + 1 != length
                or len(observation.data) != length
                or observation.total_length != self.address.object_size
            ):
                raise BooleanSourceError("range response does not match the requested bounded interval")
            return snapshot_from_range_observation(
                self.locator,
                self.address.revision,
                self.address.media_type,
                observation,
                revision_strength=self.address.revision_strength,
            )
        except (AttributeError, ExternalIOError) as exc:
            raise BooleanSourceError(f"invalid range observation: {exc}") from exc

    def observe(self, state) -> dict[str, Any]:
        if not isinstance(state, (tuple, list)) or len(state) != self.dimension:
            raise BooleanSourceError("query state has the wrong dimension")
        if any(type(bit) is not int or bit not in (0, 1) for bit in state):
            raise BooleanSourceError("query state must contain only integer bits")
        normalized = tuple(state)
        start = _HEADER_BYTES + _index(normalized)
        snapshot = self._read(start, 1)
        mask = snapshot.payload[0]
        if mask >> self.dimension:
            raise BooleanSourceError("output mask contains bits outside the declared dimension")
        output = tuple((mask >> bit) & 1 for bit in range(self.dimension))
        return {
            "state": list(normalized),
            "output": list(output),
            "source_address_fingerprint": self.address.fingerprint,
            "source_revision": self.address.revision,
            "revision_strength": self.address.revision_strength,
            "range": {
                "start": start,
                "end": start,
                "total_length": self.address.object_size,
                "sha256": snapshot.reference.sha256,
                "source_ref_fingerprint": snapshot.reference.fingerprint,
                "content_fingerprint": snapshot.reference.content_fingerprint,
            },
        }


def synthesize_boolean_source(
    remote: Any,
    locator: str,
    *,
    max_nodes: int = 5,
    max_expressions: int = 512,
    max_training_observations: int = 2**8,
) -> dict[str, Any]:
    """Actively identify and independently challenge a bounded Boolean source.

    The training policy chooses the next state by disagreement among remaining
    candidate functions. Once unique within the declared grammar, every
    unobserved state is acquired as a held-out challenge against the model.
    """
    source = BooleanTransitionSource(remote, locator)
    library = enumerate_boolean_expressions(
        source.dimension,
        max_nodes=max_nodes,
        max_expressions=max_expressions,
    )
    synthesizer = ActiveBooleanInterpreterSynthesizer(library)
    states = tuple(itertools.product((0, 1), repeat=source.dimension))
    observations: dict[tuple[int, ...], tuple[int, ...]] = {}
    training_receipts = []
    heldout_receipts = []

    seed = tuple(0 for _ in range(source.dimension))
    first = source.observe(seed)
    observations[seed] = tuple(first["output"])
    training_receipts.append(first)

    while len(training_receipts) < max_training_observations:
        candidates = library.candidate_sets(observations)
        if all(len(items) == 1 for items in candidates):
            break
        selection = synthesizer.select_next_query(observations)
        if selection is None:
            break
        receipt = source.observe(selection.state)
        output = tuple(receipt["output"])
        if selection.state in observations:
            raise BooleanSourceError("active query repeated an observed state")
        observations[selection.state] = output
        receipt["selection"] = selection.to_dict()
        training_receipts.append(receipt)

    model = synthesizer.synthesize(observations)
    for state in states:
        if state in observations:
            continue
        receipt = source.observe(state)
        predicted = model.predict(state)
        actual = tuple(receipt["output"])
        receipt["predicted_output"] = list(predicted)
        receipt["matches_model"] = actual == predicted
        heldout_receipts.append(receipt)
        if actual != predicted:
            raise BooleanSourceError(f"held-out challenge failed at state {state}")

    body = {
        "schema": "tempsynth.boolean-source-ground.v1",
        "source": {
            "locator": source.address.locator,
            "revision": source.address.revision,
            "revision_strength": source.address.revision_strength,
            "media_type": source.address.media_type,
            "object_size": source.address.object_size,
            "address_fingerprint": source.address.fingerprint,
            "header_range": {
                "start": 0,
                "end": _HEADER_BYTES - 1,
                "total_length": source.address.object_size,
                "scope": source.header_reference.scope,
                "sha256": source.header_reference.sha256,
                "source_ref_fingerprint": source.header_reference.fingerprint,
                "content_fingerprint": source.header_reference.content_fingerprint,
            },
        },
        "wire_format": {
            "name": "TBOOL1",
            "dimension": source.dimension,
            "header_bytes": _HEADER_BYTES,
            "row_count": len(states),
            "row_bytes": 1,
            "state_order": "lexicographic_binary",
            "output_bit_order": "least_significant_bit_first",
        },
        "search": {
            "library_fingerprint": library.fingerprint,
            "expression_count": len(library.expressions),
            "max_nodes": library.max_nodes,
            "operators": list(library.operators),
            "truncated": library.truncated,
            "training_observations": len(training_receipts),
            "candidate_counts": [len(items) for items in library.candidate_sets(observations)],
        },
        "model": model.to_dict(),
        "training_receipts": training_receipts,
        "heldout_receipts": heldout_receipts,
        "verification": {
            "heldout_count": len(heldout_receipts),
            "heldout_passed": all(item["matches_model"] for item in heldout_receipts),
            "all_domain_states_observed": len(observations) + len(heldout_receipts) == len(states),
        },
        "retention": {
            "raw_source_bytes_retained": 0,
            "retained_items": [
                "source revision and address fingerprint",
                "header and per-row range digests",
                "training and held-out observation receipts",
                "bounded grammar and model fingerprints",
            ],
        },
        "limitations": [
            "Uniqueness is only within the declared bounded Boolean grammar and search budget.",
            "The source revision strength is reported, not upgraded by content hashing.",
            "Held-out checks cover the finite declared input domain, not arbitrary larger dimensions.",
        ],
    }
    return {**body, "envelope_fingerprint": value_digest(body)}


__all__ = ["BooleanSourceError", "BooleanTransitionSource", "synthesize_boolean_source"]


def synthesize_boolean_source_adaptive(
    remote: Any,
    locator: str,
    *,
    grammar_ladder: tuple[dict[str, int], ...] = (
        {"max_nodes": 3, "max_expressions": 256},
        {"max_nodes": 5, "max_expressions": 512},
        {"max_nodes": 7, "max_expressions": 2048},
    ),
    max_training_observations: int = 2**8,
) -> dict[str, Any]:
    """Run bounded counterexample-guided synthesis over a revision-pinned source.

    A grammar stage may appear uniquely identifying while still selecting the
    wrong model because the target function is absent from that bounded class.
    Held-out observations therefore act as active counterexamples: a mismatch
    is retained, promoted into the fitting set, and used to refute or refine the
    current stage before the next declared grammar budget is considered.

    Matched challenges remain held out for the accepted stage. If a later
    challenge refutes a stage, all earlier challenges from that stage are
    promoted to training evidence so no acquired observation is discarded.
    """
    if not isinstance(grammar_ladder, (tuple, list)) or not grammar_ladder:
        raise BooleanSourceError("grammar_ladder must contain at least one stage")
    source = BooleanTransitionSource(remote, locator)
    states = tuple(itertools.product((0, 1), repeat=source.dimension))
    if type(max_training_observations) is not int or not 1 <= max_training_observations <= 2**8:
        raise BooleanSourceError("max_training_observations must be in [1, 256]")

    observations: dict[tuple[int, ...], tuple[int, ...]] = {}
    training_receipts = []
    heldout_receipts = []
    ladder_receipts = []
    seed = tuple(0 for _ in range(source.dimension))
    first = source.observe(seed)
    observations[seed] = tuple(first["output"])
    training_receipts.append(first)
    selected = None

    for stage_index, stage in enumerate(grammar_ladder):
        if not isinstance(stage, dict) or set(stage) != {"max_nodes", "max_expressions"}:
            raise BooleanSourceError("each grammar stage must declare max_nodes and max_expressions")
        try:
            library = enumerate_boolean_expressions(
                source.dimension,
                max_nodes=stage["max_nodes"],
                max_expressions=stage["max_expressions"],
            )
        except (TypeError, ValueError) as exc:
            raise BooleanSourceError(f"invalid grammar stage {stage_index}: {exc}") from exc
        synthesizer = ActiveBooleanInterpreterSynthesizer(library)
        stage_challenges = []
        counterexample = None
        outcome = "budget_exhausted"

        while True:
            try:
                candidates = library.candidate_sets(observations)
            except NoConsistentModelError:
                outcome = "refuted_by_observation"
                break

            candidate_counts = [len(items) for items in candidates]
            if all(count == 1 for count in candidate_counts):
                model = synthesizer.synthesize(observations)
                next_state = next((state for state in states if state not in observations), None)
                if next_state is None:
                    outcome = "identified_and_heldout_passed"
                    selected = (library, model, stage_index)
                    heldout_receipts = stage_challenges
                    break

                receipt = source.observe(next_state)
                predicted = model.predict(next_state)
                actual = tuple(receipt["output"])
                receipt["predicted_output"] = list(predicted)
                receipt["matches_model"] = actual == predicted
                receipt["challenge_stage"] = stage_index
                observations[next_state] = actual
                if actual == predicted:
                    stage_challenges.append(receipt)
                    continue

                counterexample = {
                    "state": list(next_state),
                    "predicted_output": list(predicted),
                    "observed_output": list(actual),
                    "source_ref_fingerprint": receipt["range"]["source_ref_fingerprint"],
                }
                for prior in stage_challenges:
                    prior["challenge_promoted_to_training"] = True
                    training_receipts.append(prior)
                stage_challenges.clear()
                receipt["challenge_promoted_to_training"] = True
                training_receipts.append(receipt)
                continue

            if len(training_receipts) >= max_training_observations:
                outcome = "training_budget_exhausted"
                break
            selection = synthesizer.select_next_query(observations)
            if selection is None:
                outcome = "candidate_ambiguity_unresolved"
                break
            receipt = source.observe(selection.state)
            if selection.state in observations:
                raise BooleanSourceError("adaptive grammar repeated an observed state")
            observations[selection.state] = tuple(receipt["output"])
            receipt["selection"] = selection.to_dict()
            receipt["grammar_stage"] = stage_index
            training_receipts.append(receipt)

        try:
            candidate_counts = [
                len(items) for items in library.candidate_sets(observations)
            ]
        except NoConsistentModelError:
            candidate_counts = [0] * source.dimension
            if outcome == "budget_exhausted":
                outcome = "refuted_by_observation"

        ladder_receipts.append({
            "stage": stage_index,
            "max_nodes": library.max_nodes,
            "max_expressions": stage["max_expressions"],
            "library_fingerprint": library.fingerprint,
            "expression_count": len(library.expressions),
            "library_truncated": library.truncated,
            "observation_count": len(training_receipts),
            "candidate_counts": candidate_counts,
            "counterexample": counterexample,
            "challenge_count": len(stage_challenges),
            "outcome": outcome,
        })
        if selected is not None:
            break

    if selected is None:
        raise BooleanSourceError(
            "all grammar stages were refuted, ambiguous, or exhausted their observation budget"
        )
    library, model, selected_stage = selected
    if len(observations) != len(states):
        raise BooleanSourceError("accepted model did not observe the complete finite domain")

    body = {
        "schema": "tempsynth.boolean-source-ground.v1",
        "source": {
            "locator": source.address.locator,
            "revision": source.address.revision,
            "revision_strength": source.address.revision_strength,
            "media_type": source.address.media_type,
            "object_size": source.address.object_size,
            "address_fingerprint": source.address.fingerprint,
            "header_range": {
                "start": 0, "end": _HEADER_BYTES - 1,
                "total_length": source.address.object_size,
                "scope": source.header_reference.scope,
                "sha256": source.header_reference.sha256,
                "source_ref_fingerprint": source.header_reference.fingerprint,
                "content_fingerprint": source.header_reference.content_fingerprint,
            },
        },
        "wire_format": {
            "name": "TBOOL1", "dimension": source.dimension,
            "header_bytes": _HEADER_BYTES, "row_count": len(states),
            "row_bytes": 1, "state_order": "lexicographic_binary",
            "output_bit_order": "least_significant_bit_first",
        },
        "search": {
            "library_fingerprint": library.fingerprint,
            "expression_count": len(library.expressions),
            "max_nodes": library.max_nodes,
            "operators": list(library.operators),
            "truncated": library.truncated,
            "training_observations": len(training_receipts),
            "candidate_counts": [1] * source.dimension,
            "strategy": "counterexample_guided_grammar_ladder.v1",
            "grammar_ladder": ladder_receipts,
            "selected_stage": selected_stage,
        },
        "model": model.to_dict(),
        "training_receipts": training_receipts,
        "heldout_receipts": heldout_receipts,
        "verification": {
            "heldout_count": len(heldout_receipts),
            "heldout_passed": all(item["matches_model"] for item in heldout_receipts),
            "all_domain_states_observed": len(observations) == len(states),
        },
        "retention": {
            "raw_source_bytes_retained": 0,
            "retained_items": [
                "revision", "range digests", "model", "grammar refutation history",
            ],
        },
        "limitations": [
            "finite-domain validation only",
            "model uniqueness is relative to the selected bounded Boolean grammar",
            "grammar expansion is bounded by the declared ladder",
        ],
    }
    return {**body, "envelope_fingerprint": value_digest(body)}
