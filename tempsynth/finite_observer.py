"""Exact finite future-observation quotients for manually specified transition systems.

The model is a deterministic, finite, total state/action system. It computes
the coarsest state partition preserving present observations and every future
observation under the declared action alphabet, then provides shortest
distinguishing action words for selected state pairs.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

from .composition import CompositionError, canonical_bytes


class FiniteObserverError(CompositionError):
    """Malformed finite transition system or invalid quotient request."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise FiniteObserverError(f"{label} must be non-empty text")
    return value


def _system(spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, Mapping) or set(spec) != {
        "system_id", "states", "actions", "transitions", "observations",
        "candidate_states", "pairs",
    }:
        raise FiniteObserverError("finite observation system fields do not match v1 contract")
    system_id = _text(spec["system_id"], "system_id")
    states = spec["states"]
    actions = spec["actions"]
    transitions = spec["transitions"]
    observations = spec["observations"]
    candidates = spec["candidate_states"]
    pairs = spec["pairs"]
    if not all(isinstance(value, list) for value in (states, actions, transitions, candidates, pairs)):
        raise FiniteObserverError("states, actions, transitions, candidates and pairs must be arrays")
    states = [_text(value, "state") for value in states]
    actions = [_text(value, "action") for value in actions]
    if not states or len(states) > 4096 or len(states) != len(set(states)):
        raise FiniteObserverError("states must be non-empty, unique and bounded")
    if len(actions) > 64 or len(actions) != len(set(actions)):
        raise FiniteObserverError("actions must be unique and bounded")
    states = sorted(states)
    actions = sorted(actions)
    if len(states) * len(actions) > 100_000:
        raise FiniteObserverError("state/action product exceeds the transition bound")
    if not isinstance(observations, Mapping) or set(observations) != set(states):
        raise FiniteObserverError("observations must define exactly one value per state")
    for value in observations.values():
        canonical_bytes(value)

    transition_map = {}
    for item in transitions:
        if not isinstance(item, Mapping) or set(item) != {"state", "action", "next_state"}:
            raise FiniteObserverError("transition fields must be state, action and next_state")
        state = _text(item["state"], "transition.state")
        action = _text(item["action"], "transition.action")
        target = _text(item["next_state"], "transition.next_state")
        if state not in states or action not in actions or target not in states:
            raise FiniteObserverError("transition references an undeclared state or action")
        key = (state, action)
        if key in transition_map:
            raise FiniteObserverError("duplicate state/action transition")
        transition_map[key] = target
    expected = {(state, action) for state in states for action in actions}
    if set(transition_map) != expected:
        raise FiniteObserverError("transition table must be total and exact")

    candidates = [_text(value, "candidate_state") for value in candidates]
    if len(candidates) != len(set(candidates)) or not set(candidates).issubset(states):
        raise FiniteObserverError("candidate_states must be unique declared states")
    checked_pairs = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise FiniteObserverError("each pair must contain exactly two state labels")
        left, right = (_text(value, "pair state") for value in pair)
        if left not in states or right not in states:
            raise FiniteObserverError("distinguishing pair references an unknown state")
        checked_pairs.append((left, right))

    return {
        "system_id": system_id,
        "states": tuple(states),
        "actions": tuple(actions),
        "transitions": transition_map,
        "observations": dict(observations),
        "candidate_states": tuple(candidates),
        "pairs": tuple(checked_pairs),
    }


def _refine(system: Mapping[str, Any]) -> tuple[dict[str, int], int]:
    states = system["states"]
    actions = system["actions"]
    transitions = system["transitions"]
    observations = system["observations"]
    observation_keys = {state: canonical_bytes(observations[state]) for state in states}

    initial_labels = {}
    labels_by_observation = {}
    for state in states:
        key = observation_keys[state]
        if key not in labels_by_observation:
            labels_by_observation[key] = len(labels_by_observation)
        initial_labels[state] = labels_by_observation[key]
    labels = initial_labels
    rounds = 0
    while states:
        signatures = {}
        refined = {}
        for state in states:
            signature = (
                observation_keys[state],
                tuple(labels[transitions[(state, action)]] for action in actions),
            )
            if signature not in signatures:
                signatures[signature] = len(signatures)
            refined[state] = signatures[signature]
        rounds += 1
        if len(set(refined.values())) == len(set(labels.values())):
            labels = refined
            break
        labels = refined
    return labels, rounds


def _distinguishing_word(system: Mapping[str, Any], left: str, right: str):
    observations = system["observations"]
    transitions = system["transitions"]
    actions = system["actions"]
    queue = deque([(left, right, ())])
    visited = {(left, right)}
    while queue:
        first, second, word = queue.popleft()
        if canonical_bytes(observations[first]) != canonical_bytes(observations[second]):
            return list(word)
        for action in actions:
            pair = (transitions[(first, action)], transitions[(second, action)])
            if pair not in visited:
                visited.add(pair)
                queue.append((pair[0], pair[1], word + (action,)))
    return None


def minimize_future_observer(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build an exact quotient and independently replay-check its certificate."""
    system = _system(spec)
    block_of, rounds = _refine(system)
    count = len(set(block_of.values()))
    representatives = [None] * count
    classes = [[] for _ in range(count)]
    for state in system["states"]:
        block = block_of[state]
        if representatives[block] is None:
            representatives[block] = state
        classes[block].append(state)

    quotient_transitions = []
    for block, representative in enumerate(representatives):
        quotient_transitions.append({
            "block": block,
            "representative": representative,
            "next_blocks": [
                block_of[system["transitions"][(representative, action)]]
                for action in system["actions"]
            ],
        })

    words = []
    for left, right in system["pairs"]:
        words.append({
            "left": left,
            "right": right,
            "word": _distinguishing_word(system, left, right),
        })

    candidate_blocks = {block_of[state] for state in system["candidate_states"]}
    result = {
        "system_id": system["system_id"],
        "state_count": len(system["states"]),
        "action_count": len(system["actions"]),
        "class_count": count,
        "candidate_state_count": len(system["candidate_states"]),
        "candidate_class_count": len(candidate_blocks),
        "block_of": block_of,
        "classes": classes,
        "representatives": representatives,
        "actions": list(system["actions"]),
        "quotient_transitions": quotient_transitions,
        "refinement_rounds": rounds,
        "distinguishing_words": words,
    }

    # Recompute the partition and transition table before emitting a certificate.
    replay_blocks, replay_rounds = _refine(system)
    if replay_blocks != block_of or replay_rounds != rounds:
        raise FiniteObserverError("future-observation quotient failed independent replay")
    for entry in quotient_transitions:
        state = entry["representative"]
        expected = [
            block_of[system["transitions"][(state, action)]]
            for action in system["actions"]
        ]
        if entry["next_blocks"] != expected:
            raise FiniteObserverError("quotient transition certificate failed replay")
    return result


def register_finite_observer_evaluator(registry) -> None:
    def evaluate(config, inputs):
        if config != {"schema": "tempsynth.finite-observer.v1"} or set(inputs) != {"systems"}:
            raise FiniteObserverError("finite-observer evaluator contract mismatch")
        if not isinstance(inputs["systems"], list):
            raise FiniteObserverError("systems must be an array")
        if len(inputs["systems"]) > 64:
            raise FiniteObserverError("system batch exceeds 64")
        results = [minimize_future_observer(system) for system in inputs["systems"]]
        return {"schema": "tempsynth.finite-observer-results.v1", "systems": results}

    registry.register("finite_observer", "1", evaluate)
