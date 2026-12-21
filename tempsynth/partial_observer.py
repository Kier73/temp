"""Exact finite observer quotients with partial action availability.

Unlike a total transition system, an action exists only in states whose
enabled_actions set contains it. The enabled set is itself observable evidence:
two otherwise identical states may be distinguished by control availability.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

from .composition import ComponentSpec, CompositionError, EvaluatorRegistry, Port, canonical_bytes, digest


SCHEMA = "tempsynth.partial-observer.v1"
RESULT_SCHEMA = "tempsynth.partial-observer-results.v1"


class PartialObserverError(CompositionError):
    """Malformed partial-action observer system or certificate."""


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PartialObserverError(f"{label} must be non-empty text")
    return value


def _normalize(spec: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema", "system_id", "states", "actions", "transitions",
        "observations", "enabled_actions", "candidate_states", "pairs",
    }
    if not isinstance(spec, Mapping) or set(spec) != required:
        raise PartialObserverError("partial observer fields do not match v1")
    if spec["schema"] != SCHEMA:
        raise PartialObserverError("unsupported partial observer schema")
    system_id = _text(spec["system_id"], "system_id")
    states, actions = spec["states"], spec["actions"]
    if not isinstance(states, list) or not isinstance(actions, list):
        raise PartialObserverError("states and actions must be arrays")
    states = tuple(sorted(_text(item, "state") for item in states))
    actions = tuple(sorted(_text(item, "action") for item in actions))
    if not states or len(states) > 4096 or len(states) != len(set(states)):
        raise PartialObserverError("states must be non-empty, unique and bounded")
    if len(actions) > 64 or len(actions) != len(set(actions)):
        raise PartialObserverError("actions must be unique and bounded")
    if len(states) * len(actions) > 100_000:
        raise PartialObserverError("state/action product exceeds bound")

    observations = spec["observations"]
    if not isinstance(observations, Mapping) or set(observations) != set(states):
        raise PartialObserverError("observations must define every state exactly once")
    for value in observations.values():
        canonical_bytes(value)

    enabled = spec["enabled_actions"]
    if not isinstance(enabled, Mapping) or set(enabled) != set(states):
        raise PartialObserverError("enabled_actions must define every state exactly once")
    enabled_map = {}
    for state in states:
        values = enabled[state]
        if not isinstance(values, list):
            raise PartialObserverError("each enabled action set must be an array")
        normalized = tuple(sorted(_text(value, "enabled action") for value in values))
        if len(normalized) != len(set(normalized)) or not set(normalized).issubset(actions):
            raise PartialObserverError("enabled action sets must be unique subsets of declared actions")
        enabled_map[state] = normalized

    transition_map = {}
    transitions = spec["transitions"]
    if not isinstance(transitions, list):
        raise PartialObserverError("transitions must be an array")
    for item in transitions:
        if not isinstance(item, Mapping) or set(item) != {"state", "action", "next_state"}:
            raise PartialObserverError("transition fields must be state, action, next_state")
        state = _text(item["state"], "transition state")
        action = _text(item["action"], "transition action")
        target = _text(item["next_state"], "transition next_state")
        if state not in states or target not in states or action not in actions:
            raise PartialObserverError("transition references an undeclared state or action")
        if action not in enabled_map[state]:
            raise PartialObserverError("disabled actions must not have transition rows")
        key = (state, action)
        if key in transition_map:
            raise PartialObserverError("duplicate state/action transition")
        transition_map[key] = target
    expected = {
        (state, action)
        for state in states
        for action in enabled_map[state]
    }
    if set(transition_map) != expected:
        raise PartialObserverError("transition table must cover enabled actions exactly")

    candidates = spec["candidate_states"]
    if not isinstance(candidates, list):
        raise PartialObserverError("candidate_states must be an array")
    candidates = tuple(_text(item, "candidate state") for item in candidates)
    if len(candidates) != len(set(candidates)) or not set(candidates).issubset(states):
        raise PartialObserverError("candidate_states must be unique declared states")

    pairs = spec["pairs"]
    if not isinstance(pairs, list):
        raise PartialObserverError("pairs must be an array")
    checked_pairs = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise PartialObserverError("each pair must contain exactly two state labels")
        left, right = (_text(item, "pair state") for item in pair)
        if left not in states or right not in states or left == right:
            raise PartialObserverError("distinguishing pairs must name two distinct declared states")
        checked_pairs.append((left, right))

    return {
        "system_id": system_id,
        "states": states,
        "actions": actions,
        "transitions": transition_map,
        "observations": dict(observations),
        "enabled_actions": enabled_map,
        "candidate_states": candidates,
        "pairs": tuple(checked_pairs),
    }


def common_enabled_actions(spec: Mapping[str, Any], candidate_states: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Return only actions admitted by every currently possible state."""
    system = _normalize(spec)
    candidates = tuple(candidate_states)
    if not candidates or len(candidates) != len(set(candidates)):
        raise PartialObserverError("candidate state set must be non-empty and unique")
    if not set(candidates).issubset(system["states"]):
        raise PartialObserverError("candidate set contains an unknown state")
    common = set(system["actions"])
    for state in candidates:
        common.intersection_update(system["enabled_actions"][state])
    return tuple(sorted(common))


def _refine(system: Mapping[str, Any]) -> tuple[dict[str, int], int]:
    states = system["states"]
    observations = system["observations"]
    enabled = system["enabled_actions"]
    transitions = system["transitions"]
    actions = system["actions"]

    labels = {}
    signatures = {}
    for state in states:
        signature = (canonical_bytes(observations[state]), enabled[state])
        if signature not in signatures:
            signatures[signature] = len(signatures)
        labels[state] = signatures[signature]

    rounds = 0
    while True:
        signatures = {}
        refined = {}
        for state in states:
            signature = (
                canonical_bytes(observations[state]),
                enabled[state],
                tuple(labels[transitions[(state, action)]] for action in enabled[state]),
            )
            if signature not in signatures:
                signatures[signature] = len(signatures)
            refined[state] = signatures[signature]
        rounds += 1
        if len(set(refined.values())) == len(set(labels.values())):
            return refined, rounds
        labels = refined


def _witness(system: Mapping[str, Any], left: str, right: str):
    observations = system["observations"]
    enabled = system["enabled_actions"]
    transitions = system["transitions"]
    queue = deque([(left, right, ())])
    visited = {(left, right)}
    while queue:
        first, second, word = queue.popleft()
        left_obs = canonical_bytes(observations[first])
        right_obs = canonical_bytes(observations[second])
        if left_obs != right_obs:
            return {
                "kind": "observation",
                "action_word": list(word),
                "left_observation_digest": __import__("hashlib").sha256(left_obs).hexdigest(),
                "right_observation_digest": __import__("hashlib").sha256(right_obs).hexdigest(),
            }
        left_enabled, right_enabled = set(enabled[first]), set(enabled[second])
        if left_enabled != right_enabled:
            action = min(left_enabled ^ right_enabled)
            return {
                "kind": "availability",
                "action_word": list(word),
                "action": action,
                "left_enabled": action in left_enabled,
                "right_enabled": action in right_enabled,
            }
        for action in sorted(left_enabled & right_enabled):
            pair = (
                transitions[(first, action)],
                transitions[(second, action)],
            )
            if pair not in visited:
                visited.add(pair)
                queue.append((pair[0], pair[1], word + (action,)))
    return None


def minimize_partial_future_observer(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the exact coarsest quotient and shortest observable witnesses."""
    system = _normalize(spec)
    block_of, rounds = _refine(system)
    count = len(set(block_of.values()))
    classes = [[] for _ in range(count)]
    representatives = [None] * count
    for state in system["states"]:
        block = block_of[state]
        classes[block].append(state)
        if representatives[block] is None:
            representatives[block] = state

    quotient = []
    for block, state in enumerate(representatives):
        quotient.append({
            "block": block,
            "representative": state,
            "enabled_actions": list(system["enabled_actions"][state]),
            "next_blocks": [
                {
                    "action": action,
                    "next_block": block_of[system["transitions"][(state, action)]],
                }
                for action in system["enabled_actions"][state]
            ],
        })
    witnesses = [
        {
            "left": left,
            "right": right,
            "witness": _witness(system, left, right),
        }
        for left, right in system["pairs"]
    ]
    result = {
        "schema": "tempsynth.partial-observer-result.v1",
        "system_id": system["system_id"],
        "state_count": len(system["states"]),
        "action_count": len(system["actions"]),
        "quotient_class_count": count,
        "candidate_state_count": len(system["candidate_states"]),
        "candidate_class_count": len({
            block_of[state] for state in system["candidate_states"]
        }),
        "block_of": block_of,
        "classes": classes,
        "representatives": representatives,
        "quotient_transitions": quotient,
        "refinement_rounds": rounds,
        "distinguishing_witnesses": witnesses,
    }

    # Replay the refinement and every shortest witness before certifying.
    replay_blocks, replay_rounds = _refine(system)
    if replay_blocks != block_of or replay_rounds != rounds:
        raise PartialObserverError("partial quotient failed independent refinement replay")
    for entry in quotient:
        state = entry["representative"]
        expected_actions = list(system["enabled_actions"][state])
        expected_next = [
            {
                "action": action,
                "next_block": block_of[system["transitions"][(state, action)]],
            }
            for action in expected_actions
        ]
        if entry["enabled_actions"] != expected_actions or entry["next_blocks"] != expected_next:
            raise PartialObserverError("partial quotient transition replay failed")
    for item in witnesses:
        replay = _witness(system, item["left"], item["right"])
        if replay != item["witness"]:
            raise PartialObserverError("distinguishing witness failed independent replay")
    return result


def register_partial_observer_evaluator(registry: EvaluatorRegistry) -> None:
    if not isinstance(registry, EvaluatorRegistry):
        raise PartialObserverError("registry must be an EvaluatorRegistry")

    def evaluate(config, inputs):
        if config != {"schema": SCHEMA} or set(inputs) != {"systems"}:
            raise PartialObserverError("partial observer evaluator contract mismatch")
        systems = inputs["systems"]
        if not isinstance(systems, list) or len(systems) > 64:
            raise PartialObserverError("systems must be an array bounded to 64")
        return {
            "schema": RESULT_SCHEMA,
            "systems": [minimize_partial_future_observer(item) for item in systems],
        }

    registry.register("partial_observer", "1", evaluate)


def partial_observer_witness_component(component_id: str = "witness") -> ComponentSpec:
    """Typed graph component that emits one pair's shortest distinguishing witness."""
    return ComponentSpec(
        component_id=component_id,
        evaluator_id="partial_observer_witness",
        evaluator_version="1",
        inputs=(Port("system", "json"), Port("pair", "json")),
        output=Port("witness", "json"),
        config={"schema": "tempsynth.partial-observer-witness.v1"},
    )


def register_partial_observer_witness_evaluator(registry: EvaluatorRegistry) -> None:
    if not isinstance(registry, EvaluatorRegistry):
        raise PartialObserverError("registry must be an EvaluatorRegistry")

    def evaluate(config, inputs):
        if config != {"schema": "tempsynth.partial-observer-witness.v1"}:
            raise PartialObserverError("partial witness component config mismatch")
        if set(inputs) != {"system", "pair"}:
            raise PartialObserverError("partial witness component input mismatch")
        system = _normalize(inputs["system"])
        pair = inputs["pair"]
        if not isinstance(pair, list) or len(pair) != 2:
            raise PartialObserverError("pair input must contain exactly two state IDs")
        left, right = (_text(item, "pair state") for item in pair)
        if left not in system["states"] or right not in system["states"] or left == right:
            raise PartialObserverError("pair references invalid or identical states")
        if (left, right) not in system["pairs"] and (right, left) not in system["pairs"]:
            raise PartialObserverError("pair must be declared in the system's witness request")
        return {
            "schema": "tempsynth.partial-observer-witness-result.v1",
            "system_id": system["system_id"],
            "system_digest": digest({
                "system_id": system["system_id"],
                "states": list(system["states"]),
                "actions": list(system["actions"]),
                "observations": system["observations"],
                "enabled_actions": {
                    state: list(system["enabled_actions"][state])
                    for state in system["states"]
                },
                "transitions": [
                    {"state": state, "action": action, "next_state": target}
                    for (state, action), target in sorted(system["transitions"].items())
                ],
            }),
            "left": left,
            "right": right,
            "witness": _witness(system, left, right),
        }

    registry.register("partial_observer_witness", "1", evaluate)


def partial_observer_challenge_partition(
    partition_id: str,
    context,
    spec: Mapping[str, Any],
):
    """Turn declared state-pair witnesses into source-bound challenge cases."""
    from .datasets import DatasetPartition
    from .synthesis import ExperimentCase
    from .composition import ExecutionContext

    if not isinstance(context, ExecutionContext):
        raise PartialObserverError("challenge partition requires an ExecutionContext")
    system = _normalize(spec)
    normalized_spec = {
        "schema": SCHEMA,
        "system_id": system["system_id"],
        "states": list(system["states"]),
        "actions": list(system["actions"]),
        "transitions": [
            {"state": state, "action": action, "next_state": target}
            for (state, action), target in sorted(system["transitions"].items())
        ],
        "observations": system["observations"],
        "enabled_actions": {
            state: list(system["enabled_actions"][state])
            for state in system["states"]
        },
        "candidate_states": list(system["candidate_states"]),
        "pairs": [list(pair) for pair in system["pairs"]],
    }
    cases = tuple(
        ExperimentCase(
            case_id=f"{system['system_id']}:{left}:{right}",
            external_inputs={
                "witness": {
                    "system": normalized_spec,
                    "pair": [left, right],
                }
            },
            critical=True,
        )
        for left, right in system["pairs"]
    )
    if not cases:
        raise PartialObserverError("challenge system must declare at least one state pair")
    return DatasetPartition(
        partition_id=partition_id,
        purpose="challenge",
        context=context,
        cases=cases,
    )


__all__ = [
    "SCHEMA", "RESULT_SCHEMA", "PartialObserverError",
    "common_enabled_actions", "minimize_partial_future_observer",
    "register_partial_observer_evaluator", "partial_observer_witness_component",
    "register_partial_observer_witness_evaluator", "partial_observer_challenge_partition",
]
