import unittest

from tempsynth import ComponentSpec, EvaluatorRegistry, ModelGraph, Port
from tempsynth.partial_observer import (
    PartialObserverError, common_enabled_actions,
    minimize_partial_future_observer, register_partial_observer_evaluator,
)


def pix013_fixture():
    states = [
        "pL0", "pR0", "aL0", "aR0",
        "pL1", "pR1", "aL1", "aR1",
        "pL2", "pR2",
        "v_enabled", "v_disabled", "v_after",
    ]
    enabled = {
        "pL0": ["reveal"], "pR0": ["reveal"],
        "aL0": ["reveal"], "aR0": ["reveal"],
        "pL1": ["step"], "pR1": ["step"],
        "aL1": [], "aR1": [],
        "pL2": [], "pR2": [],
        "v_enabled": ["step"], "v_disabled": [], "v_after": [],
    }
    observations = {
        state: {"frame": "initial"} for state in ("pL0", "pR0", "aL0", "aR0")
    }
    observations.update({
        "pL1": {"frame": "target-visible"},
        "pR1": {"frame": "target-visible"},
        "aL1": {"frame": "target-absent"},
        "aR1": {"frame": "target-absent"},
        "pL2": {"frame": "moved-left"},
        "pR2": {"frame": "moved-right"},
        "v_enabled": {"frame": "same-frame"},
        "v_disabled": {"frame": "same-frame"},
        "v_after": {"frame": "after-step"},
    })
    transitions = [
        {"state": "pL0", "action": "reveal", "next_state": "pL1"},
        {"state": "pR0", "action": "reveal", "next_state": "pR1"},
        {"state": "aL0", "action": "reveal", "next_state": "aL1"},
        {"state": "aR0", "action": "reveal", "next_state": "aR1"},
        {"state": "pL1", "action": "step", "next_state": "pL2"},
        {"state": "pR1", "action": "step", "next_state": "pR2"},
        {"state": "v_enabled", "action": "step", "next_state": "v_after"},
    ]
    return {
        "schema": "tempsynth.partial-observer.v1",
        "system_id": "pix013-partial-actions",
        "states": states,
        "actions": ["reveal", "step"],
        "transitions": transitions,
        "observations": observations,
        "enabled_actions": enabled,
        "candidate_states": ["pL0", "pR0", "aL0", "aR0"],
        "pairs": [["pL0", "pR0"], ["aL0", "aR0"], ["v_enabled", "v_disabled"]],
    }


class PartialActionObserverTests(unittest.TestCase):
    def test_common_actions_require_admission_in_every_possible_state(self):
        spec = pix013_fixture()
        self.assertEqual(
            common_enabled_actions(spec, ["pL0", "pR0", "aL0", "aR0"]),
            ("reveal",),
        )
        self.assertEqual(common_enabled_actions(spec, ["pL1", "pR1"]), ("step",))
        self.assertEqual(common_enabled_actions(spec, ["aL1", "aR1"]), ())

    def test_direction_requires_reveal_then_step(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        witness = witnesses[("pL0", "pR0")]
        self.assertEqual(witness["kind"], "observation")
        self.assertEqual(witness["action_word"], ["reveal", "step"])

    def test_absent_direction_remains_unobservable(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        self.assertIsNone(witnesses[("aL0", "aR0")])

    def test_enabledness_itself_is_an_observable_distinction(self):
        result = minimize_partial_future_observer(pix013_fixture())
        witnesses = {
            (item["left"], item["right"]): item["witness"]
            for item in result["distinguishing_witnesses"]
        }
        witness = witnesses[("v_enabled", "v_disabled")]
        self.assertEqual(witness, {
            "kind": "availability",
            "action_word": [],
            "action": "step",
            "left_enabled": True,
            "right_enabled": False,
        })

    def test_quotient_refines_states_with_different_enabled_action_sets(self):
        result = minimize_partial_future_observer(pix013_fixture())
        self.assertNotEqual(result["block_of"]["v_enabled"], result["block_of"]["v_disabled"])
        self.assertEqual(result["block_of"]["aL1"], result["block_of"]["aR1"])

    def test_partial_quotient_is_deterministic_and_replay_verified(self):
        spec = pix013_fixture()
        first = minimize_partial_future_observer(spec)
        second = minimize_partial_future_observer(spec)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["refinement_rounds"], 1)

    def test_rejects_transition_for_disabled_action(self):
        spec = pix013_fixture()
        spec["transitions"].append({
            "state": "aL1", "action": "step", "next_state": "aL1",
        })
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_rejects_missing_transition_for_enabled_action(self):
        spec = pix013_fixture()
        spec["transitions"] = [
            item for item in spec["transitions"]
            if not (item["state"] == "pL1" and item["action"] == "step")
        ]
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_rejects_unknown_enabled_action(self):
        spec = pix013_fixture()
        spec["enabled_actions"]["pL0"] = ["reveal", "teleport"]
        with self.assertRaises(PartialObserverError):
            minimize_partial_future_observer(spec)

    def test_registered_evaluator_composes_in_model_graph(self):
        registry = EvaluatorRegistry()
        register_partial_observer_evaluator(registry)
        component = ComponentSpec(
            "observer", "partial_observer", "1",
            (Port("systems", "json"),), Port("results", "json"),
            {"schema": "tempsynth.partial-observer.v1"},
        )
        graph = ModelGraph((component,), name="partial-observer-component")
        execution = graph.execute(
            {"observer": {"systems": [pix013_fixture()]}},
            registry,
        )
        result = execution.outputs["observer"]
        self.assertEqual(result["schema"], "tempsynth.partial-observer-results.v1")
        self.assertEqual(result["systems"][0]["system_id"], "pix013-partial-actions")
        self.assertEqual(
            result["systems"][0]["distinguishing_witnesses"][0]["witness"]["action_word"],
            ["reveal", "step"],
        )


    def test_witness_cases_become_source_bound_challenge_partition(self):
        from tempsynth import (
            CandidateProposal, ExecutionContext, SynthesisLab, SynthesisPolicy,
            partial_observer_challenge_partition, partial_observer_witness_component,
            register_partial_observer_witness_evaluator,
        )
        context = ExecutionContext(
            source_refs=({
                "source_id": "fixture://partial-observer",
                "revision": 1, "digest": "a" * 64,
                "scope": "synthetic-observer-ground", "provenance": "unit-test",
            },),
            ground={"ground_id": "pix013-fixture", "revision": 1, "digest": "b" * 64},
            intention={
                "intention_id": "distinguish-states", "revision": 1,
                "task": "find shortest observable distinction",
                "actions": ["reveal", "step"],
                "required_predicates": ["witness-or-unresolved"],
            },
            resource_budget={"max_result_bytes": 100000},
        )
        spec = pix013_fixture()
        partition = partial_observer_challenge_partition("observer-challenge", context, spec)
        self.assertEqual(partition.purpose, "challenge")
        self.assertEqual(len(partition.cases), len(spec["pairs"]))
        self.assertTrue(all(case.critical for case in partition.cases))
        self.assertTrue(all(case.external_inputs["witness"]["system"]["system_id"] == spec["system_id"] for case in partition.cases))

        registry = EvaluatorRegistry()
        register_partial_observer_witness_evaluator(registry)
        component = partial_observer_witness_component()
        graph = ModelGraph((component,), name="observer-witness-challenge")
        proposal = CandidateProposal(
            "exact-witness", graph, "witness",
            "Exact partial-action future-observation witness model.",
        )

        def independent_reference(case):
            system = case.external_inputs["witness"]["system"]
            left, right = case.external_inputs["witness"]["pair"]
            enabled = system["enabled_actions"]
            transitions = {
                (item["state"], item["action"]): item["next_state"]
                for item in system["transitions"]
            }
            queue = [(left, right, ())]
            seen = {(left, right)}
            witness = None
            while queue:
                a, b, word = queue.pop(0)
                if system["observations"][a] != system["observations"][b]:
                    from hashlib import sha256
                    from tempsynth.composition import canonical_bytes
                    witness = {
                        "kind": "observation",
                        "action_word": list(word),
                        "left_observation_digest": sha256(canonical_bytes(system["observations"][a])).hexdigest(),
                        "right_observation_digest": sha256(canonical_bytes(system["observations"][b])).hexdigest(),
                    }
                    break
                a_enabled, b_enabled = set(enabled[a]), set(enabled[b])
                if a_enabled != b_enabled:
                    action = sorted(a_enabled ^ b_enabled)[0]
                    witness = {
                        "kind": "availability", "action_word": list(word),
                        "action": action,
                        "left_enabled": action in a_enabled,
                        "right_enabled": action in b_enabled,
                    }
                    break
                for action in sorted(a_enabled & b_enabled):
                    pair = (transitions[(a, action)], transitions[(b, action)])
                    if pair not in seen:
                        seen.add(pair)
                        queue.append((pair[0], pair[1], word + (action,)))
            from tempsynth.composition import digest
            normalized = {
                "system_id": system["system_id"],
                "states": sorted(system["states"]),
                "actions": sorted(system["actions"]),
                "observations": system["observations"],
                "enabled_actions": {
                    state: sorted(enabled[state]) for state in sorted(system["states"])
                },
                "transitions": [
                    {"state": a, "action": b, "next_state": target}
                    for (a, b), target in sorted(transitions.items())
                ],
            }
            return {
                "schema": "tempsynth.partial-observer-witness-result.v1",
                "system_id": system["system_id"],
                "system_digest": digest(normalized),
                "left": left, "right": right, "witness": witness,
            }

        run = SynthesisLab(
            registry, independent_reference,
            oracle_id="independent-pair-bfs", oracle_version="1",
        ).run(
            "partial-observer-challenges", partition.cases, (proposal,),
            policy=SynthesisPolicy(min_accuracy_ppm=1_000_000, max_critical_failures=0),
            context=context,
        )
        self.assertEqual(run.promoted_candidate_id, "exact-witness")
        self.assertEqual(run.reports[0].accuracy_ppm, 1_000_000)
        self.assertTrue(all(case.correct for case in run.reports[0].cases))


if __name__ == "__main__":
    unittest.main()
