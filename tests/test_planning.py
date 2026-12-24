import hashlib
import json
import unittest

from tempsynth.external import (
    InterpreterRegistry, InterpreterSpec, SourceRef, SourceSnapshot,
    register_core_interpreters,
)
from tempsynth.planning import (
    InterpreterPlanningError, execute_interpreter_plan, search_interpreter_plans,
)


class InterpreterPlanningTests(unittest.TestCase):
    def snapshot(self):
        payload = b'{"signal":7}'
        return SourceSnapshot(SourceRef(
            "fixture://planner/source", "r1",
            hashlib.sha256(payload).hexdigest(), len(payload), "application/json",
        ), payload)

    def registry(self):
        registry = InterpreterRegistry()
        register_core_interpreters(registry)
        return registry

    def test_discovers_and_executes_typed_path_without_hardcoded_chain(self):
        registry = self.registry()
        search = search_interpreter_plans(registry, "bytes", "json")
        self.assertEqual(len(search.plans), 1)
        self.assertEqual(
            tuple(step[0] for step in search.plans[0].steps),
            ("utf8.decode.strict", "json.parse.strict"),
        )
        result = execute_interpreter_plan(self.snapshot(), search.plans[0], registry)
        self.assertEqual(result.value, {"signal": 7})
        self.assertEqual(result.source.sha256, self.snapshot().reference.sha256)

    def test_registry_snapshot_is_bound_to_plan(self):
        registry = self.registry()
        plan = search_interpreter_plans(registry, "bytes", "json").plans[0]
        registry.register(
            InterpreterSpec("json.parse.alternate", "1", "text", "json"),
            lambda value, config: json.loads(value),
        )
        with self.assertRaises(InterpreterPlanningError):
            execute_interpreter_plan(self.snapshot(), plan, registry)

    def test_allowed_interpreters_restricts_search_space(self):
        registry = self.registry()
        result = search_interpreter_plans(
            registry, "bytes", "json",
            allowed_interpreters=("utf8.decode.strict", "json.parse.strict"),
        )
        self.assertEqual(len(result.plans), 1)
        with self.assertRaises(InterpreterPlanningError):
            search_interpreter_plans(
                registry, "bytes", "json",
                allowed_interpreters=("utf8.decode.strict",),
            )

    def test_multiple_paths_are_deterministic_and_bounded(self):
        registry = self.registry()
        registry.register(
            InterpreterSpec("json.parse.alternate", "1", "text", "json"),
            lambda value, config: json.loads(value),
        )
        first = search_interpreter_plans(
            registry, "bytes", "json", max_plans=1,
        )
        second = search_interpreter_plans(
            registry, "bytes", "json", max_plans=1,
        )
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertTrue(first.truncated)
        self.assertEqual(len(first.plans), 1)

    def test_no_path_is_refused(self):
        with self.assertRaises(InterpreterPlanningError):
            search_interpreter_plans(self.registry(), "bytes", "image")

    def test_invalid_budget_is_refused(self):
        with self.assertRaises(InterpreterPlanningError):
            search_interpreter_plans(
                self.registry(), "bytes", "json", max_depth=0,
            )

    def test_empty_same_kind_path_is_not_misrepresented_as_interpretation(self):
        with self.assertRaises(InterpreterPlanningError):
            search_interpreter_plans(self.registry(), "bytes", "bytes")


if __name__ == "__main__":
    unittest.main()
