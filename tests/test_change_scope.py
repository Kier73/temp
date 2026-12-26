import unittest

from tempsynth.change_scope import (
    ChangeScopeError, assess_change_scope, classify_path,
)


class ChangeScopeTests(unittest.TestCase):
    def test_documentation_and_generated_outputs_do_not_invalidate_execution(self):
        result = assess_change_scope([
            "README.md",
            "docs/INTERFACE.md",
            "reports/nightly/summary.json",
            "artifacts/ground-report.json",
        ])
        self.assertEqual(result.status, "current")
        self.assertEqual(
            result.changed_scopes, ("documentation", "generated"),
        )
        self.assertEqual(result.invalidating_scopes, ())

    def test_implementation_test_workflow_and_dependency_changes_invalidate(self):
        cases = {
            "mailcpu/worker.py": "implementation",
            "tests/test_worker.py": "tests",
            ".github/workflows/verify.yml": "workflows",
            "pyproject.toml": "dependencies",
        }
        for path, scope in cases.items():
            with self.subTest(path=path):
                result = assess_change_scope([path])
                self.assertEqual(result.status, "stale")
                self.assertEqual(result.changed_scopes, (scope,))
                self.assertEqual(result.invalidating_scopes, (scope,))

    def test_unknown_paths_invalidate_conservatively(self):
        self.assertEqual(classify_path("opaque/contract.bin"), "other")
        result = assess_change_scope(["opaque/contract.bin"])
        self.assertEqual(result.status, "stale")
        self.assertEqual(result.invalidating_scopes, ("other",))

    def test_incomplete_inventory_is_unknown_unless_a_known_change_already_invalidates(self):
        unknown = assess_change_scope(["README.md"], complete=False)
        self.assertEqual(unknown.status, "unknown")
        self.assertFalse(unknown.complete)
        known_stale = assess_change_scope(
            ["mailcpu/worker.py"], complete=False,
            reason="GitHub truncated the changed-file list.",
        )
        self.assertEqual(known_stale.status, "stale")
        self.assertEqual(known_stale.invalidating_scopes, ("implementation",))

    def test_paths_are_deduplicated_and_canonically_ordered(self):
        result = assess_change_scope([
            "tests/test_worker.py", "README.md", "tests/test_worker.py",
            ".github/workflows/verify.yml",
        ])
        self.assertEqual(result.changed_paths, (
            ".github/workflows/verify.yml", "README.md", "tests/test_worker.py",
        ))
        self.assertEqual(
            result.changed_scopes, ("tests", "workflows", "documentation"),
        )
        self.assertEqual(
            result.invalidating_scopes, ("tests", "workflows"),
        )

    def test_unsafe_or_non_normalized_paths_are_rejected(self):
        for path in ("../outside.py", "/absolute.py", "mailcpu\\worker.py", ""):
            with self.subTest(path=path):
                with self.assertRaises(ChangeScopeError):
                    assess_change_scope([path])

    def test_assessment_is_deterministic(self):
        first = assess_change_scope(["docs/a.md", "mailcpu/a.py"])
        second = assess_change_scope(["mailcpu/a.py", "docs/a.md"])
        self.assertEqual(first.to_dict(), second.to_dict())


if __name__ == "__main__":
    unittest.main()
