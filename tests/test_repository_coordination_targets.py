import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryCoordinationTargetsTests(unittest.TestCase):
    def test_active_virtual_layer_working_set_is_complete_and_unique(self):
        path = ROOT / "config" / "repository-coordination-targets.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema"], "virtual-layer.repository-coordination-targets.v1")
        repositories = payload["repositories"]
        self.assertEqual(len(repositories), 23)
        self.assertEqual(len(set(repositories)), 23)
        for repository in repositories:
            self.assertIsInstance(repository, str)
            owner, separator, name = repository.partition("/")
            self.assertTrue(owner)
            self.assertEqual(separator, "/")
            self.assertTrue(name)
            self.assertEqual(name.strip(), name)


if __name__ == "__main__":
    unittest.main()
