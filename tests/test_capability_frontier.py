import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tempsynth.capability_frontier import (
    INPUT_SCHEMA, OUTPUT_SCHEMA, form_build_opportunities, form_quarantine_opportunities, form_contract_graph_opportunities, load_frontier_snapshot, write_contract_graph_opportunities,
)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()

def sample_snapshot():
    data = {
        "schema": INPUT_SCHEMA,
        "source_revision": "abc123",
        "repositories_requested": 1,
        "repositories_scanned": 1,
        "failures": [],
        "item_count": 2,
        "stage_counts": {"N0": 1, "N1": 0, "N2": 1, "N3": 0, "N4": 0, "N5": 0},
        "items": [
            {
                "schema": "vl.capability-frontier-item.v1",
                "repository": "Kier73/example",
                "repository_revision": "abc123",
                "path": "module.py",
                "line": 12,
                "source_sha256": "a" * 64,
                "stage": "N0",
                "markers": ["not_implemented"],
                "excerpt": "The operation is not implemented.",
                "file_callables": [],
                "item_id": "b" * 64,
            },
            {
                "schema": "vl.capability-frontier-item.v1",
                "repository": "Kier73/example",
                "path": "module.py",
                "line": 20,
                "source_sha256": "a" * 64,
                "stage": "N2",
                "markers": ["not_yet"],
                "excerpt": "Existing operation is not yet connected.",
                "file_callables": ["existing_operation"],
                "item_id": "c" * 64,
            },
        ],
    }
    data["snapshot_sha256"] = digest(data)
    return data

class CapabilityFrontierBridgeTests(unittest.TestCase):
    def test_maps_each_frontier_stage_to_a_bounded_build_action(self):
        result = form_build_opportunities(sample_snapshot())
        self.assertEqual(result["schema"], OUTPUT_SCHEMA)
        self.assertEqual(result["opportunity_count"], 3)
        self.assertEqual(result["stage_counts"]["N0"], 1)
        self.assertIn("typed contract", result["opportunities"][0]["proposed_next_action"])
        self.assertIn("execution path", result["opportunities"][1]["proposed_next_action"])
        self.assertEqual(result["opportunities"][1]["file_callables"], ["existing_operation"])
        self.assertEqual(result["opportunities"][0]["source"]["repository_revision"], "abc123")
        self.assertTrue(all(x["evidence_status"] == "DISCOVERY_ONLY" for x in result["opportunities"]))

    def test_duplicate_frontier_items_are_deduplicated_deterministically(self):
        snapshot = sample_snapshot()
        snapshot["items"].append(dict(snapshot["items"][0]))
        result = form_build_opportunities(snapshot)
        self.assertEqual(result["opportunity_count"], 2)

    def test_graph_quarantines_become_specific_non_promotable_proposals(self):
        graph = {
            "schema": "kier73.ecosystem-capability-graph.v1",
            "snapshot_digest": "d" * 64,
            "quarantined": [
                {"path": "capabilities/a.json", "reason": "capability envelope must not contain floats"},
                {"path": "capabilities/b.json", "reason": "input_contract.media_type must be a non-empty string"},
                {"path": "capabilities/c.json", "reason": "executable_artifacts[1].entrypoint must be a non-empty string"},
            ],
            "strict_discovery": {
                "dependency_error": "missing dependency 'provider.cap' required by 'consumer.cap'"
            },
        }
        result = form_quarantine_opportunities(graph)
        self.assertEqual(result["opportunity_count"], 4)
        self.assertEqual({x["stage"] for x in result["opportunities"]}, {"N1", "N2", "N5"})
        self.assertTrue(all(x["evidence_status"] == "DISCOVERY_ONLY" for x in result["opportunities"]))
        self.assertTrue(all(x["requires_independent_acceptance_test"] for x in result["opportunities"]))

    def test_quarantine_adapter_rejects_unknown_graph_schema(self):
        with self.assertRaisesRegex(ValueError, "unsupported ecosystem capability graph schema"):
            form_quarantine_opportunities({"schema": "unknown", "quarantined": []})


    def test_contract_graph_refusals_and_edges_become_distinct_proposals(self):
        graph = {
            "schema": "vl.capability-contract-compatibility-graph.v1",
            "graph_sha256": "e" * 64,
            "refused": [{
                "reason": "property 'timeout' permits floating-point numbers",
                "manifest": {"repository": "Kier73/E-CPU", "path": "capabilities/a.json"},
            }],
            "edges": [{
                "provider_identity": "provider.cap",
                "provider_repository": "Kier73/provider",
                "provider_manifest": {"path": "capabilities/provider.json"},
                "consumer_identity": "consumer.cap",
                "consumer_repository": "Kier73/consumer",
                "consumer_manifest": {"path": "capabilities/consumer.json"},
                "status": "CONTRACT_COMPATIBLE_ONLY",
                "execution_verified": False,
            }],
            "artifact_bindings": [{
                "identity": "provider.cap",
                "repository": "Kier73/provider",
                "manifest_path": "capabilities/provider.json",
                "path": "src/provider.py",
                "artifact_index": 0,
                "status": "DIGEST_MISMATCH",
                "expected_sha256": "a" * 64,
                "observed_sha256": "b" * 64,
            }],
        }
        result = form_contract_graph_opportunities(graph)
        self.assertEqual(result["opportunity_count"], 3)
        statuses = {x["evidence_status"] for x in result["opportunities"]}
        self.assertEqual(statuses, {"ADAPTER_REFUSAL", "CONTRACT_COMPATIBLE_ONLY", "ARTIFACT_BINDING_FAILURE"})
        edge = next(x for x in result["opportunities"] if x["evidence_status"] == "CONTRACT_COMPATIBLE_ONLY")
        self.assertFalse(edge["execution_verified"])
        self.assertIn("independently test", edge["proposed_next_action"])


    def test_contract_graph_file_intake_writes_deterministic_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "graph.json"
            output = root / "proposals.json"
            graph = {
                "schema": "vl.capability-contract-compatibility-graph.v1",
                "graph_sha256": "f" * 64,
                "refused": [],
                "edges": [],
            }
            source.write_text(json.dumps(graph), encoding="utf-8")
            result = write_contract_graph_opportunities(source, output)
            self.assertTrue(output.is_file())
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), result)
            self.assertEqual(result["opportunity_count"], 0)

    def test_snapshot_loader_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            data = sample_snapshot()
            data["items"][0]["excerpt"] = "tampered"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_frontier_snapshot(path)

    def test_snapshot_loader_accepts_verified_canonical_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.json"
            data = sample_snapshot()
            path.write_text(json.dumps(data), encoding="utf-8")
            loaded = load_frontier_snapshot(path)
            self.assertEqual(loaded["snapshot_sha256"], data["snapshot_sha256"])

if __name__ == "__main__":
    unittest.main()
