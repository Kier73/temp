from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_exchange_byte_lm import (
    EXTERNAL_REPOSITORY_ROLES,
    EXTERNAL_REPOSITORY_UPSTREAMS,
    SPLITS,
    _fit_and_select,
    load_exchange_corpus,
    train_exchange_models,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _fixture_exchange_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    repositories = [repo for split in SPLITS.values() for repo in split]
    roles = {
        repository: EXTERNAL_REPOSITORY_ROLES.get(repository, "virtual_layer_project")
        for repository in repositories
    }
    observations = []
    for index, repository in enumerate(repositories):
        excerpt = f"README for {repository}. This is a deterministic fixture document."
        observations.append({
            "repository": repository,
            "repository_role": roles[repository],
            "upstream_repository": EXTERNAL_REPOSITORY_UPSTREAMS.get(repository, repository),
            "is_fork": repository in EXTERNAL_REPOSITORY_ROLES,
            "license_spdx_id": "MIT" if repository == "Kier73/rea" else ("Apache-2.0" if repository in EXTERNAL_REPOSITORY_ROLES else None),
            "status": "observed",
            "visibility": "public",
            "readme_excerpt": excerpt,
            "readme_sha256": _digest("full-readme:" + repository),
            "observation_digest": _digest("observation:" + repository),
            "observed_at": "2026-12-26T00:00:00+00:00",
            "recent_commits": [{"sha": f"{index:040x}"}],
        })
    exchanges = []
    for source in repositories:
        for recipient in repositories:
            if source == recipient:
                continue
            exchanges.append({
                "source": source,
                "source_role": roles[source],
                "recipient": recipient,
                "recipient_role": roles[recipient],
                "exchange_digest": _digest(source + "->" + recipient),
                "interpretation_status": "lexical_candidate_only",
                "shared_terms": ["verified", "structure"],
                "source_distinct_terms": ["source", source.split("/")[-1].lower()],
                "recipient_distinct_terms": ["recipient", recipient.split("/")[-1].lower()],
                "jaccard_similarity": 0.125,
                "signal": "shared_vocabulary_candidate",
                "structural_relations": [],
                "contract_relations": [],
            })
    summary = {
        "schema": "kier73.repository-exchange/0.3",
        "observed_public_peers": len(repositories),
        "peer_count": len(repositories),
        "directed_exchange_count": len(exchanges),
        "unavailable_peers": 0,
        "withheld_private_or_unknown_peers": 0,
        "claim_boundary": (
            "Typed README claims are textual and unverified; "
            "structural relations are lexical candidates only."
        ),
        "summary_digest": _digest("summary"),
        "execution": {
            "repository": "Kier73/In-Formation-Space",
            "run_id": "12345",
            "run_attempt": "1",
            "source_commit": "a" * 40,
            "workflow": "Hourly repository exchange",
        },
        "external_item_count": 30,
    }
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (root / "observations.json").write_text(json.dumps(observations), encoding="utf-8")
    (root / "exchanges.json").write_text(json.dumps(exchanges), encoding="utf-8")
    return root


class ExchangeByteLanguageModelTests(unittest.TestCase):
    def test_split_is_repository_disjoint_and_cross_split_edges_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, corpora = load_exchange_corpus(
                _fixture_exchange_directory(Path(directory))
            )
        self.assertEqual(manifest["counts"]["readme_documents"], {
            "train": 15, "validation": 4, "challenge": 9
        })
        self.assertEqual(manifest["counts"]["exchange_documents"], {
            "train": 210, "validation": 12, "challenge": 72
        })
        self.assertTrue(manifest["external_repository_metadata_included"])
        self.assertEqual(manifest["external_repository_metadata_split"], "challenge")
        self.assertFalse(manifest["external_paper_abstracts_included"])
        self.assertFalse(manifest["external_formalization_source_files_included"])
        self.assertFalse(manifest["rea_analysis_evidence_included"])
        self.assertEqual(manifest["schema"], "tempsynth.exchange-corpus-manifest.v2")
        self.assertEqual(manifest["counts"]["directed_exchanges"], 756)
        self.assertEqual(sum(len(items) for items in SPLITS.values()), 28)
        self.assertTrue(set(EXTERNAL_REPOSITORY_ROLES).issubset(set(SPLITS["challenge"])))
        self.assertFalse(set(EXTERNAL_REPOSITORY_ROLES).intersection(SPLITS["train"]))
        self.assertFalse(set(EXTERNAL_REPOSITORY_ROLES).intersection(SPLITS["validation"]))
        self.assertEqual(manifest["external_repository_roles"], EXTERNAL_REPOSITORY_ROLES)
        self.assertEqual(manifest["external_repository_upstreams"], EXTERNAL_REPOSITORY_UPSTREAMS)
        for split, repositories in SPLITS.items():
            observed = {doc["repository"] for doc in corpora["readme"][split]}
            self.assertEqual(observed, set(repositories))

    def test_current_repository_exchange_schema_03_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            summary_path = root / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["schema"] = "kier73.repository-exchange/0.3"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            manifest, corpora = load_exchange_corpus(root)
        self.assertEqual(manifest["counts"]["directed_exchanges"], 756)
        self.assertEqual(sum(len(items) for items in corpora["readme"].values()), 28)



    def test_external_repository_roles_are_preserved_in_challenge_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, corpora = load_exchange_corpus(_fixture_exchange_directory(Path(directory)))
        math_doc = next(
            doc for doc in corpora["readme"]["challenge"]
            if doc["repository"] == "Kier73/math"
        )
        self.assertIn(b"REPOSITORY_ROLE=mathematical_research_corpus", math_doc["content"])
        self.assertIn(b"UPSTREAM_REPOSITORY=openai/math", math_doc["content"])
        self.assertIn(b"LICENSE_SPDX_ID=Apache-2.0", math_doc["content"])
        message = next(
            doc for doc in corpora["exchange"]["challenge"]
            if doc["source"] == "Kier73/math" and doc["recipient"] == "Kier73/formal-math"
        )
        self.assertIn(b"FROM_ROLE=mathematical_research_corpus", message["content"])
        self.assertIn(b"TO_ROLE=formalized_mathematics", message["content"])
        manifest_message = next(
            item for item in manifest["exchange_messages"]
            if item["source"] == "Kier73/math" and item["recipient"] == "Kier73/formal-math"
        )
        self.assertEqual(manifest_message["source_role"], "mathematical_research_corpus")
        self.assertEqual(manifest_message["recipient_role"], "formalized_mathematics")

    def test_external_repository_role_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            path = root / "observations.json"
            observations = json.loads(path.read_text(encoding="utf-8"))
            next(o for o in observations if o["repository"] == "Kier73/math")["repository_role"] = "virtual_layer_project"
            path.write_text(json.dumps(observations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repository role mismatch"):
                load_exchange_corpus(root)



    def test_external_upstream_identity_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            path = root / "observations.json"
            observations = json.loads(path.read_text(encoding="utf-8"))
            next(o for o in observations if o["repository"] == "Kier73/math")["upstream_repository"] = "wrong/math"
            path.write_text(json.dumps(observations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "upstream identity mismatch"):
                load_exchange_corpus(root)

    def test_external_peer_without_license_provenance_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            path = root / "observations.json"
            observations = json.loads(path.read_text(encoding="utf-8"))
            next(o for o in observations if o["repository"] == "Kier73/rea")["license_spdx_id"] = None
            path.write_text(json.dumps(observations), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fork or license provenance"):
                load_exchange_corpus(root)

    def test_exchange_role_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            path = root / "exchanges.json"
            exchanges = json.loads(path.read_text(encoding="utf-8"))
            exchanges[0]["source_role"] = "incorrect_role"
            path.write_text(json.dumps(exchanges), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exchange role metadata"):
                load_exchange_corpus(root)

    def test_unknown_repository_exchange_schema_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            summary_path = root / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["schema"] = "kier73.repository-exchange/9.9"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported repository-exchange schema"):
                load_exchange_corpus(root)

    def test_challenge_documents_do_not_change_validation_selected_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            _, corpora = load_exchange_corpus(_fixture_exchange_directory(Path(directory)))
        result_a, _, _ = _fit_and_select("readme", corpora["readme"])
        changed = {key: list(value) for key, value in corpora["readme"].items()}
        changed["challenge"] = [
            {**doc, "content": doc["content"] + b" unseen challenge-only mutation"}
            for doc in changed["challenge"]
        ]
        result_b, _, _ = _fit_and_select("readme", changed)
        self.assertEqual(
            result_a["selected_order_by_validation_only"],
            result_b["selected_order_by_validation_only"],
        )
        self.assertEqual(result_a["candidate_fingerprint"], result_b["candidate_fingerprint"])

    def test_training_writes_reproducible_cpu_model_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exchange_dir = _fixture_exchange_directory(root / "exchange")
            output_dir = root / "model"
            receipt = train_exchange_models(exchange_dir, output_dir)
            self.assertEqual(receipt["status"], "completed")
            self.assertEqual(receipt["schema"], "tempsynth.exchange-byte-lm-training.v2")
            self.assertFalse(receipt["gpu_required"])
            self.assertFalse(receipt["external_paper_abstracts_used"])
            self.assertTrue(receipt["external_repository_metadata_included_in_corpus"])
            self.assertFalse(receipt["external_repository_metadata_in_training"])
            self.assertFalse(receipt["external_repository_metadata_in_validation"])
            self.assertTrue(receipt["external_repository_metadata_in_challenge"])
            self.assertFalse(receipt["external_formalization_source_files_used"])
            self.assertFalse(receipt["rea_analysis_evidence_used"])
            self.assertFalse(receipt["candidate_relations_used_as_verified_labels"])
            self.assertTrue((output_dir / "readme-byte-ngram-candidate.json").exists())
            self.assertTrue((output_dir / "readme-byte-ngram-model.json").exists())
            self.assertTrue((output_dir / "exchange-byte-ngram-candidate.json").exists())
            self.assertTrue((output_dir / "exchange-byte-ngram-model.json").exists())
            self.assertTrue((output_dir / "corpus-manifest.json").exists())
            self.assertTrue((output_dir / "training-receipt.json").exists())
            stored = json.loads((output_dir / "training-receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["receipt_digest"], receipt["receipt_digest"])

    def test_exchange_candidates_must_remain_explicitly_unverified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            exchanges_path = root / "exchanges.json"
            exchanges = json.loads(exchanges_path.read_text(encoding="utf-8"))
            exchanges[0]["interpretation_status"] = "verified"
            exchanges_path.write_text(json.dumps(exchanges), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_exchange_corpus(root)

    def test_missing_repository_observation_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = _fixture_exchange_directory(Path(directory))
            observations_path = root / "observations.json"
            observations = json.loads(observations_path.read_text(encoding="utf-8"))
            observations.pop()
            observations_path.write_text(json.dumps(observations), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_exchange_corpus(root)


if __name__ == "__main__":
    unittest.main()
