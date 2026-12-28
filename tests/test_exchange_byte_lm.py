from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_exchange_byte_lm import (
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
    observations = []
    for index, repository in enumerate(repositories):
        excerpt = f"README for {repository}. This is a deterministic fixture document."
        observations.append({
            "repository": repository,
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
                "recipient": recipient,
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
        "schema": "kier73.repository-exchange/0.2",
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
            "train": 15, "validation": 4, "challenge": 6
        })
        self.assertEqual(manifest["counts"]["exchange_documents"], {
            "train": 210, "validation": 12, "challenge": 30
        })
        self.assertFalse(manifest["external_sources_included"])
        self.assertEqual(manifest["counts"]["directed_exchanges"], 600)
        self.assertEqual(sum(len(items) for items in SPLITS.values()), 25)
        self.assertIn("Kier73/formal-papers", SPLITS["challenge"])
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
        self.assertEqual(manifest["counts"]["directed_exchanges"], 600)
        self.assertEqual(sum(len(items) for items in corpora["readme"].values()), 25)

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
            self.assertFalse(receipt["gpu_required"])
            self.assertFalse(receipt["external_paper_abstracts_used"])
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
