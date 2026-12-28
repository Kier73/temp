from __future__ import annotations

import unittest

from scripts.experiment_source_artifact_byte_lm import (
    build_source_artifact_corpus,
    source_artifact_text,
)


def _artifact(path: str) -> dict:
    return {
        "path": path,
        "artifact_kind": "python_source",
        "artifact_digest": "a" * 64,
        "content_sha256": "b" * 64,
        "source_code": "THIS RAW SOURCE BODY MUST NOT BE INCLUDED",
        "schema_ids": ["example.schema.v1"],
        "operations": [{
            "name": "compile_model",
            "parameters": [{"name": "payload", "annotation": "bytes"}],
            "return_annotation": "CompiledModel",
            "async": False,
            "docstring_excerpt": "Compile a source-ground Boolean model.",
            "source_status": "static_callable_signature_observed",
        }],
        "invariants": [{
            "kind": "assertion_guard",
            "expression": "receipt.committed is True",
            "source_status": "static_assertion_observed",
        }],
        "interfaces": [{
            "name": "CompileReceipt",
            "interface_kind": ["dataclass"],
            "field_types": [{"name": "digest", "annotation": "str"}],
            "required": ["digest"],
            "source_status": "python_typed_model_structure_observed",
        }],
        "test_evidence": [{
            "test_name": "test_compile_model_commits_receipt",
            "assertion_count": 4,
            "source_status": "test_function_and_assertions_observed",
        }],
        "workflow_pins": [{
            "workflow_path": ".github/workflows/build.yml",
            "pinned_ref": "c" * 40,
            "source_status": "workflow_dependency_pin_observed",
        }],
    }


def _observation(repository: str, role: str, upstream: str, artifact_path: str) -> dict:
    return {
        "repository": repository,
        "repository_role": role,
        "upstream_repository": upstream,
        "status": "observed",
        "visibility": "public",
        "source_artifacts": {"files": [_artifact(artifact_path)]},
    }


class SourceArtifactByteLMTests(unittest.TestCase):
    def test_metadata_renderer_includes_typed_evidence_but_not_source_body(self):
        observation = _observation(
            "Kier73/The-Virtual-Layer",
            "virtual_layer_project",
            "Kier73/The-Virtual-Layer",
            "src/compiler.py",
        )
        rendered = source_artifact_text(observation, _artifact("src/compiler.py")).decode("utf-8")
        for token in (
            "SOURCE_ARTIFACT_STRUCTURE",
            "INTERPRETATION=STATIC_METADATA_ONLY",
            "OPERATION=compile_model(payload:bytes)->CompiledModel",
            "INVARIANT=assertion_guard:receipt.committed is True",
            "INTERFACE=CompileReceipt",
            "TEST_EVIDENCE=test_compile_model_commits_receipt",
            "WORKFLOW_PIN=.github/workflows/build.yml",
            "SCHEMA_ID=example.schema.v1",
        ):
            self.assertIn(token, rendered)
        self.assertNotIn("THIS RAW SOURCE BODY MUST NOT BE INCLUDED", rendered)

    def test_repository_disjoint_source_corpus_keeps_external_peers_challenge_only(self):
        observations = [
            _observation(
                "Kier73/The-Virtual-Layer",
                "virtual_layer_project",
                "Kier73/The-Virtual-Layer",
                "src/compiler.py",
            ),
            _observation(
                "Kier73/Navigable-Compute",
                "virtual_layer_project",
                "Kier73/Navigable-Compute",
                "src/navigation.py",
            ),
            _observation(
                "Kier73/math",
                "mathematical_research_corpus",
                "openai/math",
                "src/formal.py",
            ),
        ]
        manifest, partitions = build_source_artifact_corpus(observations)
        self.assertEqual(len(partitions["train"]), 1)
        self.assertEqual(len(partitions["validation"]), 1)
        self.assertEqual(len(partitions["challenge"]), 1)
        self.assertEqual(partitions["challenge"][0]["repository"], "Kier73/math")
        self.assertFalse(any(
            item["repository"] == "Kier73/math"
            for split in ("train", "validation")
            for item in partitions[split]
        ))
        self.assertTrue(manifest["source_artifact_summaries_only"])
        self.assertFalse(manifest["source_file_bodies_included"])
        self.assertEqual(manifest["counts"]["operations"]["train"], 1)

    def test_higher_order_candidate_is_compared_with_its_own_unigram(self):
        from scripts.experiment_source_artifact_byte_lm import compare_generalization

        result = compare_generalization({
            "source_artifact": {
                "candidate": {"weighted_bits_per_token": 7.0},
                "promoted": {"weighted_bits_per_token": 7.0},
                "unigram": {"weighted_bits_per_token": 5.5},
            }
        })
        self.assertAlmostEqual(
            result["source_artifact"]["candidate_minus_unigram_bits_per_token"],
            1.5,
        )
        self.assertFalse(result["source_artifact"]["candidate_beats_unigram"])
        self.assertEqual(
            result["source_artifact"]["interpretation_status"],
            "higher_order_model_underperforms_unigram_on_external_holdout",
        )

    def test_source_artifact_document_order_is_deterministic(self):
        observation = _observation(
            "Kier73/The-Virtual-Layer",
            "virtual_layer_project",
            "Kier73/The-Virtual-Layer",
            "src/compiler.py",
        )
        first = source_artifact_text(observation, _artifact("src/compiler.py"))
        second = source_artifact_text(observation, _artifact("src/compiler.py"))
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
