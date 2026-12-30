from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tempsynth.causal_byte_transformer import (
        CausalByteTransformer,
        CausalByteTransformerConfig,
    )
    from tempsynth.byte_ngram import ByteNGramModel
    from scripts.train_repo_causal_lm import (
        byte_ngram_bits_per_byte,
        evaluate_bits_per_byte,
        evaluate_hybrid_mixture_grid,
        evaluation_windows,
        generate_hybrid_bytes,
        load_source_evidence_documents,
        utf8_safe_prefix,
        valid_utf8_next_byte_mask,
        train_model,
    )


@unittest.skipIf(torch is None, "PyTorch is installed only in the dedicated neural-training workflow")
class CausalByteTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_forward_shape_and_finite_logits(self):
        model = CausalByteTransformer()
        tokens = torch.randint(0, 256, (2, 32), dtype=torch.long)
        logits = model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 32, 256))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_future_bytes_cannot_change_past_logits(self):
        model = CausalByteTransformer()
        model.eval()
        first = torch.randint(0, 256, (1, 32), dtype=torch.long)
        second = first.clone()
        second[:, 16:] = (second[:, 16:] + 1) % 256
        with torch.inference_mode():
            logits_a = model(first)
            logits_b = model(second)
        self.assertTrue(torch.allclose(logits_a[:, :16], logits_b[:, :16], atol=0, rtol=0))

    def test_generation_is_bounded_and_byte_valid(self):
        model = CausalByteTransformer()
        output = model.generate(b"prompt", max_new_bytes=9)
        self.assertEqual(len(output), 9)
        self.assertTrue(all(0 <= value <= 255 for value in output))

    def test_hybrid_mixture_endpoints_match_individual_models(self):
        model = CausalByteTransformer()
        model.eval()
        train = b"virtual layer state transition invariant " * 20
        validation = b"virtual layer state transition " * 8
        ngram = ByteNGramModel.train([train], order=3)
        mixture = evaluate_hybrid_mixture_grid(
            model, ngram, validation, [0.0, 1.0], batch_size=8
        )
        neural = evaluate_bits_per_byte(model, validation, batch_size=8)
        statistical = byte_ngram_bits_per_byte(ngram, validation)
        self.assertAlmostEqual(mixture[0.0], neural, places=6)
        self.assertAlmostEqual(mixture[1.0], statistical, places=6)

    def test_hybrid_generation_is_bounded_and_deterministic(self):
        model = CausalByteTransformer()
        ngram = ByteNGramModel.train([b"virtual layer invariant transition " * 8], order=3)
        first = generate_hybrid_bytes(
            model, ngram, b"virtual layer ", max_new_bytes=32, ngram_weight=0.8
        )
        second = generate_hybrid_bytes(
            model, ngram, b"virtual layer ", max_new_bytes=32, ngram_weight=0.8
        )
        self.assertEqual(len(first), 32)
        self.assertEqual(first, second)
        self.assertEqual(first.decode("utf-8").encode("utf-8"), first)

    def test_utf8_safe_prefix_trims_only_an_incomplete_trailing_codepoint(self):
        raw = "abc€tail".encode("utf-8")
        self.assertEqual(utf8_safe_prefix(raw, 5), b"abc")
        self.assertEqual(utf8_safe_prefix(raw, 6), "abc€".encode("utf-8"))
        with self.assertRaises(ValueError):
            utf8_safe_prefix(b"abc\xfftail", 8)

    def test_utf8_next_byte_mask_enforces_unicode_scalar_ranges(self):
        ascii_only = valid_utf8_next_byte_mask(b"", 1)
        self.assertTrue(ascii_only[0x41])
        self.assertFalse(ascii_only[0xC2])
        self.assertFalse(ascii_only[0xE0])

        two_byte_start = valid_utf8_next_byte_mask(b"", 2)
        self.assertTrue(two_byte_start[0xC2])
        self.assertFalse(two_byte_start[0xC0])
        self.assertFalse(two_byte_start[0xE0])

        e0_second = valid_utf8_next_byte_mask(bytes([0xE0]), 2)
        self.assertTrue(e0_second[0xA0])
        self.assertFalse(e0_second[0x9F])

        ed_second = valid_utf8_next_byte_mask(bytes([0xED]), 2)
        self.assertTrue(ed_second[0x9F])
        self.assertFalse(ed_second[0xA0])

        f0_second = valid_utf8_next_byte_mask(bytes([0xF0]), 3)
        self.assertTrue(f0_second[0x90])
        self.assertFalse(f0_second[0x8F])

        f4_second = valid_utf8_next_byte_mask(bytes([0xF4]), 3)
        self.assertTrue(f4_second[0x8F])
        self.assertFalse(f4_second[0x90])

    def test_utf8_next_byte_mask_completes_pending_sequences_within_budget(self):
        continuation = valid_utf8_next_byte_mask(bytes([0xE2, 0x82]), 1)
        self.assertTrue(continuation[0x80])
        self.assertTrue(continuation[0xBF])
        self.assertFalse(continuation[0xC2])

        final_slot = valid_utf8_next_byte_mask(bytes([0xE2, 0x82, 0xAC]), 1)
        self.assertTrue(final_slot[0x41])
        self.assertFalse(final_slot[0xC2])

        with self.assertRaises(ValueError):
            valid_utf8_next_byte_mask(bytes([0xF0]), 2)


    def test_utf8_next_byte_mask_rejects_invalid_prefixes_and_non_integer_bytes(self):
        with self.assertRaises(ValueError):
            valid_utf8_next_byte_mask(bytes([0xFF, 0x41]), 2)
        with self.assertRaises(ValueError):
            valid_utf8_next_byte_mask(bytes([0xE2, 0x28]), 2)
        with self.assertRaises(ValueError):
            valid_utf8_next_byte_mask([0x41, 1.5], 2)
        with self.assertRaises(ValueError):
            valid_utf8_next_byte_mask(b"A", 1.5)

    def test_evaluation_windows_score_each_target_once(self):
        raw = bytes((index % 251 for index in range(1000)))
        windows = evaluation_windows(raw, 128)
        targets = [
            start + position + 1
            for start, positions in windows
            for position in positions
        ]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertEqual(min(targets), 65)
        self.assertEqual(max(targets), len(raw) - 1)

    def test_source_evidence_split_is_repository_disjoint_and_identity_free(self):
        profiles = []
        for repository in ("owner/train", "owner/validation", "owner/challenge"):
            profiles.append({
                "repository": repository,
                "source_artifacts": {
                    "files": [{
                        "path": "src/example.py",
                        "artifact_kind": "python_source",
                        "parser": "ast",
                        "counts": {"operations": 1, "invariants": 1},
                        "operations": [{
                            "name": "transition",
                            "parameters": ["state: int"],
                            "return_annotation": "int",
                            "async": False,
                            "docstring_excerpt": "Apply a reversible state transition.",
                            "assertion_count": 1,
                            "source_status": "static_function_observed",
                        }],
                        "invariants": [{
                            "expression": "next_state >= 0",
                            "kind": "assertion_guard",
                            "source_status": "static_assertion_observed",
                        }],
                        "interfaces": [],
                        "test_evidence": [],
                        "workflow_pins": [{
                            "target_repository": "owner/challenge",
                            "workflow_path": ".github/workflows/test.yml",
                            "pinned_ref": "secret-source-ref",
                            "source_status": "static_workflow_pin_observed",
                        }],
                        "schema_ids": ["example.transition.v1"],
                        "content_sha256": "must-not-enter-model-input",
                    }]
                },
            })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.json"
            path.write_text(json.dumps(profiles), encoding="utf-8")
            documents, receipt = load_source_evidence_documents(
                path,
                {
                    "train": ["owner/train"],
                    "validation": ["owner/validation"],
                    "challenge": ["owner/challenge"],
                },
            )
        self.assertEqual(receipt["profile_count"], 3)
        self.assertEqual(receipt["artifact_count"], 3)
        self.assertEqual(
            set(documents),
            {"train", "validation", "challenge"},
        )
        for split_docs in documents.values():
            payload = split_docs[0]["content"].decode("utf-8")
            self.assertNotIn("owner/", payload)
            self.assertNotIn("must-not-enter-model-input", payload)
            self.assertNotIn("owner/challenge", payload)
            self.assertNotIn("secret-source-ref", payload)

    def test_cpu_training_smoke_selects_validation_checkpoint(self):
        train = (b"virtual layer invariant state transition " * 80)
        validation = (b"virtual layer state transition " * 20)
        model, receipt = train_model(
            train,
            validation,
            steps=2,
            batch_size=2,
            seed=19,
            eval_interval=1,
        )
        self.assertEqual(receipt["steps"], 2)
        self.assertIn(receipt["selected_step"], (1, 2))
        self.assertTrue(torch.isfinite(torch.tensor(receipt["best_validation_bits_per_byte"])))
        self.assertEqual(model.config.sequence_length, 128)


if __name__ == "__main__":
    unittest.main()
