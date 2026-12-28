from __future__ import annotations

import unittest

from tempsynth.byte_ngram import (
    BOS,
    EOS,
    VOCAB_SIZE,
    ByteNGramModel,
    train_byte_ngram,
)


class ByteNGramModelTests(unittest.TestCase):
    def setUp(self):
        self.documents = (b"abababab", b"abababab", b"abababab")

    def test_training_is_deterministic_and_document_order_independent(self):
        first = train_byte_ngram(self.documents, order=3)
        second = train_byte_ngram(tuple(reversed(self.documents)), order=3)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.manifest(), second.manifest())

    def test_manifest_round_trip_preserves_model_identity(self):
        model = train_byte_ngram(self.documents, order=2)
        restored = ByteNGramModel.from_json_bytes(model.to_json_bytes())
        self.assertEqual(model.fingerprint, restored.fingerprint)
        self.assertEqual(model.predict_next([BOS, BOS]), restored.predict_next([BOS, BOS]))

    def test_smoothed_probabilities_normalize_for_seen_and_unseen_contexts(self):
        model = train_byte_ngram(self.documents, order=3)
        for history in ([BOS, BOS, BOS], [ord("a"), ord("b"), ord("a")], [1, 2]):
            total = sum(model.probability(history, token) for token in range(VOCAB_SIZE))
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_byte_probabilities_renormalize_over_emitted_vocabulary(self):
        model = train_byte_ngram(self.documents, order=3)
        for history in ([BOS, BOS, BOS], [ord("a"), ord("b"), ord("a")], [1, 2]):
            probabilities = [model.byte_probability(history, token) for token in range(256)]
            self.assertAlmostEqual(sum(probabilities), 1.0, places=12)
            raw = [model.probability(history, token) for token in range(256)]
            normalizer = sum(raw)
            for token in range(256):
                self.assertAlmostEqual(
                    probabilities[token],
                    raw[token] / normalizer,
                    places=12,
                )

    def test_byte_probability_rejects_special_tokens(self):
        model = train_byte_ngram(self.documents, order=1)
        with self.assertRaises(ValueError):
            model.byte_probability([BOS], EOS)

    def test_higher_order_model_beats_unigram_on_repeated_sequence(self):
        unigram = train_byte_ngram(self.documents, order=0)
        trigram = train_byte_ngram(self.documents, order=3)
        held_out = b"abababab"
        self.assertLess(trigram.bits_per_token(held_out), unigram.bits_per_token(held_out))

    def test_greedy_generation_is_deterministic(self):
        model = train_byte_ngram(self.documents, order=2)
        first = model.generate(b"ab", max_new_tokens=16)
        second = model.generate(b"ab", max_new_tokens=16)
        self.assertEqual(first, second)
        self.assertIsInstance(first, bytes)

    def test_empty_training_corpus_is_rejected(self):
        with self.assertRaises(ValueError):
            train_byte_ngram([], order=2)

    def test_model_records_integer_training_state(self):
        model = train_byte_ngram(self.documents, order=2)
        manifest = model.manifest()
        self.assertEqual(manifest["training_state"], "integer_counts_only")
        self.assertEqual(manifest["special_tokens"], {"BOS": BOS, "EOS": EOS})
        self.assertTrue(all(isinstance(row[2], int) for row in manifest["counts"]))


if __name__ == "__main__":
    unittest.main()
