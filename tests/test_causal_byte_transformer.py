from __future__ import annotations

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
