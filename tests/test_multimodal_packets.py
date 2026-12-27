from __future__ import annotations

import hashlib
import unittest

from tempsynth.multimodal import (
    Feature,
    ModalityPacket,
    Relation,
    TrainingExample,
    quantize_q16_16,
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class MultimodalPacketTests(unittest.TestCase):
    def make_packet(self, features=None, relations=None):
        return ModalityPacket(
            packet_id="audio.case-01",
            modality="audio",
            source_sha256=digest(b"raw-audio"),
            sequence_index=0,
            features=tuple(features or (
                Feature("sample_rate_hz", 8000, "Hz", "observed"),
                Feature("pre_mode_omega", 3, "mod8", "derived"),
            )),
            relations=tuple(relations if relations is not None else (
                Relation("pre_mode_omega", "precedes", "sample_rate_hz", "candidate"),
            )),
            evidence_status="observed",
            timestamp_utc="2026-12-26T00:00:00Z",
            uncertainty_ppm=1250,
        )

    def test_feature_order_does_not_change_canonical_packet_identity(self):
        a = Feature("a_feature", 1, "unitless")
        b = Feature("b_feature", 2, "unitless")
        relation = (Relation("a_feature", "related_to", "b_feature"),)
        first = self.make_packet((b, a), relation)
        second = self.make_packet((a, b), relation)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.to_json_bytes(), second.to_json_bytes())
        self.assertEqual(first.to_token_bytes(), second.to_token_bytes())

    def test_predictive_view_excludes_packet_identity_and_source_provenance(self):
        features = (
            Feature("transition_sample", 129, "sample", "observed"),
            Feature("sample_rate_hz", 8000, "Hz", "observed"),
        )
        first = ModalityPacket(
            packet_id="audio.source-a",
            modality="audio",
            source_sha256=digest(b"raw-source-a"),
            sequence_index=0,
            features=features,
            timestamp_utc="2026-12-26T00:00:00Z",
        )
        second = ModalityPacket(
            packet_id="audio.source-b",
            modality="audio",
            source_sha256=digest(b"raw-source-b"),
            sequence_index=0,
            features=features,
            timestamp_utc="2026-12-27T00:00:00Z",
        )
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(first.to_token_bytes(), second.to_token_bytes())
        self.assertEqual(first.to_model_bytes(), second.to_model_bytes())
        model_view = first.to_model_bytes()
        self.assertNotIn(first.packet_id.encode(), model_view)
        self.assertNotIn(first.source_sha256.encode(), model_view)
        self.assertNotIn(b"TIMESTAMP_UTC", model_view)

    def test_float_features_are_rejected_until_quantized(self):
        with self.assertRaises(ValueError):
            Feature("mean_intensity", 0.5, "intensity")
        quantized = Feature(
            "mean_intensity_q16",
            quantize_q16_16(0.5),
            "Q16.16",
            "observed",
            "Q16.16",
        )
        self.assertEqual(quantized.value, 32768)

    def test_q16_16_quantization_is_deterministic_and_signed(self):
        self.assertEqual(quantize_q16_16(0.5), 32768)
        self.assertEqual(quantize_q16_16(-1.25), -81920)
        self.assertEqual(quantize_q16_16(0.1), 6554)
        self.assertEqual(quantize_q16_16(0.5 / 65536), 0)
        self.assertEqual(quantize_q16_16(1.5 / 65536), 2)

    def test_relations_must_reference_packet_features(self):
        with self.assertRaises(ValueError):
            ModalityPacket(
                packet_id="vision.case-01",
                modality="image",
                source_sha256=digest(b"image"),
                sequence_index=0,
                features=(Feature("patch_0", 1),),
                relations=(Relation("patch_0", "adjacent_to", "patch_1"),),
            )

    def test_packet_rejects_invalid_digest_modality_and_boolean_index(self):
        with self.assertRaises(ValueError):
            ModalityPacket("bad", "audio", "not-a-digest", 0, (Feature("x", 1),))
        with self.assertRaises(ValueError):
            ModalityPacket("bad", "radar", digest(b"x"), 0, (Feature("x", 1),))
        with self.assertRaises(ValueError):
            ModalityPacket("bad", "audio", digest(b"x"), True, (Feature("x", 1),))

    def test_packet_fingerprint_binds_source_and_evidence(self):
        packet = self.make_packet()
        changed_source = ModalityPacket(
            packet_id=packet.packet_id,
            modality=packet.modality,
            source_sha256=digest(b"different-audio"),
            sequence_index=packet.sequence_index,
            features=packet.features,
            relations=packet.relations,
            evidence_status=packet.evidence_status,
            timestamp_utc=packet.timestamp_utc,
            uncertainty_ppm=packet.uncertainty_ppm,
        )
        self.assertNotEqual(packet.fingerprint, changed_source.fingerprint)

    def test_training_target_is_separate_from_input_packet(self):
        packet = self.make_packet()
        target = "The audio signal changes phase mode at sample 129."
        example = TrainingExample(
            example_id="audio-shift-01",
            task="describe_transition",
            input_packet=packet,
            target_text=target,
            target_source_sha256=digest(b"ground-truth"),
            target_evidence_status="verified",
        )
        input_bytes = packet.to_token_bytes()
        training_bytes = example.to_training_bytes()
        self.assertNotIn(target.encode("utf-8"), input_bytes)
        self.assertIn(b"TARGET_JSON=", training_bytes)
        self.assertIn(target.encode("utf-8"), training_bytes)
        manifest = example.to_manifest()
        self.assertEqual(manifest["input_packet_fingerprint"], packet.fingerprint)
        self.assertEqual(manifest["target_source_sha256"], digest(b"ground-truth"))

    def test_training_stream_uses_predictive_view_not_identity_provenance(self):
        packet = self.make_packet()
        example = TrainingExample(
            example_id="audio-train-01",
            task="predict_transition",
            input_packet=packet,
            target_text='{"transition_sample":129}',
            target_source_sha256=digest(b"label-receipt"),
            target_evidence_status="verified",
        )
        training_bytes = example.to_training_bytes()
        self.assertNotIn(packet.packet_id.encode(), training_bytes)
        self.assertNotIn(packet.source_sha256.encode(), training_bytes)
        self.assertIn(b"MODALITY=AUDIO", training_bytes)
        self.assertIn(b"TARGET_JSON=", training_bytes)

    def test_candidate_target_is_preserved_as_metadata_but_not_trainable(self):
        packet = self.make_packet()
        example = TrainingExample(
            example_id="candidate-01",
            task="describe_transition",
            input_packet=packet,
            target_text="possible phase transition",
            target_source_sha256=digest(b"candidate-source"),
            target_evidence_status="candidate",
        )
        self.assertFalse(example.is_trainable)
        self.assertEqual(example.to_manifest()["target_evidence_status"], "candidate")
        with self.assertRaises(ValueError):
            example.to_training_bytes()

    def test_token_stream_keeps_modality_and_provenance_markers(self):
        packet = self.make_packet()
        stream = packet.to_token_bytes().decode("utf-8")
        self.assertIn("MODALITY=AUDIO", stream)
        self.assertIn("SOURCE_SHA256=" + digest(b"raw-audio"), stream)
        self.assertIn("EVIDENCE_STATUS=OBSERVED", stream)
        self.assertIn("RELATION", stream)
        self.assertTrue(stream.endswith("END_PACKET\n"))


if __name__ == "__main__":
    unittest.main()
