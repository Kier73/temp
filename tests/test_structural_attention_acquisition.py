import unittest
from dataclasses import dataclass

from tempsynth.acquisition import (
    AcquisitionBudget, AcquisitionError,
    acquisition_queries_from_structural_observation,
    select_next_acquisition,
)
from tempsynth.external import SourceAddress


@dataclass
class Provenance:
    source: str
    locator: str
    byte_start: int
    byte_end: int


@dataclass
class Unit:
    id: str
    modality: str
    kind: str
    features: dict
    position: dict
    provenance: Provenance
    metadata: dict


@dataclass
class Relationship:
    source_id: str
    target_id: str
    kind: str
    weight: float = 1.0


@dataclass
class Observation:
    source_id: str
    modality: str
    units: tuple
    relationships: tuple = ()


@dataclass
class Prediction:
    target_id: str
    residual: float | None
    uncertainty: float


class StructuralAttentionAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.address = SourceAddress(
            "fixture://structural/source", "revision-1",
            "application/octet-stream", "strong", 64,
        )
        self.observation = Observation(
            "observation-1",
            "bytes",
            (
                Unit(
                    "window-a", "bytes", "byte_window",
                    {"entropy": 0.7}, {"offset": 0.0},
                    Provenance(self.address.locator, "bytes[0:8]", 0, 8), {},
                ),
                Unit(
                    "window-b", "bytes", "byte_window",
                    {"entropy": 0.2}, {"offset": 16.0},
                    Provenance(self.address.locator, "bytes[16:24]", 16, 24), {},
                ),
            ),
        )
        self.predictions = (
            Prediction("window-a", 0.9, 0.8),
            Prediction("window-b", 0.2, 0.3),
        )
        self.models = {
            "window-a": {
                "hypotheses": ("normal", "anomalous"),
                "prior": (0.5, 0.5),
                "outcomes": ("positive", "negative"),
                "likelihoods": ((0.6, 0.4), (0.4, 0.6)),
                "predictor_id": "window-a-model",
                "predictor_version": "1",
            },
            "window-b": {
                "hypotheses": ("normal", "anomalous"),
                "prior": (0.5, 0.5),
                "outcomes": ("positive", "negative"),
                "likelihoods": ((0.95, 0.05), (0.05, 0.95)),
                "predictor_id": "window-b-model",
                "predictor_version": "1",
            },
        }

    def test_attention_targets_become_exact_source_bound_range_queries(self):
        queries = acquisition_queries_from_structural_observation(
            self.observation, self.predictions, self.address, self.models,
            observation_revision=self.address.revision, top_k=2,
        )
        by_id = {item.query_id: item for item in queries}
        self.assertEqual(by_id["window-a"].byte_start, 0)
        self.assertEqual(by_id["window-a"].byte_length, 8)
        self.assertEqual(by_id["window-b"].byte_start, 16)
        self.assertEqual(by_id["window-b"].byte_length, 8)
        self.assertEqual(by_id["window-a"].source_address_fingerprint, self.address.fingerprint)
        self.assertEqual(by_id["window-a"].attention_rank, 1)
        self.assertEqual(by_id["window-b"].attention_rank, 2)
        self.assertIsNotNone(by_id["window-a"].structural_observation_fingerprint)

    def test_information_gain_can_override_residual_attention_rank(self):
        queries = acquisition_queries_from_structural_observation(
            self.observation, self.predictions, self.address, self.models,
            observation_revision=self.address.revision, top_k=2,
        )
        plan = select_next_acquisition(queries, AcquisitionBudget(max_bytes=16))
        self.assertEqual(plan.query_id, "window-b")
        self.assertEqual(plan.attention_rank, 2)

    def test_target_range_must_belong_to_same_source_address(self):
        wrong = SourceAddress(
            "fixture://other/source", "revision-1",
            "application/octet-stream", "strong", 64,
        )
        with self.assertRaises(AcquisitionError):
            acquisition_queries_from_structural_observation(
                self.observation, self.predictions, wrong, self.models,
                observation_revision=self.address.revision,
            )

    def test_missing_likelihood_model_is_not_replaced_by_residual_heuristic(self):
        with self.assertRaises(AcquisitionError):
            acquisition_queries_from_structural_observation(
                self.observation, self.predictions, self.address,
                {"window-a": self.models["window-a"]},
                observation_revision=self.address.revision, top_k=2,
            )

    def test_observation_revision_must_match_source_address(self):
        with self.assertRaises(AcquisitionError):
            acquisition_queries_from_structural_observation(
                self.observation, self.predictions, self.address, self.models,
                observation_revision="different-revision", top_k=2,
            )

    def test_byte_end_is_exclusive(self):
        queries = acquisition_queries_from_structural_observation(
            self.observation, self.predictions, self.address, self.models,
            observation_revision=self.address.revision, top_k=1,
        )
        self.assertEqual(queries[0].byte_length, 8)

    def test_observation_fingerprint_changes_when_provenance_changes(self):
        first = acquisition_queries_from_structural_observation(
            self.observation, self.predictions, self.address, self.models,
            observation_revision=self.address.revision, top_k=2,
        )[0].structural_observation_fingerprint
        self.observation.units[0].provenance.byte_end = 7
        second = acquisition_queries_from_structural_observation(
            self.observation, self.predictions, self.address, self.models,
            observation_revision=self.address.revision, top_k=2,
        )[0].structural_observation_fingerprint
        self.assertNotEqual(first, second)

    def test_candidate_likelihood_models_must_share_a_prior(self):
        altered = dict(self.models)
        altered["window-b"] = dict(self.models["window-b"])
        altered["window-b"]["prior"] = (0.6, 0.4)
        with self.assertRaises(AcquisitionError):
            acquisition_queries_from_structural_observation(
                self.observation, self.predictions, self.address, altered,
                observation_revision=self.address.revision, top_k=2,
            )


if __name__ == "__main__":
    unittest.main()
