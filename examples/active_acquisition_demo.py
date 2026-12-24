"""Synthetic demonstration of budgeted information-gain acquisition.

The likelihoods are declared predictions for a toy problem, not measurements
from an external source. The example selects one read, then updates the
hypothesis posterior from its interpreted outcome.
"""
import json

from tempsynth.acquisition import (
    AcquisitionBudget, AcquisitionQuery, apply_acquisition_observation,
    select_next_acquisition,
)


def main():
    source_address_fingerprint = "1" * 64
    candidates = (
        AcquisitionQuery(
            "deep-diagnostic",
            source_address_fingerprint,
            "fixture://external/diagnostic/deep",
            0, 10,
            ("normal", "anomalous"),
            (0.5, 0.5),
            ("positive", "negative"),
            ((1.0, 0.0), (0.0, 1.0)),
            "toy-likelihood-model", "1",
        ),
        AcquisitionQuery(
            "cheap-screen",
            source_address_fingerprint,
            "fixture://external/diagnostic/screen",
            10, 1,
            ("normal", "anomalous"),
            (0.5, 0.5),
            ("positive", "negative"),
            ((0.8, 0.2), (0.2, 0.8)),
            "toy-likelihood-model", "1",
        ),
    )
    plan = select_next_acquisition(
        candidates, AcquisitionBudget(max_bytes=10),
    )
    query = next(item for item in candidates if item.query_id == plan.query_id)
    receipt = apply_acquisition_observation(
        plan, query,
        source_address_fingerprint=source_address_fingerprint,
        observation_digest="2" * 64,
        observed_outcome="positive",
    )
    print(json.dumps({
        "selected_query": plan.query_id,
        "expected_information_gain_bits": plan.predicted_information_gain_bits,
        "information_gain_per_byte": plan.information_gain_per_byte,
        "actual_outcome": receipt.observed_outcome,
        "posterior": dict(receipt.posterior),
        "status": "synthetic_planning_demo_not_live_acquisition",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
