"""Use Structural Vision byte-window provenance to propose active range reads.

Predictions and likelihoods are explicit fixture inputs, not learned model
outputs. This demonstration tests that attention ranking, source byte spans,
and information-gain selection remain distinct and traceable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "Structural-Vision" / "src"))

from structural_vision.adapters.bytes import BytesAdapter
from tempsynth.acquisition import (
    AcquisitionBudget, acquisition_queries_from_structural_observation,
    select_next_acquisition,
)
from tempsynth.external import SourceAddress


def main():
    payload = b"ABCDEFGH12345678"
    address = SourceAddress(
        "fixture://external/byte-windows", "fixture-revision-1",
        "application/octet-stream", "strong", len(payload),
    )
    observation = BytesAdapter(window_size=8).observe(
        payload, source=address.locator,
    )
    predictions = (
        {"target_id": "window:0", "residual": 0.9, "uncertainty": 0.8},
        {"target_id": "window:1", "residual": 0.2, "uncertainty": 0.3},
    )
    common = {
        "hypotheses": ("normal", "anomalous"),
        "prior": (0.5, 0.5),
        "outcomes": ("positive", "negative"),
        "predictor_version": "fixture-1",
    }
    models = {
        "window:0": {
            **common,
            "likelihoods": ((0.6, 0.4), (0.4, 0.6)),
            "predictor_id": "weak-window-model",
        },
        "window:1": {
            **common,
            "likelihoods": ((0.95, 0.05), (0.05, 0.95)),
            "predictor_id": "strong-window-model",
        },
    }
    queries = acquisition_queries_from_structural_observation(
        observation, predictions, address, models,
        observation_revision=address.revision, top_k=2,
    )
    plan = select_next_acquisition(
        queries, AcquisitionBudget(max_bytes=16),
    )
    result = {
        "observation_units": len(observation.units),
        "candidate_queries": len(queries),
        "attention_rank_of_selected": plan.attention_rank,
        "selected_query": plan.query_id,
        "byte_start": plan.byte_start,
        "byte_length": plan.byte_length,
        "predicted_information_gain_bits": plan.predicted_information_gain_bits,
        "structural_observation_fingerprint": plan.structural_observation_fingerprint,
        "status": "structural-vision-provenance-fixture_not_live_read",
    }
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as stream:
            stream.write("# Structural attention to active acquisition\n\n")
            stream.write(f"- Selected target: `{plan.query_id}`\n")
            stream.write(f"- Attention rank: {plan.attention_rank}\n")
            stream.write(f"- Byte range: [{plan.byte_start}, {plan.byte_start + plan.byte_length})\n")
            stream.write("- Likelihoods: declared fixtures, not calibrated.\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
