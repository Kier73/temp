"""Active-inspection ranking ported from Structural Vision's attention contract.

This module accepts predictions already produced by an observer. It does not
pretend to acquire new source evidence or generate predictions itself.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from .composition import CompositionError


def select_attention_targets(
    predictions: list[Mapping[str, Any]], top_k: int = 5
) -> dict[str, Any]:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise CompositionError("top_k must be a non-negative integer")
    if not isinstance(predictions, list):
        raise CompositionError("predictions must be an array")

    normalized = []
    seen = set()
    for item in predictions:
        if not isinstance(item, Mapping) or set(item) != {"target_id", "residual", "uncertainty"}:
            raise CompositionError("prediction fields must be target_id, residual and uncertainty")
        target_id = item["target_id"]
        if not isinstance(target_id, str) or not target_id:
            raise CompositionError("prediction target_id must be non-empty text")
        if target_id in seen:
            raise CompositionError("prediction target IDs must be unique")
        seen.add(target_id)
        residual = item["residual"]
        uncertainty = item["uncertainty"]
        if residual is not None:
            if isinstance(residual, bool) or not isinstance(residual, (int, float)):
                raise CompositionError("residual must be a finite non-negative number or null")
            if not math.isfinite(float(residual)) or residual < 0:
                raise CompositionError("residual must be a finite non-negative number or null")
            residual = float(residual)
        if isinstance(uncertainty, bool) or not isinstance(uncertainty, (int, float)):
            raise CompositionError("uncertainty must be a finite number in [0, 1]")
        uncertainty = float(uncertainty)
        if not math.isfinite(uncertainty) or not 0.0 <= uncertainty <= 1.0:
            raise CompositionError("uncertainty must be a finite number in [0, 1]")
        normalized.append((target_id, residual, uncertainty))

    maximum = max((residual for _, residual, _ in normalized if residual is not None), default=0.0)
    scored = []
    for target_id, residual, uncertainty in normalized:
        normalized_error = residual / maximum if residual is not None and maximum > 0 else 0.0
        priority = (
            0.75 * normalized_error + 0.25 * uncertainty
            if residual is not None else uncertainty
        )
        scored.append((priority, residual, target_id, uncertainty, normalized_error))
    # Match Structural Vision's stable policy: descending priority, residual,
    # then target ID. The tie rule is deliberately explicit and tested.
    scored.sort(
        key=lambda item: (item[0], item[1] if item[1] else -1.0, item[2]),
        reverse=True,
    )

    targets = []
    for rank, (priority, residual, target_id, uncertainty, normalized_error) in enumerate(scored[:top_k], 1):
        if residual is None:
            reason = "insufficient_context"
        elif normalized_error >= 0.8:
            reason = "high_structural_residual"
        elif uncertainty >= 0.5:
            reason = "limited_context"
        else:
            reason = "relative_structural_deviation"
        targets.append({
            "unit_id": target_id,
            "rank": rank,
            "priority": priority,
            "uncertainty": uncertainty,
            "anomaly_score": residual,
            "reason": reason,
        })
    return {
        "targets": targets,
        "budget": top_k,
        "candidate_count": len(predictions),
    }


def register_attention_evaluator(registry) -> None:
    """Register the source-compatible attention selection operator."""
    def evaluate(config, inputs):
        if set(config) != {"top_k"} or set(inputs) != {"predictions"}:
            raise CompositionError("attention adapter contract mismatch")
        return select_attention_targets(inputs["predictions"], config["top_k"])

    registry.register("structural_attention", "1", evaluate)
