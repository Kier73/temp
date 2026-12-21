# Active attention model v0.1

## Purpose

Rank already-produced structural predictions for follow-up inspection under an explicit top-k budget. This is an attention selector, not a predictor or an acquisition executor.

## Source compatibility

The scoring and reason codes follow Structural Vision's AttentionPolicy implementation at source commit bc22dc795c71555ce83b9842c2831e5e0ee1407c, path src/structural_vision/attention.py. The upstream observer must provide target IDs, residuals (or null when no prediction is available), and uncertainty values.

For maximum observed residual r_max, normalized error e_i is residual_i/r_max when residual_i exists and r_max>0, otherwise zero. Priority is 0.75 e_i + 0.25 uncertainty_i for predicted units and uncertainty_i for units with no residual. The output retains the upstream residual as anomaly_score and labels insufficient context, high residual, limited context, or relative deviation.

Ties are resolved by descending priority, residual and target ID, matching the source policy. This tie rule is deterministic and tested.

## Graph integration

The structural active-observer example composes three operations: (1) tokenize a source-linked Structural Vision observation, (2) derive graph reachability with relational rules, and (3) rank upstream prediction records for inspection. A final report joins the inference and attention outputs.

The predictions are explicit external inputs from an upstream observer. TEMP does not fabricate residuals, claim to discover hidden visual states, or fetch more pixels. A future acquisition adapter must enforce the same source revision, read budget, intervention authority and receipt discipline as the Structural Vision / In-Formation-Space pipeline.

## Limitations

This version ranks a supplied prediction set. It does not implement the PredictiveObserver, learn a latent field, perform active reads, optimize a read policy against a random/rank baseline, or prove that the top-ranked region is semantically important. Priority is a heuristic ordering, not a calibrated probability.