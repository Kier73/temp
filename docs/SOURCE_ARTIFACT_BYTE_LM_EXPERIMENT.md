# Source-artifact byte n-gram experiment

**Status:** completed, experimental only; no model promoted to a canonical release.

## Reproduction inputs

- Experiment workflow run: [TEMP run 52369853302](https://github.com/Kier73/temp/actions/runs/52369853302)
- Source exchange run: [In-Formation-Space run 52366522862](https://github.com/Kier73/In-Formation-Space/actions/runs/52366522862)
- Exchange repository commit: `458141f967374771243854d7938e6e158c133a18`
- Intelligent Emulation held-out commit: `93a810e1976a1dbc37d37505e017bc6a5a6e243b`
- Exchange input artifact digest: `859ad928c1bed568846e210d79c027edb99d15698b07ff4543097973d1c5b400`

The experiment trains on 28 peers and 756 directed exchanges. It uses the existing repository-disjoint 15/4/9 train/validation/challenge split.

## Corpus construction

The third corpus is built from typed source-artifact summaries, not source file bodies. It includes operation names/signatures, bounded docstring excerpts, interface fields, invariants, schema IDs, test evidence and workflow dependency pins.

| Partition | Documents | Bytes | Operations | Invariants | Test evidence |
|---|---:|---:|---:|---:|---:|
| Train | 198 | 450,168 | 1,571 | 699 | 329 |
| Validation | 44 | 83,426 | 260 | 121 | 95 |
| Challenge | 83 | 160,653 | 614 | 85 | 135 |

External mathematical, formal-mathematics, formal-papers and REA repositories remain challenge-only.

## Internal promotion results

The source-artifact order-4 candidate was accepted by the existing train/validation/challenge policy:
- Validation improvement over its corpus unigram: 69.10%.
- Challenge guard ratio: 0.329.

This is an internal corpus result, not proof of cross-repository generalization.

## Intelligent Emulation held-out evaluation

Five documents from Intelligent Emulation were held out from training and adaptation. Weighted bits per token were evaluated against both the corpus-specific unigram and the uniform 258-symbol baseline (`log2(258) ≈ 8.0112`).

| Corpus model | Higher-order model | Own unigram | Candidate minus unigram |
|---|---:|---:|---:|
| README | 7.3984 | 5.1534 | +2.2450 |
| Directed exchange | 10.5051 | 7.0181 | +3.4870 |
| Source-artifact metadata | 6.9477 | 5.7186 | +1.2291 |

Lower is better. All three higher-order candidates underperformed their own corpus unigram on this external holdout. The README and source-artifact candidates were better than uniform overall; the exchange candidate was worse than uniform.

## Interpretation

The source-artifact candidate was relatively better than the exchange candidate on Intelligent Emulation code and tests, but it did not beat its own unigram baseline. Therefore it is **not promoted** and is not part of the canonical byte-model release.

The experiment demonstrates that repository-disjoint internal challenge guards do not guarantee transfer to a new repository's source code. Increasing n-gram order can improve in-domain validation while harming cross-domain held-out likelihood.

The next promising direction is to preserve the typed source structures as relations—repository, artifact, operation, interface, invariant, test, schema and workflow pin—and learn/query those relationships directly. The semantic-memory and exchange-capability layers are better suited to this than treating all structural metadata as undifferentiated bytes.

## Claim boundary

These models are statistical byte priors. Their likelihood scores are not semantic correctness, causal explanation, verified invariants or proof of generalization. The experiment is reproducible from the pinned exchange epoch and held-out repository revisions, but it does not authorize model publication or replacement of the existing two-corpus release.
