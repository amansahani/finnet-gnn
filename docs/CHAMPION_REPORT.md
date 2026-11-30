# Champion study — synthetic evidence (corrected 2026-11-30)

This report records the preregistered champion/challenger comparison for
FinNet-GNN. It is based on the reproducible synthetic stream, not IEEE-CIS.
IEEE-CIS files and Kaggle credentials were unavailable at run time.

## Correction history

The first report incorrectly concluded that the GNN variants were unstable
under seed 42. A layer-by-layer audit found the root cause at the **artifact
cache boundary**, not in the model:

- the smoke test wrote checkpoints named `champion_temporal_seed42_*.pt`
- the full study reused those files because it only checked `Path.exists()`
- those checkpoints had `epochs=1`, while the study requested `epochs=12`
- their training history contained exactly one epoch with unchanged loss

The study script now validates the saved checkpoint metadata (`epochs`, `seed`,
`risk_gate`, `temporal_encoding`, `temporal_memory`, `time_dim`) before reuse.
All stale checkpoints were retrained. The corrected report supersedes the first
one; synthetic results still cannot establish real-world performance.

## Protocol

```bash
python scripts/champion_study.py \
  --events 12000 --seeds 42,7,13 \
  --protocols temporal,card-holdout,device-holdout,merchant-holdout \
  --epochs 12 --output artifacts/champion_report.json
```

- 11,995 synthetic events, fixed stream
- four protocols, three seeds, identical samples per comparison
- 12 epochs for every GNN checkpoint
- candidates: logistic, hist-GB, LightGBM, XGBoost, CatBoost, baseline GNN,
  risk-gated + Time2Vec GNN, temporal-memory GNN
- primary metric AP, with dollar recall, cost and ECE guardrails

## Aggregate results across all protocols

| Model | Mean AP | Mean cost | Mean ECE |
|---|---:|---:|---:|
| HistGradientBoosting | **0.999999** | **0.75** | **0.001018** |
| LightGBM | 0.999994 | 1.08 | 0.001417 |
| CatBoost | 0.999999 | 1.83 | 0.005133 |
| Baseline GNN | 0.999614 | 9.00 | 0.012001 |
| Temporal-memory GNN | 0.997283 | 73.33 | 0.010627 |
| XGBoost | 0.999822 | 2.00 | 0.003695 |
| Logistic | 0.999981 | 21.58 | 0.025975 |
| Risk-gated + Time2Vec GNN | 0.995371 | 194.50 | 0.021320 |

All models except the risk-gated variant score at or near AP ceiling. Cost and
calibration separate them.

## Temporal split

| Model | AP mean | AP min–max | Dollar recall | Cost mean | ECE |
|---|---:|---:|---:|---:|---:|
| Baseline GNN | 1.000 | 1.000–1.000 | 1.000 | 2.33 | 0.0027 |
| LightGBM | 1.000 | 1.000–1.000 | 1.000 | 0.00 | 0.00006 |
| Logistic | 1.000 | 1.000–1.000 | 1.000 | 0.00 | 0.00087 |
| HistGradientBoosting | 1.000 | 1.000–1.000 | 1.000 | 0.67 | 0.00064 |
| Temporal-memory GNN | 0.99997 | 0.99991–1.000 | 0.994 | 67.67 | 0.0086 |
| Risk-gated + Time2Vec | 0.99981 | 0.99956–1.000 | 0.975 | 229.33 | 0.0248 |

The corrected data show no GNN instability. The earlier apparent failure was
stale one-epoch checkpoints.

## Entity-held-out splits

| Protocol | AP ceiling families | Lowest mean cost | Lowest ECE |
|---|---|---|---|
| Card holdout | LightGBM, HistGradientBoosting | XGBoost 1.00 | HistGradientBoosting 0.0012 |
| Device holdout | CatBoost, HistGradientBoosting | HistGradientBoosting 1.00 | HistGradientBoosting 0.0016 |
| Merchant holdout | Logistic, XGBoost, CatBoost, LightGBM | HistGradientBoosting 0.00 | HistGradientBoosting 0.0006 |

## External web checks

Browser/web search was used to verify that the results match current findings
and to diagnose what might be wrong:

- Strong tabular baselines remain difficult to beat on fraud tasks. The public
  [Unified Risk Engine](https://github.com/jackalaka21/unified-risk-engine)
  repository reports IEEE-CIS PR-AUC 0.713 for a refitted tabular booster versus
  0.347 for its best graph model under a strict temporal protocol.
- [Label Information Enhanced Fraud Detection against Low Homophily in Graphs](https://doi.org/10.1145/3543507.3583373)
  (WWW 2023) reports that GNN fraud detectors often struggle under low
  homophily/camouflage. The synthetic generator here has strong entity
  homophily, so this does not explain our GNN result, but it matters for IEEE-CIS.
- [RGH-GNN](https://arxiv.org/abs/2610.27107) uses a **supervised LightGBM**
  risk signal to gate graph messages. FinNet’s risk gate currently uses a
  label-free heuristic EWMA, which is weaker and may explain why that variant
  underperforms the untargeted baseline GNN here.

## Decision

Use **HistGradientBoosting** as the synthetic champion/production default
candidate, with LightGBM as the dependency-light alternative.

A validation-only GNN tuning run subsequently produced a competitive GNN:
AP 0.99997, dollar recall 1.0, expected cost 3.0 and p95 GNN latency 0.303 ms.
See [GNN_TUNING.md](GNN_TUNING.md). It still does not outperform the
tree baselines on calibration/cost, so keep all GNN variants as challengers in
shadow mode. Do not promote a GNN based on synthetic evidence. Re-run the same
protocol on IEEE-CIS before changing the decision.

## Root-cause rule extracted

The cache validator now compares full model configuration **and** a dataset
fingerprint; checkpoint filenames also include event count and fingerprint
prefix. A stale checkpoint is a silent experiment-design failure.
`champion_study.py` now trains tabular baselines once per protocol/seed and
reuses those scores across the three GNN variants.

## Limitations

- Synthetic generator is deliberately separable; AP near 1.0 is expected.
- Three seeds provide stability evidence, not statistical confidence intervals.
- Cost uses configured FP/FN weights, not measured analyst economics.
- No hyperparameter search; default configurations used consistently.
- No IEEE-CIS result; the production model decision is provisional.
