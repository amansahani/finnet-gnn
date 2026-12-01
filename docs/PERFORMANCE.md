# Performance

Numbers below are reproducible local measurements, not guarantees on other hardware or real payment traffic. Synthetic fraud is deliberately separable; the current strongest real-data evidence is the full original ULB dataset with derived pseudo-entities.

## Released checkpoint

The full original ULB checkpoint is published as `finnet_gnn_ulb_full.pt` in
[v0.3.0](https://github.com/amansahani/finnet-gnn/releases/tag/v0.3.0).

```text
source:   ulb
SHA-256:  9a7ef64478f94aaebd467fde5c9525334ffe8344307cea459394f66d7a8098e4
parameters: 23,937
```

The released model card states that ULB entities are derived pseudo-entities and that the checkpoint is not production evidence. Dataset CSVs are not released.

## Evidence map

| Evidence | Purpose | Can it prove real-world fraud performance? |
|---|---|---|
| Synthetic stream | Pipeline validation, reproducible demo, multi-seed champion study | No |
| PaySim sample | External negative result with derived account entities | No |
| ULB first 100,000 rows | Small external comparison | No |
| Full original ULB | Current headline benchmark | No; ULB has no real network identities |
| TCP simulation | Server/policy integration smoke test | No; it is generated traffic |

No IEEE-CIS score is claimed. No PCI-DSS, EMV, HSM, acquirer, or production certification is claimed.

## Environment

- Recorded host: Apple Silicon macOS, CPU-only PyTorch.
- Default inference: one PyTorch intra-op thread, 24 features per node, two GNN layers, hidden width 64, 128-node snapshot cap.
- 20 ms budget covers model scoring. It does not include TCP, upstream authorisation, or firewall execution.
- Current test suite: 62 passed.
- Static checks: `ruff check src tests scripts` and `ruff format --check src tests scripts` passed.

## 1. Full original ULB benchmark

Download and hash are documented in `DATASET.md`. The verified file has 284,807 events and SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

Split:

```text
training events: 227,845
test events:     56,962
held-out snapshots: 300
held-out fraud:     75
held-out normal:    225
```

Reproduce:

```bash
python -m finnet train --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 --epochs 12 \
  --output artifacts/ulb_full_gnn.pt

python -m finnet baseline-run --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/ulb_full_gnn.pt \
  --protocol temporal --calibration-method none \
  --json-out artifacts/ulb_original_downloaded.verification.json
```

### Model comparison

Cost uses `FP=1`, `FN=10`. Dollar recall uses the original ULB `Amount` field.

| Model | AP | ROC-AUC | Precision @0.5 | Recall @0.5 | Dollar recall | Expected cost |
|---|---:|---:|---:|---:|---:|---:|
| **GNN** | **0.899735** | **0.939200** | 0.813333 | **0.813333** | **0.797776** | **154** |
| Logistic | 0.895909 | 0.934874 | 0.805556 | 0.773333 | 0.655092 | 184 |
| CatBoost | 0.871969 | 0.921185 | 0.915254 | 0.720000 | 0.646189 | 215 |
| XGBoost | 0.862554 | 0.918400 | 0.885246 | 0.720000 | 0.641433 | 217 |
| LightGBM | 0.864651 | 0.918815 | 0.912281 | 0.693333 | 0.645709 | 235 |
| HistGradientBoosting | 0.873818 | 0.925156 | 0.923077 | 0.640000 | 0.608565 | 274 |

Result: the GNN is best on AP, ROC-AUC, recall, dollar recall, and configured cost on this holdout. CatBoost and LightGBM have higher precision but lower recall.

The only 300 held-out snapshots contain 75 frauds. This is a small test set; no statistical dominance claim is made without the bootstrap results below.

### Full-population replay

The 300-snapshot test set is stratified: all 75 frauds plus 225 sampled normal transactions. To measure operational FP/FN counts, every one of the 56,962 test events was replayed through the same graph, telemetry, `RiskScorer`, and model checkpoint used by the server. The server itself was not loaded as a TCP process for this replay; the scoring path is the same.

```text
test events: 56,962
test fraud:  75
test normal: 56,887
fraud rate:  0.1316%
AP:          0.144128
ROC-AUC:     0.933639
```

AP is much lower than the 0.899735 stratified-sample AP because the normal population is 56,887 rather than 225. The no-skill AP baseline is about 0.001316; AP 0.144 is roughly 109x that baseline. ROC-AUC stays close to the sampled value.

Score distribution overlap remains:

```text
minimum fraud score:  0.06394275
maximum normal score: 0.96624649
```

| Threshold / use | TP | FP | FN | TN | Recall | Precision | FP rate | Fraud missed | Expected cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.55 review | 60 | 3,635 | 15 | 53,252 | 0.8000 | 0.0162 | 6.39% | 1608.55 | 3,785 |
| 0.50 binary comparator | 61 | 4,192 | 14 | 52,695 | 0.8133 | 0.0143 | 7.37% | 1563.04 | 4,332 |
| 0.45 first non-ALLOW | 63 | 4,874 | 12 | 52,013 | 0.8400 | 0.0128 | 8.57% | 1367.14 | 4,994 |
| 0.232 practical | 68 | 10,297 | 7 | 46,590 | 0.9067 | 0.0066 | 18.10% | 354.93 | 10,367 |
| 0.116 recall-first | 72 | 23,076 | 3 | 33,811 | 0.9600 | 0.0031 | 40.56% | 70.07 | 23,106 |
| 0.076 near-zero FN | 74 | 36,725 | 1 | 20,162 | 0.9867 | 0.0020 | 64.56% | 19.95 | 36,735 |
| zero-FN empirical | 75 | 43,481 | 0 | 13,406 | 1.0000 | 0.0017 | 76.43% | 0.00 | 43,481 |

**Operational conclusion:** at the server's first mitigation threshold (`0.45`), the model flags 63 of 75 frauds but produces 4,874 false positives among 56,887 normal transactions. Recall-first thresholds reduce FN but create tens of thousands of FPs. There is no low-FP, high-recall operating point on the full population. Use lower thresholds for step-up/manual review, not hard quarantine. Hard quarantine must respect an FP budget and should be validated before enforcement.

### Industry-style recall at fixed FPR

Fraud systems normally choose an alert budget before choosing a threshold. The table below maximizes recall at fixed false-positive-rate limits on the full held-out population. These are diagnostic budgets; deployment thresholds must come from validation data.

| FPR budget | Threshold | TP | FP | FN | Recall | Precision | Alerts | Fraud missed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ≤1% | 0.9121 | 43 | 501 | 32 | 0.5733 | 0.0790 | 544 | 6289.00 |
| ≤2% | 0.8564 | 49 | 1,011 | 26 | 0.6533 | 0.0462 | 1,060 | 4415.80 |
| ≤5% | 0.6745 | 55 | 2,443 | 20 | 0.7333 | 0.0220 | 2,498 | 3762.10 |
| ≤10% | 0.4514 | 63 | 4,850 | 12 | **0.8400** | 0.0128 | 4,913 | 1367.14 |
| ≤20% | 0.2357 | 68 | 10,135 | 7 | 0.9067 | 0.0067 | 10,203 | 354.93 |

An FPR of 1–5% is a defensible starting band for manual review or step-up authentication. Ten percent is only defensible when review capacity is high. Twenty percent produces too many alerts for a default production policy. Hard blocking or quarantine should not be triggered by these thresholds alone.

A practical tiered policy is:

```text
score >= 0.6745  -> high-risk review or step-up; about 5% FPR, 73% recall
score >= 0.4514  -> expanded review queue; about 10% FPR, 84% recall
score >= 0.86    -> quarantine candidate only after validation/calibration
```

The current `0.86` quarantine band catches 48/75 frauds with 984 FPs (`1.73%` FPR) on this test set, but its low recall means it cannot be the only fraud control. The `0.96` terminate band is too strict as a primary detector: 9/75 frauds and 34 FPs.

Outputs: `artifacts/ulb_full_population_inference.json`, `artifacts/ulb_full_population_scores.npz`, and `artifacts/ulb_industry_operating_points.json`.

### Default-threshold confusion

At score threshold `0.5`:

```text
TP = 61
FP = 14
FN = 14
TN = 211

fraud amount caught = 6166.22
fraud amount missed = 1563.04
total fraud amount  = 7729.259885
```

The missed amount is material. Threshold selection and ensemble behaviour are analysed below.

## 2. Threshold operating points

The holdout contains **300 transactions: 75 true frauds and 225 normal transactions**. `FP rate` is `FP / 225`; `alert volume` is `(TP + FP) / 300`.

| Target | Threshold | TP | FP | FN | TN | Recall | Precision | FP rate | Alert volume | Dollar recall | Fraud missed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lower FP | 0.232 | 68 | 35 | 7 | 190 | 0.9067 | 0.6602 | 15.6% | 34.3% | 0.9541 | 354.93 |
| Recall ≥95% | 0.116 | 72 | 86 | 3 | 139 | 0.9600 | 0.4557 | 38.2% | 52.7% | 0.9909 | 70.07 |
| Recall ≥98% | 0.076 | 74 | 147 | 1 | 78 | 0.9867 | 0.3348 | 65.3% | 73.7% | 0.9974 | 19.95 |
| Zero FN | 0.0639427677 | 75 | 175 | 0 | 50 | 1.0000 | 0.3000 | 77.8% | 83.3% | 1.0000 | 0.00 |

### Interpretation

- **Hard quarantine:** `0.232` is the defensible compromise: 7 FN, 35 FP, 15.6% FP rate.
- **Step-up or manual review:** `0.116` catches 72/75 frauds and 99.09% fraud amount, but creates 86 FP.
- **Do not hard-quarantine at `0.116` or `0.06394`.** At the zero-FN point, 175 of 225 normal transactions are flagged. That is poor precision and poor FP performance.
- Fraud and normal scores overlap: `score_min_fraud=0.06394`, `score_max_normal=0.89766`. No threshold gives zero FN and low FP.

These thresholds were measured on the test holdout for analysis. Production thresholds must be selected on validation data. Outputs: `artifacts/ulb_threshold_sweep.verification.json` and `artifacts/ulb_recall_first.verification.json`.

### Other objective points

| Objective | Threshold | Accuracy | Recall | Precision | F1 | F2 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max accuracy | 0.583 | 0.9167 | 0.7867 | 0.8676 | 0.8252 | 0.8016 | 9 | 16 |
| Max F1 | 0.534 | 0.9167 | 0.8133 | 0.8472 | 0.8299 | 0.8199 | 11 | 14 |
| Max F2 / balanced accuracy | 0.386 | 0.9000 | 0.8667 | 0.7647 | 0.8125 | 0.8442 | 20 | 10 |

Output: `artifacts/ulb_operating_points.verification.json`.

## 3. Bootstrap ensemble study

Command:

```bash
make ensemble-bootstrap
```

Protocol:

- Full original ULB population.
- 1,000 bootstrap resamples, seed 42.
- Fixed ensembles; no member, weight, or threshold selected from test scores.
- Fixed decision threshold `0.5`.
- GNN test scores cached in `artifacts/ulb_full_test_scores.npz`.

| Candidate | AP [95% CI] | ROC-AUC [95% CI] | Recall @0.5 | Precision @0.5 | FP | FN | Fraud missed |
|---|---|---|---:|---:|---:|---:|---:|
| GNN | 0.8997 [0.8423, 0.9476] | **0.9392** [0.9001, 0.9724] | 0.8133 | 0.8133 | 14 | 14 | 1563.04 |
| Logistic | 0.8959 [0.8414, 0.9429] | 0.9349 [0.8959, 0.9698] | 0.7733 | 0.8056 | 14 | 17 | 2665.88 |
| Probability mean, all | 0.8949 [0.8389, 0.9447] | 0.9341 [0.8940, 0.9710] | 0.7333 | 0.9322 | 4 | 20 | 2761.90 |
| Rank mean, all | **0.9019** [0.8473, 0.9499] | 0.9353 [0.8960, 0.9738] | 0.9333 | 0.4575 | 83 | 5 | 329.95 |
| Rank mean, GNN+trees | 0.8966 [0.8404, 0.9475] | 0.9318 [0.8919, 0.9715] | 0.9333 | 0.4375 | 90 | 5 | 150.84 |
| Probability mean, GNN+trees | 0.8907 [0.8328, 0.9424] | 0.9341 [0.8959, 0.9701] | 0.7067 | 0.9298 | 4 | 22 | 2764.90 |

Paired AP bootstrap differences:

```text
rank_mean_all - GNN:       +0.00235, CI [-0.01174, +0.01687]
rank_mean_all - logistic:  +0.00594, CI [-0.01047, +0.02303]
rank_gnn_trees - GNN:      -0.00348, CI [-0.01904, +0.01253]
prob_mean_all - GNN:       -0.00430, CI [-0.02260, +0.01387]
```

Conclusion: no ensemble reliably beats the GNN. Rank averaging has the highest point AP and high recall at `0.5`, but poor precision and 83–90 false positives. Rank outputs are empirical percentiles, not calibrated probabilities, so `0.5` is arbitrary for them.

Outputs:

```text
artifacts/ulb_ensemble_bootstrap.json
artifacts/ulb_ensemble_bootstrap_predictions.npz
artifacts/ulb_ensemble_paired_bootstrap.json
```

## 4. Calibration

```bash
python -m finnet calibrate --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/ulb_full_gnn.pt \
  --method isotonic \
  --output artifacts/ulb_calibrator.json
```

Isotonic calibration improves ECE from `0.075146` to `0.045540`, but recall at 0.5 falls from `0.813333` to `0.680000`, and dollar recall falls from `0.797776` to `0.480532`. It is not a fix for missed fraud. `finnet calibrate` reports actual test amounts; `baseline-run` raw sections are the fraud-amount reference.

Output: `artifacts/ulb_calibration.verification.json`.

## 5. Network server smoke test

Server command:

```bash
python -m finnet serve \
  --model artifacts/ulb_full_gnn.pt \
  --host 127.0.0.1 --port 8583 \
  --metrics-port 9101 \
  --trust-client-subnet
```

TCP client:

```bash
python -m finnet simulate \
  --host 127.0.0.1 --port 8583 \
  --events 120 --fraud-share 0.6 \
  --json-out artifacts/tcp_fraud_check.verification.json
```

Successful run:

```text
sent=66, responses=25, closed=41, errors=0
QUARANTINE=25, response_code=05
legitimate:   35 sent, 17 responses, 18 closed
card_testing:  6 sent,  1 response,   5 closed
botnet:       25 sent,  7 responses, 18 closed
latency p50/p95/p99: 9.33 / 15.89 / 16.45 ms
```

This verifies TCP framing, ISO decoding, graph/score/policy execution, and clean server shutdown. It does **not** measure recall/AUC because `finnet simulate` generates its own traffic without per-message truth labels.

## 6. Synthetic benchmark

Synthetic data is deliberately separable. The current default synthetic checkpoint reports:

| Metric | Value |
|---|---:|
| ROC-AUC | 1.000 |
| PR-AUC / AP | 1.000 |
| Accuracy @0.5 | 0.998075 |
| Precision @0.5 | 0.992278 |
| Recall @0.5 | 1.000 |
| Train/test snapshots | 2,783 / 1,039 |
| Parameters | 23,937 |
| Recorded training time | 17.67 s |

Synthetic champion study: HistGradientBoosting has mean AP `0.999999`, mean cost `0.75`, mean ECE `0.001018` across four protocols and three seeds. GNN variants remain challengers on synthetic evidence. Reproduce with `make champion-study`.

Tuned synthetic GNN: AP `0.999970`, ROC-AUC `0.999990`, precision `0.988462`, recall `1.000`, expected cost `3.0`. Reproduce with `make tune-gnn`. The checkpoint is generated and not committed.

## 7. Latency

Current local benchmark:

```bash
python -m finnet benchmark --model artifacts/risk_gnn.pt --iterations 2000
```

| Stage | p50 | p95 | p99 |
|---|---:|---:|---:|
| Graph update + snapshot + GNN + policy-ready score | 0.617 ms | 0.882 ms | 1.020 ms |
| GNN forward only | 0.201 ms | 0.236 ms | 0.275 ms |

100% of 2,000 iterations stayed within the 20 ms scoring budget; zero fallbacks. Re-run locally; these are not cross-machine guarantees.

## 8. Smaller external checks

- **PaySim sample:** 30,181 events, 181 frauds, 6,037 test. LightGBM AP `0.941`; GNN AP `0.373`. Trees won.
- **ULB first 100,000 rows:** 223 frauds, 20,000 test. GNN AP `0.763`, ROC-AUC `0.865`; logistic AP `0.735`. No dollar-recall win for GNN in that recorded sample.
- **IEEE-CIS:** no run; Kaggle data/credentials were unavailable.

## 9. Limitations

- 75 frauds in the full ULB holdout; thresholds and paired bootstrap intervals are exploratory.
- ULB has no real card, device, merchant, or IP fields.
- Derived pseudo-entities are not recovered payment identities.
- Monetary `Amount` is original ULB data, but no real payment-network cost model is available.
- `baseline-run` classical baseline features are 57 structural dimensions, not the 24 GNN inputs only.
- The deployed policy ladder is driven by calibrated score when a calibrator is configured. Thresholds in this document are analysis, not production defaults.

Dataset sources are in `../sources.md`. Dataset download and derivation details are in `DATASET.md`.
