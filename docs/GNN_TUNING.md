# GNN tuning on the Mac (2026-11-30)

This document records the validation-only GNN tuning run on the Apple Silicon
Mac. The test split was sealed until the final evaluation.

## Population and split ratios

Requested synthetic events: **12,000**  
Actual unique population after generation: **11,995**

| Class | Count | Share |
|---|---:|---:|
| Total | 11,995 | 100.00% |
| Fraud | 955 | 7.96% |
| Normal | 11,040 | 92.04% |

Attack composition:

| Attack type | Count |
|---|---:|
| Card testing | 400 |
| Botnet | 345 |
| Account takeover | 210 |

Outer protocol splits, using the temporal protocol for tuning:

| Split | Events | Fraud | Ratio of total |
|---|---:|---:|---:|
| Train | 9,596 | 698 | 80.03% |
| Test | 2,399 | 257 | 20.00% |

Inner split of the training side for validation-only tuning:

| Split | Events | Ratio of train | Ratio of total |
|---|---:|---:|---:|
| Fit | 7,676 | 80.00% | 63.99% |
| Validation | 1,920 | 20.00% | 16.01% |

Snapshot counts retained by stratified sampling:

| Split | Snapshots |
|---|---:|
| Fit | 2,595 |
| Validation | 158 |
| Full train | 2,783 |
| Test | 1,039 |

Other entity-holdout outer splits in the champion study:

| Protocol | Train events | Test events | Train share | Test share |
|---|---:|---:|---:|---:|
| Card holdout | 9,130 | 2,865 | 76.12% | 23.88% |
| Device holdout | 9,030 | 2,965 | 75.28% | 24.72% |
| Merchant holdout | 8,941 | 3,054 | 74.54% | 25.46% |

## Compute

- Host: Apple Silicon Mac
- Device: CPU, four PyTorch threads
- MPS was checked and a forward pass succeeded, but the tiny GNN is faster and
  more deterministic on CPU; CPU was therefore used for the long search.
- Runtime for validation-selected final run: about 1.7 seconds.
- Full 36-configuration search: all configurations reached validation AP 1.0
  and validation expected cost 0.0; selection could not discriminate.

## Selection rule

Because validation AP and cost saturated, the tie-break was:

```text
lowest validation expected cost → highest validation AP → smallest hidden width → earliest epoch
```

Selected configuration:

```text
learning_rate = 0.001
hidden_dim    = 32
dropout       = 0.0
epochs        = 2
```

The full search result is `artifacts/gnn_tuning_report.json`.

The `--gateway` option accepts `baseline_gnn`, `risk_gate_time2vec` and
`temporal_memory_gnn`; the last one enables the temporal-memory GNN.

## Final test result

The selected model was retrained on the full training population and then
evaluated once on the sealed test population.

| Metric | Value |
|---|---:|
| AP | 0.999970 |
| ROC-AUC | 0.999990 |
| Precision @ 0.5 | 0.988462 |
| Recall @ 0.5 | 1.000 |
| Dollar recall @ 0.5 | 1.000 |
| Expected cost @ 0.5 | 3.00 |
| Cost-optimal threshold | 0.8511 |
| Cost at optimal threshold | 1.00 |
| Brier | 0.002700 |
| ECE | 0.019830 |

## Latency

`finnet benchmark --model artifacts/tuned_gnn.pt`:

| Stage | p50 | p95 | p99 |
|---|---:|---:|---:|
| Graph + snapshot + GNN | 0.945 ms | 1.332 ms | 1.513 ms |
| GNN forward only | 0.276 ms | 0.303 ms | 0.388 ms |

100% of 1,000 iterations stayed within the 20 ms budget.

## Interpretation

- A GNN can be made to work well on this synthetic benchmark: AP near ceiling,
  dollar recall 1.0, and sub-millisecond scoring.
- However, validation saturation means the hyperparameter choice is weakly
  identified; there is no evidence that one grid point is truly superior.
- Tree baselines still have better calibration and lower expected cost on the
  same synthetic population.
- This result does not replace IEEE-CIS validation; it only shows the GNN path
  is operational and competitive on synthetic data.

## Reproduce

```bash
make tune-gnn
```

Or use the full grid again:

```bash
python scripts/gnn_tune.py --events 12000 --protocol temporal \
  --seed 42 --device cpu --epochs 30 \
  --output artifacts/gnn_tuning_report.json \
  --checkpoint artifacts/tuned_gnn.pt
```
