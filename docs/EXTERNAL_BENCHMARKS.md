# External dataset benchmark

Two non-Kaggle datasets were added to test whether FinNet generalizes beyond
its synthetic generator. All data files are gitignored. Entities derived from
hashes/quantiles are explicitly pseudo-entities, not recovered identities.

## Adapters

| Source | Adapter | Real identities | Real network fields |
|---|---|---|---|
| PaySim | `src/finnet/data/paysim.py` | Account names only; tokenized | No |
| ULB credit card | `src/finnet/data/ulb.py` | None; pseudo-entities from V1–V3 | No |

Downloads used public Hugging Face mirrors:

- PaySim: `theman10/paysim` (`paysim.csv`, MIT tag)
- ULB: `David-Egea/Creditcard-fraud-detection` (`creditcard.csv`, derived from Kaggle ULB)

## PaySim protocol

The full first 300,000 rows were read, then a class-balanced, time-ordered
sample was written:

```text
all frauds: 181
normal sample: 30,000
population: 30,181 (fraud rate 0.006)
```

Time-ordered outer split:

```text
train: 24,144
test:   6,037
```

Stratified snapshot counts:

```text
train: 662 snapshots (167 fraud)
test:   48 snapshots (14 fraud)
```

## PaySim results

| Model | AP | ROC-AUC | Dollar recall | Expected cost | Raw ECE |
|---|---:|---:|---:|---:|---:|
| Logistic | 0.904 | 0.901 | **0.946** | **21** | 0.118 |
| HistGradientBoosting | 0.905 | 0.924 | 0.779 | 50 | 0.096 |
| LightGBM | **0.941** | **0.947** | 0.779 | 50 | 0.097 |
| XGBoost | 0.927 | 0.941 | 0.849 | 40 | **0.089** |
| CatBoost | 0.902 | 0.922 | 0.822 | 50 | 0.115 |
| GNN | 0.373 | 0.553 | 0.230 | 130 | 0.198 |

Bootstrap AP 95% intervals were wide because only 14 frauds were in the test
snapshots. LightGBM’s interval was 0.842–1.0.

**Interpretation:** the GNN is clearly worse on PaySim with derived account
entities. Tree models dominate. This is a strong negative result and is recorded
as such.

## ULB protocol

First 100,000 rows of the ULB mirror:

```text
population: 100,000
fraud: 223
train: 80,000
test: 20,000
```

Stratified snapshot counts:

```text
train: 781 snapshots (196 fraud)
test:   98 snapshots (27 fraud)
```

## ULB results

| Model | AP | ROC-AUC | Dollar recall | Expected cost | Raw ECE |
|---|---:|---:|---:|---:|---:|
| Logistic | 0.735 | 0.851 | **0.940** | **87** | **0.122** |
| HistGradientBoosting | 0.715 | 0.851 | 0.376 | 152 | 0.163 |
| LightGBM | 0.639 | 0.815 | 0.378 | 135 | 0.156 |
| XGBoost | 0.667 | 0.824 | 0.377 | 135 | 0.164 |
| CatBoost | 0.633 | 0.814 | 0.370 | 125 | 0.182 |
| GNN | **0.763** | **0.865** | 0.873 | 95 | 0.125 |

Bootstrap AP 95% interval for the GNN: 0.597–0.921. Logistic: 0.580–0.899.

**Interpretation:** the GNN wins on AP and ROC-AUC but not on dollar recall or
expected cost. ULB has no real card/merchant/IP fields, so its graph is made of
quantized pseudo-entities. This is not evidence of graph superiority in a real
payment network.

## Combined conclusion

- PaySim: trees win decisively.
- ULB: GNN wins ranking metrics, logistic wins business metrics.
- No consistent basis to replace the tree champion.
- Keep GNN as a shadow challenger.
- Re-run IEEE-CIS remains the decisive payment benchmark.

## Reproduce

```bash
finnet train --source paysim --max-events 100000 --epochs 12 \
  --output artifacts/paysim_gnn.pt
finnet baseline-run --source paysim --max-events 100000 \
  --model artifacts/paysim_gnn.pt --bootstrap \
  --json-out artifacts/paysim_baseline.json

finnet train --source ulb --max-events 100000 --epochs 12 \
  --output artifacts/ulb_gnn.pt
finnet baseline-run --source ulb --max-events 100000 \
  --model artifacts/ulb_gnn.pt --bootstrap \
  --json-out artifacts/ulb_baseline.json
```

Artifacts: `artifacts/paysim_baseline.json`, `artifacts/ulb_baseline.json`.
