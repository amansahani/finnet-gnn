# Datasets

No dataset CSV is committed. Local data belongs under `data/`; generated checkpoints, scores, and reports belong under `artifacts/`. Git ignores both locations.

## Source summary

| Source | Type | Real network telemetry | Used for current headline result |
|---|---|---|---|
| Synthetic generator | Generated in code | No | Pipeline validation only |
| IEEE-CIS | Anonymised tabular payments | No | Not evaluated; Kaggle data unavailable |
| PaySim | Simulated mobile money | No | Recorded small external check |
| ULB credit-card fraud | Real anonymised tabular transactions | No | Yes; full original file |

## 1. Synthetic stream

`src/finnet/data/synthetic.py` generates deterministic transactions without external downloads. Defaults: 12,000 requested events, 8% fraud, seed 7, 80/20 temporal split. Observed population is 11,995 unique events. This source validates the pipeline; its near-perfect scores are not fraud-performance evidence.

```bash
python -m finnet gen-data --events 12000 --fraud-rate 0.08 --seed 7 \
  --out data/synthetic_transactions.csv

python -m finnet train --source synthetic --events 12000 --epochs 12 \
  --output artifacts/risk_gnn.pt
```

`finnet simulate` and `finnet benchmark` generate their own synthetic workloads.

## 2. IEEE-CIS Fraud Detection

Source: [IEEE-CIS Fraud Detection on Kaggle](https://www.kaggle.com/c/ieee-fraud-detection/data).

Accept competition rules first. Then install and configure the Kaggle CLI:

```bash
python -m pip install -e ".[kaggle]"
# Configure ~/.kaggle/kaggle.json according to Kaggle instructions.
python -m finnet download-data --dest data
```

Expected local files:

```text
data/train_transaction.csv
data/train_identity.csv
```

Train:

```bash
python -m finnet train --source ieee \
  --transactions data/train_transaction.csv \
  --identity data/train_identity.csv \
  --max-events 150000 --epochs 12 \
  --output artifacts/risk_gnn_ieee.pt
```

IEEE-CIS is anonymised tabular data. It has no IP packets, TCP RTT, subnets, device terminal IDs, or live network telemetry. `src/finnet/data/ieee_cis.py` tokenises card identity, derives stable pseudonymous entities, computes benchmark telemetry from event timing/payload, and adds deterministic pseudo-RTT. These are not captured network measurements. No IEEE-CIS score is claimed in this repository.

## 3. PaySim

Source: [PaySim1 on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). Original paper: Lopez-Rojas, Axelsson, and Baca, 2018; DOI `10.1504/ijspm.2018.093756`.

Download option:

```bash
python -m pip install kaggle
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
```

The adapter expects `data/paysim.csv`, or any locally downloaded file passed with `--paysim-csv`. Required columns are `step`, `type`, `amount`, `nameOrig`, `nameDest`, and `isFraud`.

```bash
python -m finnet train --source paysim \
  --paysim-csv data/paysim.csv \
  --max-events 100000 --epochs 12 \
  --output artifacts/paysim_gnn.pt
```

PaySim has no network fields. Subnets, terminals, and account/card pseudonyms are deterministic hashes for graph benchmarking only. They are not recovered identities or captured IP/device telemetry. The recorded small benchmark used a class-balanced time-ordered sample of 30,181 events with 181 frauds and a 6,037-event test split. Trees won that sample; GNN AP was 0.373 against LightGBM AP 0.941.

## 4. ULB credit-card fraud

Original source: [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

A public copy is available at [David-Egea/Creditcard-fraud-detection](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv). Its metadata states that it was downloaded from the Kaggle original.

Full download and verification:

```bash
mkdir -p data/original_ulb
curl -fL --retry 3 \
  -o data/original_ulb/creditcard.csv \
  https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv
sha256sum data/original_ulb/creditcard.csv
```

Expected verified values:

```text
data rows: 284,807
SHA-256:   76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
```

Alternative Kaggle download:

```bash
python -m pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```

The adapter default is `data/creditcard.csv`. Use `--ulb-csv` for the verified full file. Required columns are `Time`, `Amount`, and `Class`; `V1`–`V3`, when present, are used to derive pseudo-entities. The other PCA columns remain available for future ablations but are not all passed into the current GNN.

Train and evaluate:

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

The current full-data run uses 227,845 training events and a 300-snapshot holdout from 56,962 test events. The holdout contains 75 frauds and 225 normal transactions. ULB has no real card, device, merchant, or IP fields; derived pseudo-entities are not recovered payment identities.

## 5. Evaluation methods

Common commands:

```bash
# Baseline comparison
python -m finnet baseline-run --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 --model artifacts/ulb_full_gnn.pt

# JSON calibration
python -m finnet calibrate --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 --model artifacts/ulb_full_gnn.pt \
  --method isotonic --output artifacts/ulb_calibrator.json

# Evasive-attack robustness
python -m finnet attack-eval --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 --model artifacts/ulb_full_gnn.pt

# Bootstrap fixed ensembles
make ensemble-bootstrap
```

Events are sorted by timestamp. The default temporal split is 80% train / 20% test. Training snapshots are capped at 20,000 and test snapshots at 5,000; fraud is retained by stratified sampling. Average precision is the primary metric. Dollar recall, expected cost, Brier, log loss, ECE/MCE, review budgets, and attack-specific recall are supplementary.

Thresholds reported in `PERFORMANCE.md` are diagnostic and were measured on the same holdout. Before deployment, select a threshold on a separate validation set and then evaluate once on test.

## 6. Licensing and privacy

- IEEE-CIS follows Kaggle competition rules.
- ULB and PaySim terms are those on their dataset pages.
- ULB/PaySim mirrors are not owned by this project.
- Do not commit CSVs, credentials, Kaggle tokens, TLS keys, MAC secrets, or production PANs.
- Change the development `pan_salt` before any real use.
- Derived identifiers are pseudonymous, not anonymous.

Dataset citations are in `../sources.md`. Measured results are in `PERFORMANCE.md`.
