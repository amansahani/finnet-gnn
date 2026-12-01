# FinNet-GNN

FinNet-GNN is a research prototype of an ISO-8583 gateway. It accepts binary ISO messages over TCP, updates live flow telemetry, maintains a bounded transaction graph, scores a two-layer relational GraphSAGE model with PyTorch, and applies a local mitigation policy.

The work is an M.Tech IoT and Autonomous Systems course project at IIIT Sri City. The problem is modelled on real payment-risk systems; public sources of ideation and dataset citations are listed in `sources.md`.

## Scope

- **Implemented:** asyncio TCP server, ISO-8583 encoding/decoding, flow telemetry, dynamic graph, inductive GNN, trained checkpoint loading, 20 ms scoring budget, heuristic fallback, token bucket, quarantine, policy ladder, audit firewall, metrics, CLI, training/evaluation scripts.
- **Not claimed:** PCI-DSS, EMV, HSM, acquirer certification, real PAN/CVV/PIN safety, complete ISO-8583 coverage, production fraud performance, or IEEE-CIS results.
- **Synthetic result:** near-perfect synthetic scores validate the pipeline only. They are not fraud-performance evidence.
- **Current real-data evidence:** full original ULB dataset with derived pseudo-entities and explicit limitations.

## 1. Setup

Requirements:

- Python 3.10 or newer.
- CPU PyTorch. A CUDA GPU is not required.
- Linux/macOS shell. On Apple Silicon, keep `model.device: cpu`.

```bash
git clone https://github.com/amansahani/finnet-gnn.git
cd finnet-gnn

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install optional boosting baselines and Kaggle support when needed:

```bash
python -m pip install -e ".[benchmark]"
python -m pip install -e ".[kaggle]"
```

If an existing virtual environment is used:

```bash
source /path/to/venv/bin/activate
python -m pip install -e ".[dev]"
```

Use `python -m finnet` instead of `finnet` if the console script is not on `PATH`.

Verify setup:

```bash
python -m finnet validate --config configs/default.yaml
python -m pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
```

`Makefile` entry points:

```bash
make help
make install-dev
make test
make lint
```

## 1.1 Download released models

The repository does not commit model weights. The current research checkpoint is released at
[v0.3.0](https://github.com/amansahani/finnet-gnn/releases/tag/v0.3.0). It is trained on
public ULB data with derived pseudo-entities. It is not a production fraud model.

With GitHub CLI installed:

```bash
gh release download v0.3.0 \
  --repo amansahani/finnet-gnn \
  --pattern 'finnet_gnn_ulb_full.pt' \
  --pattern 'finnet_gnn_ulb_full.pt.report.json' \
  --pattern 'finnet_ulb_calibrator.json' \
  --pattern 'models.sha256' \
  --pattern 'MODEL_CARD.md' \
  --dir artifacts
```

To download the whole release, including evaluation reports and the slide deck:

```bash
gh release download v0.3.0 --repo amansahani/finnet-gnn --dir artifacts
```

If GitHub CLI is unavailable, download the same files from the release page.

Verify the checkpoint on macOS:

```bash
cd artifacts
shasum -a 256 -c models.sha256
cd ..
```

On Linux:

```bash
cd artifacts
sha256sum -c models.sha256
cd ..
```

Inspect the model:

```bash
python -m finnet info --model artifacts/finnet_gnn_ulb_full.pt
```

Expected checkpoint facts:

```text
source:     ulb
parameters: 23937
input_dim:  24
layers:     2
hidden_dim: 64
```

The older synthetic research weights remain available in `v0.2.0`:

```bash
gh release download v0.2.0 \
  --repo amansahani/finnet-gnn \
  --pattern 'finnet_gnn_synthetic_tuned.pt' \
  --dir artifacts
```

## 2. Shortest run

With an existing synthetic checkpoint:

```bash
python -m finnet demo --no-train --events 60
```

To train first and then run the full demo:

```bash
python -m finnet demo --events 60
```

The demo starts the gateway on ephemeral ports, sends legitimate and attack traffic, prints policy actions, and stops the server.

## 3. Network inference pipeline

The network path is:

```text
TCP client
  -> 2-byte big-endian length + ISO-8583 payload
  -> GatewayServer (asyncio; optional uvloop)
  -> ISO8583Codec (MTI, bitmap, fields, PAN tokenisation)
  -> GatewayEngine
  -> FlowTelemetry + DynamicTransactionGraph
  -> RiskScorer -> RelationalSAGEConv -> risk head
  -> PolicyEngine (token bucket, quarantine, firewall audit)
  -> ISO 0210 response and/or socket close
```

### Train a synthetic checkpoint

```bash
python -m finnet train \
  --source synthetic \
  --events 12000 \
  --epochs 12 \
  --output artifacts/risk_gnn.pt
```

### Terminal 1 — start the gateway

```bash
source .venv/bin/activate
python -m finnet serve \
  --model artifacts/risk_gnn.pt \
  --host 127.0.0.1 \
  --port 8583 \
  --metrics-port 9101 \
  --trust-client-subnet
```

`--trust-client-subnet` is test-only. It lets the simulator carry source-network metadata in ISO private field 61 on macOS, where loopback aliases are unavailable. Do not use it in production.

### Terminal 2 — send TCP test traffic

```bash
source .venv/bin/activate
python -m finnet simulate \
  --host 127.0.0.1 \
  --port 8583 \
  --events 900 \
  --fraud-share 0.6 \
  --json-out artifacts/simulation.json
```

`finnet simulate` generates its own test messages. It does not read a CSV and does not calculate recall/AUC. It tests TCP framing, ISO decoding, telemetry, graph update, GNN scoring, policy, and socket behaviour.

### Experiment with the released ULB model

Use the downloaded checkpoint directly in the same TCP path:

```bash
python -m finnet serve \
  --model artifacts/finnet_gnn_ulb_full.pt \
  --host 127.0.0.1 \
  --port 8583 \
  --metrics-port 9101 \
  --trust-client-subnet
```

In a second terminal:

```bash
python -m finnet simulate \
  --host 127.0.0.1 \
  --port 8583 \
  --events 120 \
  --fraud-share 0.6 \
  --json-out artifacts/ulb_network_experiment.json
```

For offline evaluation on the original ULB CSV, download the data as described in `docs/DATASET.md`, then run:

```bash
python -m finnet baseline-run --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/finnet_gnn_ulb_full.pt \
  --protocol temporal --calibration-method none \
  --json-out artifacts/ulb_baseline_experiment.json

python -m finnet attack-eval --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/finnet_gnn_ulb_full.pt \
  --json-out artifacts/ulb_attack_experiment.json
```

The result metrics in `docs/PERFORMANCE.md` were produced with this checkpoint and the same dataset hash.

### Observe

```bash
curl -s http://127.0.0.1:9101/healthz
curl -s http://127.0.0.1:9101/metrics
```

Outputs:

- `artifacts/decisions.jsonl` — decision audit.
- `artifacts/firewall.jsonl` — firewall intent.
- `GET /metrics` — Prometheus text metrics.
- `GET /healthz` — engine status.

ISO responses use MTI `0210`, response codes `00`, `05`, or `96`, and field 60 contains decision metadata. `TERMINATE` closes the socket without a response. The default firewall backend is `audit`, so no host firewall rule is created.

## 4. Dataset setup

See `docs/DATASET.md` for full download commands, hashes, licensing, and derivation boundaries.

| Source | Status | Local path |
|---|---|---|
| Synthetic generator | Built in; no download | generated in memory |
| IEEE-CIS | Adapter ready; not evaluated here | `data/train_transaction.csv`, `data/train_identity.csv` |
| PaySim | Adapter ready; sample benchmark recorded | `data/paysim.csv` |
| ULB | Downloaded and verified; full original benchmark | `data/original_ulb/creditcard.csv` |

IEEE-CIS needs Kaggle credentials and competition-rule acceptance:

```bash
python -m pip install kaggle
python -m finnet download-data --dest data
```

Full original ULB download and verification:

```bash
mkdir -p data/original_ulb
curl -fL --retry 3 \
  -o data/original_ulb/creditcard.csv \
  https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv
sha256sum data/original_ulb/creditcard.csv
```

Expected SHA-256:

```text
76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89
```

Train and evaluate on the full original ULB data:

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

ULB has no real IP, device, card, or merchant fields. The adapter derives pseudo-entities for graph execution. These are not recovered identities or captured network telemetry.

## 5. Research methods

### Offline scoring and latency

```bash
python -m finnet benchmark \
  --model artifacts/risk_gnn.pt \
  --events 5000 \
  --iterations 2000 \
  --json-out artifacts/benchmark.json
```

The 20 ms budget applies to model scoring. It does not include TCP time, upstream authorisation, or firewall execution.

### Classical baselines and GNN

```bash
python -m finnet baseline-run \
  --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/ulb_full_gnn.pt \
  --protocol temporal \
  --json-out artifacts/ulb_baseline.json
```

Protocols: `temporal`, `card-holdout`, `device-holdout`, `merchant-holdout`.

### Calibration

```bash
python -m finnet calibrate --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/ulb_full_gnn.pt \
  --method isotonic \
  --output artifacts/ulb_calibrator.json
```

JSON calibrators only. No pickle. Calibration improves ECE but did not improve recall on the current ULB holdout.

### Attack robustness

```bash
python -m finnet attack-eval --source ulb \
  --ulb-csv data/original_ulb/creditcard.csv \
  --max-events 284807 \
  --model artifacts/ulb_full_gnn.pt \
  --json-out artifacts/ulb_attack_report.json
```

### Champion study and tuning

```bash
make champion-study
make tune-gnn
```

`champion-study` is synthetic and multi-seed. `tune-gnn` uses validation-only tuning on a synthetic stream and evaluates the selected model once on a sealed test split.

### Bootstrap ensemble study

```bash
make ensemble-bootstrap
```

This trains fixed ensembles on the full original ULB population and bootstraps AP, ROC-AUC, recall, precision, and fraud amount missed. Ensemble members and thresholds are not selected from test scores. Results are in `docs/PERFORMANCE.md`.

### Threshold analysis

Threshold tables in `docs/PERFORMANCE.md` are diagnostic. They were measured after seeing the holdout. Deployment requires selecting a threshold on a separate validation set and then evaluating once on test.

## 6. Result summary

On the full original ULB holdout (300 snapshots, 75 fraud, 225 normal):

| Candidate | AP | ROC-AUC | Recall @0.5 | Precision @0.5 | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| GNN | **0.8997** | **0.9392** | 0.8133 | 0.8133 | 14 | 14 |
| Logistic | 0.8959 | 0.9349 | 0.7733 | 0.8056 | 14 | 17 |
| LightGBM | 0.8647 | 0.9188 | 0.6933 | 0.9123 | 5 | 23 |
| Rank mean ensemble | 0.9019 | 0.9353 | 0.9333 | 0.4575 | 83 | 5 |

The GNN has the best ROC-AUC and strong AP. The rank ensemble has slightly higher point AP but poor precision and 83 false positives. Bootstrap paired AP differences include zero, so no ensemble reliably beats the GNN. See `docs/PERFORMANCE.md` for confidence intervals, dollar recall, missed fraud amount, and operating-point tables.

## 7. Documentation

- `docs/PROJECT_STRUCTURE.md` — source tree, configuration, and command map.
- `docs/ARCHITECTURE.md` — request-path, ML-pipeline, and GNN diagrams; wire protocol, telemetry, graph, model, policy, and dataset boundary.
- `docs/PERFORMANCE.md` — all measured results and limitations.
- `docs/DATASET.md` — dataset downloads, hashes, adapters, and derivations.
- `sources.md` — company ideation sources, papers, and dataset citations.

MIT licensed; see `LICENSE`.
