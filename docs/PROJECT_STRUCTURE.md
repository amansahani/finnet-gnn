# Project structure

```text
finnet-gnn/
├── README.md
├── sources.md
├── LICENSE
├── pyproject.toml
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── configs/
│   ├── default.yaml
│   └── production.example.yaml
├── docs/
│   ├── PROJECT_STRUCTURE.md
│   ├── ARCHITECTURE.md
│   ├── PERFORMANCE.md
│   └── DATASET.md
├── scripts/
│   ├── champion_study.py
│   ├── ensemble_bootstrap.py
│   ├── gnn_tune.py
│   └── export_release.py
├── src/finnet/
│   ├── cli.py
│   ├── __main__.py
│   ├── server.py
│   ├── upstream.py
│   ├── iso8583.py
│   ├── telemetry.py
│   ├── graph.py
│   ├── features.py
│   ├── history.py
│   ├── model.py
│   ├── scorer.py
│   ├── training.py
│   ├── evaluation.py
│   ├── baselines.py
│   ├── calibration.py
│   ├── risk_cascade.py
│   ├── rejection.py
│   ├── policy.py
│   ├── firewall.py
│   ├── engine.py
│   ├── simulator.py
│   ├── security.py
│   ├── deployment.py
│   ├── metrics.py
│   ├── config.py
│   ├── attacks.py
│   ├── sketches.py
│   ├── communities.py
│   └── data/
│       ├── common.py
│       ├── synthetic.py
│       ├── ieee_cis.py
│       ├── paysim.py
│       └── ulb.py
├── tests/
├── artifacts/             generated checkpoints, reports, logs, scores
├── data/                  local datasets; CSVs ignored by git
└── deploy/kubernetes/
```

The installable package is `finnet`, found under `src/finnet`. Console entry:

```bash
finnet --help
python -m finnet --help
```

## Configuration

Typed dataclasses live in `src/finnet/config.py`. `load_config` reads `configs/default.yaml`, applies a supplied YAML file, then applies CLI overrides. Unknown keys are rejected.

```bash
python -m finnet validate --config configs/default.yaml
```

`configs/production.example.yaml` is a template that intentionally fails validation until real TLS, MAC, upstream, checkpoint, and salt settings are supplied.

## CLI methods

| Command | Purpose |
|---|---|
| `finnet train` | Train a GNN from synthetic, IEEE-CIS, PaySim, or ULB events. |
| `finnet serve` | Start the asyncio ISO-8583 gateway. |
| `finnet simulate` | TCP client that sends generated legitimate and attack traffic. |
| `finnet demo` | Train if needed, start gateway, run simulator, print report. |
| `finnet benchmark` | Offline graph + snapshot + inference latency benchmark. |
| `finnet baseline-run` | Compare GNN with classical baselines on identical snapshots. |
| `finnet calibrate` | Fit isotonic, Platt, or temperature JSON calibrator. |
| `finnet attack-eval` | Evaluate constrained evasive transformations. |
| `finnet download-data` | Download IEEE-CIS with Kaggle CLI. |
| `finnet gen-data` | Write a synthetic inspection CSV. |
| `finnet info` | Print effective config and checkpoint metadata. |
| `finnet validate` | Check startup profile safety. |

## Scripts and Makefile targets

| Target/script | Purpose |
|---|---|
| `make champion-study` | Synthetic multi-seed champion/challenger comparison. |
| `make tune-gnn` | Validation-only synthetic GNN search and sealed test evaluation. |
| `make ensemble-bootstrap` | Bootstrap fixed ensembles on full original ULB. |
| `scripts/export_release.py` | Build release assets and SHA-256 manifest. |

## Data flow in code

- `server.py` owns sockets and framing.
- `iso8583.py` decodes/encodes MTI, bitmap, fields, tokenises PANs, and handles private fields 61/62.
- `engine.py` orchestrates one request.
- `telemetry.py` and `graph.py` produce graph state and detached snapshots.
- `scorer.py` loads the checkpoint, enforces the inference budget, and falls back to `heuristic_score`.
- `model.py` defines `RiskGNN` and `RelationalSAGEConv`.
- `policy.py` applies the action ladder, token bucket, violations, and quarantine.
- `firewall.py` writes audit records or, only when enabled, applies OS firewall commands.
- `upstream.py` optionally relays allowed ISO messages.
- `metrics.py` serves `/metrics` and `/healthz`.
- `training.py` builds temporal and entity-held-out train/test sets.
- `evaluation.py` and `baselines.py` compute metrics and structural baseline features.
- `data/` contains the common event model and dataset adapters.

Artifacts are generated under `artifacts/`. Dataset CSVs under `data/` are ignored by git. Do not commit credentials, private data, or trained model files.
