# Release process

FinNet-GNN releases contain source code and research checkpoints. They never
contain datasets, PANs, credentials, decision logs or firewall logs.

## Current release

`v0.2.0-reference`: production-reference packaging plus synthetic research
weights.

## Local packaging

The exporter validates checkpoint provenance before packaging; only
synthetic-derived sources (`synthetic`, `tuned_gnn`) are accepted. This prevents
external or real-data weights from being released with a synthetic model card.

```bash
make export-release VERSION=v0.2.0
```

This writes `dist/` with:

- `finnet_gnn_synthetic_tuned.pt`
- `finnet_gnn_synthetic_risk_time2vec.pt`
- `finnet_gnn_synthetic_baseline.pt`
- checkpoint reports
- `finnet_calibrator_synthetic_isotonic.json`
- champion/tuning/external benchmark reports
- `MODEL_CARD.md`
- `checkpoints.sha256`

All assets are generated locally from gitignored artifacts. No dataset file is
copied.

## Publishing from a tagged build

GitHub Actions workflow `.github/workflows/release.yml` is triggered by tags
`v*`:

1. installs CPU PyTorch and project dependencies;
2. runs tests, lint and config validation;
3. trains a deterministic synthetic checkpoint;
4. exports the release bundle;
5. creates a GitHub release and uploads `dist/*`.

## Rules

- Never attach Kaggle CSVs, PaySim CSVs, ULB CSVs or `artifacts/*.jsonl`.
- Never attach a checkpoint trained on real cardholder data without an explicit
  data-governance approval.
- Always publish `MODEL_CARD.md` and SHA256 hashes with weights.
- Keep model provenance in the checkpoint and report JSON.
- After a release, verify download and load:

```bash
gh release download v0.2.0 -D /tmp/finnet-release
finnet info --model /tmp/finnet-release/finnet_gnn_synthetic_tuned.pt
```
