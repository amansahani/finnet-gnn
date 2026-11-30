"""Package research checkpoints into a release-ready asset directory.

The exporter never reads or copies dataset files. It emits model weights, their
checkpoint reports, a model card and SHA256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CHECKPOINTS = (
    ("artifacts/tuned_gnn.pt", "finnet_gnn_synthetic_tuned.pt"),
    ("artifacts/risk_gnn_v2.pt", "finnet_gnn_synthetic_risk_time2vec.pt"),
    ("artifacts/risk_gnn.pt", "finnet_gnn_synthetic_baseline.pt"),
)
SYNTHETIC_SOURCES = {"synthetic", "tuned_gnn"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_optional(source: str | Path, destination: Path) -> bool:
    src = Path(source)
    if not src.exists():
        return False
    shutil.copy2(src, destination)
    return True


def inspect_checkpoint(path: Path) -> dict[str, object]:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"unreadable checkpoint: {path}") from exc
    source = str(checkpoint.get("source", ""))
    if source not in SYNTHETIC_SOURCES:
        raise ValueError(
            f"checkpoint {path} has source={source!r}; release packaging accepts only "
            f"synthetic-derived sources {sorted(SYNTHETIC_SOURCES)}"
        )
    parameters = sum(
        value.numel()
        for value in checkpoint.get("state_dict", {}).values()
        if hasattr(value, "numel")
    )
    metrics = checkpoint.get("metrics", {})
    accuracy = metrics.get("accuracy_at_0.5", metrics.get("average_precision", "not reported"))
    return {"source": source, "parameters": parameters, "accuracy": accuracy}


def build_model_card(
    packaged: list[dict[str, object]],
    version: str,
    generated_at: str,
) -> str:
    rows = "\n".join(
        f"| `{item['asset']}` | `{item['sha256']}` | {item['parameters']} | {item['accuracy']} |"
        for item in packaged
    )
    return f"""# FinNet-GNN synthetic research checkpoints — {version}

Generated: {generated_at}

## What these weights are

These are research checkpoints trained on FinNet-GNN's deterministic synthetic
transaction generator. They are not trained on IEEE-CIS, ULB, PaySim, customer
data, PANs, network packets or any real cardholder records. No credentials or
secrets were used to produce them.

| Asset | SHA256 | Parameters | Test accuracy @ 0.5 |
|---|---|---:|---:|
{rows}

## Intended use

- local demo and integration testing;
- reproducible research baseline;
- fine-tuning starting point after explicit authorization;
- shadow-mode evaluation behind a policy gate.

## Not for

- production authorization of real payments;
- PCI-DSS, EMV or card-network certification;
- deployment against real PAN, CVV, track or PIN data;
- claims of real-world fraud detection performance.

## Known limitations

- Synthetic data is deliberately separable; near-perfect synthetic scores do not
  estimate real fraud performance.
- External PaySim and ULB tests showed no consistent GNN advantage over strong
  tree baselines.
- The checkpoint supersedes no policy or compliance review. Calibration must be
  refit on the target population before enforcement.
- No private or real-world dataset is distributed with these weights.

## Loading

```bash
finnet serve --model finnet_gnn_synthetic_tuned.pt
finnet info --model finnet_gnn_synthetic_tuned.pt
```

See `docs/EXTERNAL_BENCHMARKS.md`, `docs/CHAMPION_REPORT.md` and
`docs/GNN_TUNING.md` for full evaluation context.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", default="dist")
    parser.add_argument("--version", default="v0.2.0")
    parser.add_argument(
        "--checkpoint",
        action="append",
        nargs=2,
        metavar=("SOURCE", "ASSET_NAME"),
        default=None,
        help="checkpoint path plus release asset name; repeatable",
    )
    args = parser.parse_args()

    dist = Path(args.dist)
    dist.mkdir(parents=True, exist_ok=True)
    checkpoints = args.checkpoint or DEFAULT_CHECKPOINTS
    packaged: list[dict[str, object]] = []

    for source, asset_name in checkpoints:
        source_path = Path(source)
        if not source_path.exists():
            print(f"skip missing checkpoint: {source_path}")
            continue
        asset = dist / asset_name
        shutil.copy2(source_path, asset)
        report = Path(str(source_path.with_suffix("")) + ".report.json")
        report_asset = dist / f"{asset_name}.report.json"
        copy_optional(report, report_asset)
        inspected = inspect_checkpoint(source_path)
        item = {
            "asset": asset_name,
            "sha256": sha256(asset),
            "source": inspected["source"],
            "parameters": inspected["parameters"],
            "accuracy": inspected["accuracy"],
        }
        packaged.append(item)

    for optional in (
        ("artifacts/calibrator.json", "finnet_calibrator_synthetic_isotonic.json"),
        ("artifacts/champion_report.json", "finnet_champion_report.json"),
        ("artifacts/gnn_tuning_report.json", "finnet_gnn_tuning_report.json"),
        ("artifacts/paysim_baseline.json", "finnet_paysim_baseline.json"),
        ("artifacts/ulb_baseline.json", "finnet_ulb_baseline.json"),
    ):
        copy_optional(optional[0], dist / optional[1])

    card = dist / "MODEL_CARD.md"
    card.write_text(
        build_model_card(packaged, args.version, datetime.now(timezone.utc).isoformat()),
        encoding="utf-8",
    )
    hashes = dist / "checkpoints.sha256"
    hashes.write_text(
        "\n".join(f"{item['sha256']}  {item['asset']}" for item in packaged) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"dist": str(dist), "assets": packaged}, indent=2))


if __name__ == "__main__":
    main()
