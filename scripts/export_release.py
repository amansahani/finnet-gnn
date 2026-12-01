"""Package research checkpoints into a release-ready asset directory.

The exporter never reads or copies dataset files. It emits model weights, their
checkpoint reports, a model card and SHA-256 hashes. Provenance is validated so
an ULB checkpoint cannot be published with a synthetic model card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CHECKPOINTS = (
    ("artifacts/tuned_gnn.pt", "finnet_gnn_synthetic_tuned.pt"),
    ("artifacts/risk_gnn_v2.pt", "finnet_gnn_synthetic_risk_time2vec.pt"),
    ("artifacts/risk_gnn.pt", "finnet_gnn_synthetic_baseline.pt"),
)
SYNTHETIC_SOURCES = {"synthetic", "tuned_gnn"}
RELEASE_SOURCES = SYNTHETIC_SOURCES | {"ulb"}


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


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"unreadable checkpoint: {path}") from exc
    source = str(checkpoint.get("source", ""))
    if source not in RELEASE_SOURCES:
        raise ValueError(
            f"checkpoint {path} has source={source!r}; release packaging accepts only "
            f"supported research sources {sorted(RELEASE_SOURCES)}"
        )
    parameters = sum(
        value.numel()
        for value in checkpoint.get("state_dict", {}).values()
        if hasattr(value, "numel")
    )
    metrics = checkpoint.get("metrics", {})
    return {
        "source": source,
        "parameters": parameters,
        "accuracy": metrics.get("accuracy_at_0.5", "not reported"),
        "ap": metrics.get("auc_pr", metrics.get("average_precision", "not reported")),
        "auc": metrics.get("auc_roc", "not reported"),
    }


def _rows(packaged: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"| `{item['asset']}` | `{item['sha256']}` | {item['parameters']} | "
        f"{item['accuracy']} | {item['ap']} | {item['auc']} |"
        for item in packaged
    )


def build_model_card(
    packaged: list[dict[str, Any]],
    version: str,
    generated_at: str,
) -> str:
    sources = {str(item["source"]) for item in packaged}
    if sources and sources <= SYNTHETIC_SOURCES:
        data_text = (
            "These are research checkpoints trained on FinNet-GNN's deterministic "
            "synthetic transaction generator. They are not trained on IEEE-CIS, ULB, "
            "PaySim, customer data, PANs, network packets or any real cardholder records."
        )
        title = "synthetic research checkpoints"
        limitation = (
            "- Synthetic data is deliberately separable; near-perfect synthetic scores "
            "do not estimate real fraud performance."
        )
    elif sources == {"ulb"}:
        data_text = (
            "This is a research checkpoint trained on the public ULB credit-card fraud "
            "dataset through FinNet-GNN's adapter. ULB is anonymised tabular data with no "
            "real IP, device, card or merchant identities. The adapter derives pseudo-entities "
            "only to exercise the graph pipeline. No IEEE-CIS, PaySim, customer data, PANs, "
            "network packets or private records were used."
        )
        title = "ULB research checkpoint"
        limitation = (
            "- ULB has no real network or entity identities. Pseudo-entities are not "
            "recovered payment identities, and the checkpoint is not production fraud evidence."
        )
    else:
        raise ValueError(f"unsupported release provenance: {sorted(sources)}")

    rows = _rows(packaged)
    return f"""# FinNet-GNN {title} — {version}

Generated: {generated_at}

## What these weights are

{data_text}

No credentials, secrets or dataset files are distributed with this release.

| Asset | SHA-256 | Parameters | Accuracy @ 0.5 | AP | ROC-AUC |
|---|---|---:|---:|---:|---:|
{rows}

## Intended use

- local experiment with the served checkpoint;
- reproducible research baseline and comparison against `baseline-run`;
- shadow-mode evaluation behind a policy gate;
- fine-tuning starting point after explicit authorization.

## Not for

- production authorization of real payments;
- PCI-DSS, EMV or card-network certification;
- deployment against real PAN, CVV, track or PIN data;
- claims of real-world fraud detection performance.

## Known limitations

{limitation}
- The checkpoint supersedes no policy or compliance review. Calibration and thresholds must be
  selected on target validation data before enforcement.
- `finnet simulate` generates its own network traffic and does not calculate recall or AUC.

## Loading

```bash
gh release download {version} --repo amansahani/finnet-gnn \\
  --pattern 'finnet_gnn_ulb_full.pt' --dir artifacts
python -m finnet info --model artifacts/finnet_gnn_ulb_full.pt
python -m finnet serve --model artifacts/finnet_gnn_ulb_full.pt --trust-client-subnet
```

See `docs/PERFORMANCE.md` for evaluation context and `sources.md` for citations.

"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", default="dist")
    parser.add_argument("--version", default="v0.3.0")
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
    packaged: list[dict[str, Any]] = []

    for source, asset_name in checkpoints:
        source_path = Path(source)
        if not source_path.exists():
            print(f"skip missing checkpoint: {source_path}")
            continue
        asset = dist / asset_name
        shutil.copy2(source_path, asset)
        report = Path(str(source_path.with_suffix("")) + ".report.json")
        copy_optional(report, dist / f"{asset_name}.report.json")
        inspected = inspect_checkpoint(source_path)
        packaged.append(
            {
                "asset": asset_name,
                "sha256": sha256(asset),
                "source": inspected["source"],
                "parameters": inspected["parameters"],
                "accuracy": inspected["accuracy"],
                "ap": inspected["ap"],
                "auc": inspected["auc"],
            }
        )

    optional = (
        ("artifacts/calibrator.json", "finnet_calibrator_synthetic_isotonic.json"),
        ("artifacts/champion_report.json", "finnet_champion_report.json"),
        ("artifacts/gnn_tuning_report.json", "finnet_gnn_tuning_report.json"),
        ("artifacts/paysim_baseline.json", "finnet_paysim_baseline.json"),
        ("artifacts/ulb_baseline.json", "finnet_ulb_baseline.json"),
        ("artifacts/ulb_calibrator.json", "finnet_ulb_calibrator.json"),
        (
            "artifacts/ulb_original_downloaded.verification.json",
            "finnet_ulb_original_downloaded.verification.json",
        ),
        (
            "artifacts/ulb_full_population_inference.json",
            "finnet_ulb_full_population_inference.json",
        ),
        (
            "artifacts/ulb_industry_operating_points.json",
            "finnet_ulb_industry_operating_points.json",
        ),
        ("artifacts/ulb_ensemble_bootstrap.json", "finnet_ulb_ensemble_bootstrap.json"),
        ("finnet_gnn_project.pptx", "finnet_gnn_project.pptx"),
    )
    for source, asset_name in optional:
        copy_optional(source, dist / asset_name)

    card = dist / "MODEL_CARD.md"
    card.write_text(
        build_model_card(packaged, args.version, datetime.now(timezone.utc).isoformat()),
        encoding="utf-8",
    )
    model_hashes = dist / "models.sha256"
    model_hashes.write_text(
        "\n".join(f"{item['sha256']}  {item['asset']}" for item in packaged) + "\n",
        encoding="utf-8",
    )
    hashes = dist / "checkpoints.sha256"
    assets = sorted(
        path for path in dist.iterdir() if path.is_file() and path not in {hashes, model_hashes}
    )
    hashes.write_text(
        "\n".join(f"{sha256(path)}  {path.name}" for path in assets) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps({"dist": str(dist), "assets": packaged, "hashed_files": len(assets)}, indent=2)
    )


if __name__ == "__main__":
    main()
