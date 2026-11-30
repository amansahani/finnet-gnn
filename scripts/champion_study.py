"""Reproducible champion/challenger study for FinNet-GNN.

Protocol:
- one fixed synthetic event stream;
- multiple temporal and entity-held-out protocols;
- multiple seeds, fixed sample sizes and identical evaluation metrics;
- LightGBM/XGBoost/CatBoost/hist-GB/logistic versus three GNN variants;
- AP primary, with dollar recall, expected cost and ECE as guardrails.

Generated outputs are intentionally gitignored under artifacts/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from finnet.baselines import run_baseline_benchmark
from finnet.config import AppConfig, load_config
from finnet.data.synthetic import generate_synthetic_events
from finnet.evaluation import BaselineName
from finnet.training import train_from_events

PROTOCOLS = ("temporal", "card-holdout", "device-holdout", "merchant-holdout")
SEEDS = (42, 7, 13)
BASELINES: tuple[BaselineName, ...] = (
    "logistic",
    "hist_gradient_boosting",
    "lightgbm",
    "xgboost",
    "catboost",
)
VARIANTS = {
    "baseline_gnn": {"risk_gate": False, "temporal_encoding": False, "temporal_memory": False},
    "risk_gate_time2vec": {"risk_gate": True, "temporal_encoding": True, "temporal_memory": False},
    "temporal_memory_gnn": {"risk_gate": True, "temporal_encoding": True, "temporal_memory": True},
}


def _config_for(seed: int, variant: str, checkpoint: Path, base: AppConfig, epochs: int) -> AppConfig:
    flags = VARIANTS[variant]
    return replace(
        base,
        model=replace(
            base.model,
            seed=seed,
            checkpoint=str(checkpoint),
            risk_gate=bool(flags["risk_gate"]),
            temporal_encoding=bool(flags["temporal_encoding"]),
            temporal_memory=bool(flags["temporal_memory"]),
            time_dim=16,
            epochs=epochs,
        ),
    )


def dataset_fingerprint(events) -> str:
    digest = hashlib.sha256()
    for event in events:
        digest.update(
            f"{event.event_id}|{event.timestamp}|{event.amount}|{event.label}|"
            f"{event.card_token}|{event.device_id}|{event.merchant_id}\n".encode()
        )
    return digest.hexdigest()


def _checkpoint_matches(
    config: AppConfig,
    checkpoint: Path,
    expected_fingerprint: str | None = None,
) -> bool:
    if not checkpoint.exists():
        return False
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        saved = payload.get("model_config", {})
    except Exception:  # noqa: BLE001 - unreadable cache must never be trusted
        return False
    expected = {
        "epochs": config.model.epochs,
        "seed": config.model.seed,
        "risk_gate": config.model.risk_gate,
        "temporal_encoding": config.model.temporal_encoding,
        "temporal_memory": config.model.temporal_memory,
        "time_dim": config.model.time_dim,
    }
    matches = all(saved.get(key) == value for key, value in expected.items())
    if expected_fingerprint is not None:
        matches = matches and saved.get("dataset_fingerprint") == expected_fingerprint
    return matches


def _ensure_checkpoint(
    events,
    config: AppConfig,
    checkpoint: Path,
    fingerprint: str,
    protocol: str,
    seed: int,
    variant: str,
) -> bool:
    if _checkpoint_matches(config, checkpoint, fingerprint):
        return False
    print(f"train {protocol} seed={seed} {variant}", flush=True)
    train_from_events(
        events,
        config,
        output_path=checkpoint,
        source_name="synthetic",
        epochs=config.model.epochs,
        progress=None,
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload.update(
        {
            "dataset_fingerprint": fingerprint,
            "dataset_events": len(events),
            "protocol": protocol,
            "experiment_seed": seed,
            "variant": variant,
        }
    )
    torch.save(payload, checkpoint)
    return True


def _mean_range(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(statistics.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=12_000)
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--protocols", default=",".join(PROTOCOLS))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--output", default="artifacts/champion_report.json")
    args = parser.parse_args()

    seeds = tuple(int(part) for part in args.seeds.split(",") if part.strip())
    protocols = tuple(part.strip() for part in args.protocols.split(",") if part.strip())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = load_config("configs/default.yaml")
    base = replace(
        base,
        data=replace(base.data, synthetic_events=args.events),
        log_path=str(out.parent / "champion_decisions.jsonl"),
    )
    events = generate_synthetic_events(args.events)
    fingerprint = dataset_fingerprint(events)
    print(f"loaded {len(events):,} synthetic events", flush=True)

    report: dict[str, Any] = {
        "dataset": "synthetic",
        "events": len(events),
        "dataset_fingerprint": fingerprint,
        "protocols": list(protocols),
        "seeds": list(seeds),
        "variants": list(VARIANTS),
        "started_at": time.time(),
        "runs": {},
    }

    for protocol in protocols:
        report["runs"][protocol] = {}
        for seed in seeds:
            checkpoints: dict[str, Path] = {}
            configs: dict[str, AppConfig] = {}
            for variant in VARIANTS:
                checkpoint = out.parent / (
                    f"champion_{protocol}_seed{seed}_{variant}_n{len(events)}_{fingerprint[:8]}.pt"
                )
                config = _config_for(seed, variant, checkpoint, base, args.epochs)
                _ensure_checkpoint(
                    events, config, checkpoint, fingerprint, protocol, seed, variant
                )
                checkpoints[variant] = checkpoint
                configs[variant] = config

            first_variant = next(iter(VARIANTS))
            print(f"evaluate {protocol} seed={seed} baselines", flush=True)
            baseline_result = run_baseline_benchmark(
                events,
                configs[first_variant],
                source_name="synthetic",
                baselines=BASELINES,
                calibration_method="none",
                model_path=checkpoints[first_variant],
                protocol=protocol,  # type: ignore[arg-type]
                seed=seed,
                include_uncertainty=False,
            )
            runs: dict[str, dict[str, Any]] = {first_variant: baseline_result}
            for variant in list(VARIANTS)[1:]:
                print(f"evaluate {protocol} seed={seed} {variant}", flush=True)
                runs[variant] = run_baseline_benchmark(
                    events,
                    configs[variant],
                    source_name="synthetic",
                    baselines=(),
                    calibration_method="none",
                    model_path=checkpoints[variant],
                    protocol=protocol,  # type: ignore[arg-type]
                    seed=seed,
                    include_uncertainty=False,
                )
            report["runs"][protocol][str(seed)] = runs
            out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    summary: dict[str, Any] = {}
    for protocol in protocols:
        families = list(BASELINES) + list(VARIANTS)
        summary[protocol] = {}
        for family in families:
            aps: list[float] = []
            dollar_recalls: list[float] = []
            costs: list[float] = []
            eces: list[float] = []
            for seed in seeds:
                run = report["runs"][protocol][str(seed)]
                # One baseline result is shared across variants for this protocol/seed.
                payload = next(iter(run.values()))
                models = payload.get("baselines", {})
                if family in BASELINES:
                    entry = models.get(family)
                elif family in VARIANTS:
                    variant_payload = run.get(family, {}).get("baselines", {})
                    entry = variant_payload.get("gnn")
                else:
                    entry = None
                if entry is None:
                    continue
                raw = entry.get("raw", {})
                aps.append(float(raw.get("average_precision", 0.0)))
                dollar_recalls.append(float(raw.get("dollar_recall_at_0.5", 0.0)))
                costs.append(float(raw.get("expected_cost_at_0.5", 0.0)))
                eces.append(float(raw.get("calibration", {}).get("ece", 0.0)))
            summary[protocol][family] = {
                "average_precision": _mean_range(aps),
                "dollar_recall_at_0.5": _mean_range(dollar_recalls),
                "expected_cost_at_0.5": _mean_range(costs),
                "ece": _mean_range(eces),
            }
    report["summary"] = summary
    report["finished_at"] = time.time()
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
