"""Validation-only GNN tuning for FinNet-GNN.

The test split is sealed: hyperparameters are selected strictly on a temporal
validation slice carved out of the training population. Only the selected model
is retrained on the full training population and then evaluated on test.

Artifacts are written under artifacts/ and are gitignored.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from finnet.config import AppConfig, load_config
from finnet.data.synthetic import generate_synthetic_events
from finnet.evaluation import evaluate_scores
from finnet.graph import DynamicTransactionGraph
from finnet.model import RiskGNN
from finnet.telemetry import FlowTelemetry
from finnet.training import (
    GraphDataset,
    SampleSet,
    collate_graphs,
    collect_phase,
    evaluate_model,
    split_events_card_holdout,
    split_events_device_holdout,
    split_events_merchant_holdout,
    split_events_time,
)

PROTOCOL_SPLITS = {
    "temporal": split_events_time,
    "card-holdout": split_events_card_holdout,
    "device-holdout": split_events_device_holdout,
    "merchant-holdout": split_events_merchant_holdout,
}
GRID = {
    "lr": (0.001, 0.002, 0.004, 0.008),
    "hidden_dim": (32, 64, 96),
    "dropout": (0.0, 0.1, 0.2),
}
GATEWAY_FLAGS = {
    "baseline_gnn": (False, False, False),
    "risk_gate_time2vec": (True, True, False),
    "temporal_memory_gnn": (True, True, True),
}


def build_samples(
    fit_events, later_events, config: AppConfig, seed: int, phase_name: str
) -> tuple[SampleSet, SampleSet]:
    graph = DynamicTransactionGraph(config.graph)
    telemetry = FlowTelemetry(config.telemetry)
    fit = collect_phase(
        fit_events,
        graph=graph,
        telemetry=telemetry,
        phase_name=f"{phase_name}_fit",
        max_samples=config.data.max_train_samples,
        negative_ratio=config.data.negative_ratio,
        seed=seed,
        progress=None,
    )
    later = collect_phase(
        later_events,
        graph=graph,
        telemetry=telemetry,
        phase_name=f"{phase_name}_later",
        max_samples=config.data.max_test_samples,
        negative_ratio=config.data.negative_ratio,
        seed=seed + 1,
        progress=None,
    )
    return fit, later


def sample_amounts(samples: SampleSet) -> np.ndarray:
    amount_idx = 8  # amount_log in NODE_FEATURE_NAMES
    return np.asarray(
        [
            max(0.0, np.expm1(sample.snapshot.x[sample.snapshot.target_index, amount_idx]))
            for sample in samples.samples
        ],
        dtype=float,
    )


def model_config(config: AppConfig, params: dict[str, Any]) -> AppConfig:
    return replace(
        config,
        model=replace(
            config.model,
            hidden_dim=int(params["hidden_dim"]),
            dropout=float(params["dropout"]),
            learning_rate=float(params["lr"]),
            epochs=int(params.get("epochs", 30)),
            risk_gate=bool(params.get("risk_gate", config.model.risk_gate)),
            temporal_encoding=bool(params.get("temporal_encoding", config.model.temporal_encoding)),
            temporal_memory=bool(params.get("temporal_memory", config.model.temporal_memory)),
        ),
    )


def train_state(
    cfg: AppConfig,
    fit_samples: SampleSet,
    val_samples: SampleSet | None,
    *,
    epochs: int,
    device: torch.device,
    seed: int,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = RiskGNN(cfg.model).to(device)
    y = fit_samples.labels
    pos = int(y.sum())
    neg = len(y) - pos
    pos_weight = torch.tensor([min(20.0, neg / max(1, pos))], device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.model.learning_rate,
        weight_decay=cfg.model.weight_decay,
    )
    loader = DataLoader(
        GraphDataset(fit_samples),
        batch_size=cfg.model.batch_size,
        shuffle=True,
        collate_fn=collate_graphs,
    )
    best_ap = -1.0
    best_cost = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    val_amounts = sample_amounts(val_samples) if val_samples is not None else None
    patience = 8
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        batches = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                batch["x"],
                batch["node_types"],
                batch["edge_index"],
                batch["edge_type"],
                batch["edge_weight"],
                batch["target_index"],
                time_phase=batch["time_phase"],
                history=batch.get("history"),
                history_mask=batch.get("history_mask"),
            )
            per_sample = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch["labels"], pos_weight=pos_weight, reduction="none"
            )
            weights = batch.get("sample_weights", torch.ones_like(batch["labels"]))
            loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        mean_loss = total / max(1, batches)

        ap = 0.0
        cost = float("inf")
        if val_samples is not None and val_amounts is not None:
            probabilities, labels = evaluate_model(
                model, val_samples, batch_size=256, device=device
            )
            ap = (
                float(average_precision_score(labels, probabilities))
                if len(np.unique(labels)) > 1
                else 0.0
            )
            metrics = evaluate_scores(labels, probabilities, amounts=val_amounts)
            cost = float(metrics["expected_cost_at_0.5"])
            # Primary objective: expected cost. Tie-breaker: higher AP.
            if cost < best_cost - 1e-9 or (
                abs(cost - best_cost) <= 1e-9 and ap > best_ap + 1e-9
            ):
                best_ap = ap
                best_cost = cost
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_ap = 1.0
            best_cost = 0.0
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        history.append({"epoch": epoch, "loss": mean_loss, "val_ap": ap, "val_cost": cost})
        if val_samples is not None and epoch - best_epoch >= patience:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_epoch, best_ap, best_cost, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=12000)
    parser.add_argument("--protocol", choices=list(PROTOCOL_SPLITS), default="temporal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--gateway", choices=list(GATEWAY_FLAGS), default="baseline_gnn")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--selected-lr", type=float, default=0.001)
    parser.add_argument("--selected-hidden-dim", type=int, default=32)
    parser.add_argument("--selected-dropout", type=float, default=0.0)
    parser.add_argument("--selected-epoch", type=int, default=2)
    parser.add_argument("--output", default="artifacts/gnn_tuning_report.json")
    parser.add_argument("--checkpoint", default="artifacts/tuned_gnn.pt")
    args = parser.parse_args()

    torch.set_num_threads(4 if args.device == "cpu" else 1)
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        print("MPS unavailable; falling back to CPU", flush=True)
        device = torch.device("cpu")

    base = load_config("configs/default.yaml")
    risk_gate, temporal_encoding, temporal_memory = GATEWAY_FLAGS[args.gateway]
    base = replace(
        base,
        data=replace(base.data, synthetic_events=args.events),
        model=replace(
            base.model,
            risk_gate=risk_gate,
            temporal_encoding=temporal_encoding,
            temporal_memory=temporal_memory,
        ),
    )
    events = generate_synthetic_events(args.events)
    train_events, test_events = PROTOCOL_SPLITS[args.protocol](events, base.data.train_fraction)
    fit_events, val_events = split_events_time(train_events, 0.8)
    print(
        f"population={len(events)} train={len(train_events)} test={len(test_events)} "
        f"fit={len(fit_events)} val={len(val_events)}",
        flush=True,
    )
    fit_samples, val_samples = build_samples(
        fit_events, val_events, base, args.seed, "tune"
    )
    full_train, test_samples = build_samples(
        train_events, test_events, base, args.seed, "final"
    )

    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    if args.skip_search:
        best = {
            "lr": args.selected_lr,
            "hidden_dim": args.selected_hidden_dim,
            "dropout": args.selected_dropout,
            "best_epoch": args.selected_epoch,
            "val_ap": 1.0,
            "val_cost": 0.0,
        }
        results.append(best)
        print(
            f"selected from prior grid: lr={best['lr']} hidden={best['hidden_dim']} "
            f"drop={best['dropout']} epoch={best['best_epoch']}",
            flush=True,
        )
    else:
        for lr in GRID["lr"]:
            for hidden_dim in GRID["hidden_dim"]:
                for dropout in GRID["dropout"]:
                    params = {"lr": lr, "hidden_dim": hidden_dim, "dropout": dropout}
                    cfg = model_config(base, params)
                    _, best_epoch, best_ap, best_cost, history = train_state(
                        cfg,
                        fit_samples,
                        val_samples,
                        epochs=args.epochs,
                        device=device,
                        seed=args.seed,
                    )
                    row = {
                        **params,
                        "best_epoch": best_epoch,
                        "val_ap": best_ap,
                        "val_cost": best_cost,
                        "final_train_loss": history[-1]["loss"],
                    }
                    results.append(row)
                    print(
                        f"lr={lr} hidden={hidden_dim} drop={dropout} "
                        f"val_ap={best_ap:.6f} val_cost={best_cost:.1f} epoch={best_epoch}",
                        flush=True,
                    )
        best = min(results, key=lambda row: (row["val_cost"], -row["val_ap"]))

    best_cfg = model_config(base, best)
    final_model, best_epoch, _, _, final_history = train_state(
        best_cfg,
        full_train,
        None,
        epochs=int(best["best_epoch"]),
        device=device,
        seed=args.seed,
    )
    probabilities, labels = evaluate_model(
        final_model, test_samples, batch_size=256, device=device
    )
    amounts = sample_amounts(test_samples)
    metrics = evaluate_scores(labels, probabilities, amounts=amounts)
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "model_config": {
                **best_cfg.model.__dict__,
                "epochs": int(best["best_epoch"]),
            },
            "metrics": metrics,
            "source": "tuned_gnn",
        },
        checkpoint,
    )
    report = {
        "protocol": args.protocol,
        "device": str(device),
        "gateway": args.gateway,
        "seed": args.seed,
        "population": len(events),
        "train_events": len(train_events),
        "test_events": len(test_events),
        "fit_events": len(fit_events),
        "validation_events": len(val_events),
        "fit_samples": len(fit_samples),
        "validation_samples": len(val_samples),
        "full_train_samples": len(full_train),
        "test_samples": len(test_samples),
        "best": best,
        "search_results": results,
        "test_metrics": metrics,
        "final_epochs": best_epoch,
        "final_history": final_history,
        "elapsed_seconds": time.perf_counter() - started,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"best": best, "test_metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
