"""Bootstrap evaluation of fixed ensembles on the original ULB population.

The ensemble recipes are fixed before evaluation. No ensemble member, weight, or
threshold is selected from the held-out test scores. Bootstrap intervals are
exploratory; production thresholds must be selected on validation data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from finnet.config import load_config
from finnet.data.ulb import load_ulb
from finnet.evaluation import (
    available_baselines,
    evaluate_scores,
    fit_baseline,
    flatten_snapshot_features,
    predict_proba,
)
from finnet.features import feature_index
from finnet.model import load_model_checkpoint
from finnet.training import SampleSet, evaluate_model, make_datasets

TREE_BASELINES = ("hist_gradient_boosting", "lightgbm", "xgboost", "catboost")
METRIC_KEYS = (
    "average_precision",
    "auc_roc",
    "precision_at_0.5",
    "recall_at_0.5",
    "dollar_recall_at_0.5",
    "fraud_amount_caught_at_0.5",
    "fraud_amount_missed_at_0.5",
    "expected_cost_at_0.5",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_amounts(samples: SampleSet) -> np.ndarray:
    index = feature_index("amount_log")
    return np.asarray(
        [
            max(
                0.0,
                math.expm1(float(sample.snapshot.x[sample.snapshot.target_index, index])),
            )
            for sample in samples.samples
        ],
        dtype=float,
    )


def rank_map(train_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Map test scores to empirical percentiles from the training scores."""
    reference = np.sort(np.asarray(train_scores, dtype=float))
    if reference.size == 0:
        return np.zeros_like(test_scores, dtype=float)
    return np.searchsorted(reference, test_scores, side="right") / reference.size


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def logit_scores(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def metric_row(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
) -> dict[str, float | int]:
    raw = evaluate_scores(labels, scores, amounts=amounts, include_uncertainty=False)
    predictions = np.asarray(scores) >= 0.5
    fraud = labels == 1
    false_positive = predictions & (labels == 0)
    false_negative = ~predictions & fraud
    return {
        "average_precision": float(raw["average_precision"]),
        "auc_roc": float(raw["auc_roc"]),
        "precision_at_0.5": float(raw["precision_at_0.5"]),
        "recall_at_0.5": float(raw["recall_at_0.5"]),
        "dollar_recall_at_0.5": float(raw["dollar_recall_at_0.5"]),
        "fraud_amount_caught_at_0.5": float(raw["fraud_amount_caught_at_0.5"]),
        "fraud_amount_missed_at_0.5": float(raw["fraud_amount_missed_at_0.5"]),
        "expected_cost_at_0.5": float(raw["expected_cost_at_0.5"]),
        "tp": int(np.sum(predictions & fraud)),
        "fp": int(np.sum(false_positive)),
        "fn": int(np.sum(false_negative)),
        "tn": int(np.sum(~predictions & (labels == 0))),
        "flagged": int(np.sum(predictions)),
    }


def bootstrap_summary(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    collected: dict[str, list[float]] = {key: [] for key in METRIC_KEYS}
    for _ in range(max(1, iterations)):
        indices = rng.integers(0, len(labels), len(labels))
        sample_labels = labels[indices]
        if len(np.unique(sample_labels)) < 2:
            continue
        row = metric_row(sample_labels, scores[indices], amounts[indices])
        for key in METRIC_KEYS:
            collected[key].append(float(row[key]))
    return {
        key: {
            "low": float(np.quantile(values, 0.025)),
            "high": float(np.quantile(values, 0.975)),
        }
        for key, values in collected.items()
        if values
    }


def evaluate_candidate(
    name: str,
    scores: np.ndarray,
    labels: np.ndarray,
    amounts: np.ndarray,
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    row = metric_row(labels, scores, amounts)
    row.update(
        {
            "name": name,
            "confidence_intervals": bootstrap_summary(
                labels,
                scores,
                amounts,
                iterations=iterations,
                seed=seed,
            ),
        }
    )
    return row


def build_ensembles(
    base_scores: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    test_names = sorted(base_scores)
    ranks = {name: rank_map(base_scores[name][0], base_scores[name][1]) for name in test_names}
    ensembles: dict[str, np.ndarray] = {}
    if not test_names:
        return ensembles

    ensembles["prob_mean_all"] = np.mean([base_scores[name][1] for name in test_names], axis=0)
    ensembles["rank_mean_all"] = np.mean([ranks[name] for name in test_names], axis=0)
    ensembles["logit_mean_all"] = sigmoid(
        np.mean([logit_scores(base_scores[name][1]) for name in test_names], axis=0)
    )

    tree_names = [name for name in TREE_BASELINES if name in base_scores]
    if "gnn" in base_scores:
        tree_names.insert(0, "gnn")
    if tree_names:
        ensembles["rank_mean_gnn_trees"] = np.mean([ranks[name] for name in tree_names], axis=0)
        ensembles["prob_mean_gnn_trees"] = np.mean(
            [base_scores[name][1] for name in tree_names], axis=0
        )
    return ensembles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ulb-csv", default="data/original_ulb/creditcard.csv")
    parser.add_argument("--checkpoint", default="artifacts/ulb_full_gnn.pt")
    parser.add_argument("--max-events", type=int, default=284807)
    parser.add_argument("--gnn-scores", default="artifacts/ulb_full_test_scores.npz")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="artifacts/ulb_ensemble_bootstrap.json")
    args = parser.parse_args()

    csv_path = Path(args.ulb_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"ULB CSV not found: {csv_path}")
    config = load_config("configs/default.yaml")
    config = replace(config, data=replace(config.data, max_events=args.max_events))
    events = load_ulb(csv_path, max_events=args.max_events, pan_salt=config.data.pan_salt)
    train_samples, test_samples, _, _ = make_datasets(events, config)

    x_train = np.stack(
        [flatten_snapshot_features(sample.snapshot) for sample in train_samples.samples],
        axis=0,
    )
    x_test = np.stack(
        [flatten_snapshot_features(sample.snapshot) for sample in test_samples.samples],
        axis=0,
    )
    labels = np.asarray(test_samples.labels, dtype=int)
    train_labels = np.asarray(train_samples.labels, dtype=int)
    amounts = sample_amounts(test_samples)

    base_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in sorted(available_baselines()):
        model = fit_baseline(name, x_train, train_labels, seed=args.seed)  # type: ignore[arg-type]
        model.fit(x_train, train_labels)
        base_scores[name] = (
            predict_proba(model, x_train),
            predict_proba(model, x_test),
        )

    model, _ = load_model_checkpoint(args.checkpoint, config.model.device)
    gnn_train_scores, _ = evaluate_model(
        model, train_samples, batch_size=256, device=config.model.device
    )
    score_path = Path(args.gnn_scores)
    if score_path.exists():
        cached = np.load(score_path)
        cached_labels = np.asarray(cached["labels"], dtype=int)
        if not np.array_equal(cached_labels, labels):
            raise ValueError(f"cached GNN labels do not match test samples: {score_path}")
        gnn_test_scores = np.asarray(cached["scores"], dtype=float)
        cached_amounts = np.asarray(cached["amounts"], dtype=float)
        if not np.allclose(cached_amounts, amounts):
            raise ValueError(f"cached GNN amounts do not match test samples: {score_path}")
    else:
        gnn_test_scores, gnn_labels = evaluate_model(
            model, test_samples, batch_size=256, device=config.model.device
        )
        if not np.array_equal(gnn_labels, labels):
            raise RuntimeError("GNN labels do not match test samples")
        score_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(score_path, scores=gnn_test_scores, labels=labels, amounts=amounts)
    base_scores["gnn"] = (gnn_train_scores, gnn_test_scores)

    candidates = {name: base_scores[name][1] for name in base_scores}
    candidates.update(build_ensembles(base_scores))
    results = {
        name: evaluate_candidate(
            name,
            scores,
            labels,
            amounts,
            iterations=args.iterations,
            seed=args.seed,
        )
        for name, scores in candidates.items()
    }

    report = {
        "dataset": "ulb",
        "csv": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "checkpoint": str(args.checkpoint),
        "events": len(events),
        "train_samples": train_samples.summary(),
        "test_samples": test_samples.summary(),
        "feature_count": int(x_train.shape[1]),
        "bootstrap_iterations": args.iterations,
        "seed": args.seed,
        "threshold": 0.5,
        "selection": "fixed ensembles; no test-set member or threshold selection",
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    predictions_path = output.with_name(f"{output.stem}_predictions.npz")
    np.savez(predictions_path, labels=labels, amounts=amounts, **candidates)

    print(
        json.dumps(
            {
                "output": str(output),
                "predictions": str(predictions_path),
                "test_samples": report["test_samples"],
                "results": {
                    name: {
                        "average_precision": row["average_precision"],
                        "auc_roc": row["auc_roc"],
                        "recall_at_0.5": row["recall_at_0.5"],
                        "precision_at_0.5": row["precision_at_0.5"],
                        "fp": row["fp"],
                        "fn": row["fn"],
                    }
                    for name, row in results.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
