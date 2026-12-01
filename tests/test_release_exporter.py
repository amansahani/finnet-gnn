from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.export_release import build_model_card, inspect_checkpoint


def _checkpoint(path: Path, source: str) -> None:
    torch.save(
        {
            "source": source,
            "state_dict": {"weight": torch.ones(3)},
            "metrics": {
                "accuracy_at_0.5": 0.9,
                "auc_pr": 0.8,
                "auc_roc": 0.85,
            },
        },
        path,
    )


def test_inspect_checkpoint_accepts_synthetic_source(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    _checkpoint(path, "synthetic")
    result = inspect_checkpoint(path)
    assert result["source"] == "synthetic"
    assert result["parameters"] == 3
    assert result["accuracy"] == 0.9


def test_inspect_checkpoint_accepts_ulb_source(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    _checkpoint(path, "ulb")
    assert inspect_checkpoint(path)["source"] == "ulb"


def test_inspect_checkpoint_rejects_external_source(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    _checkpoint(path, "paysim")
    with pytest.raises(ValueError, match="supported research sources"):
        inspect_checkpoint(path)


def test_model_card_uses_ulb_provenance() -> None:
    packaged = [
        {
            "asset": "finnet_gnn_ulb_full.pt",
            "sha256": "abc",
            "parameters": 23937,
            "accuracy": 0.906667,
            "ap": 0.899735,
            "auc": 0.9392,
            "source": "ulb",
        }
    ]
    card = build_model_card(packaged, "v0.3.0", "2026-12-02T00:00:00+00:00")
    assert "ULB research checkpoint" in card
    assert "no real IP, device, card or merchant identities" in card
    assert "not trained on IEEE-CIS, ULB" not in card


def test_model_card_rejects_mixed_provenance() -> None:
    packaged = [
        {
            "asset": "a.pt",
            "sha256": "a",
            "parameters": 1,
            "accuracy": 1,
            "ap": 1,
            "auc": 1,
            "source": "ulb",
        },
        {
            "asset": "b.pt",
            "sha256": "b",
            "parameters": 1,
            "accuracy": 1,
            "ap": 1,
            "auc": 1,
            "source": "synthetic",
        },
    ]
    with pytest.raises(ValueError, match="unsupported release provenance"):
        build_model_card(packaged, "v0.3.0", "now")
