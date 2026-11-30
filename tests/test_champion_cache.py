from __future__ import annotations

from pathlib import Path

import torch

from finnet.config import load_config
from scripts.champion_study import _checkpoint_matches


def test_checkpoint_cache_guard_rejects_stale_epochs(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    checkpoint = tmp_path / "model.pt"
    payload = {
        "model_config": {
            "epochs": config.model.epochs,
            "seed": config.model.seed,
            "risk_gate": config.model.risk_gate,
            "temporal_encoding": config.model.temporal_encoding,
            "temporal_memory": config.model.temporal_memory,
            "time_dim": config.model.time_dim,
        }
    }
    torch.save(payload, checkpoint)
    assert _checkpoint_matches(config, checkpoint)
    torch.save({"model_config": {**payload["model_config"], "epochs": 1}}, checkpoint)
    assert not _checkpoint_matches(config, checkpoint)


def test_checkpoint_cache_guard_rejects_dataset_mismatch(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "model_config": {
                "epochs": config.model.epochs,
                "seed": config.model.seed,
                "risk_gate": config.model.risk_gate,
                "temporal_encoding": config.model.temporal_encoding,
                "temporal_memory": config.model.temporal_memory,
                "time_dim": config.model.time_dim,
                "dataset_fingerprint": "old-dataset",
            }
        },
        checkpoint,
    )
    assert _checkpoint_matches(config, checkpoint)
    assert not _checkpoint_matches(config, checkpoint, "new-dataset")


def test_checkpoint_cache_guard_rejects_unreadable_file(tmp_path: Path) -> None:
    config = load_config("configs/default.yaml")
    checkpoint = tmp_path / "broken.pt"
    checkpoint.write_bytes(b"not a torch file")
    assert not _checkpoint_matches(config, checkpoint)
