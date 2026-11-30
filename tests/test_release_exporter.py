from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.export_release import inspect_checkpoint


def _checkpoint(path: Path, source: str) -> None:
    torch.save(
        {
            "source": source,
            "state_dict": {"weight": torch.ones(3)},
            "metrics": {"average_precision": 0.99},
        },
        path,
    )


def test_inspect_checkpoint_accepts_synthetic_source(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    _checkpoint(path, "synthetic")
    result = inspect_checkpoint(path)
    assert result["source"] == "synthetic"
    assert result["parameters"] == 3
    assert result["accuracy"] == 0.99


def test_inspect_checkpoint_rejects_external_source(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    _checkpoint(path, "paysim")
    with pytest.raises(ValueError, match="synthetic-derived sources"):
        inspect_checkpoint(path)
