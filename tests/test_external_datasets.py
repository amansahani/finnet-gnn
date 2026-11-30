from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from finnet.data.paysim import load_paysim
from finnet.data.ulb import load_ulb


def test_paysim_adapter_maps_accounts_to_graph_entities(tmp_path: Path) -> None:
    path = tmp_path / "paysim.csv"
    pd.DataFrame(
        {
            "step": [1, 2, 3],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT"],
            "amount": [10.0, 500.0, 20.0],
            "nameOrig": ["C1", "C2", "C3"],
            "nameDest": ["M1", "M2", "M3"],
            "oldbalanceOrg": [0.0] * 3,
            "newbalanceOrig": [0.0] * 3,
            "oldbalanceDest": [0.0] * 3,
            "newbalanceDest": [0.0] * 3,
            "isFraud": [0, 1, 0],
            "isFlaggedFraud": [0, 0, 0],
        }
    ).to_csv(path, index=False)
    events = load_paysim(path)
    assert len(events) == 3
    assert sum(event.label for event in events) == 1
    assert events[1].attack_type == "TRANSFER"
    assert events[0].subnet.startswith("10.")
    assert events[0].card_token.startswith("card_")
    assert events[0].merchant_id.startswith("M")


def test_ulb_adapter_marks_derived_entities(tmp_path: Path) -> None:
    path = tmp_path / "creditcard.csv"
    frame = pd.DataFrame(
        {
            "Time": [0, 10, 20],
            "V1": [-1.0, 2.0, 0.5],
            "V2": [1.0, -2.0, 0.3],
            "V3": [0.1, 0.2, -0.4],
            "Amount": [5.0, 100.0, 12.0],
            "Class": [0, 1, 0],
        }
    )
    frame.to_csv(path, index=False)
    events = load_ulb(path)
    assert len(events) == 3
    assert events[1].label == 1
    assert events[1].attack_type == "fraud"
    assert events[0].device_id.startswith("T")
    assert events[0].merchant_id.startswith("M")


def test_external_adapters_report_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_paysim(tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError):
        load_ulb(tmp_path / "missing.csv")
