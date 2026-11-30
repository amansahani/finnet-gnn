from __future__ import annotations

from finnet.config import load_config
from scripts.gnn_tune import GATEWAY_FLAGS, model_config


def test_gateway_flags_include_temporal_memory() -> None:
    assert GATEWAY_FLAGS["baseline_gnn"] == (False, False, False)
    assert GATEWAY_FLAGS["risk_gate_time2vec"] == (True, True, False)
    assert GATEWAY_FLAGS["temporal_memory_gnn"] == (True, True, True)


def test_model_config_preserves_gateway_flags() -> None:
    base = load_config("configs/default.yaml")
    risk_gate, temporal_encoding, temporal_memory = GATEWAY_FLAGS["temporal_memory_gnn"]
    from dataclasses import replace

    configured = replace(
        base,
        model=replace(
            base.model,
            risk_gate=risk_gate,
            temporal_encoding=temporal_encoding,
            temporal_memory=temporal_memory,
        ),
    )
    tuned = model_config(
        configured, {"lr": 0.001, "hidden_dim": 32, "dropout": 0.0}
    )
    assert tuned.model.temporal_memory is True
    assert tuned.model.risk_gate is True
    assert tuned.model.temporal_encoding is True
