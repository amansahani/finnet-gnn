from __future__ import annotations

import numpy as np

from scripts.ensemble_bootstrap import build_ensembles, logit_scores, rank_map, sigmoid


def test_rank_map_uses_training_reference() -> None:
    train = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=float)
    test = np.asarray([0.0, 0.2, 0.5, 1.0], dtype=float)
    result = rank_map(train, test)
    assert np.allclose(result, [0.0, 0.5, 1.0, 1.0])


def test_logit_and_sigmoid_roundtrip() -> None:
    probabilities = np.asarray([1e-6, 0.25, 0.5, 0.75, 1 - 1e-6])
    assert np.allclose(sigmoid(logit_scores(probabilities)), probabilities, atol=1e-6)


def test_build_ensembles_uses_fixed_members() -> None:
    scores = {
        "gnn": (np.asarray([0.1, 0.9]), np.asarray([0.2, 0.8])),
        "lightgbm": (np.asarray([0.2, 0.8]), np.asarray([0.3, 0.7])),
    }
    ensembles = build_ensembles(scores)
    assert set(ensembles) == {
        "prob_mean_all",
        "rank_mean_all",
        "logit_mean_all",
        "rank_mean_gnn_trees",
        "prob_mean_gnn_trees",
    }
    assert np.allclose(ensembles["prob_mean_all"], [0.25, 0.75])
