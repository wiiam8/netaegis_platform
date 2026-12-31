import numpy as np
import pytest

import pandas as pd

from src.models.rf import (
    _comparison_metrics,
    _estimator,
    _fold_indexes,
    _selection_from_search,
)


@pytest.fixture
def rf_config():
    return {
        "model": {
            "n_estimators": 100,
            "max_features": "sqrt",
            "max_samples": 0.3,
            "min_samples_leaf": 5,
            "class_weight": "balanced_subsample",
            "bootstrap": True,
            "n_jobs": -1,
            "compression": 3,
        }
    }


def test_estimator_uses_fixed_baseline_parameters_and_seed(rf_config):
    model = _estimator(rf_config, 47)
    assert model.get_params()["n_estimators"] == 100
    assert model.get_params()["max_features"] == "sqrt"
    assert model.get_params()["max_samples"] == 0.3
    assert model.get_params()["min_samples_leaf"] == 5
    assert model.get_params()["class_weight"] == "balanced_subsample"
    assert model.get_params()["n_jobs"] == -1
    assert model.get_params()["random_state"] == 47


def test_fold_indexes_exclude_validation_and_purged_rows():
    folds = np.array([0, 1, 2, 0, 1, 2], dtype=np.int8)
    purged = np.zeros((6, 3), dtype=bool)
    purged[4, 0] = True
    training, validation = _fold_indexes(folds, purged, 0)
    assert validation.tolist() == [0, 3]
    assert training.tolist() == [1, 2, 5]


@pytest.mark.parametrize(
    ("purged", "fold"),
    [
        (np.zeros((2, 1), dtype=bool), 1),
        (np.zeros((3, 1), dtype=bool), -1),
    ],
)
def test_fold_indexes_reject_invalid_or_empty_folds(purged, fold):
    with pytest.raises(ValueError):
        _fold_indexes(np.zeros(purged.shape[0], dtype=np.int8), purged, fold)


def test_search_selection_keeps_baseline_when_gain_is_under_margin():
    config = {
        "search": {
            "tie_margin": 0.004,
            "folds": [0, 1, 2],
            "configurations": [
                {"max_samples": 0.3, "min_samples_leaf": 5},
                {"max_samples": 0.5, "min_samples_leaf": 5},
                {"max_samples": 0.3, "min_samples_leaf": 1},
                {"max_samples": 0.5, "min_samples_leaf": 1},
            ],
        }
    }
    rows = []
    means = {
        (0.3, 5): 0.90,
        (0.5, 5): 0.903,
        (0.3, 1): 0.901,
        (0.5, 1): 0.902,
    }
    for (max_samples, min_leaf), mean in means.items():
        for fold in range(3):
            rows.append(
                {
                    "max_samples": max_samples,
                    "min_samples_leaf": min_leaf,
                    "fold": fold,
                    "pr_auc": mean,
                }
            )
    selected = _selection_from_search(config, pd.DataFrame(rows))
    assert selected["max_samples"] == 0.3
    assert selected["min_samples_leaf"] == 5


def test_comparison_metrics_reports_pr_auc_and_tpr():
    metrics = _comparison_metrics(
        np.array([0, 0, 1, 1], dtype=np.int8),
        np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32),
    )
    assert metrics["pr_auc"] == 1.0
    assert metrics["tpr_at_fpr_1pct"] == 1.0
