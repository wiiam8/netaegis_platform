import numpy as np
from sklearn.preprocessing import LabelEncoder

from src.models.multiclass import (
    _eligible_classes,
    _analyze_subset,
    _decode_probabilities,
    _estimate_fit_cost,
    macro_f1_views,
)


def test_select_classes_uses_train_and_test_threshold():
    selected, excluded = _eligible_classes(
        ["BENIGN", "Bot", "Rare"],
        {"BENIGN": 50, "Bot": 50, "Rare": 100},
        {"BENIGN": 50, "Bot": 50, "Rare": 49},
        50,
    )

    assert selected == ["BENIGN", "Bot"]
    assert excluded == [{"label": "Rare", "train": 100, "test": 49}]


def test_macro_f1_reports_bot_included_and_excluded():
    actual = np.asarray(["BENIGN", "Bot", "DDoS", "DDoS"])
    predicted = np.asarray(["BENIGN", "BENIGN", "DDoS", "BENIGN"])

    scores = macro_f1_views(
        actual,
        predicted,
        ["BENIGN", "Bot", "DDoS"],
        bot_policy="exclude_from_macro",
    )

    assert set(scores) == {"avec Bot", "sans Bot", "macro_f1_principal"}
    assert scores["macro_f1_principal"] == scores["sans Bot"]
    assert scores["avec Bot"] != scores["sans Bot"]


def test_fit_cost_estimate_scales_by_rows_not_forest_work_units():
    oof_seconds, seed_seconds = _estimate_fit_cost(
        fit_seconds=100,
        fit_rows=1000,
        fold_train_sizes=[900, 1100],
        full_train_rows=1500,
    )

    assert oof_seconds == 200
    assert seed_seconds == 150


def test_decode_probabilities_returns_predicted_label_and_its_probability():
    encoder = LabelEncoder().fit(["BENIGN", "Bot", "DDoS"])
    probabilities = np.asarray([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])

    labels, scores = _decode_probabilities(probabilities, encoder)

    assert labels.tolist() == ["Bot", "BENIGN"]
    assert np.allclose(scores, [0.8, 0.7])


def test_out_of_set_truth_is_excluded_from_macro_but_not_class_precision():
    truth = np.asarray(["BENIGN", "DDoS", "Infiltration"])
    predicted = np.asarray(["BENIGN", "BENIGN", "BENIGN"])

    metrics, per_class, matrix = _analyze_subset(
        truth,
        predicted,
        np.ones(len(truth), dtype=bool),
        ["BENIGN", "DDoS"],
        "include",
    )

    assert metrics["macro_f1_avec_bot"] == metrics["macro_f1_sans_bot"]
    assert np.isclose(per_class["BENIGN"]["precision"], 1 / 3)
    assert matrix[2, 0] == 1
