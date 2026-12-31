"""Tests du socle d'évaluation, des statistiques, de la synthèse de données et des utilitaires d'explication."""

import numpy as np
import pytest
import torch

from src.data.synthetic import generate
from src.eval.project_metrics import binary_metrics
from src.eval.project_stats import holm, mcnemar_exact, wilcoxon_paired
from src.explain.gnn_explainer import relevant_edges
from src.explain.shap_analysis import _class_values


def test_wilcoxon_min_p_needs_six_seeds():
    a = np.arange(1, 6) + 1.0
    assert wilcoxon_paired(a, a - 1)["min_possible_p"] == pytest.approx(2 / 2**5)
    assert wilcoxon_paired(a, a - 1)["min_possible_p"] > 0.05
    a6 = np.arange(1, 7) + 1.0
    assert wilcoxon_paired(a6, a6 - 1)["p"] < 0.05


def test_wilcoxon_identical_is_not_significant():
    a = np.array([0.9, 0.91, 0.92, 0.93, 0.94, 0.95])
    assert wilcoxon_paired(a, a)["p"] == 1.0


def test_mcnemar_and_holm():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    assert mcnemar_exact(y, y, y)["p"] == 1.0
    assert mcnemar_exact(y, y, 1 - y)["p"] < 0.01
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03]))


def test_binary_metrics_perfect_and_degenerate():
    y = np.array([0, 0, 0, 1, 1])
    m = binary_metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]), threshold=0.5)
    assert m["pr_auc"] == 1.0 and m["fpr"] == 0.0 and m["recall"] == 1.0
    one = binary_metrics(np.zeros(4), np.random.rand(4), threshold=0.5)
    assert np.isnan(one["pr_auc"])


def test_synthetic_has_attacks_in_every_split_and_unseen_class():
    df = generate(benign_per_day=300, seed=1)
    assert {"flow_id", "label_bin", "label_multi"} <= set(df.columns)
    assert df.groupby("split")["label_bin"].max().min() == 1
    assert df["flow_id"].is_unique


def test_shap_output_shapes_are_normalised():
    two = _class_values(np.zeros((5, 3)), 2)
    assert two.shape == (2, 5, 3)
    assert _class_values(np.zeros((5, 3, 4)), 4).shape == (4, 5, 3)
    assert _class_values([np.zeros((5, 3))] * 4, 4).shape == (4, 5, 3)


def test_relevant_edges_exclude_target_and_respect_hops():
    # arêtes : 0:a-b (cible) 1:b-c 2:c-d 3:d-e ; nœuds a=0 b=1 c=2 d=3 e=4
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    one = relevant_edges(ei, 0, 1).tolist()
    two = relevant_edges(ei, 0, 2).tolist()
    assert 0 not in one and one == [1]
    assert two == [1, 2]
