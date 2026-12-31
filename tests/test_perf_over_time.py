import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.eval.perf_over_time import metrics_by_group, to_day


def test_metriques_par_groupe_calculees_a_la_main():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    p = np.array([1, 0, 0, 1, 1, 0, 0, 0])
    s = np.array([0.9, 0.4, 0.2, 0.6, 0.8, 0.1, 0.3, 0.2])
    g = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    out = metrics_by_group(y, p, s, g).set_index("group")
    # groupe a : 2 attaques (1 détectée), 2 bénins (1 fausse alerte)
    assert out.loc["a", "n"] == 4 and out.loc["a", "n_attacks"] == 2
    assert out.loc["a", "recall"] == pytest.approx(0.5)
    assert out.loc["a", "fpr"] == pytest.approx(0.5)
    assert out.loc["a", "pr_auc"] == pytest.approx(average_precision_score(y[:4], s[:4]))
    # groupe b : 1 attaque détectée, 3 bénins sans fausse alerte
    assert out.loc["b", "recall"] == pytest.approx(1.0)
    assert out.loc["b", "fpr"] == pytest.approx(0.0)


def test_groupe_sans_attaque_donne_nan():
    y = np.array([0, 0, 0, 1, 0])
    p = np.array([0, 0, 0, 1, 0])
    s = np.array([0.1, 0.2, 0.1, 0.9, 0.2])
    g = np.array(["x", "x", "x", "y", "y"])
    out = metrics_by_group(y, p, s, g).set_index("group")
    assert np.isnan(out.loc["x", "pr_auc"]) and np.isnan(out.loc["x", "recall"])
    assert out.loc["x", "fpr"] == pytest.approx(0.0)


def test_to_day_datetime_et_secondes():
    dt = pd.Series(pd.to_datetime(["2017-07-03 23:59:59", "2017-07-04 00:00:01"]))
    assert to_day(dt).tolist() == ["2017-07-03", "2017-07-04"]
    sec = pd.Series([1499040000.0, 1499126400.0])  # 3 et 4 juillet 2017, 00:00 UTC
    assert to_day(sec).tolist() == ["2017-07-03", "2017-07-04"]
    ns = pd.Series([1499040000.0e9])
    assert to_day(ns).tolist() == ["2017-07-03"]
