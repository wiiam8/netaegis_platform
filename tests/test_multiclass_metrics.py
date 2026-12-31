import numpy as np
import pytest

from src.eval.multiclass_metrics import multiclass_metrics


def test_sans_bot_vaut_avec_bot_fois_11_sur_10_si_f1_bot_nul():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 11, 4000)
    p = np.where(rng.random(4000) < 0.8, y, rng.integers(0, 11, 4000))
    p[y == 1] = 0                                   # Bot jamais détecté : F1 = 0
    m = multiclass_metrics(y, p, 11, 1)
    assert m["f1_per_class"][1] == 0.0
    assert m["macro_f1_without_bot"] == pytest.approx(m["macro_f1_with_bot"] * 11 / 10)


def test_classe_exclue_hors_macro_f1_mais_dans_mcc():
    y = np.array([0, 0, 1, 1, -1, -1])
    p = np.array([0, 0, 1, 1, 0, 0])               # parfait sur les 11, erreurs sur les exclus
    m = multiclass_metrics(y, p, 2, 1)
    assert m["macro_f1_with_bot"] == pytest.approx(1.0)   # les flux exclus sortent du macro-F1
    assert m["n_excluded"] == 2
    assert m["mcc"] < 1.0
