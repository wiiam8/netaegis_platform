import numpy as np
import pytest
from src.eval.fixed_fpr import threshold_at_fpr, tpr_fpr_by_group


def test_global_fpr_respecte():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.1).astype(int)
    s = rng.normal(size=y.size) + 2 * y
    t = threshold_at_fpr(y, s, 0.01)
    fpr = ((s >= t) & (y == 0)).sum() / (y == 0).sum()
    assert fpr <= 0.01 and fpr > 0.009


def test_par_groupe_nan_sans_attaque():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 0])
    s = np.array([.1, .2, .1, .3, .9, .8, .2, .1])
    g = np.array(["a"] * 4 + ["b"] * 4)
    out = tpr_fpr_by_group(y, s, g, 0.2).set_index("group")
    assert np.isnan(out.loc["a", "tpr"]) and out.loc["b", "tpr"] == pytest.approx(1.0)
    assert out["threshold"].nunique() == 1


def test_sans_benin_leve_erreur():
    with pytest.raises(ValueError):
        threshold_at_fpr([1, 1], [.5, .6])
