import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_curve

from src.eval.paired_bootstrap import (
    pair_stats,
    point_estimates,
    prepare,
    run_bootstrap,
    weighted_metrics,
)

N_BLOCKS = 40


def _data(n=4000, seed=0, ties=False, shift=1.5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    s = rng.normal(size=n) + shift * y
    if ties:
        s = np.round(s, 1)  # beaucoup d'ex æquo de scores
    block = rng.integers(0, N_BLOCKS, n).astype(np.int32)
    return y, s, block


@pytest.mark.parametrize("ties", [False, True])
def test_metriques_ponderees_egales_a_sklearn(ties):
    y, s, block = _data(ties=ties)
    rng = np.random.default_rng(1)
    counts = np.bincount(rng.integers(0, N_BLOCKS, N_BLOCKS), minlength=N_BLOCKS).astype(float)
    got = weighted_metrics(prepare(y, s, block), counts)
    w = counts[block]
    fpr, tpr, _ = roc_curve(y, s, sample_weight=w, drop_intermediate=False)
    assert got[0] == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-9)
    assert got[1] == pytest.approx(tpr[fpr <= 0.01].max(), abs=1e-9)
    assert got[2] == pytest.approx(fpr[tpr >= 0.95].min(), abs=1e-9)


def test_poids_uniformes_donnent_le_test_complet():
    y, s, block = _data(ties=True)
    got = weighted_metrics(prepare(y, s, block), np.ones(N_BLOCKS))
    assert got[0] == pytest.approx(average_precision_score(y, s), abs=1e-9)


def _models(shift_a, shift_b, n_seeds=3, n=4000):
    """Deux modèles évalués sur les MÊMES flux (mêmes y et mêmes blocs)."""
    base_y, _, block = _data(n=n, seed=0)
    preps = {"A": [], "B": []}
    for sd in range(n_seeds):
        rng = np.random.default_rng(100 + sd)
        preps["A"].append(prepare(base_y, rng.normal(size=n) + shift_a * base_y, block))
        preps["B"].append(prepare(base_y, rng.normal(size=n) + shift_b * base_y, block))
    return preps


def test_modele_nettement_meilleur_est_detecte():
    preps = _models(shift_a=3.0, shift_b=0.5)
    rng = np.random.default_rng(0)
    res = run_bootstrap(preps, N_BLOCKS, n_boot=100, rng=rng, progress_every=0)
    est = point_estimates(preps, N_BLOCKS)
    st = pair_stats(res["A"], res["B"], est["A"], est["B"], 0, rng)
    assert st["delta"] > 0.3
    assert st["ci_blocks_low"] > 0 and st["ci_both_low"] > 0
    assert st["p_boot"] < 0.05


def test_modeles_identiques_difference_nulle():
    preps = _models(shift_a=1.5, shift_b=1.5)
    preps["B"] = preps["A"]  # exactement les mêmes scores
    rng = np.random.default_rng(0)
    res = run_bootstrap(preps, N_BLOCKS, n_boot=100, rng=rng, progress_every=0)
    est = point_estimates(preps, N_BLOCKS)
    st = pair_stats(res["A"], res["B"], est["A"], est["B"], 0, rng)
    assert st["delta"] == pytest.approx(0.0, abs=1e-12)
    assert st["ci_blocks_low"] <= 0 <= st["ci_blocks_high"]
    assert st["ci_both_low"] <= 0 <= st["ci_both_high"]
