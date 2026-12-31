"""Bootstrap apparié en blocs temporels sur la DIFFÉRENCE de métrique entre deux modèles.

Pourquoi (guide V3, section 5.5) : les flux voisins sont corrélés, donc un test sur
les flux pris un par un (McNemar) est beaucoup trop optimiste. On rééchantillonne des
blocs temporels entiers, avec les MÊMES blocs pour tous les modèles (tirages communs),
ce qui apparie naturellement les comparaisons.

Calcul rapide : les flux de chaque (modèle, graine) sont triés une fois par score ;
un tirage de blocs devient un vecteur de poids (nombre de fois où chaque bloc est tiré),
et PR-AUC / TPR@FPR / FPR@TPR se recalculent par cumuls pondérés, sans retrier.
Les ex æquo de scores sont traités comme dans scikit-learn (un seul point par seuil).

Deux intervalles de confiance sont produits pour chaque différence A - B :
  * « blocs »          : variabilité due à l'échantillon de test seul ;
  * « blocs + graines » : on rééchantillonne aussi les graines (indépendamment pour A
    et B, car les graines de deux familles de modèles ne sont pas appariées). Avec 5
    graines, ce second intervalle reste grossier : à interpréter comme un ordre de
    grandeur, pas comme une garantie.
"""
from __future__ import annotations

import time

import numpy as np

METRICS = ("pr_auc", "tpr_at_fpr1", "fpr_at_tpr95")


def prepare(y: np.ndarray, score: np.ndarray, block_id: np.ndarray) -> dict:
    """Tri décroissant par score (stable) et repérage de la fin de chaque groupe d'ex æquo."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    return {
        "y": y[order].astype(np.float64),
        "block": block_id[order].astype(np.int32),
        "last": last,
    }


def weighted_metrics(prep: dict, counts: np.ndarray) -> np.ndarray:
    """[PR-AUC, TPR à FPR <= 1 %, FPR à TPR >= 95 %] avec poids = counts[bloc du flux]."""
    w = counts[prep["block"]]
    y = prep["y"]
    last = prep["last"]
    tp = np.cumsum(w * y)[last]
    fp = np.cumsum(w * (1.0 - y))[last]
    n_pos, n_neg = tp[-1], fp[-1]
    if n_pos <= 0 or n_neg <= 0:  # rééchantillon sans positifs ou sans négatifs
        return np.array([np.nan, np.nan, np.nan])
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / n_pos
    fpr = fp / n_neg
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    i = int(np.searchsorted(fpr, 0.01, side="right")) - 1
    tpr_at = 0.0 if i < 0 else float(rec[i])
    j = min(int(np.searchsorted(rec, 0.95, side="left")), len(fpr) - 1)
    return np.array([ap, tpr_at, float(fpr[j])])


def point_estimates(preps: dict[object, list[dict]], n_blocks: int) -> dict[object, np.ndarray]:
    """Métriques sur le test complet (chaque bloc une fois) : forme (n_graines, 3)."""
    ones = np.ones(n_blocks, dtype=np.float64)
    return {k: np.array([weighted_metrics(p, ones) for p in items]) for k, items in preps.items()}


def run_bootstrap(
    preps: dict[object, list[dict]],
    n_blocks: int,
    n_boot: int,
    rng: np.random.Generator,
    progress_every: int = 50,
) -> dict[object, np.ndarray]:
    """Tirages de blocs COMMUNS à tous les modèles. Retour : clé -> (n_graines, n_boot, 3)."""
    res = {k: np.empty((len(items), n_boot, 3)) for k, items in preps.items()}
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    t0 = time.perf_counter()
    for b in range(n_boot):
        counts = np.bincount(draws[b], minlength=n_blocks).astype(np.float64)
        for k, items in preps.items():
            for si, item in enumerate(items):
                res[k][si, b] = weighted_metrics(item, counts)
        if progress_every and (b + 1) % progress_every == 0:
            print(f"      tirage {b + 1}/{n_boot}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return res


def _boot_p(d: np.ndarray) -> float:
    """p-value bootstrap bilatérale (avec correction +1), fondée sur la part de tirages
    dont la différence a le signe opposé ou nul."""
    d = d[~np.isnan(d)]
    n = len(d)
    lo = (np.sum(d <= 0) + 1) / (n + 1)
    hi = (np.sum(d >= 0) + 1) / (n + 1)
    return float(min(1.0, 2.0 * min(lo, hi)))


def pair_stats(
    res_a: np.ndarray,
    res_b: np.ndarray,
    est_a: np.ndarray,
    est_b: np.ndarray,
    metric: int,
    rng: np.random.Generator,
) -> dict:
    """Différence A - B pour une métrique (indice dans METRICS)."""
    ra, rb = res_a[:, :, metric], res_b[:, :, metric]
    delta = float(est_a[:, metric].mean() - est_b[:, metric].mean())
    d_blocks = ra.mean(axis=0) - rb.mean(axis=0)
    ia = rng.integers(0, ra.shape[0], size=ra.shape)
    ib = rng.integers(0, rb.shape[0], size=rb.shape)
    d_both = np.take_along_axis(ra, ia, axis=0).mean(axis=0) - np.take_along_axis(
        rb, ib, axis=0
    ).mean(axis=0)
    ci_b = np.nanpercentile(d_blocks, [2.5, 97.5])
    ci_g = np.nanpercentile(d_both, [2.5, 97.5])
    return {
        "delta": delta,
        "ci_blocks_low": float(ci_b[0]),
        "ci_blocks_high": float(ci_b[1]),
        "ci_both_low": float(ci_g[0]),
        "ci_both_high": float(ci_g[1]),
        "p_boot": _boot_p(d_both),
    }
