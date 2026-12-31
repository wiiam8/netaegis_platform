"""Module statistique (M2, guide 5.5 et tâche 3) : bootstrap en blocs temporels, Wilcoxon, McNemar, correction de Holm."""

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.models.ssl_metrics import fpr_at_tpr

METRICS: dict[str, Callable] = {
    "pr_auc": lambda y, s, p: average_precision_score(y, s),
    "roc_auc": lambda y, s, p: roc_auc_score(y, s),
    "f1": lambda y, s, p: f1_score(y, p, zero_division=0),
    "fpr_at_tpr": lambda y, s, p: fpr_at_tpr(y, s, 0.95),
}


def make_blocks(ts: np.ndarray, day: np.ndarray, block_s: float) -> np.ndarray:
    """Numéro de bloc temporel par flux : les flux voisins (même fenêtre de `block_s` secondes, même jour) sont corrélés."""
    day_codes = pd.factorize(pd.Series(day).astype(str), sort=True)[0]
    key = day_codes.astype(np.int64) * 10_000_000 + np.floor(np.asarray(ts, dtype=np.float64) / block_s).astype(np.int64) % 10_000_000
    return pd.factorize(key)[0]


def block_bootstrap(
    y: np.ndarray,
    scores: list[np.ndarray],
    preds: list[np.ndarray],
    blocks: np.ndarray,
    n: int = 200,
    alpha: float = 0.05,
    max_flows: int = 300_000,
    seed: int = 0,
    metrics: dict[str, Callable] | None = None,
) -> pd.DataFrame:
    """IC bootstrap par rééchantillonnage de BLOCS temporels.

    `scores[k]` et `preds[k]` sont les sorties de la graine k (alignées sur `y`). À chaque réplique on tire les blocs une seule
    fois, on calcule la métrique pour chaque graine puis on fait la moyenne : l'IC mesure l'incertitude due à l'échantillon de
    test (la variabilité entre graines est rapportée à part). Au-delà de `max_flows`, on sous-échantillonne des BLOCS entiers.
    """
    metrics = metrics or METRICS
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    ids = np.unique(blocks)
    sizes = np.bincount(blocks)
    if len(y) > max_flows:
        order = rng.permutation(ids)
        ids = order[: int(np.searchsorted(np.cumsum(sizes[order]), max_flows)) + 1]
    members = {b: np.where(blocks == b)[0] for b in ids}
    point = {k: float(np.mean([f(y, s, p) for s, p in zip(scores, preds)])) for k, f in metrics.items()}
    draws = {k: [] for k in metrics}
    for _ in range(n):
        pick = rng.choice(ids, len(ids), replace=True)
        idx = np.concatenate([members[b] for b in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        for k, f in metrics.items():
            draws[k].append(np.mean([f(yy, s[idx], p[idx]) for s, p in zip(scores, preds)]))
    rows = []
    for k in metrics:
        d = np.array(draws[k], dtype=float)
        rows.append({"metric": k, "value": point[k], "ci_low": float(np.nanquantile(d, alpha / 2)) if len(d) else np.nan,
                     "ci_high": float(np.nanquantile(d, 1 - alpha / 2)) if len(d) else np.nan, "n_boot": len(d)})
    return pd.DataFrame(rows)


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signé-rangé apparié sur les graines (exact si n <= 25). Avec n graines, p minimal bilatéral = 2 / 2^n."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    diff = a - b
    n = len(diff)
    min_p = 2.0 / 2 ** n if n else 1.0
    if n < 2 or np.allclose(diff, 0):
        return {"n": n, "mean_diff": float(diff.mean()) if n else float("nan"), "statistic": float("nan"), "p": 1.0, "min_possible_p": min_p}
    res = stats.wilcoxon(a, b, zero_method="wilcox", method="exact" if n <= 25 else "approx")
    return {"n": n, "mean_diff": float(diff.mean()), "statistic": float(res.statistic), "p": float(res.pvalue), "min_possible_p": min_p}


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar exact (binomial) sur les flux appariés : b = A juste & B faux, c = A faux & B juste."""
    y = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = 1.0 if b + c == 0 else float(stats.binomtest(b, b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p": p}


def holm(pvalues: list[float]) -> list[float]:
    """Correction de Holm-Bonferroni (p ajustées, dans l'ordre d'entrée)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted.tolist()


def compare_to_reference(per_seed: dict[str, pd.DataFrame], reference: str, metric: str = "pr_auc", alpha: float = 0.05) -> pd.DataFrame:
    """Wilcoxon de chaque modèle contre la référence sur la métrique par graine, avec correction de Holm.

    `per_seed[model]` : DataFrame indexé par graine. Les graines sont appariées par valeur (mêmes graines pour tous)."""
    if reference not in per_seed:
        raise ValueError(f"Modèle de référence absent : {reference} (disponibles : {sorted(per_seed)})")
    ref = per_seed[reference][metric]
    rows = []
    for name, frame in per_seed.items():
        if name == reference:
            continue
        common = ref.index.intersection(frame.index)
        res = wilcoxon_paired(frame.loc[common, metric].to_numpy(), ref.loc[common].to_numpy())
        rows.append({"model": name, "reference": reference, "metric": metric, **res})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = holm(out["p"].tolist())
    out["significant"] = out["p_holm"] < alpha
    out["resolvable"] = out["min_possible_p"] < alpha  # faux : trop peu de graines pour atteindre le seuil
    return out
