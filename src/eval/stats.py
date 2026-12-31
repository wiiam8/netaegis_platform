from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon


def block_bootstrap_ci(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    time_col: str = "ts_end",
    block_size: int = 1000,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Estime une métrique et son IC bootstrap par blocs temporels contigus."""
    if df.empty:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    if block_size <= 0:
        raise ValueError("block_size doit être strictement positif.")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap doit être strictement positif.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha doit être compris entre 0 et 1.")

    ordered = (
        df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
        if time_col in df.columns
        else df.reset_index(drop=True)
    )
    n_rows = len(ordered)
    blocks = [ordered.iloc[i : i + block_size] for i in range(0, n_rows, block_size)]
    n_blocks = len(blocks)

    rng = np.random.default_rng(seed)
    point_estimate = float(metric_fn(ordered))
    boot_values = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_blocks, size=n_blocks)
        sample_df = pd.concat([blocks[idx] for idx in sampled_idx], ignore_index=True)
        if len(sample_df) > n_rows:
            sample_df = sample_df.iloc[:n_rows].reset_index(drop=True)
        boot_values[b] = float(metric_fn(sample_df))

    valid = boot_values[np.isfinite(boot_values)]
    if len(valid) == 0:
        return {"estimate": point_estimate, "ci_low": float("nan"), "ci_high": float("nan")}

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "estimate": point_estimate,
        "ci_low": float(np.percentile(valid, low_q)),
        "ci_high": float(np.percentile(valid, high_q)),
    }


def wilcoxon_paired_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Applique le test de rangs signés de Wilcoxon sur des mesures appariées (ex. par graine)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("scores_a et scores_b doivent être des vecteurs 1D de même longueur.")

    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    diffs = a - b

    if len(diffs) == 0 or np.allclose(diffs, 0.0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "median_diff": 0.0,
            "n_pairs": int(len(diffs)),
        }

    stat, p_val = wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "median_diff": float(np.median(diffs)),
        "n_pairs": int(len(diffs)),
    }


def mcnemar_paired_test(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
    exact: bool = False,
    correction: bool = True,
) -> dict[str, Any]:
    """Applique le test de McNemar sur les prédictions binaires appariées de deux modèles."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(y_pred_a, dtype=int)
    pb = np.asarray(y_pred_b, dtype=int)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValueError("y_true, y_pred_a et y_pred_b doivent avoir la même forme.")

    correct_a = pa == yt
    correct_b = pb == yt

    # n01 : A faux et B vrai ; n10 : A vrai et B faux
    n01 = int(np.sum((~correct_a) & correct_b))
    n10 = int(np.sum(correct_a & (~correct_b)))
    n_discordant = n01 + n10

    if n_discordant == 0:
        return {
            "n01": 0,
            "n10": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_binomial" if exact else "chi2",
        }

    if exact:
        from scipy.stats import binomtest

        p_val = float(
            binomtest(min(n01, n10), n=n_discordant, p=0.5, alternative="two-sided").pvalue
        )
        stat = float(min(n01, n10))
        method = "exact_binomial"
    else:
        num = abs(n10 - n01) - (1.0 if correction else 0.0)
        num = max(0.0, num)
        stat = float((num ** 2) / n_discordant)
        p_val = float(chi2.sf(stat, df=1))
        method = "chi2_continuity" if correction else "chi2"

    return {
        "n01": n01,
        "n10": n10,
        "statistic": stat,
        "p_value": p_val,
        "method": method,
    }


def adjust_pvalues(pvalues: Sequence[float], method: str = "holm") -> list[float]:
    """Ajuste une liste de p-values pour comparaisons multiples ('holm' ou 'bh')."""
    p_arr = np.asarray(pvalues, dtype=float)
    m = len(p_arr)
    if m == 0:
        return []
    if method not in {"holm", "bh"}:
        raise ValueError("method doit être 'holm' ou 'bh'.")

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    adjusted_sorted = np.empty(m, dtype=float)

    if method == "holm":
        factors = np.arange(m, 0, -1, dtype=float)
        raw_adj = sorted_p * factors
        adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(raw_adj))
    else:
        ranks = np.arange(1, m + 1, dtype=float)
        raw_adj = sorted_p * (m / ranks)
        adjusted_sorted = np.minimum(1.0, np.minimum.accumulate(raw_adj[::-1])[::-1])

    out = np.empty(m, dtype=float)
    out[order] = adjusted_sorted
    return [float(x) for x in out]
