"""TPR par groupe (jour) à un point de fonctionnement COMMUN : seuil unique par modèle.

Le seuil est celui qui donne FPR <= target_fpr sur l'ensemble du test (diagnostic :
il est lu sur le test, comme les chiffres à FPR égal de M1). Il est ensuite appliqué
tel quel à chaque groupe : les jours sont comparables entre eux et entre modèles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_at_fpr(y_true, score, target_fpr: float = 0.01) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    benign = np.sort(s[y == 0])
    if benign.size == 0:
        raise ValueError("Aucun flux bénin : seuil à FPR fixé indéfini.")
    k = int(np.floor(target_fpr * benign.size))      # nb de bénins autorisés au-dessus du seuil
    if k == 0:
        return float(np.nextafter(benign[-1], np.inf))
    # plus petit seuil t tel que #(benign >= t) <= k
    t = benign[-k - 1]
    return float(np.nextafter(t, np.inf))


def tpr_fpr_by_group(y_true, score, group, target_fpr: float = 0.01) -> pd.DataFrame:
    """Une ligne par groupe : n, n_attacks, threshold, tpr, fpr (NaN si indéfini)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    g = np.asarray(group)
    thr = threshold_at_fpr(y, s, target_fpr)
    rows = []
    for name in sorted(set(g.tolist())):
        m = g == name
        ym, pm = y[m], s[m] >= thr
        n_att, n_ben = int(ym.sum()), int((1 - ym).sum())
        rows.append({
            "group": name, "n": int(m.sum()), "n_attacks": n_att, "threshold": thr,
            "tpr": float((pm & (ym == 1)).sum() / n_att) if n_att else np.nan,
            "fpr": float((pm & (ym == 0)).sum() / n_ben) if n_ben else np.nan,
        })
    return pd.DataFrame(rows)
