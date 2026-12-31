"""Performance par groupe (typiquement par jour) à partir de prédictions existantes.

Sert la partie « performance dans le temps » d'E4 : aucun réentraînement.

Attention à la lecture : les attaques diffèrent d'un jour à l'autre dans CIC-IDS2017.
Une différence de score entre deux jours reflète donc autant la composition des
attaques de la journée que la dérive du modèle. À toujours lire avec le tableau
de composition des attaques par jour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def metrics_by_group(y_true, y_pred, score, group) -> pd.DataFrame:
    """Une ligne par groupe : n, n_attacks, pr_auc, recall, fpr.

    pr_auc est NaN si le groupe n'a pas à la fois des attaques et du bénin ;
    recall est NaN sans attaque ; fpr est NaN sans bénin. recall et fpr
    s'appuient sur y_pred (seuil choisi sur la validation).
    """
    df = pd.DataFrame(
        {
            "y": np.asarray(y_true).astype(int),
            "p": np.asarray(y_pred).astype(int),
            "s": np.asarray(score, dtype=float),
            "g": np.asarray(group),
        }
    )
    rows = []
    for g, d in df.groupby("g", sort=True):
        y, p, s = d["y"].to_numpy(), d["p"].to_numpy(), d["s"].to_numpy()
        n_att = int(y.sum())
        n_ben = len(y) - n_att
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        rows.append(
            {
                "group": g,
                "n": len(y),
                "n_attacks": n_att,
                "pr_auc": float(average_precision_score(y, s)) if n_att > 0 and n_ben > 0 else np.nan,
                "recall": tp / n_att if n_att > 0 else np.nan,
                "fpr": fp / n_ben if n_ben > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def to_day(ts: pd.Series) -> pd.Series:
    """Jour (AAAA-MM-JJ) d'une colonne d'horodatages, datetime ou numérique
    (secondes, millisecondes, microsecondes ou nanosecondes depuis l'époque)."""
    if pd.api.types.is_datetime64_any_dtype(ts):
        return ts.dt.strftime("%Y-%m-%d")
    m = float(np.nanmax(np.abs(ts.to_numpy(dtype=float))))
    unit = "s" if m < 1e11 else "ms" if m < 1e14 else "us" if m < 1e17 else "ns"
    return pd.to_datetime(ts, unit=unit).dt.strftime("%Y-%m-%d")
