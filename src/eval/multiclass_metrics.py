"""Métriques multiclasses au protocole de M4 (reports/multiclass_v3.md).

- 11 classes retenues (indices 0..10) ; les flux dont la vraie classe est hors de ces 11
  portent y_true = -1.
- Macro-F1 : moyenne des F1 par classe sur les flux de vraie classe retenue (les flux
  de classe exclue sont retirés du calcul).
- « Sans Bot » : moyenne des F1 des 10 autres classes (le F1 de Bot est exclu de la
  moyenne). Vérifié sur les valeurs de M4 : sans Bot = avec Bot x 11/10 quand F1(Bot) = 0.
- MCC : calculé sur TOUS les flux ; les flux de classe exclue y comptent comme des erreurs.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score


def multiclass_metrics(y_true, y_pred, n_classes: int, bot_idx: int) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    kept = y_true >= 0
    f1s = f1_score(y_true[kept], y_pred[kept], labels=labels, average=None, zero_division=0)
    rec = recall_score(y_true[kept], y_pred[kept], labels=labels, average=None, zero_division=0)
    return {
        "macro_f1_with_bot": float(f1s.mean()),
        "macro_f1_without_bot": float(np.delete(f1s, bot_idx).mean()),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "f1_per_class": f1s,
        "recall_per_class": rec,
        "n_excluded": int((~kept).sum()),
    }
