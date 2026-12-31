from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Calcule le TPR maximal atteignant un FPR <= target_fpr."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = fpr <= target_fpr
    if not np.any(valid):
        return float(tpr[0])
    return float(np.max(tpr[valid]))


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    """Calcule le FPR minimal atteignant un TPR >= target_tpr."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = tpr >= target_tpr
    if not np.any(valid):
        return float(fpr[-1])
    return float(np.min(fpr[valid]))


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    target_fprs: tuple[float, ...] = (0.01,),
    target_tprs: tuple[float, ...] = (0.95,),
) -> dict[str, Any]:
    """Calcule les métriques binaires principales et les taux à seuil fixé."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")

    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    if scores is not None:
        scores_arr = np.asarray(scores, dtype=float)
        if len(np.unique(y_true)) >= 2:
            out["roc_auc"] = float(roc_auc_score(y_true, scores_arr))
            out["pr_auc"] = float(average_precision_score(y_true, scores_arr))
        else:
            out["roc_auc"] = float("nan")
            out["pr_auc"] = float("nan")

        for tf in target_fprs:
            out[f"tpr_at_fpr_{tf:g}"] = tpr_at_fpr(y_true, scores_arr, target_fpr=tf)
        for tt in target_tprs:
            out[f"fpr_at_tpr_{tt:g}"] = fpr_at_tpr(y_true, scores_arr, target_tpr=tt)

    return out


def per_attack_recall(
    label_multi: pd.Series | np.ndarray,
    y_pred_bin: np.ndarray,
) -> dict[str, float]:
    """Calcule le taux de détection (recall binaire) pour chaque catégorie de label_multi."""
    labels = pd.Series(label_multi).astype(str).to_numpy()
    preds = np.asarray(y_pred_bin, dtype=int)
    recalls: dict[str, float] = {}
    for cls in sorted(np.unique(labels)):
        mask = labels == cls
        if cls == "BENIGN":
            recalls[cls] = float(np.mean(preds[mask] == 0))
        else:
            recalls[cls] = float(np.mean(preds[mask] == 1))
    return recalls


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Calcule l'accuracy, le Macro-F1 et le recall par classe multiclasse."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true_arr, y_pred_arr]))
    per_cls_rec = recall_score(
        y_true_arr, y_pred_arr, labels=classes, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "per_class_recall": {str(c): float(r) for c, r in zip(classes, per_cls_rec)},
    }
