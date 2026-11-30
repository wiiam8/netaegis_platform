"""Métriques de détection pour le score d'anomalie (version locale M3 ; celle de M2 fait foi)."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score, roc_curve


def fpr_at_tpr(y_true, score, tpr_target: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y_true, score)
    idx = np.searchsorted(tpr, tpr_target, side="left")
    return float(fpr[min(idx, len(fpr) - 1)])


def tpr_at_fpr(y_true, score, fpr_target: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, score)
    idx = np.searchsorted(fpr, fpr_target, side="right") - 1
    return float(tpr[max(idx, 0)])


def detection_metrics(y_true, score, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=np.float64)
    y_pred = (score >= threshold).astype(int)
    metrics = {"n": float(len(y_true)), "n_attack": float(y_true.sum()), "threshold": float(threshold)}
    if len(np.unique(y_true)) < 2:
        metrics.update({k: float("nan") for k in ("pr_auc", "roc_auc", "fpr_at_tpr95", "tpr_at_fpr1")})
    else:
        metrics["pr_auc"] = float(average_precision_score(y_true, score))
        metrics["roc_auc"] = float(roc_auc_score(y_true, score))
        metrics["fpr_at_tpr95"] = fpr_at_tpr(y_true, score, 0.95)
        metrics["tpr_at_fpr1"] = tpr_at_fpr(y_true, score, 0.01)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    benign = y_true == 0
    metrics.update(
        precision=float(p),
        recall=float(r),
        f1=float(f1),
        fpr=float(y_pred[benign].mean()) if benign.any() else float("nan"),
    )
    return metrics


def recall_per_class(labels, y_pred) -> dict[str, float]:
    """Recall par type d'attaque (classe = label_multi ; BENIGN exclu)."""
    labels = np.asarray(labels).astype(str)
    y_pred = np.asarray(y_pred).astype(int)
    return {c: float(y_pred[labels == c].mean()) for c in sorted(set(labels)) if c != "BENIGN"}


def choose_threshold(y_true, score, method: str = "benign_quantile", quantile: float = 0.99) -> float:
    """Seuil choisi sur la VALIDATION uniquement."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=np.float64)
    benign = score[y_true == 0]
    if method == "benign_quantile":
        if len(benign) == 0:
            raise ValueError("Aucun flux bénin en validation pour fixer le seuil.")
        return float(np.quantile(benign, quantile))
    if method == "max_f1":
        if len(np.unique(y_true)) < 2:
            raise ValueError("max_f1 exige des attaques et du bénin en validation.")
        candidates = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 200)))
        f1s = [precision_recall_fscore_support(y_true, score >= t, average="binary", zero_division=0)[2] for t in candidates]
        return float(candidates[int(np.argmax(f1s))])
    raise ValueError("method doit être benign_quantile ou max_f1.")
