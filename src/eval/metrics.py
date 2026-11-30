"""Métriques d'évaluation (M2, section 5.5 du guide) : binaire, multiclasse, par type d'attaque."""

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src.models.ssl_metrics import choose_threshold, fpr_at_tpr, recall_per_class, tpr_at_fpr  # noqa: F401  (ré-exportés)


def binary_metrics(y_true, score, y_pred=None, threshold: float | None = None, tpr_target: float = 0.95, fpr_target: float = 0.01) -> dict:
    """Accuracy, precision, recall, F1, macro-F1, PR-AUC, ROC-AUC, FPR, FPR à TPR fixé, TPR à FPR fixé, confusion."""
    y = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=np.float64)
    if y_pred is None:
        if threshold is None:
            raise ValueError("Fournir y_pred ou threshold.")
        y_pred = (score >= threshold).astype(int)
    p = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    out = {
        "n": len(y), "n_attack": int(y.sum()), "accuracy": accuracy_score(y, p), "precision": prec, "recall": rec, "f1": f1,
        "macro_f1": f1_score(y, p, average="macro", labels=[0, 1], zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if len(np.unique(y)) == 2:
        out.update(pr_auc=average_precision_score(y, score), roc_auc=roc_auc_score(y, score),
                   fpr_at_tpr=fpr_at_tpr(y, score, tpr_target), tpr_at_fpr=tpr_at_fpr(y, score, fpr_target))
    else:
        out.update(pr_auc=float("nan"), roc_auc=float("nan"), fpr_at_tpr=float("nan"), tpr_at_fpr=float("nan"))
    return {k: float(v) if isinstance(v, (np.floating, float)) else v for k, v in out.items()}


def multiclass_metrics(y_true, y_pred, classes: list[str]) -> dict:
    """Accuracy, Macro-F1, rappel par classe (rapport par classe systématique), matrice de confusion."""
    y_true, y_pred = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    present = [c for c in classes if (y_true == c).any()]
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    return {
        "n": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(present, prec, rec, f1, support)},
        "confusion": confusion_matrix(y_true, y_pred, labels=present).tolist(), "labels": present,
    }
