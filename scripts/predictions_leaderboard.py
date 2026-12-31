"""Tableau comparatif de tous les fichiers de predictions/<dossier>/<tag>_seed<N>.parquet (jeu de test V3).

  python -m scripts.predictions_leaderboard            # écrit reports/predictions_leaderboard.md

Les `y_pred` ont un seuil propre à chaque graine : on compare donc sur `score` (PR-AUC, TPR à FPR <= 1 %),
moyenne et écart-type sur les graines. Ce sont des prédictions hors ligne sur CIC-IDS2017, pas une validation en conditions réelles.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from app.data_access import discover_team_predictions, load_model_predictions


def tpr_at_fpr(y: np.ndarray, score: np.ndarray, fpr_max: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[np.searchsorted(fpr, fpr_max, side="right") - 1])


def leaderboard(root: Path) -> pd.DataFrame:
    rows = []
    for name, path in discover_team_predictions(root).items():
        frame = load_model_predictions(path)
        frame = frame[frame["y_true"] >= 0]
        if frame["y_true"].nunique() > 2:           # prédictions multiclasses : hors de ce tableau binaire
            continue
        for seed, part in frame.groupby("seed"):
            y, s = part["y_true"].to_numpy(), part["score"].to_numpy()
            rows.append({"modele": name, "seed": int(seed), "n": len(part), "pr_auc": average_precision_score(y, s),
                         "roc_auc": roc_auc_score(y, s), "tpr_fpr1": tpr_at_fpr(y, s)})
    if not rows:
        raise SystemExit(f"Aucune prédiction binaire trouvée dans {root}.")
    per_seed = pd.DataFrame(rows)
    agg = per_seed.groupby("modele").agg(graines=("seed", "count"), flux=("n", "first"),
                                         pr_auc=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
                                         roc_auc=("roc_auc", "mean"), tpr_fpr1=("tpr_fpr1", "mean"), tpr_fpr1_sd=("tpr_fpr1", "std"))
    return agg.sort_values("pr_auc", ascending=False).reset_index()


def to_markdown(table: pd.DataFrame) -> str:
    lines = ["# Comparaison des prédictions (test V3)", "",
             "Moyenne ± écart-type sur les graines, calculées sur `score` (les seuils de `y_pred` diffèrent d'une graine à l'autre).",
             "Prédictions hors ligne sur CIC-IDS2017 : ni temps réel, ni validation en conditions réelles. "
             "XGBoost reste le meilleur modèle global (voir `reports/xgboost_v3.md`).", "",
             "| Modèle | Graines | Flux | PR-AUC | ROC-AUC | TPR à FPR ≤ 1 % |", "|---|---:|---:|---:|---:|---:|"]
    for r in table.itertuples():
        sd1 = 0.0 if pd.isna(r.pr_auc_sd) else r.pr_auc_sd
        sd2 = 0.0 if pd.isna(r.tpr_fpr1_sd) else r.tpr_fpr1_sd
        lines.append(f"| `{r.modele}` | {r.graines} | {r.flux:,} | {r.pr_auc:.4f} ± {sd1:.4f} | {r.roc_auc:.4f} | {r.tpr_fpr1:.4f} ± {sd2:.4f} |".replace(",", " "))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="predictions")
    ap.add_argument("--out", default="reports/predictions_leaderboard.md")
    a = ap.parse_args()
    table = leaderboard(Path(a.root))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(to_markdown(table), encoding="utf-8")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
