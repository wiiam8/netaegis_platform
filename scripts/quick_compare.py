"""Comparaison rapide (hors rapport officiel) des prédictions binaires.

  # une seule graine
  .\\.venv\\Scripts\\python.exe .\\scripts\\quick_compare.py --seed 42
  # moyenne ± écart-type sur toutes les graines trouvées
  .\\.venv\\Scripts\\python.exe .\\scripts\\quick_compare.py --agg --quiet

Ne remplace pas run_m2_report.py : pas d'intervalles de confiance ni de tests ici.
Attention : ne compare que des modèles évalués sur le même jeu de test (même pos_reels).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

SEED_RE = re.compile(r"[_-]?seed(\d+)")
METRICS = ["PR-AUC", "ROC-AUC", "F1", "TPR@FPR1%", "FPR@TPR95%"]


def tpr_at_fpr(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def fpr_at_tpr(y, s, tpr_min):
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[tpr >= tpr_min].min())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="predictions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--agg", action="store_true", help="agrège sur toutes les graines")
    ap.add_argument("--quiet", action="store_true", help="n'affiche pas les fichiers ignorés")
    args = ap.parse_args()

    def note(msg: str) -> None:
        if not args.quiet:
            print(msg)

    rows = []
    for f in sorted(Path(args.dir).glob("*/*.parquet")):
        try:
            d = pd.read_parquet(f, columns=["y_true", "y_pred", "score", "seed"])
        except Exception as exc:  # colonnes manquantes : fichier d'un autre format
            note(f"ignoré {f} ({type(exc).__name__})")
            continue
        seeds = d["seed"].dropna().unique()
        if len(seeds) == 1:
            seed = int(seeds[0])
        else:
            m = SEED_RE.search(f.stem)
            seed = int(m.group(1)) if m else -1
        if not args.agg and seed != args.seed:
            continue
        y, s, p = d["y_true"].to_numpy(), d["score"].to_numpy(), d["y_pred"].to_numpy()
        if set(pd.unique(y)) - {0, 1} or set(pd.unique(p)) - {0, 1}:
            note(f"ignoré {f} (multiclasse, comparaison binaire seulement)")
            continue
        if len(set(pd.unique(y))) < 2:
            note(f"ignoré {f} (une seule classe dans y_true, {len(y)} lignes)")
            continue
        rows.append(
            {
                "modele": f"{f.parent.name}/{SEED_RE.sub('', f.stem)}",
                "seed": seed,
                "PR-AUC": average_precision_score(y, s),
                "ROC-AUC": roc_auc_score(y, s),
                "F1": f1_score(y, p),
                "TPR@FPR1%": tpr_at_fpr(y, s, 0.01),
                "FPR@TPR95%": fpr_at_tpr(y, s, 0.95),
                "pos_reels": int(y.sum()),
            }
        )
    if not rows:
        print("Aucun fichier trouvé.")
        return
    df = pd.DataFrame(rows)
    if not args.agg:
        print(df.drop(columns="seed").sort_values("PR-AUC", ascending=False).round(4).to_string(index=False))
        return
    g = df.groupby("modele")
    out = pd.DataFrame({"n_graines": g["seed"].nunique(), "pos_reels": g["pos_reels"].first()})
    for m in METRICS:
        mean, std = g[m].mean(), g[m].std()
        out[m] = [f"{a:.4f} ± {0.0 if pd.isna(b) else b:.4f}" for a, b in zip(mean, std)]
    out["_k"] = g["PR-AUC"].mean()
    print(out.sort_values("_k", ascending=False).drop(columns="_k").to_string())


if __name__ == "__main__":
    main()
