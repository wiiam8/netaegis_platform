"""M1 (tache 7) : courbes d'entrainement des 3 modeles E-GraphSAGE V3 depuis logs/.
Produit reports/figures/training_curves_v3.png et reports/training_curves_v3_summary.csv.
Usage : python scripts/plot_training_curves.py
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EPOCH = re.compile(r"^seed (\d+) epoch (\d+): loss ([\d.]+)\s+val PR-AUC ([\d.]+)\s+\((\d+)s\)")
MODELS = [
    ("logs/det_full.log", "Principal (graphe hôtes)\nmlp_feat_det_v3"),
    ("logs/det_B1.log", "Graphe IP+port\ne6_B1_det_v3"),
    ("logs/det_mlp.log", "MLP sans graphe\nmlp_only_det_v3"),
]


def parse(path):
    runs = {}
    last = None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = EPOCH.match(line.strip())
        if m:
            seed, ep = int(m.group(1)), int(m.group(2))
            if ep == 0:
                runs[seed] = {"epoch": [], "loss": [], "val": [], "sec": [], "early": False}
            r = runs.setdefault(seed, {"epoch": [], "loss": [], "val": [], "sec": [], "early": False})
            r["epoch"].append(ep)
            r["loss"].append(float(m.group(3)))
            r["val"].append(float(m.group(4)))
            r["sec"].append(int(m.group(5)))
            last = seed
        elif "early stopping" in line and last is not None:
            runs[last]["early"] = True
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", default="reports/figures/training_curves_v3.png")
    ap.add_argument("--csv", default="reports/training_curves_v3_summary.csv")
    args = ap.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex="col")
    colors = plt.cm.tab10(np.arange(10))
    rows = []
    for j, (log, title) in enumerate(MODELS):
        if not Path(log).exists():
            print("journal introuvable :", log)
            continue
        runs = parse(log)
        for k, seed in enumerate(sorted(runs)):
            r = runs[seed]
            c = colors[k % 10]
            axes[0, j].plot(r["epoch"], r["loss"], color=c, label=f"graine {seed}")
            axes[1, j].plot(r["epoch"], r["val"], color=c, label=f"graine {seed}")
            b = int(np.argmax(r["val"]))
            axes[1, j].scatter(r["epoch"][b], r["val"][b], color=c, marker="*", s=90, zorder=3)
            rows.append({"modele": title.split("\n")[1], "graine": seed, "epoques": len(r["epoch"]),
                         "meilleure_epoque": r["epoch"][b], "val_pr_auc_max": round(r["val"][b], 4),
                         "perte_derniere_epoque": r["loss"][-1], "arret_anticipe": r["early"],
                         "duree_mediane_epoque_s": int(np.median(r["sec"]))})
        axes[0, j].set_title(title)
        axes[0, j].set_yscale("log")
        axes[0, j].set_ylabel("perte d'entraînement (échelle log)" if j == 0 else "")
        axes[1, j].set_xlabel("époque")
        axes[1, j].set_ylabel("PR-AUC validation" if j == 0 else "")
        axes[1, j].set_ylim(0, 1)
        for i in (0, 1):
            axes[i, j].grid(alpha=0.3)
        axes[0, j].legend(fontsize=8)
    fig.suptitle("E-GraphSAGE V3 : courbes d'entraînement (étoile = meilleure époque, modèle retenu)")
    fig.tight_layout()
    Path(args.fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig, dpi=150)
    df = pd.DataFrame(rows)
    df.to_csv(args.csv, index=False)
    print(df.to_string(index=False))
    print("écrit :", args.fig, "et", args.csv)


if __name__ == "__main__":
    main()
