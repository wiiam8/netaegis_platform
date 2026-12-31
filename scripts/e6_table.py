"""M1 (tache 8) : tableau E6 (hotes contre IP+port) et MLP sans graphe, depuis data/predictions/*_det_v3.
Produit reports/e6_table_v3.csv (par graine) et reports/e6_table_v3.md (moyenne, min-max).
Usage : python scripts/e6_table.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from src.data.access import load_split, strict_test_mask

MODELS = {
    "mlp_feat_det_v3": "Graphe hôtes (principal)",
    "e6_B1_det_v3": "Graphe IP+port",
    "mlp_only_det_v3": "MLP sans graphe",
    "e6_A2_det_v3": "Graphe hôtes sans remappage",
    "e6_B2_det_v3": "Graphe IP+port sans remappage",
}
SEEDS = range(42, 47)


def tpr_at(y, s, f=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= f].max())


def metrics(d):
    y, s = d.y_true.to_numpy(), d.score.to_numpy()
    return tpr_at(y, s), average_precision_score(y, s), roc_auc_score(y, s)


def main():
    t = load_split("test", columns=["flow_id"], variant="v3")
    strict = set(t["flow_id"].astype(str)[strict_test_mask("v3").to_numpy()])
    rows = []
    for tag, name in MODELS.items():
        for s in SEEDS:
            d = pd.read_parquet(f"data/predictions/{tag}_seed{s}.parquet")
            d["flow_id"] = d.flow_id.astype(str)
            tf, pf, rf = metrics(d)
            ts, ps, rs = metrics(d[d.flow_id.isin(strict)])
            rows.append({"modele": name, "tag": tag, "graine": s, "tpr1_complet": tf, "pr_auc_complet": pf,
                         "roc_auc_complet": rf, "tpr1_strict": ts, "pr_auc_strict": ps})
    df = pd.DataFrame(rows)
    df.round(4).to_csv("reports/e6_table_v3.csv", index=False)

    def fmt(x):
        return f"{x.mean():.3f} ({x.min():.3f}–{x.max():.3f})"

    lines = ["| Modèle | TPR@FPR 1 % complet | TPR@FPR 1 % strict | PR-AUC complet |", "|---|---|---|---|"]
    for tag, name in MODELS.items():
        g = df[df.tag == tag]
        lines.append(f"| {name} | {fmt(g.tpr1_complet)} | {fmt(g.tpr1_strict)} | {fmt(g.pr_auc_complet)} |")
    h = df[df.tag == "mlp_feat_det_v3"].set_index("graine")
    b = df[df.tag == "e6_B1_det_v3"].set_index("graine")
    lines.append("")
    lines.append(f"Graines où hôtes > IP+port (même graine) : complet {(h.tpr1_complet > b.tpr1_complet).sum()}/5, "
                 f"strict {(h.tpr1_strict > b.tpr1_strict).sum()}/5.")
    open("reports/e6_table_v3.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
