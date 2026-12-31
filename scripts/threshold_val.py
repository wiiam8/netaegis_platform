"""M1 (guide §12) : seuil de décision choisi sur la VALIDATION, appliqué au test.

Pour chaque modèle et chaque graine : prédit la validation avec les poids sauvegardés, prend le seuil qui
donne un FPR <= 1 % sur la validation, puis mesure TPR et FPR sur le test (scores lus dans data/predictions).
Écrit reports/m1_threshold_val_v3.csv et .md.   Usage : PYTHONPATH=. python scripts/threshold_val.py
Limite : la validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan, donc le seuil n'est pas calibré
sur toutes les attaques du test.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

MODELS = [("mlp_feat_det_v3", "host", "Graphe hôtes (principal)"),
          ("e6_B1_det_v3", "ip_port", "Graphe IP+port"),
          ("mlp_only_det_v3", "host", "MLP sans graphe")]
SEEDS = range(42, 47)


def threshold_at_fpr(y, s, fpr_max=0.01):
    fpr, _, th = roc_curve(y, s)
    return float(th[fpr <= fpr_max][-1])


def apply_threshold(y, s, thr):
    pred = s >= thr
    return float(pred[y == 1].mean()), float(pred[y == 0].mean())


def main():
    import torch
    from src.graph.build import build_graph
    from src.models.encoder import load_encoder
    from src.models.train_egraphsage import load_all, predict
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df, feats = load_all("real", "v3")
    rows = []
    for node_mode in ("host", "ip_port"):
        g = build_graph(df, feats, node_mode=node_mode, remap_seed=0)
        for tag, mode, name in MODELS:
            if mode != node_mode:
                continue
            for seed in SEEDS:
                model = load_encoder(f"models/{tag}_seed{seed}.pt")
                _, yv, pv = predict(model, g, "val", 15.0, 60.0)
                thr = threshold_at_fpr(yv, pv)
                t = pd.read_parquet(f"data/predictions/{tag}_seed{seed}.parquet")
                tpr, fpr = apply_threshold(t.y_true.to_numpy(), t.score.to_numpy(np.float64), thr)
                rows.append({"modele": name, "tag": tag, "graine": seed, "seuil_val": thr,
                             "tpr_test": tpr, "fpr_test": fpr})
                print(rows[-1], flush=True)
        del g
    res = pd.DataFrame(rows)
    res.round(4).to_csv("reports/m1_threshold_val_v3.csv", index=False)
    fmt = lambda x: f"{x.mean():.3f} ({x.min():.3f}–{x.max():.3f})"  # noqa: E731
    lines = ["# Seuil choisi sur la validation (FPR ≤ 1 % sur la validation), appliqué au test", "",
             "| Modèle | TPR test | FPR test |", "|---|---|---|"]
    for tag, _, name in MODELS:
        g_ = res[res.tag == tag]
        lines.append(f"| {name} | {fmt(g_.tpr_test)} | {fmt(g_.fpr_test)} |")
    lines += ["", "La validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan : le FPR visé (1 %) n'est pas "
              "forcément atteint sur le test."]
    open("reports/m1_threshold_val_v3.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
