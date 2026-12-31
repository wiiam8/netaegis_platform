"""M2 / E2 : GCN (ou GAT, GraphSAGE) multiclasse, 11 classes, protocole de M4.

  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_gnn_multiclass.py --seeds 42 --convs gcn   # 1 graine (~25-40 min)
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_gnn_multiclass.py                           # 5 graines, GCN

Sorties :
  predictions/gnn_multiclass/<conv>_multi_det_v3_seed<N>.parquet   (flow_id, y_true, y_pred, score, recon_error, seed ; labels en chaînes)
  reports/m2_gnn_multiclass_metrics.csv        une ligne par (modèle, graine, vue)
  reports/m2_gnn_multiclass_recall_classe.csv  rappel et F1 par classe

Différences de protocole avec les GNN binaires (à écrire dans le rapport) :
  * tous les snapshots contenant une attaque sont conservés pour l'entraînement ; seuls les
    snapshots 100 % bénins sont sous-échantillonnés (--benign-keep) : sinon les classes rares
    (XSS, Brute Force) disparaîtraient. Le binaire garde 25 % des snapshots au hasard.
  * décision par argmax, sans seuil (comme M4).
  * arrêt anticipé sur le macro-F1 de validation, calculé sur les classes présentes en validation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.access import load_split, strict_test_mask
from src.eval.multiclass_metrics import multiclass_metrics
from src.graph.build import SPLIT_IDS, build_graph
from src.models.gnn_multiclass import (
    BOT_IDX, CLASS_TO_IDX, CLASSES, FlowGNNMulti, collect_multi, fit_multi, predict_multi,
)
from src.models.train_egraphsage import load_all

# Références de M4 (reports/multiclass_v3.md) : Macro-F1 avec Bot / sans Bot / MCC
M4_REF = {
    ("xgboost", "test_complet"): (0.7542, 0.8296, 0.9631),
    ("rf", "test_complet"): (0.7343, 0.8078, 0.9126),
    ("xgboost", "test_strict"): (0.6914, 0.7606, 0.9360),
    ("rf", "test_strict"): (0.6699, 0.7369, 0.8888),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--convs", nargs="+", default=["gcn"], choices=["sage", "gat", "gcn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=15.0)
    ap.add_argument("--benign-keep", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--out-dir", default="predictions/gnn_multiclass")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--suffix", default="multi_det_v3")
    args = ap.parse_args()

    if args.deterministic:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    out_dir, rep_dir = Path(args.out_dir), Path(args.report_dir)
    t0 = time.perf_counter()

    print("[1/4] Données, graphe global et labels multiclasses...")
    df, feats = load_all("real", "v3")
    g = build_graph(df, feats, node_mode="host", remap_seed=0)
    del df
    labels = pd.concat(
        [load_split(s, columns=["flow_id", "label_multi"], variant="v3") for s in ("train", "val", "test")],
        ignore_index=True,
    )
    labels["flow_id"] = labels["flow_id"].astype(str)
    lab = labels.set_index("flow_id")["label_multi"].astype(str)
    if lab.index.duplicated().any():
        raise RuntimeError("flow_id dupliqués dans les labels.")
    names = lab.reindex(g.flow_ids)                      # ALIGNEMENT par flow_id (le graphe est trié par ts_end)
    if names.isna().any():
        raise RuntimeError("des flux du graphe n'ont pas de label_multi.")
    idx = names.map(CLASS_TO_IDX).fillna(-1).astype(int).to_numpy()   # -1 = classe hors des 11
    g.y_multi = torch.from_numpy(idx.astype(np.int64))
    print("      flux par classe retenue (tous splits) :",
          {c: int((idx == i).sum()) for i, c in enumerate(CLASSES)}, "| hors 11 :", int((idx < 0).sum()))

    test_pos = np.flatnonzero((g.split_id == SPLIT_IDS["test"]).numpy())
    n_test = len(test_pos)
    t = load_split("test", columns=["flow_id"], variant="v3")
    t["strict"] = strict_test_mask("v3").to_numpy()
    t["flow_id"] = t["flow_id"].astype(str)
    strict_of = t.set_index("flow_id")["strict"]

    print(f"[2/4] Snapshots val/test (window={args.window}, step={args.step})...")
    val_snaps = collect_multi(g, "val", args.step, args.window)
    test_snaps = collect_multi(g, "test", args.step, args.window)
    print(f"      val : {len(val_snaps)}, test : {len(test_snaps)}")

    metric_rows, class_rows = [], []
    print("[3/4] Entraînement et prédictions...")
    for seed in args.seeds:
        train_snaps = collect_multi(g, "train", args.step, args.window,
                                    benign_keep=args.benign_keep, seed=seed)
        print(f"      seed {seed} : {len(train_snaps)} snapshots d'entraînement")
        edge_dim = train_snaps[0].edge_attr.size(1)
        for conv in args.convs:
            t1 = time.perf_counter()
            model = FlowGNNMulti(conv, edge_dim, len(CLASSES), hidden=args.hidden)
            info = fit_multi(model, train_snaps, val_snaps, epochs=args.epochs, lr=args.lr,
                             patience=args.patience, seed=seed, accum=args.accum,
                             clip_grad=args.clip_grad, verbose=args.verbose)
            pred = predict_multi(model, test_snaps)
            if len(pred) != n_test:
                raise RuntimeError(f"{conv}/{seed} : {len(pred)} flux prédits pour {n_test}.")
            fid = g.flow_ids[pred["flow_id"].to_numpy()]
            true_names = lab.reindex(fid).to_numpy()        # label d'origine en chaîne (y compris classes exclues)
            out = pd.DataFrame({
                "flow_id": fid, "y_true": true_names,
                "y_pred": np.asarray(CLASSES, dtype=object)[pred["y_pred"].to_numpy()],
                "score": pred["score"].to_numpy(dtype=np.float32),
                "recon_error": np.float32("nan"), "seed": np.int32(seed),
            })
            path = out_dir / f"{conv}_{args.suffix}_seed{seed}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(path, index=False)

            is_strict = strict_of.reindex(fid).to_numpy(dtype=bool)
            for view, mask in (("test_complet", np.ones(len(pred), bool)), ("test_strict", is_strict)):
                m = multiclass_metrics(pred["y_true"].to_numpy()[mask], pred["y_pred"].to_numpy()[mask],
                                       len(CLASSES), BOT_IDX)
                metric_rows.append({"modele": conv, "graine": seed, "vue": view, "n": int(mask.sum()),
                                    "macro_f1_avec_bot": m["macro_f1_with_bot"],
                                    "macro_f1_sans_bot": m["macro_f1_without_bot"], "mcc": m["mcc"],
                                    "best_epoch": info["best_epoch"], "best_val_macro_f1": info["best_val_macro_f1"]})
                for i, c in enumerate(CLASSES):
                    class_rows.append({"modele": conv, "graine": seed, "vue": view, "classe": c,
                                       "f1": float(m["f1_per_class"][i]), "rappel": float(m["recall_per_class"][i]),
                                       "support": int(((pred["y_true"].to_numpy()[mask]) == i).sum())})
            print(f"      {conv} seed {seed} -> {path} ({time.perf_counter() - t1:.0f}s, "
                  f"meilleure époque {info['best_epoch']})", flush=True)
            pd.DataFrame(metric_rows).to_csv(rep_dir / "m2_gnn_multiclass_metrics.csv", index=False)
            pd.DataFrame(class_rows).to_csv(rep_dir / "m2_gnn_multiclass_recall_classe.csv", index=False)

    print("[4/4] Résumé (moyenne ± écart-type sur les graines) et références M4")
    res = pd.DataFrame(metric_rows)
    for (conv, view), grp in res.groupby(["modele", "vue"]):
        cells = []
        for col in ("macro_f1_avec_bot", "macro_f1_sans_bot", "mcc"):
            sd = grp[col].std() if len(grp) > 1 else 0.0
            cells.append(f"{grp[col].mean():.4f} ± {sd:.4f}")
        print(f"  {conv:5s} {view:13s} avec Bot / sans Bot / MCC : " + " | ".join(cells))
    for (mod, view), (a, b, c) in M4_REF.items():
        print(f"  M4 {mod:7s} {view:13s} : {a:.4f} | {b:.4f} | {c:.4f}")
    print(f"Terminé en {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
