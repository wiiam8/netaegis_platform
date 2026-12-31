"""M2.5 / M2.6 : GraphSAGE encodeur, GAT, GCN sur le vrai split, multi-graines.

Exemple :
  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_gnn_baselines.py `
      --seeds 42 --convs sage --epochs 1 --train-keep-prob 0.05   # essai court

Les réglages par défaut (window, step, epochs, patience, keep-prob) sont ceux de
train_egraphsage.py, pour que la comparaison E1 se fasse à protocole de données égal.

Sorties : un fichier Parquet par (modèle, graine) dans --out-dir, au format commun
(flow_id chaînes de M4, y_true, y_pred, score, recon_error, seed).

Garde-fous :
  * seuil de décision choisi sur la validation uniquement (dans run_one) ;
  * keep_prob < 1 appliqué au TRAIN seulement ;
  * contrôle final : chaque flux de test est prédit exactement une fois.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from src.graph.adapter_m2 import collect
from src.graph.build import SPLIT_IDS, build_graph
from src.models.sage_gat_gcn import CONVS, run_one
from src.models.train_egraphsage import load_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", choices=["real", "fake"], default="real")
    ap.add_argument("--variant", choices=["v2", "v3"], default="v3")
    ap.add_argument("--node-mode", choices=["host", "ip_port"], default="host",
                    help="host = représentation A (noyau)")
    ap.add_argument("--remap-seed", type=int, default=0)
    ap.add_argument("--convs", nargs="+", default=list(CONVS), choices=CONVS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--window", type=float, default=60.0, help="<= 0 : tout le passé (coûteux)")
    ap.add_argument("--step", type=float, default=15.0)
    ap.add_argument("--train-keep-prob", type=float, default=1.0)
    ap.add_argument("--benign-keep", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=1, help="snapshots par pas de gradient (M1 : 8)")
    ap.add_argument("--clip-grad", type=float, default=None, help="norme max des gradients")
    ap.add_argument("--verbose", action="store_true", help="courbe d'entraînement par époque")
    ap.add_argument(
        "--deterministic", action="store_true",
        help="1 thread + algorithmes déterministes (comme M1) : plus lent, mais reproductible",
    )
    ap.add_argument("--out-dir", default="predictions/sage_gat_gcn")
    ap.add_argument("--suffix", default="v3")
    args = ap.parse_args()

    if args.deterministic:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    window = args.window if args.window > 0 else None
    out_dir = Path(args.out_dir)
    t0 = time.perf_counter()

    print("[1/3] Chargement des données et construction du graphe global...")
    df, feats = load_all(args.source, args.variant)
    g = build_graph(df, feats, node_mode=args.node_mode, remap_seed=args.remap_seed)
    n_test = int((g.split_id == SPLIT_IDS["test"]).sum())

    print(f"[2/3] Snapshots val/test (window={window}, step={args.step}), complets...")
    val_snaps = collect(g, "val", args.step, window)
    test_snaps = collect(g, "test", args.step, window)
    print(f"      val : {len(val_snaps)} snapshots, test : {len(test_snaps)} snapshots")

    print("[3/3] Entraînement et prédictions...")
    for seed in args.seeds:
        train_snaps = collect(
            g, "train", args.step, window, keep_prob=args.train_keep_prob, seed=seed
        )
        for conv in args.convs:
            t1 = time.perf_counter()
            pred = run_one(
                conv, seed, train_snaps, val_snaps, test_snaps,
                model_kwargs={"hidden": args.hidden},
                epochs=args.epochs, patience=args.patience, lr=args.lr,
                benign_keep=args.benign_keep, device=args.device,
                accum=args.accum, clip_grad=args.clip_grad, verbose=args.verbose,
            )
            if len(pred) != n_test:
                raise RuntimeError(
                    f"{conv}/seed {seed} : {len(pred)} flux prédits pour {n_test} flux de test."
                )
            # row_id interne -> flow_id (chaînes) de M4, pour joindre avec les autres modèles
            pred["flow_id"] = g.flow_ids[pred["flow_id"].to_numpy()]
            path = out_dir / f"{conv}_{args.suffix}_seed{seed}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pred.to_parquet(path, index=False)
            print(f"      {conv} seed {seed} -> {path} ({time.perf_counter() - t1:.0f}s)")
    print(f"Terminé en {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
