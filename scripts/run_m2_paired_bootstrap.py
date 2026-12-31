"""M2 : comparaisons de modèles par bootstrap apparié en blocs temporels (E1 / E3).

  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_paired_bootstrap.py --n-boot 20      # essai rapide
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_paired_bootstrap.py                  # version finale

Pour chaque paire (A, B) et chaque métrique : différence A - B, intervalle de confiance
à 95 % (blocs seuls, puis blocs + graines), p-value bootstrap et correction de Holm
(par métrique, sur l'ensemble des paires). Sortie : reports/m2_paired_bootstrap.csv.

Lecture : Delta = A - B. Pour fpr_at_tpr95, une valeur NÉGATIVE est favorable à A.
Une comparaison n'est jugée « significative » que si l'intervalle blocs + graines
exclut 0 ET si la p-value corrigée (Holm) est < 0,05.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.eval.paired_bootstrap import (
    METRICS,
    pair_stats,
    point_estimates,
    prepare,
    run_bootstrap,
    weighted_metrics,
)
from src.eval.report import infer_seed, infer_tag, load_prediction_files
from src.eval.stats import adjust_pvalues

XGB = ("xgboost_v3", "xgb_bin_b0__v3")
RF = ("rf_v3", "rf_bin_b0__rf")
GAT = ("sage_gat_gcn", "gat_det_v3")
GCN = ("sage_gat_gcn", "gcn_det_v3")
SAGE = ("sage_gat_gcn", "sage_det_v3")
GCN_W300 = ("sage_gat_gcn", "gcn_w300_det_v3")
MLP_FEAT = ("e_graphsage", "mlp_feat_det_v3")  # E-GraphSAGE de M1 (graphe d'hôtes)
MLP_ONLY = ("e_graphsage", "mlp_only_det_v3")  # même MLP sans graphe

PAIRS = [
    (GCN, XGB), (GAT, XGB), (SAGE, XGB),      # le graphe fait-il mieux que les arbres ?
    (GCN, RF), (GAT, RF), (SAGE, RF),         # E3 : graphe contre Random Forest
    (MLP_FEAT, XGB),                          # E-GraphSAGE de M1 contre XGBoost
    (GCN, MLP_FEAT), (GAT, MLP_FEAT), (SAGE, MLP_FEAT),  # modèles M2 contre M1
    (MLP_FEAT, MLP_ONLY),                     # apport du graphe pour M1
    (GCN, GAT), (GCN, SAGE), (GAT, SAGE),
    (GCN_W300, GCN), (GCN_W300, XGB),     # entre convolutions
]
NAMES = {"pr_auc": "PR-AUC", "tpr_at_fpr1": "TPR@FPR1%", "fpr_at_tpr95": "FPR@TPR95%"}


def build_blocks(pred_dir: Path, block_seconds: float) -> tuple[pd.Series, int]:
    """Identifiant de bloc temporel (entier) de chaque flux de test, indexé par flow_id."""
    print("[1/4] Lecture des horodatages du test...")
    entries = load_prediction_files(
        predictions_dir=pred_dir, model_dirs=["sage_gat_gcn"], include_test_meta=True
    )
    ref = entries[0]["df"][["flow_id", "ts_end"]].drop_duplicates("flow_id")
    col = ref["ts_end"]
    if pd.api.types.is_datetime64_any_dtype(col):
        ts = col.astype("int64").to_numpy() / 1e9
    else:
        ts = col.to_numpy(dtype=np.float64)
    _, block_id = np.unique(np.floor(ts / block_seconds), return_inverse=True)
    block_id = np.asarray(block_id).reshape(-1)
    print(f"      {len(ref)} flux de test, {block_id.max() + 1} blocs non vides de {block_seconds:.0f} s")
    return pd.Series(block_id.astype(np.int32), index=ref["flow_id"].to_numpy()), int(block_id.max() + 1)


def load_models(pred_dir: Path, block_of: pd.Series, seeds: list[int], needed: set) -> dict:
    print("[2/4] Chargement des prédictions nécessaires...")
    preps: dict = {}
    checked = False
    for m_dir in sorted({k[0] for k in needed}):
        for f in sorted((pred_dir / m_dir).glob("*.parquet")):
            key = (m_dir, infer_tag(f))
            if key not in needed:
                continue
            df = pd.read_parquet(f, columns=["flow_id", "y_true", "score", "seed"])
            seed = infer_seed(df, f)
            if seed not in seeds:
                continue
            y = df["y_true"].to_numpy()
            if set(np.unique(y)) - {0, 1}:
                raise ValueError(f"{f} : y_true non binaire.")
            blocks = block_of.reindex(df["flow_id"].to_numpy()).to_numpy()
            if np.isnan(blocks.astype(float)).any():
                raise RuntimeError(f"{f} : des flow_id n'ont pas d'horodatage de test.")
            score = df["score"].to_numpy(dtype=np.float64)
            prep = prepare(y, score, blocks.astype(np.int32))
            if not checked:  # contrôle de cohérence avec scikit-learn sur un vrai fichier
                ours = weighted_metrics(prep, np.ones(int(blocks.max()) + 1))[0]
                sk = average_precision_score(y, score)
                print(f"      contrôle PR-AUC {key[1]} seed {seed} : écart avec sklearn = {abs(ours - sk):.2e}")
                checked = True
            preps.setdefault(key, []).append((int(seed), prep))
    out = {}
    for key, items in preps.items():
        items.sort(key=lambda t: t[0])
        out[key] = [p for _, p in items]
        print(f"      {key[0]}/{key[1]} : graines {[s for s, _ in items]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred-dir", default="predictions")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--block-seconds", type=float, default=300.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    pred_dir = Path(args.pred_dir)
    block_of, n_blocks = build_blocks(pred_dir, args.block_seconds)

    needed = {k for pair in PAIRS for k in pair}
    preps = load_models(pred_dir, block_of, args.seeds, needed)
    missing = needed - set(preps)
    if missing:
        print(f"ATTENTION : modèles introuvables (paires ignorées) : {sorted(missing)}")
    pairs = [(a, b) for a, b in PAIRS if a in preps and b in preps]
    for k, items in preps.items():
        if len(items) != len(args.seeds):
            print(f"ATTENTION : {k} n'a que {len(items)} graines sur {len(args.seeds)}.")

    print(f"[3/4] Bootstrap : {args.n_boot} tirages de {n_blocks} blocs, {len(preps)} modèles...")
    rng = np.random.default_rng(args.rng_seed)
    res = run_bootstrap(preps, n_blocks, args.n_boot, rng)
    est = point_estimates(preps, n_blocks)

    print("[4/4] Différences, intervalles et corrections...")
    rows = []
    for a, b in pairs:
        for mi, metric in enumerate(METRICS):
            st = pair_stats(res[a], res[b], est[a], est[b], mi, rng)
            rows.append({"metric": metric, "A": a[1], "B": b[1], **st})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for metric in METRICS:
        m = out["metric"] == metric
        out.loc[m, "p_holm"] = adjust_pvalues(out.loc[m, "p_boot"].to_numpy(dtype=float), method="holm")
    out["significatif"] = (
        ((out["ci_both_low"] > 0) | (out["ci_both_high"] < 0)) & (out["p_holm"] < 0.05)
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "m2_paired_bootstrap.csv", index=False)

    for metric in METRICS:
        sub = out[out["metric"] == metric]
        view = pd.DataFrame(
            {
                "A": sub["A"], "B": sub["B"],
                "Delta(A-B)": sub["delta"].map("{:+.4f}".format),
                "IC95 blocs": [f"[{l:+.4f}, {h:+.4f}]" for l, h in zip(sub["ci_blocks_low"], sub["ci_blocks_high"])],
                "IC95 blocs+graines": [f"[{l:+.4f}, {h:+.4f}]" for l, h in zip(sub["ci_both_low"], sub["ci_both_high"])],
                "p_holm": sub["p_holm"].map("{:.3f}".format),
                "signif.": sub["significatif"].map({True: "oui", False: "non"}),
            }
        )
        print(f"\n=== {NAMES[metric]} ===")
        print(view.to_string(index=False))
    print(f"\nTerminé en {time.perf_counter() - t0:.0f}s -> {out_dir / 'm2_paired_bootstrap.csv'}")


if __name__ == "__main__":
    main()
