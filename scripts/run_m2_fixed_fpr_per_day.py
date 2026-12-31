"""M2 : TPR par jour à FPR fixé (1 %), même seuil par modèle sur tout le test.

  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_fixed_fpr_per_day.py

Sortie : reports/m2_tpr_fpr_fixe_par_jour.csv. Lecture : le seuil est lu sur le test
(diagnostic, comme M1) ; il rend les jours et les modèles comparables, contrairement au
rappel au seuil de validation de m2_perf_par_jour.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eval.fixed_fpr import tpr_fpr_by_group
from src.eval.perf_over_time import to_day
from src.eval.report import infer_seed, infer_tag, load_prediction_files

MODELS = {
    ("xgboost_v3", "xgb_bin_b0__v3"): "XGBoost",
    ("rf_v3", "rf_bin_b0__rf"): "RF",
    ("sage_gat_gcn", "gcn_det_v3"): "GCN",
    ("sage_gat_gcn", "gat_det_v3"): "GAT",
    ("sage_gat_gcn", "sage_det_v3"): "GraphSAGE",
    ("e_graphsage", "mlp_feat_det_v3"): "E-GraphSAGE (M1)",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred-dir", default="predictions")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--fpr", type=float, default=0.01)
    args = ap.parse_args()
    pred_dir, out_dir = Path(args.pred_dir), Path(args.out_dir)

    entries = load_prediction_files(predictions_dir=pred_dir, model_dirs=["sage_gat_gcn"], include_test_meta=True)
    ref = entries[0]["df"][["flow_id", "ts_end"]].drop_duplicates("flow_id")
    day_of = pd.Series(to_day(ref["ts_end"]).to_numpy(), index=ref["flow_id"].to_numpy())

    rows = []
    for (m_dir, tag), name in MODELS.items():
        for f in sorted((pred_dir / m_dir).glob("*.parquet")):
            if infer_tag(f) != tag:
                continue
            df = pd.read_parquet(f, columns=["flow_id", "y_true", "score", "seed"])
            seed = infer_seed(df, f)
            if seed not in args.seeds:
                continue
            days = day_of.reindex(df["flow_id"].to_numpy()).to_numpy()
            if pd.isna(days).any():
                raise RuntimeError(f"{f} : des flow_id n'ont pas de jour.")
            r = tpr_fpr_by_group(df["y_true"], df["score"], days, args.fpr)
            r.insert(0, "seed", int(seed))
            r.insert(0, "modele", name)
            rows.append(r)
    long = pd.concat(rows, ignore_index=True).rename(columns={"group": "jour"})
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "m2_tpr_fpr_fixe_par_jour.csv", index=False)

    g = long.groupby(["modele", "jour"])
    for col in ("tpr", "fpr"):
        mean, std = g[col].mean().unstack("jour"), g[col].std().unstack("jour")
        view = mean.copy().astype(object)
        for r in mean.index:
            for c in mean.columns:
                m, s = mean.loc[r, c], std.loc[r, c]
                view.loc[r, c] = "n/a" if pd.isna(m) else f"{m:.3f} ± {0.0 if pd.isna(s) else s:.3f}"
        print(f"\n=== {col.upper()} au seuil FPR global {args.fpr:.0%} ===")
        print(view.reindex([m for m in MODELS.values() if m in view.index]).to_string())


if __name__ == "__main__":
    main()
