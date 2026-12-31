"""M2 : performance par jour (E4, « performance dans le temps »), sans réentraînement.

  $env:PYTHONPATH = "."
  .\\.venv\\Scripts\\python.exe .\\scripts\\run_m2_perf_over_time.py

Sorties dans reports/ :
  m2_perf_par_jour.csv         une ligne par (modèle, graine, jour)
  m2_composition_par_jour.csv  nombre d'attaques par type et par jour (à lire AVEC les scores)

Lecture : les attaques de CIC-IDS2017 diffèrent d'un jour à l'autre. Une différence entre
jours reflète donc la composition des attaques autant que la stabilité du modèle.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.perf_over_time import metrics_by_group, to_day
from src.eval.report import infer_seed, infer_tag, load_prediction_files

MODELS = {
    ("xgboost_v3", "xgb_bin_b0__v3"): "XGBoost",
    ("rf_v3", "rf_bin_b0__rf"): "RF",
    ("sage_gat_gcn", "gcn_det_v3"): "GCN",
    ("sage_gat_gcn", "gat_det_v3"): "GAT",
    ("sage_gat_gcn", "sage_det_v3"): "GraphSAGE",
    ("e_graphsage", "mlp_feat_det_v3"): "E-GraphSAGE (M1)",
}
METRICS = [("pr_auc", "PR-AUC"), ("recall", "Rappel (seuil val)"), ("fpr", "FPR (seuil val)")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred-dir", default="predictions")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = ap.parse_args()

    t0 = time.perf_counter()
    pred_dir, out_dir = Path(args.pred_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Jour de chaque flux de test et composition des attaques...")
    entries = load_prediction_files(
        predictions_dir=pred_dir, model_dirs=["sage_gat_gcn"], include_test_meta=True
    )
    ref = entries[0]["df"][["flow_id", "ts_end", "label_multi"]].drop_duplicates("flow_id")
    ref["day"] = to_day(ref["ts_end"])
    del entries
    sizes = ref["day"].value_counts().sort_index()
    print("      flux de test par jour :", {d: int(n) for d, n in sizes.items()})
    if len(sizes) != 5:
        print(f"      ATTENTION : {len(sizes)} jours trouvés au lieu de 5 attendus (lun.-ven.). "
              "Vérifier le fuseau horaire de ts_end avant d'interpréter.")
    comp = (
        ref[ref["label_multi"] != "BENIGN"]
        .groupby(["day", "label_multi"]).size().unstack("day", fill_value=0)
    )
    comp.to_csv(out_dir / "m2_composition_par_jour.csv")
    print("\n  Attaques par type et par jour (flux de test) :")
    print(comp.to_string())

    day_of = pd.Series(ref["day"].to_numpy(), index=ref["flow_id"].to_numpy())

    print("\n[2/3] Métriques par jour, par modèle et par graine...")
    rows = []
    for (m_dir, tag), name in MODELS.items():
        for f in sorted((pred_dir / m_dir).glob("*.parquet")):
            if infer_tag(f) != tag:
                continue
            df = pd.read_parquet(f, columns=["flow_id", "y_true", "y_pred", "score", "seed"])
            seed = infer_seed(df, f)
            if seed not in args.seeds:
                continue
            days = day_of.reindex(df["flow_id"].to_numpy()).to_numpy()
            if pd.isna(days).any():
                raise RuntimeError(f"{f} : des flow_id n'ont pas de jour.")
            res = metrics_by_group(df["y_true"], df["y_pred"], df["score"], days)
            res.insert(0, "seed", int(seed))
            res.insert(0, "modele", name)
            rows.append(res)
    if not rows:
        raise SystemExit("Aucun fichier de prédictions trouvé.")
    long = pd.concat(rows, ignore_index=True).rename(columns={"group": "jour"})
    long.to_csv(out_dir / "m2_perf_par_jour.csv", index=False)

    print("[3/3] Résumés (moyenne ± écart-type sur les graines)")
    order = list(MODELS.values())
    g = long.groupby(["modele", "jour"])
    for col, title in METRICS:
        mean, std = g[col].mean().unstack("jour"), g[col].std().unstack("jour")
        view = mean.copy().astype(object)
        for r in mean.index:
            for c in mean.columns:
                m, s = mean.loc[r, c], std.loc[r, c]
                view.loc[r, c] = "n/a" if pd.isna(m) else f"{m:.3f} ± {0.0 if pd.isna(s) else s:.3f}"
        view = view.reindex([m for m in order if m in view.index])
        print(f"\n=== {title} ===")
        print(view.to_string())
    print(f"\nTerminé en {time.perf_counter() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
