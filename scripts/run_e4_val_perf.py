import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = fpr <= max_fpr
    return float(tpr[valid].max()) if np.any(valid) else 0.0


def load_and_attach_scores(val_df: pd.DataFrame, preds_path: str, score_col: str) -> pd.DataFrame:
    preds = pd.read_csv(preds_path) if preds_path.endswith(".csv") else pd.read_parquet(preds_path)
    if "flow_id" not in preds.columns:
        raise ValueError(f"Colonne 'flow_id' absente dans {preds_path}.")
    if score_col not in preds.columns:
        candidates = [c for c in preds.columns if c != "flow_id" and pd.api.types.is_numeric_dtype(preds[c])]
        if not candidates:
            raise ValueError(f"Colonne de score '{score_col}' introuvable dans {preds_path}.")
        score_col = candidates[0]

    sub = preds[["flow_id", score_col]].drop_duplicates(subset=["flow_id"]).rename(columns={score_col: "score"})
    merged = val_df.merge(sub, on="flow_id", how="left")
    n_missing = int(merged["score"].isna().sum())
    if n_missing > 0:
        raise ValueError(f"{n_missing} flux de val n'ont pas de score rattaché depuis {preds_path}.")
    merged["score"] = pd.to_numeric(merged["score"], errors="raise").to_numpy(dtype=np.float64)
    return merged


def compute_metrics_for_window(df: pd.DataFrame, window_label: str, step_label: str, threshold: float) -> dict:
    y_true = df["label_bin"].to_numpy(dtype=int)
    y_score = df["score"].to_numpy(dtype=np.float64)
    y_pred = (y_score >= threshold).astype(int)

    row = {
        "split": "val",
        "window": window_label,
        "step": step_label,
        "n_flows": int(len(df)),
        "n_pos": int(y_true.sum()),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "f1_at_thr": float(f1_score(y_true, y_pred, zero_division=0)),
        "tpr_at_fpr_0.01": tpr_at_fpr(y_true, y_score, 0.01),
        "tpr_at_fpr_0.001": tpr_at_fpr(y_true, y_score, 0.001),
    }

    if "label_multi" in df.columns:
        attack_df = df[df["label_multi"] != "BENIGN"]
        for cls_name, grp in attack_df.groupby("label_multi", observed=False):
            yt_c = np.ones(len(grp), dtype=int)
            yp_c = (grp["score"].to_numpy(dtype=np.float64) >= threshold).astype(int)
            row[f"recall_{cls_name}"] = float(recall_score(yt_c, yp_c, zero_division=0))

    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Rattache les scores sur val pour comparer 60 s vs 5 min (E4).")
    ap.add_argument("--val-path", default="data/processed_v3/val.parquet")
    ap.add_argument("--preds-60", default=None, help="Fichier de scores val pour fenêtre 60 s")
    ap.add_argument("--preds-300", default=None, help="Fichier de scores val pour fenêtre 5 min (300 s)")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--step-60", default="n/a")
    ap.add_argument("--step-300", default="n/a")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true", help="Vérifie val.parquet sans exiger de prédictions")
    ap.add_argument("--out-csv", default="reports/m2_e4_val_perf.csv")
    args = ap.parse_args()

    val_df = pd.read_parquet(args.val_path, columns=["flow_id", "ts_end", "label_bin", "label_multi"])
    if args.dry_run or (args.preds_60 is None and args.preds_300 is None):
        print(f"Dry-run OK : val chargée ({len(val_df)} lignes, {int(val_df['label_bin'].sum())} positifs).")
        print("Fournir --preds-60 et/ou --preds-300 pour rattacher les scores et comparer 60 s vs 5 min sur val.")
        return

    rows = []
    if args.preds_60:
        m60 = load_and_attach_scores(val_df, args.preds_60, args.score_col)
        rows.append(compute_metrics_for_window(m60, "60s", str(args.step_60), args.threshold))
    if args.preds_300:
        m300 = load_and_attach_scores(val_df, args.preds_300, args.score_col)
        rows.append(compute_metrics_for_window(m300, "300s (5min)", str(args.step_300), args.threshold))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_csv, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSauvegardé : {args.out_csv}")


if __name__ == "__main__":
    main()
