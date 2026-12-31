from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from src.data.access import load_split, strict_test_mask
from src.eval.metrics import compute_binary_metrics, per_attack_recall


_SEED_RE = re.compile(r"seed(\d+)", re.IGNORECASE)


def infer_seed(df: pd.DataFrame, file_path: Path) -> int | str:
    """Extrait la graine depuis la colonne 'seed' ou le nom du fichier."""
    if "seed" in df.columns and not df["seed"].isna().all():
        vals = df["seed"].dropna().unique()
        if len(vals) == 1:
            val = vals[0]
            try:
                return int(val)
            except (TypeError, ValueError):
                return str(val)
    match = _SEED_RE.search(file_path.stem)
    if match:
        return int(match.group(1))
    return file_path.stem


def infer_tag(file_path: Path) -> str:
    """Déduit un identifiant de variante depuis le nom de fichier ou le dossier."""
    stem = file_path.stem
    cleaned = _SEED_RE.sub("", stem).strip("_-")
    if cleaned:
        return cleaned
    return file_path.parent.name


def load_prediction_files(
    predictions_dir: str | Path = "predictions",
    model_dirs: list[str] | None = None,
    include_test_meta: bool = True,
) -> list[dict[str, Any]]:
    """Charge les fichiers .parquet de prédictions et y adjoint optionnellement les métadonnées test V3."""
    base_dir = Path(predictions_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Répertoire de prédictions introuvable : {base_dir}")

    test_meta: pd.DataFrame | None = None
    if include_test_meta:
        cols = ["flow_id", "label_multi", "ts_end"]
        test_meta = load_split("test", columns=cols).copy()
        test_meta["is_strict"] = strict_test_mask().to_numpy()

    target_dirs: list[Path]
    if model_dirs is not None:
        target_dirs = [base_dir / m for m in model_dirs]
    else:
        target_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir()])

    entries: list[dict[str, Any]] = []
    for m_dir in target_dirs:
        if not m_dir.exists():
            continue
        for p_file in sorted(m_dir.glob("*.parquet")):
            df = pd.read_parquet(p_file)
            seed_val = infer_seed(df, p_file)
            tag_val = infer_tag(p_file)
            if test_meta is not None and "flow_id" in df.columns:
                merged = df.merge(test_meta, on="flow_id", how="inner")
            else:
                merged = df.copy()
            entries.append(
                {
                    "model_dir": m_dir.name,
                    "tag": tag_val,
                    "seed": seed_val,
                    "file": str(p_file),
                    "df": merged,
                }
            )
    return entries


def evaluate_entries(entries: list[dict[str, Any]]) -> pd.DataFrame:
    """Calcule les métriques binaires (complet et strict) pour chaque fichier chargé."""
    rows: list[dict[str, Any]] = []
    for item in entries:
        df = item["df"]
        if df.empty or not {"y_true", "y_pred"}.issubset(df.columns):
            continue
        scores = df["score"] if "score" in df.columns else None
        m_all = compute_binary_metrics(df["y_true"], df["y_pred"], scores=scores)

        row: dict[str, Any] = {
            "model_dir": item["model_dir"],
            "tag": item["tag"],
            "seed": item["seed"],
            "n_rows": int(len(df)),
            "f1": m_all["f1"],
            "precision": m_all["precision"],
            "recall": m_all["recall"],
            "fpr": m_all["fpr"],
            "pr_auc": m_all.get("pr_auc", float("nan")),
            "roc_auc": m_all.get("roc_auc", float("nan")),
            "tpr_at_fpr_0.01": m_all.get("tpr_at_fpr_0.01", float("nan")),
            "fpr_at_tpr_0.95": m_all.get("fpr_at_tpr_0.95", float("nan")),
        }

        if "is_strict" in df.columns:
            sub_str = df[df["is_strict"].astype(bool)]
            if not sub_str.empty:
                s_scores = sub_str["score"] if "score" in sub_str.columns else None
                m_str = compute_binary_metrics(sub_str["y_true"], sub_str["y_pred"], scores=s_scores)
                row["strict_f1"] = m_str["f1"]
                row["strict_pr_auc"] = m_str.get("pr_auc", float("nan"))
                row["strict_tpr_at_fpr_0.01"] = m_str.get("tpr_at_fpr_0.01", float("nan"))
                row["strict_fpr_at_tpr_0.95"] = m_str.get("fpr_at_tpr_0.95", float("nan"))

        if "label_multi" in df.columns:
            rec_atk = per_attack_recall(df["label_multi"], df["y_pred"])
            for atk, val in rec_atk.items():
                if atk != "BENIGN":
                    row[f"recall_{atk}"] = val

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_by_group(
    per_seed_df: pd.DataFrame,
    group_cols: list[str] | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Agrège les métriques multi-graines (moyenne et écart-type)."""
    if per_seed_df.empty:
        return pd.DataFrame()
    g_cols = group_cols or ["model_dir", "tag"]
    num_cols = metrics or [
        "pr_auc",
        "roc_auc",
        "tpr_at_fpr_0.01",
        "fpr_at_tpr_0.95",
        "f1",
        "strict_pr_auc",
        "strict_tpr_at_fpr_0.01",
    ]
    available_metrics = [c for c in num_cols if c in per_seed_df.columns]

    summary_rows: list[dict[str, Any]] = []
    for keys, grp in per_seed_df.groupby(g_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: dict[str, Any] = {col: val for col, val in zip(g_cols, keys)}
        rec["n_seeds"] = int(grp["seed"].nunique()) if "seed" in grp.columns else int(len(grp))
        for m in available_metrics:
            vals = pd.to_numeric(grp[m], errors="coerce").to_numpy(dtype=float)
            rec[f"{m}_mean"] = float(np.nanmean(vals))
            rec[f"{m}_std"] = float(np.nanstd(vals, ddof=1)) if np.sum(np.isfinite(vals)) > 1 else 0.0
        summary_rows.append(rec)

    return pd.DataFrame(summary_rows)
