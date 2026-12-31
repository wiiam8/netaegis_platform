from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.eval.metrics import per_attack_recall
from src.eval.report import aggregate_by_group, evaluate_entries, load_prediction_files
from src.eval.stats import (
    adjust_pvalues,
    block_bootstrap_ci,
    mcnemar_paired_test,
    wilcoxon_paired_test,
)


PROVISIONAL_V3_VARIANTS: list[tuple[str, str]] = [
    ("e_graphsage", "mlp_feat_v3"),
    ("e_graphsage", "mlp_only_long_v3"),
    ("e_graphsage", "e6_B1_v3"),
    ("xgboost_v3", "xgb_bin_b0__v3"),
    ("sage_gat_gcn", "sage_v3"),
    ("sage_gat_gcn", "gat_v3"),
    ("sage_gat_gcn", "gcn_v3"),
    ("rf_v3", "rf_bin_b0__rf"),
]


def fast_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true == 1
    yp = y_pred == 1
    tp = float(np.sum(yt & yp))
    fp = float(np.sum((~yt) & yp))
    fn = float(np.sum(yt & (~yp)))
    denom = 2.0 * tp + fp + fn
    return 0.0 if denom == 0.0 else (2.0 * tp) / denom


def choose_output_dir() -> Path:
    """Choisit 'reports' si non mentionné dans .gitignore, sinon 'outputs'."""
    gitignore_path = Path(".gitignore")
    ignored_patterns: set[str] = set()
    if gitignore_path.exists():
        for line in gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                ignored_patterns.add(stripped.strip("/"))

    for candidate in ("reports", "outputs"):
        if candidate not in ignored_patterns:
            p = Path(candidate)
            p.mkdir(parents=True, exist_ok=True)
            return p

    fallback = Path("outputs")
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def collect_target_variants(entries: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Conserve les variantes V3 provisoires et ajoute automatiquement les tags *_det_v3 disponibles."""
    variants: list[tuple[str, str]] = list(PROVISIONAL_V3_VARIANTS)
    seen = set(variants)
    for item in entries:
        key = (str(item.get("model_dir", "")), str(item.get("tag", "")))
        if key[1].endswith("_det_v3") and key not in seen:
            variants.append(key)
            seen.add(key)
    return variants


def collect_comparison_pairs(
    available_keys: set[tuple[str, str]],
) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Construit les paires de comparaison sur la référence V3 et les paires *_det_v3 quand présentes."""
    candidate_pairs: list[tuple[tuple[str, str], tuple[str, str]]] = [
        (("e_graphsage", "mlp_feat_v3"), ("e_graphsage", "mlp_only_long_v3")),
        (("e_graphsage", "mlp_feat_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("e_graphsage", "mlp_feat_det_v3"), ("e_graphsage", "mlp_only_det_v3")),
        (("e_graphsage", "mlp_feat_det_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("e_graphsage", "mlp_feat_det_v3"), ("e_graphsage", "mlp_feat_v3")),
        (("e_graphsage", "mlp_only_det_v3"), ("e_graphsage", "mlp_only_long_v3")),
        (("e_graphsage", "e6_B1_det_v3"), ("e_graphsage", "e6_B1_v3")),
        # E1/E3 : modèles M2 contre arbres et contre E-GraphSAGE de M1
        (("sage_gat_gcn", "gat_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "gcn_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "sage_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "gat_v3"), ("rf_v3", "rf_bin_b0__rf")),
        (("sage_gat_gcn", "gcn_v3"), ("rf_v3", "rf_bin_b0__rf")),
        (("sage_gat_gcn", "gat_v3"), ("e_graphsage", "mlp_feat_v3")),
        (("sage_gat_gcn", "gat_v3"), ("sage_gat_gcn", "gcn_v3")),
        # Versions déterministes (protocole final)
        (("sage_gat_gcn", "gat_det_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "gcn_det_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "sage_det_v3"), ("xgboost_v3", "xgb_bin_b0__v3")),
        (("sage_gat_gcn", "gat_det_v3"), ("rf_v3", "rf_bin_b0__rf")),
        (("sage_gat_gcn", "gcn_det_v3"), ("rf_v3", "rf_bin_b0__rf")),
        (("sage_gat_gcn", "gat_det_v3"), ("e_graphsage", "mlp_feat_det_v3")),
        (("sage_gat_gcn", "gat_det_v3"), ("sage_gat_gcn", "gcn_det_v3")),
    ]
    return [
        (left, right)
        for left, right in candidate_pairs
        if left in available_keys and right in available_keys
    ]


def main(
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    block_size: int = 5000,
    n_bootstrap: int = 50,
) -> None:
    t0 = time.perf_counter()
    out_dir = choose_output_dir()

    print("[1/4] Chargement et évaluation multi-graines...")
    entries = load_prediction_files(model_dirs=["e_graphsage", "xgboost_v3", "sage_gat_gcn", "rf_v3"], include_test_meta=True)
    per_seed_df = evaluate_entries(entries)
    summary_df = aggregate_by_group(per_seed_df)

    det_tags = sorted(
        {
            str(e.get("tag"))
            for e in entries
            if str(e.get("tag", "")).endswith("_det_v3")
        }
    )
    print(f"Tags déterministes *_det_v3 détectés : {det_tags if det_tags else 'aucun (référence V3 provisoire active)'}")

    print("[2/4] Calcul du recall par type d'attaque...")
    atk_records: list[dict[str, Any]] = []
    for item in entries:
        df = item["df"]
        if "label_multi" not in df.columns:
            continue
        rec = per_attack_recall(df["label_multi"], df["y_pred"])
        row: dict[str, Any] = {
            "model_dir": item["model_dir"],
            "tag": item["tag"],
            "seed": item["seed"],
        }
        for k, v in rec.items():
            if k != "BENIGN":
                row[k] = v
        atk_records.append(row)

    atk_per_seed = pd.DataFrame(atk_records)
    if not atk_per_seed.empty:
        atk_cols = [c for c in atk_per_seed.columns if c not in {"model_dir", "tag", "seed"}]
        atk_agg = (
            atk_per_seed.groupby(["model_dir", "tag"], dropna=False)[atk_cols]
            .agg(["mean", "std"])
        )
        atk_agg.columns = [f"{col}_{stat}" for col, stat in atk_agg.columns]
        atk_agg = atk_agg.reset_index()
    else:
        atk_agg = pd.DataFrame()

    print("[3/4] Bootstrap en blocs temporels...")
    target_variants = collect_target_variants(entries)
    entry_lookup = {(e["model_dir"], e["tag"], e["seed"]): e["df"] for e in entries}

    boot_rows: list[dict[str, Any]] = []
    for m_dir, tag in target_variants:
        for s in seeds:
            df_s = entry_lookup.get((m_dir, tag, s))
            if df_s is None or df_s.empty:
                continue
            slim = (
                df_s[["ts_end", "y_true", "y_pred", "score"]]
                .sort_values("ts_end", kind="mergesort")
                .reset_index(drop=True)
            )
            ci_prauc = block_bootstrap_ci(
                slim,
                metric_fn=lambda d: float(
                    average_precision_score(
                        d["y_true"].to_numpy(), d["score"].to_numpy()
                    )
                ),
                time_col="ts_end",
                block_size=block_size,
                n_bootstrap=n_bootstrap,
                seed=s,
            )
            ci_f1 = block_bootstrap_ci(
                slim,
                metric_fn=lambda d: fast_f1(
                    d["y_true"].to_numpy(), d["y_pred"].to_numpy()
                ),
                time_col="ts_end",
                block_size=block_size,
                n_bootstrap=n_bootstrap,
                seed=s,
            )
            boot_rows.append(
                {
                    "model_dir": m_dir,
                    "tag": tag,
                    "seed": s,
                    "pr_auc_est": ci_prauc["estimate"],
                    "pr_auc_ci95_low": ci_prauc["ci_low"],
                    "pr_auc_ci95_high": ci_prauc["ci_high"],
                    "f1_est": ci_f1["estimate"],
                    "f1_ci95_low": ci_f1["ci_low"],
                    "f1_ci95_high": ci_f1["ci_high"],
                }
            )
    boot_df = pd.DataFrame(boot_rows)

    print("[4/4] Tests statistiques appariés et export...")
    def series_for(m_dir: str, tag: str, col: str) -> list[float]:
        sub = per_seed_df[
            (per_seed_df["model_dir"] == m_dir)
            & (per_seed_df["tag"] == tag)
            & (per_seed_df["seed"].isin(seeds))
        ].sort_values("seed")
        return sub[col].tolist()

    available_keys = {(str(e["model_dir"]), str(e["tag"])) for e in entries}
    pairs = collect_comparison_pairs(available_keys)

    test_rows: list[dict[str, Any]] = []
    for left_key, right_key in pairs:
        w_prauc = wilcoxon_paired_test(
            series_for(left_key[0], left_key[1], "pr_auc"),
            series_for(right_key[0], right_key[1], "pr_auc"),
        )
        w_f1 = wilcoxon_paired_test(
            series_for(left_key[0], left_key[1], "f1"),
            series_for(right_key[0], right_key[1], "f1"),
        )

        df_l = entry_lookup.get((left_key[0], left_key[1], 42))
        df_r = entry_lookup.get((right_key[0], right_key[1], 42))
        if df_l is not None and df_r is not None:
            aligned = df_l[["flow_id", "y_true", "y_pred"]].merge(
                df_r[["flow_id", "y_pred"]],
                on="flow_id",
                suffixes=("_a", "_b"),
            )
            mc = mcnemar_paired_test(aligned["y_true"], aligned["y_pred_a"], aligned["y_pred_b"])
        else:
            mc = {"n01": 0, "n10": 0, "statistic": float("nan"), "p_value": float("nan"), "method": "na"}

        test_rows.append(
            {
                "comparison": f"{left_key[1]} vs {right_key[1]}",
                "test": "wilcoxon_pr_auc_seeds_42_46",
                "statistic": w_prauc["statistic"],
                "p_value_raw": w_prauc["p_value"],
                "detail": f"median_diff={w_prauc['median_diff']:.6f}, n_pairs={w_prauc['n_pairs']}",
            }
        )
        test_rows.append(
            {
                "comparison": f"{left_key[1]} vs {right_key[1]}",
                "test": "wilcoxon_f1_seeds_42_46",
                "statistic": w_f1["statistic"],
                "p_value_raw": w_f1["p_value"],
                "detail": f"median_diff={w_f1['median_diff']:.6f}, n_pairs={w_f1['n_pairs']}",
            }
        )
        test_rows.append(
            {
                "comparison": f"{left_key[1]} vs {right_key[1]}",
                "test": "mcnemar_seed42",
                "statistic": mc["statistic"],
                "p_value_raw": mc["p_value"],
                "detail": f"n01={mc['n01']}, n10={mc['n10']}, method={mc['method']}",
            }
        )

    stats_df = pd.DataFrame(test_rows)
    if not stats_df.empty:
        raw_vals = stats_df["p_value_raw"].to_numpy(dtype=float)
        stats_df["p_value_holm"] = adjust_pvalues(raw_vals, method="holm")
        stats_df["p_value_bh"] = adjust_pvalues(raw_vals, method="bh")

    summary_df.to_csv(out_dir / "m2_summary_v3.csv", index=False)
    if not atk_agg.empty:
        atk_agg.to_csv(out_dir / "m2_per_attack_recall_v3.csv", index=False)
    boot_df.to_csv(out_dir / "m2_block_bootstrap_v3.csv", index=False)
    stats_df.to_csv(out_dir / "m2_stats_tests_v3.csv", index=False)

    status_note = (
        f"Tags déterministes actifs : {', '.join(det_tags)}."
        if det_tags
        else "En attente des runs déterministes *_det_v3 : les variantes *_v3 sont conservées comme référence provisoire."
    )

    md_lines = [
        "# Synthèse Évaluation M2 — Variantes V3",
        "",
        f"> Note méthodologique : {status_note}",
        "",
        "## 1. Tableau comparatif multi-graines (test complet et test strict)",
        "",
        summary_df.round(4).to_string(index=False),
        "",
        "## 2. Recall moyen et écart-type par type d'attaque",
        "",
        atk_agg.round(4).to_string(index=False) if not atk_agg.empty else "Aucune donnée d'attaque.",
        "",
        "## 3. Bootstrap en blocs temporels (graines 42–46)",
        "",
        boot_df.round(4).to_string(index=False) if not boot_df.empty else "Aucune donnée bootstrap.",
        "",
        "## 4. Tests statistiques appariés et corrections Holm / BH",
        "",
        stats_df.round(6).to_string(index=False) if not stats_df.empty else "Aucun test statistique.",
        "",
    ]
    (out_dir / "m2_report_v3.md").write_text("\n".join(md_lines), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"Terminé en {elapsed:.1f}s -> {out_dir.resolve()}")


if __name__ == "__main__":
    main()
