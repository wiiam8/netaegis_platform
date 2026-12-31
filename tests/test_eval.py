from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    fpr_at_tpr,
    per_attack_recall,
    tpr_at_fpr,
)
from src.eval.report import aggregate_by_group, evaluate_entries
from src.eval.stats import (
    adjust_pvalues,
    block_bootstrap_ci,
    mcnemar_paired_test,
    wilcoxon_paired_test,
)


def test_metrics_thresholds_and_binary():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.10, 0.20, 0.90, 0.80, 0.85, 0.95, 0.40])
    y_pred = (scores >= 0.5).astype(int)

    m = compute_binary_metrics(y_true, y_pred, scores=scores, target_fprs=(0.25,), target_tprs=(0.75,))
    assert 0.0 <= m["pr_auc"] <= 1.0
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert tpr_at_fpr(y_true, scores, target_fpr=0.25) == m["tpr_at_fpr_0.25"]
    assert fpr_at_tpr(y_true, scores, target_tpr=0.75) == m["fpr_at_tpr_0.75"]


def test_per_attack_recall_and_multiclass():
    labels = ["BENIGN", "BENIGN", "DoS Hulk", "DoS Hulk", "PortScan"]
    y_pred = [0, 1, 1, 0, 1]
    rec = per_attack_recall(labels, y_pred)
    assert np.isclose(rec["BENIGN"], 0.5)
    assert np.isclose(rec["DoS Hulk"], 0.5)
    assert np.isclose(rec["PortScan"], 1.0)

    mc = compute_multiclass_metrics(["a", "b", "c"], ["a", "b", "a"])
    assert "macro_f1" in mc
    assert "per_class_recall" in mc


def test_block_bootstrap_wilcoxon_mcnemar_and_adjust():
    df = pd.DataFrame(
        {
            "ts_end": np.arange(100, dtype=float),
            "y_true": ([0, 1] * 50),
            "y_pred_a": ([0, 1] * 50),
            "y_pred_b": ([0, 0] * 50),
            "score": np.linspace(0.0, 1.0, 100),
        }
    )
    ci = block_bootstrap_ci(
        df,
        metric_fn=lambda d: float(np.mean(d["y_true"] == d["y_pred_a"])),
        time_col="ts_end",
        block_size=10,
        n_bootstrap=30,
        seed=42,
    )
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]

    mc = mcnemar_paired_test(df["y_true"], df["y_pred_a"], df["y_pred_b"])
    assert mc["n10"] == 50
    assert mc["n01"] == 0
    assert 0.0 <= mc["p_value"] <= 1.0

    w = wilcoxon_paired_test([0.8, 0.85, 0.9, 0.88], [0.7, 0.75, 0.8, 0.79])
    assert w["n_pairs"] == 4
    assert w["median_diff"] > 0

    adj = adjust_pvalues([0.01, 0.04, 0.2], method="holm")
    assert len(adj) == 3
    assert adj[0] <= adj[1] <= adj[2]


def test_evaluate_and_aggregate():
    df1 = pd.DataFrame({"y_true": [0, 1, 1, 0], "y_pred": [0, 1, 0, 0], "score": [0.1, 0.9, 0.4, 0.2]})
    df2 = pd.DataFrame({"y_true": [0, 1, 1, 0], "y_pred": [0, 1, 1, 0], "score": [0.2, 0.8, 0.7, 0.1]})
    entries = [
        {"model_dir": "m1", "tag": "t1", "seed": 42, "file": "f1.parquet", "df": df1},
        {"model_dir": "m1", "tag": "t1", "seed": 43, "file": "f2.parquet", "df": df2},
    ]
    per_seed = evaluate_entries(entries)
    agg = aggregate_by_group(per_seed)
    assert len(agg) == 1
    assert int(agg.loc[0, "n_seeds"]) == 2
