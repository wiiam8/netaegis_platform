"""Coût de la réduction de features (guide M3, tâche 4) : RF sur 69 features vs features communes Zeek.

    python -m src.zeek.feature_cost --source real

Entraîne le RF sur train, évalue sur test (seuil 0,5, PR-AUC/ROC-AUC/FPR@TPR95) et sauvegarde le
modèle réduit (utilisé par la démo) dans models/m3/zeek_rf.joblib.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.models.flows import feature_columns, load_flows
from src.models.ssl_metrics import detection_metrics
from src.utils.m3_config import load_m3_config
from src.zeek.features import common_feature_names


def _fit_eval(train, test, features, seed, max_train):
    rng = np.random.default_rng(seed)
    if len(train) > max_train:
        train = train.iloc[np.sort(rng.choice(len(train), max_train, replace=False))]
    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight="balanced_subsample", random_state=seed)
    model.fit(train[features].to_numpy(np.float32), train["label_bin"].to_numpy())
    score = model.predict_proba(test[features].to_numpy(np.float32))[:, 1]
    return model, detection_metrics(test["label_bin"].to_numpy(), score, 0.5)


def run(source: str, seed: int = 42, max_train: int = 300_000, min_status: str = "approx") -> dict:
    config = load_m3_config()
    train, test = load_flows("train", source), load_flows("test", source)
    all_features = feature_columns(train)
    common = [f for f in common_feature_names(min_status) if f in all_features]
    if not common:
        raise ValueError("Aucune feature commune dans ce jeu (noms CIC requis : utiliser --source real).")
    _, full = _fit_eval(train, test, all_features, seed, max_train)
    reduced_model, reduced = _fit_eval(train, test, common, seed, max_train)
    out_dir = config["paths"]["checkpoints"]
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": reduced_model, "features": common}, out_dir / "zeek_rf.joblib")
    result = {"n_features_full": len(all_features), "n_features_common": len(common), "common": common, "full": full, "reduced": reduced}
    report = config["paths"]["reports"] / "zeek_feature_cost.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    rows = [f"| {k} | {full[k]:.4f} | {reduced[k]:.4f} | {reduced[k] - full[k]:+.4f} |" for k in ("pr_auc", "roc_auc", "fpr_at_tpr95", "tpr_at_fpr1", "f1", "recall", "fpr")]
    report.write_text(
        "\n".join([
            "# Coût de la réduction de features (RF, test)", "",
            f"Features : {len(all_features)} (complet) vs {len(common)} (communes CIC/Zeek, niveau >= {min_status}).", "",
            "| métrique | 69 features | features communes | écart |", "|---|---|---|---|", *rows, "",
            "Features communes : " + ", ".join(common),
        ]),
        encoding="utf-8",
    )
    (config["paths"]["reports"] / "zeek_feature_cost.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report.read_text(encoding="utf-8"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="real", choices=["fake", "real"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=300_000)
    parser.add_argument("--min-status", default=None, choices=["exact", "approx"])
    args = parser.parse_args()
    run(args.source, args.seed, args.max_train, args.min_status or load_m3_config()["zeek"]["min_status"])
