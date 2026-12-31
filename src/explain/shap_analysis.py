"""SHAP sur Random Forest / XGBoost (M4, tâche 8) : importance globale et par classe, figures et analyse.

    python -m src.explain.shap_analysis --model xgboost                 # binaire
    python -m src.explain.shap_analysis --model rf --task multi

Le modèle est ré-entraîné ici avec les premiers hyperparamètres de la grille (explication, pas évaluation : aucune métrique de
performance n'est calculée). SHAP est calculé sur un échantillon du TEST (jamais sur le train). Sorties : CSV, PNG, MD.
"""

import argparse

import numpy as np
import pandas as pd

from src.models.flows import feature_columns
from src.models.gnn_train import get_classes, load_frames
from src.models.rf_tabular import _fit, _grid, _subsample
from src.utils.exp_config import load_exp_config


def _class_values(values, n_classes: int) -> np.ndarray:
    """Normalise la sortie de shap en tableau [classes, flux, features] (selon la version de shap et le modèle)."""
    if isinstance(values, list):
        return np.stack(values)
    values = np.asarray(values)
    if values.ndim == 2:                      # binaire XGBoost : une seule sortie (log-odds de la classe 1)
        return np.stack([-values, values])
    return np.moveaxis(values, -1, 0)         # [flux, features, classes] -> [classes, flux, features]


def explain_tabular(config: dict, kind: str = "xgboost", task: str = "bin", frames=None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    frames = frames or load_frames(config)
    features = feature_columns(frames["train"])
    classes = get_classes(frames, config)
    index = {c: i for i, c in enumerate(classes)}
    seed = config["seeds"][0]

    def arrays(split):
        f = frames[split]
        y = f["label_bin"].to_numpy(np.int64) if task == "bin" else f["label_multi"].astype(str).map(index).fillna(-1).astype(np.int64).to_numpy()
        keep = np.ones(len(f), bool) if task == "bin" else y >= 0
        return f[features].to_numpy(np.float32)[keep], y[keep]

    Xtr, ytr = arrays("train")
    present = np.unique(ytr)
    ytr_m = np.vectorize({c: i for i, c in enumerate(present)}.get)(ytr)
    params = _grid(config["tabular"]["rf_grid" if kind == "rf" else "xgb_grid"])[0]
    model = _fit(kind, params, Xtr, ytr_m, seed, len(present) if task == "multi" else 2, int(config["tabular"]["max_train_rows"]))

    Xte, yte = arrays("test")
    rng = np.random.default_rng(seed)
    n = int(config["explain"]["shap_sample"])
    attacks, benign = np.where(yte != 0)[0], np.where(yte == 0)[0]
    pick = np.concatenate([rng.choice(attacks, min(len(attacks), n // 2), replace=False), rng.choice(benign, min(len(benign), n - min(len(attacks), n // 2)), replace=False)])
    X = Xte[pick]
    values = _class_values(shap.TreeExplainer(model).shap_values(X), 2 if task == "bin" else len(present))
    top = int(config["explain"]["shap_top"])
    out = config["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    stem = f"shap_{kind}_{task}"

    glob = np.abs(values[-1] if task == "bin" else values).mean(axis=tuple(range(values.ndim - 1)) if task != "bin" else 0)
    table = pd.DataFrame({"feature": features, "mean_abs_shap": glob}).sort_values("mean_abs_shap", ascending=False)
    table.to_csv(out / f"{stem}_global.csv", index=False)
    lines = [f"# SHAP : {kind} ({'binaire' if task == 'bin' else 'multiclasse'})", "",
             f"Échantillon de test : {len(pick)} flux (attaques et bénin). Source : `{config['data_source']}`.", ""]
    if config["data_source"] != "real":
        lines += ["> **Données non réelles : à ne pas interpréter.**", ""]
    lines += [f"## Importance globale (moyenne de |SHAP|, top {top})", "", table.head(top).round(5).to_markdown(index=False)]
    per_class = {}
    if task == "multi":
        for k, cls_idx in enumerate(present):
            per_class[classes[cls_idx]] = pd.Series(np.abs(values[k]).mean(0), index=features).sort_values(ascending=False)
        lines += ["", "## Features les plus importantes par classe", ""]
        lines += [f"- **{c}** : " + ", ".join(f"{f} ({v:.3f})" for f, v in s.head(5).items()) for c, s in per_class.items()]
        pd.DataFrame(per_class).to_csv(out / f"{stem}_per_class.csv")
    (out / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    t = table.head(top).iloc[::-1]
    ax.barh(t["feature"], t["mean_abs_shap"], color="#0E7490")
    ax.set_xlabel("moyenne de |SHAP|")
    ax.set_title(f"SHAP : {kind} ({task})")
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=150)
    plt.close(fig)
    return {"global": table, "per_class": per_class, "files": [out / f"{stem}.md", out / f"{stem}.png"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="xgboost", choices=["rf", "xgboost"])
    parser.add_argument("--task", default="bin", choices=["bin", "multi"])
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    args = parser.parse_args()
    result = explain_tabular(load_exp_config(**({"data_source": args.source} if args.source else {})), args.model, args.task)
    print(result["global"].head(10).to_string(index=False))
    print("Fichiers :", *map(str, result["files"]))


if __name__ == "__main__":
    main()
