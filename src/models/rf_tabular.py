"""Baselines tabulaires (M4) : Random Forest et XGBoost, binaire et multiclasse, multi-graines.

    python -m src.models.rf --model rf                 # E1 binaire
    python -m src.models.rf --model xgboost --task multi   # E2

Hyperparamètres choisis sur la validation (graine de tête), poids de classes, sous-échantillonnage du bénin à
l'entraînement seulement, seuil choisi sur la validation (max F1), prédictions au format commun.
"""

import argparse
import itertools
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

from src.eval.project_metrics import choose_threshold
from src.models.flows import feature_columns, load_flows
from src.models.gnn_train import get_classes, load_frames
from src.utils.exp_config import load_exp_config, predictions_dir
from src.utils.predictions import log_timing, make_predictions, write_multiclass_predictions, write_predictions

KINDS = ("rf", "xgboost")


def _grid(cfg: dict) -> list[dict]:
    keys = list(cfg)
    return [dict(zip(keys, values)) for values in itertools.product(*[cfg[k] for k in keys])]


def _make(kind: str, params: dict, seed: int, n_classes: int, pos_weight: float):
    if kind == "rf":
        return RandomForestClassifier(**params, n_jobs=-1, class_weight="balanced_subsample", random_state=seed)
    from xgboost import XGBClassifier

    extra = {"objective": "binary:logistic", "scale_pos_weight": pos_weight} if n_classes == 2 else {"objective": "multi:softprob", "num_class": n_classes}
    return XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed, verbosity=0, **extra)


def _subsample(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Garde toutes les attaques et sous-échantillonne le bénin pour ne pas dépasser `cap` lignes (entraînement seulement)."""
    if len(y) <= cap:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    attacks, benign = np.where(y != 0)[0], np.where(y == 0)[0]
    keep = rng.choice(benign, max(cap - len(attacks), 0), replace=False) if len(benign) > cap - len(attacks) else benign
    return np.sort(np.concatenate([attacks, keep]))


def _fit(kind, params, X, y, seed, n_classes, cap):
    idx = _subsample(y, cap, seed)
    Xs, ys = X[idx], y[idx]
    pos_weight = float(np.clip((ys == 0).sum() / max((ys != 0).sum(), 1), 1, 50))
    model = _make(kind, params, seed, n_classes, pos_weight)
    if kind == "xgboost" and n_classes > 2:
        model.fit(Xs, ys, sample_weight=compute_sample_weight("balanced", ys))
    else:
        model.fit(Xs, ys)
    return model


def _score(y_val, probs, task) -> float:
    if task == "bin":
        return float(average_precision_score(y_val, probs[:, 1])) if len(np.unique(y_val)) == 2 else 0.0
    return float(f1_score(y_val, probs.argmax(1), average="macro", zero_division=0))


def run_tabular(kind: str, config: dict, task: str = "bin", frames=None, out_name: str | None = None, seeds: list[int] | None = None,
                save: bool = True, save_model: bool | None = None, verbose: bool = True) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind doit être dans {KINDS}")
    frames = frames or load_frames(config)
    features = feature_columns(frames["train"])
    classes = get_classes(frames, config)
    index = {c: i for i, c in enumerate(classes)}
    seeds = seeds or config["seeds"]
    out_name = out_name or kind
    cap = int(config["tabular"]["max_train_rows"])

    def arrays(split):
        f = frames[split]
        y = f["label_bin"].to_numpy(np.int64) if task == "bin" else f["label_multi"].astype(str).map(index).fillna(-1).astype(np.int64).to_numpy()
        keep = np.ones(len(f), bool) if task == "bin" else y >= 0
        return f[features].to_numpy(np.float32)[keep], y[keep], f["flow_id"].to_numpy(object)[keep]

    Xtr, ytr, _ = arrays("train")
    Xva, yva, idva = arrays("val")
    Xte, yte, idte = arrays("test")
    present = np.unique(ytr)
    if len(present) < 2:
        raise ValueError(
            "Le train ne contient qu'une seule classe : un modèle supervisé ne peut pas apprendre. "
            "Vérifier le split avec M4 (avec le split V1 du guide, les attaques du matin sont à 100 % en train, celles de l'après-midi en val/test)."
        )
    remap = {c: i for i, c in enumerate(present)}                     # XGBoost exige des classes 0..K-1 contiguës
    ytr_m = np.vectorize(remap.get)(ytr)
    n_classes = len(present) if task == "multi" else 2

    grid = _grid(config["tabular"]["rf_grid" if kind == "rf" else "xgb_grid"])
    if len(grid) > 1 and len(np.unique(yva)) > 1:
        scores = []
        for params in grid:
            m = _fit(kind, params, Xtr, ytr_m, seeds[0], n_classes, cap)
            p = m.predict_proba(Xva)
            full = np.zeros((len(Xva), 2 if task == "bin" else len(classes)), np.float32)
            full[:, present] = p
            scores.append(_score(yva, full, task))
            if verbose:
                print(f"[{out_name}] grille {params} -> val {scores[-1]:.4f}")
        best = grid[int(np.argmax(scores))]
    else:
        best = grid[0]

    pred = {"val": [], "test": []}
    runs = []
    for seed in seeds:
        t0 = time.time()
        model = _fit(kind, best, Xtr, ytr_m, seed, n_classes, cap)
        train_s = time.time() - t0
        t0 = time.time()
        out = {}
        for split, X in (("val", Xva), ("test", Xte)):
            p = model.predict_proba(X)
            full = np.zeros((len(X), 2 if task == "bin" else len(classes)), np.float32)
            full[:, present] = p
            out[split] = full
        infer_s = time.time() - t0
        threshold = choose_threshold(yva, out["val"][:, 1], "max_f1") if task == "bin" and len(np.unique(yva)) == 2 else 0.5
        for split, ids, y in (("val", idva, yva), ("test", idte, yte)):
            if task == "bin":
                pred[split].append(make_predictions(ids, y, out[split][:, 1], threshold=threshold, seed=seed))
            elif split == "test":
                names = np.array(classes)
                pred[split].append(pd.DataFrame({"flow_id": ids, "y_true": names[y], "y_pred": names[out[split].argmax(1)], "seed": seed}))
        log_timing(predictions_dir(config), out_name, seed, train_s, infer_s)
        runs.append({"seed": seed, "threshold": threshold, "train_s": train_s, "infer_s": infer_s})
        if save_model is None:
            save_model = kind == "xgboost"
        if save and save_model and seed == seeds[0]:
            d = config["paths"]["checkpoints"]
            d.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "features": features, "classes": classes, "present": present, "task": task, "params": best}, d / f"{out_name}_{task}.joblib")
    if save:
        d = predictions_dir(config)
        if task == "bin":
            for split in ("val", "test"):
                write_predictions(pd.concat(pred[split], ignore_index=True), d / f"{out_name}_{split}.parquet")
        else:
            write_multiclass_predictions(pd.concat(pred["test"], ignore_index=True), d / f"{out_name}_multi.parquet")
    return {"model": out_name, "task": task, "best_params": best, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=KINDS)
    parser.add_argument("--task", default="bin", choices=["bin", "multi"])
    parser.add_argument("--source", choices=["fake", "real"])
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    config = load_exp_config(**({"data_source": args.source} if args.source else {}))
    result = run_tabular(args.model, config, args.task, seeds=args.seeds)
    print(result["best_params"])
    print(pd.DataFrame(result["runs"]).to_string(index=False))


if __name__ == "__main__":
    main()
