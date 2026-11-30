"""Entraînement de production : XGBoost binaire + multiclasse, détecteur d'anomalies, E-GraphSAGE, seuils calibrés, évaluation 24 h/24.

    # démonstration (données simulées, ~5-8 min sur CPU) :
    python -m netaegis.ml.train --source sim --out models/netaegis

    # vraies données CIC-IDS2017 (CSV 'TrafficLabelling', jamais lues par le dépôt tant que vous ne les fournissez pas) :
    python -m netaegis.ml.train --source cic --csv-dir data/raw/GeneratedLabelledFlows/TrafficLabelling --out models/netaegis

Le split est TEMPOREL (jamais aléatoire) : train 60 % / validation 15 % / test 25 % par segment (jour, classe), comme la variante V2 du projet.
Les seuils sont calibrés sur la validation (taux de fausses alertes cible), jamais sur le test.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from netaegis.ml.bundle import Bundle, save_bundle
from netaegis.ml.prep import Prep
from netaegis.schema import FEATURES
from netaegis.sim.week import generate_week, office_hours


def _fpr_threshold(score_benign: np.ndarray, fpr: float) -> float:
    return float(np.quantile(score_benign, 1 - fpr)) if len(score_benign) else 0.5


def fit_models(train: pd.DataFrame, val: pd.DataFrame, seed: int = 42, verbose: bool = True):
    prep = Prep().fit(train)
    xtr, xva = prep.transform(train), prep.transform(val)
    ytr, yva = train["label_bin"].to_numpy(), val["label_bin"].to_numpy()
    if len(np.unique(ytr)) < 2:
        raise ValueError("Le train ne contient qu'une classe : impossible d'apprendre à distinguer attaque et bénin.")
    pos = float(np.clip((ytr == 0).sum() / max((ytr == 1).sum(), 1), 1, 30))
    t = time.time()
    binm = xgb.XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos ** 0.5,
                             tree_method="hist", n_jobs=2, random_state=seed, eval_metric="aucpr", early_stopping_rounds=25)
    binm.fit(xtr, ytr, eval_set=[(xva, yva)], verbose=False)
    classes = ["BENIGN"] + sorted(set(train["label_multi"]) - {"BENIGN"})
    ci = {c: i for i, c in enumerate(classes)}
    ymt, ymv = train["label_multi"].map(ci).to_numpy(), val["label_multi"].map(ci).fillna(-1).to_numpy()
    mult = xgb.XGBClassifier(n_estimators=250, max_depth=7, learning_rate=0.1, subsample=0.85, colsample_bytree=0.85, tree_method="hist",
                             n_jobs=2, random_state=seed, objective="multi:softprob", num_class=len(classes))
    mult.fit(xtr, ymt, sample_weight=compute_sample_weight("balanced", ymt))
    benign = xtr[ytr == 0]
    iso = IsolationForest(n_estimators=150, max_samples=min(20000, len(benign)), contamination="auto", n_jobs=2, random_state=seed).fit(benign[:60000])
    if verbose:
        print(f"modèles tabulaires : {time.time() - t:.0f}s ; classes : {classes}")
    return prep, binm, mult, classes, iso


def evaluate(det, df: pd.DataFrame, label: str = "test") -> dict:
    """Métriques sur un jeu étiqueté, dont les taux de fausses alertes par période (bureau / nuit / week-end)."""
    pred = det.predict(df)
    y = df["label_bin"].to_numpy()
    yhat = pred["is_attack"].to_numpy().astype(int)
    out = {"n": int(len(df)), "n_attack": int(y.sum())}
    if len(np.unique(y)) == 2:
        out.update(pr_auc=float(average_precision_score(y, pred["score"])), roc_auc=float(roc_auc_score(y, pred["score"])))
    out.update(f1=float(f1_score(y, yhat, zero_division=0)), recall=float(((yhat == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)),
               fpr=float(((yhat == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)),
               precision=float(((yhat == 1) & (y == 1)).sum() / max((yhat == 1).sum(), 1)))
    per_class = {}
    for c in sorted(set(df["label_multi"]) - {"BENIGN"}):
        m = (df["label_multi"] == c).to_numpy()
        per_class[c] = {"n": int(m.sum()), "recall": float(yhat[m].mean()),
                        "typed_correctly": float((pred["attack_type"].to_numpy()[m] == c).mean())}
    out["per_class"] = per_class
    if "ts_end" in df:
        off = office_hours(df["ts_end"].to_numpy())
        ben = y == 0
        out["fpr_office"] = float(yhat[ben & off].mean()) if (ben & off).any() else None
        out["fpr_offhours"] = float(yhat[ben & ~off].mean()) if (ben & ~off).any() else None
        out["n_benign_offhours"] = int((ben & ~off).sum())
    return out


def build_bundle(train, val, test, trained_on: str, profile: str, out_dir: Path, with_gnn: bool = True, gnn_epochs: int = 8,
                 fpr_target: float = 0.005, verbose: bool = True, extra_eval: dict | None = None) -> Bundle:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prep, binm, mult, classes, iso = fit_models(train, val, verbose=verbose)
    b = Bundle(version=datetime.now(timezone.utc).strftime("%Y.%m.%d-%H%M"), trained_on=trained_on, profile=profile,
               created=datetime.now(timezone.utc).isoformat(timespec="seconds"), prep=prep, xgb_bin=binm, xgb_multi=mult, multi_classes=classes,
               iforest=iso, thresholds={"bin": 0.5, "anomaly": 0.0, "operating_points": {}})
    from netaegis.ml.detector import Detector

    # benign de référence (plages « normales » pour les explications) et seuil d'anomalie
    ben = train[train["label_bin"] == 0]
    b.benign_quantiles = {f: [float(v) for v in np.quantile(ben[f].to_numpy(np.float64), [0.05, 0.5, 0.95])] for f in FEATURES}
    if with_gnn:
        gp = out_dir / "e_graphsage.pt"
        from netaegis.ml.gnn import train_gnn
        info = train_gnn({"train": train, "val": val, "test": test}, {"train": prep.transform(train), "val": prep.transform(val), "test": prep.transform(test)},
                         gp, epochs=gnn_epochs, verbose=verbose)
        b.gnn_path = str(gp)
        b.metrics["gnn_training"] = info
    det = Detector(b)
    sv = det.scores(val.reset_index(drop=True), context=None)
    yv = val["label_bin"].to_numpy()
    sb = sv["score"].to_numpy()[yv == 0]
    ops = {"p001": _fpr_threshold(sb, 0.001), "p005": _fpr_threshold(sb, 0.005), "p020": _fpr_threshold(sb, 0.02)}
    b.thresholds = {"bin": ops["p005"], "anomaly": float(np.quantile(sv["anomaly"].to_numpy()[yv == 0], 0.997)), "operating_points": ops,
                    "fpr_target": fpr_target}
    b.ref_hist = {"bins": np.linspace(0, 1, 21).tolist(), "counts": np.histogram(sv["score"].to_numpy()[yv == 0], bins=np.linspace(0, 1, 21))[0].tolist()}
    det = Detector(b)
    b.metrics["val"] = evaluate(det, val)
    b.metrics["test"] = evaluate(det, test)
    b.metrics["test_by_profile"] = {}
    for name in ("strict", "balanced", "sensitive"):
        det.set_profile(name)
        m = evaluate(det, test)
        b.metrics["test_by_profile"][name] = {k: m.get(k) for k in ("recall", "fpr", "precision", "f1", "fpr_office", "fpr_offhours")}
    det.set_profile("balanced")
    if extra_eval:
        b.metrics.update(extra_eval)
    b.metrics["importance"] = det.global_importance()
    b.metrics["n_train"] = int(len(train))
    save_bundle(b, out_dir / "bundle.joblib")
    (out_dir / "metrics.json").write_text(json.dumps({k: v for k, v in b.metrics.items()}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return b


def split_by_segment(df: pd.DataFrame, fractions=(0.6, 0.15)) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split temporel par segment (jour, classe) : jamais aléatoire (le contexte et les rafales d'attaque se ressemblent)."""
    df = df.sort_values("ts_end", kind="stable").reset_index(drop=True)
    g = df.groupby(["day", "label_multi"])
    rank = g.cumcount() / g["ts_end"].transform("size")
    tr = df[rank < fractions[0]]
    va = df[(rank >= fractions[0]) & (rank < sum(fractions))]
    te = df[rank >= sum(fractions)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def run_sim(out: Path, base_rate: float = 1500.0, with_gnn: bool = True, gnn_epochs: int = 8, days: int = 7, verbose: bool = True) -> Bundle:
    """Démonstration : 3 semaines simulées (train, validation, test), puis comparaison « bureau seulement » contre « 24 h/24 »."""
    t0 = time.time()
    weeks = {k: generate_week(seed=s, days=days, base_rate=base_rate, profile="24x7") for k, s in (("train", 11), ("val", 12), ("test", 13))}
    if verbose:
        print({k: len(v) for k, v in weeks.items()}, f"{time.time() - t0:.0f}s")
    train, val, test = weeks["train"], weeks["val"], weeks["test"]
    # point de comparaison équitable : même modèle appris uniquement sur du trafic de bureau (comme CIC-IDS2017), mêmes nombres de campagnes
    off_train = generate_week(seed=11, days=days, base_rate=base_rate, profile="office")
    off_val = generate_week(seed=12, days=days, base_rate=base_rate, profile="office")
    off = lambda d: d
    train_o, val_o = off_train, off_val
    from netaegis.ml.detector import Detector

    p2, b2, m2, c2, i2 = fit_models(train_o, val_o, verbose=False)
    b_off = Bundle("x", "sim", "office", "", p2, b2, m2, c2, i2, {"bin": 0.5, "anomaly": 0, "operating_points": {}})
    sv = Detector(b_off).scores(val_o)
    ops = _fpr_threshold(sv["score"].to_numpy()[val_o["label_bin"].to_numpy() == 0], 0.005)
    b_off.thresholds = {"bin": ops, "anomaly": 1e9, "operating_points": {"p005": ops}}
    cmp_off = evaluate(Detector(b_off), test)
    b = build_bundle(train, val, test, "synthetic-sim", "24x7", out, with_gnn, gnn_epochs, verbose=verbose,
                     extra_eval={"office_only_baseline": {k: cmp_off.get(k) for k in ("recall", "fpr", "fpr_office", "fpr_offhours", "f1", "pr_auc")}})
    b.notes.append("Modèle de DÉMONSTRATION entraîné sur du trafic simulé : à remplacer par un entraînement sur CIC-IDS2017 et/ou votre propre trafic.")
    save_bundle(b, Path(out) / "bundle.joblib")
    (Path(out) / "demo_week.parquet").parent.mkdir(exist_ok=True)
    return b


def run_cic(csv_dir: Path, out: Path, with_gnn: bool = True, gnn_epochs: int = 8, verbose: bool = True) -> Bundle:
    from netaegis.flows.csvio import read_cic_dir

    df = read_cic_dir(csv_dir)
    if verbose:
        print(df.label_multi.value_counts().to_string())
    train, val, test = split_by_segment(df)
    b = build_bundle(train, val, test, "cic-ids2017", "office", out, with_gnn, gnn_epochs, verbose=verbose)
    b.notes.append("CIC-IDS2017 ne contient que des heures de bureau : calibrez les seuils sur VOTRE trafic de nuit / week-end (page Modèles > Calibration).")
    save_bundle(b, Path(out) / "bundle.joblib")
    return b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["sim", "cic"], default="sim")
    ap.add_argument("--csv-dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("models/netaegis"))
    ap.add_argument("--base-rate", type=float, default=1500.0)
    ap.add_argument("--no-gnn", action="store_true")
    ap.add_argument("--gnn-epochs", type=int, default=8)
    a = ap.parse_args()
    if a.source == "cic":
        if not a.csv_dir:
            ap.error("--csv-dir est requis avec --source cic")
        b = run_cic(a.csv_dir, a.out, not a.no_gnn, a.gnn_epochs)
    else:
        b = run_sim(a.out, a.base_rate, not a.no_gnn, a.gnn_epochs)
    print(json.dumps({k: b.metrics[k] for k in ("test", "office_only_baseline") if k in b.metrics}, indent=2, default=float)[:3000])


if __name__ == "__main__":
    main()
