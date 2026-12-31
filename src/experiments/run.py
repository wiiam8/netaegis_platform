"""Lanceur des expériences E1 à E7 du guide (section 12).

    python -m src.experiments.run e1 e2 e3 --source synthetic --quick     # essai rapide sur données synthétiques
    python -m src.experiments.run all --source real                       # tout, vraies données (long : voir docs/PROJET.md)

E1 binaire (RF, XGBoost, GraphSAGE, E-GraphSAGE, GAT, GCN) | E2 multiclasse | E3 graphe contre RF + test statistique
E4 contexte temporel (sans fenêtre, 60 s, 5 min ; W choisi sur la validation) | E5 leave-one-day-out
E6 ablation du graphe (hôtes / IP+port, avec / sans embedding d'identité) | E7 auto-supervisé (MAE de M3) contre supervisé.
Chaque expérience écrit ses prédictions (format commun) et un rapport dans reports/experiments/.
"""

import argparse
import copy
import json
import sys
import time

import numpy as np
import pandas as pd

from src.eval.project_metrics import binary_metrics, recall_per_class
from src.eval.protocol import evaluate_binary, evaluate_multiclass, metrics_over_time, fmt, per_seed_metrics
from src.experiments.folds import fold_ids, load_fold
from src.graph.snapshots import snapshot_specs, window_size_report
from src.models.export_embeddings import export
from src.models.gnn_train import load_frames, make_table, run_gnn
from src.models.rf_tabular import run_tabular
from src.utils.exp_config import load_exp_config, predictions_dir
from src.utils.predictions import read_predictions

GNN = {"graphsage", "e_graphsage", "gat", "gcn"}


def quick(config: dict) -> dict:
    """Réglages d'essai rapide (plomberie seulement, aucun résultat à retenir)."""
    config = copy.deepcopy(config)
    config["seeds"] = config["seeds"][:2]
    config["experiments"]["e5_seeds"] = config["seeds"]
    config["train"].update(epochs=3, steps_per_epoch=40, val_steps=30, patience=2)
    config["graph"]["max_edges"] = 4000
    config["tabular"].update(max_train_rows=60_000, rf_grid={"n_estimators": [40], "max_depth": [None]},
                             xgb_grid={"n_estimators": [60], "max_depth": [6], "learning_rate": [0.2]})
    config["eval"]["bootstrap_n"] = 40
    return config


def _train(model: str, config: dict, task: str, frames=None, table=None, out_name: str | None = None, seeds=None):
    if model in GNN:
        return run_gnn(model, config, task, frames=frames, table=table, out_name=out_name, seeds=seeds, verbose=False)
    return run_tabular(model, config, task, frames=frames, out_name=out_name, seeds=seeds, verbose=False)


def _variant(config: dict, **graph) -> dict:
    cfg = copy.deepcopy(config)
    cfg["graph"].update(graph)
    return cfg


def e1(config: dict, frames) -> None:
    models = config["experiments"]["e1_models"]
    table = make_table(frames, config)
    for m in models:
        t = time.time()
        _train(m, config, "bin", frames=frames, table=table if m in GNN else None)
        print(f"[E1] {m} : {time.time() - t:.0f} s")
    evaluate_binary(config, models, config["eval"]["reference_model"], "E1")


def e2(config: dict, frames) -> None:
    models = config["experiments"]["e2_models"]
    table = make_table(frames, config)
    for m in models:
        _train(m, config, "multi", frames=frames, table=table if m in GNN else None)
        print(f"[E2] {m} fait")
    evaluate_multiclass(config, models, "E2")


def e3(config: dict, frames) -> None:
    """Graphe contre Random Forest, mêmes features, multi-graines, test statistique (réutilise les prédictions de E1)."""
    ref = config["eval"]["reference_model"]
    have = [m for m in ("rf", "xgboost", "graphsage", "e_graphsage") if (predictions_dir(config) / f"{m}_test.parquet").exists()]
    if ref not in have:
        print("[E3] lancer E1 d'abord (le RF de référence manque).")
        return
    evaluate_binary(config, have, ref, "E3")


def e4(config: dict, frames) -> None:
    windows = config["experiments"]["e4_windows"]
    table = make_table(frames, config)
    sizes = pd.concat([window_size_report(table, "val", [float(w) for w in windows if w], config["graph"]["max_edges"])]).reset_index(drop=True)
    names = {}
    for w in windows:
        name = f"e_graphsage_w{int(w)}"
        names[w] = name
        run_gnn("e_graphsage", _variant(config, window_s=float(w)), "bin", frames=frames, table=table, out_name=name, verbose=False)
        print(f"[E4] W = {w} s fait")
    # W choisi sur la VALIDATION uniquement
    val_scores = {}
    for w, name in names.items():
        v = read_predictions(predictions_dir(config) / f"{name}_val.parquet")
        v = v[v["y_true"] >= 0]
        from sklearn.metrics import average_precision_score
        val_scores[w] = float(np.mean([average_precision_score(g["y_true"], g["score"]) if g["y_true"].nunique() == 2 else np.nan for _, g in v.groupby("seed")]))
    best = max(val_scores, key=lambda k: -np.inf if val_scores[k] != val_scores[k] else val_scores[k])
    evaluate_binary(config, list(names.values()), names[windows[0]], "E4")
    out = config["paths"]["reports"]
    lines = ["# E4 : choix de la fenêtre W (validation uniquement)", "", "| W (s) | PR-AUC validation |", "|---|---|"]
    lines += [f"| {int(w)} | {s:.4f} |" for w, s in val_scores.items()]
    lines += ["", f"**W retenu : {int(best)} s** (PR-AUC de validation la plus élevée ; aucune information de test).", "",
              "## Taille des fenêtres (nombre de flux par fenêtre, split de validation)", "", sizes.to_markdown(index=False) if not sizes.empty else "(aucune fenêtre)",
              "", "Un plafond `max_edges` atteint (colonne capped_share > 0) signifie que la fenêtre est tronquée aux flux les plus récents."]
    best_name = names[best]
    over_time = metrics_over_time(config, best_name)
    over_time.to_csv(out / "E4_performance_over_time.csv", index=False)
    lines += ["", f"Performance dans le temps pour `{best_name}` : `E4_performance_over_time.csv` (rappel et FPR par heure et par jour)."]
    (out / "E4_window_choice.md").write_text("\n".join(lines), encoding="utf-8")


def e5(config: dict, frames) -> None:
    source, kind = config["data_source"], config["experiments"]["e5_kind"]
    seeds, models = config["experiments"]["e5_seeds"], config["experiments"]["e5_models"]
    rows, recalls = [], []
    for pli in fold_ids(source, kind):
        fold = load_fold(source, pli)
        if min(len(f) for f in fold.values()) == 0:
            print(f"[E5] pli {pli} ignoré (un split est vide)")
            continue
        seen = set(fold["train"].loc[fold["train"]["label_bin"] == 1, "label_multi"].astype(str))
        table = make_table(fold, config)
        test_labels = fold["test"]["label_multi"].astype(str).to_numpy()
        for m in models:
            name = f"E5_{pli}_{m}"
            try:
                _train(m, config, "bin", frames=fold, table=table if m in GNN else None, out_name=name, seeds=seeds)
            except ValueError as error:
                print(f"[E5] {pli} / {m} impossible : {error}")
                continue
            preds = read_predictions(predictions_dir(config) / f"{name}_test.parquet")
            ps = per_seed_metrics(preds, config)
            rows.append({"pli": pli, "model": m, "n_test": len(fold["test"]), "n_attack": int(fold["test"]["label_bin"].sum()),
                         **{k: ps[k].mean() for k in ("pr_auc", "roc_auc", "fpr_at_tpr", "f1", "recall", "fpr")}})
            lab = pd.Series(test_labels, index=fold["test"]["flow_id"].astype(str).to_numpy())
            for cls, r in pd.DataFrame([recall_per_class(lab.loc[g["flow_id"].astype(str)].to_numpy(), g["y_pred"].to_numpy()) for _, g in preds.groupby("seed")]).mean().items():
                recalls.append({"pli": pli, "model": m, "classe": cls, "recall": r, "vu_au_train": cls in seen})
            print(f"[E5] {pli} / {m} fait")
    if not rows:
        print("[E5] aucun pli exploitable.")
        return
    df, rec = pd.DataFrame(rows), pd.DataFrame(recalls)
    out = config["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "E5_generalization.csv", index=False)
    lines = ["# E5 : généralisation (leave-one-day-out)", "", "Chaque pli teste un jour entier jamais vu ; les classes absentes du train restent dans le test (recall à 0 attendu pour un supervisé).", ""]
    if config["data_source"] != "real":
        lines += ["> **Données non réelles : résultats de développement, à ne pas publier.**", ""]
    lines += ["| Pli | Modèle | Flux test | Attaques | PR-AUC | ROC-AUC | FPR@TPR95 | F1 |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.pli} | {r.model} | {r.n_test} | {r.n_attack} | {r.pr_auc:.3f} | {r.roc_auc:.3f} | {r.fpr_at_tpr:.3f} | {r.f1:.3f} |" for r in df.itertuples()]
    mean = df.groupby("model")[["pr_auc", "roc_auc", "fpr_at_tpr", "f1"]].mean()
    lines += ["", "## Moyenne sur les plis", "", mean.round(3).to_markdown(), "", "## Recall par classe d'attaque", "",
              rec.pivot_table(index=["pli", "classe", "vu_au_train"], columns="model", values="recall").round(3).reset_index().to_markdown(index=False),
              "", "Limite : une seule dimension de généralisation (jour). Sans second jeu de données (NF-ToN-IoT), la généralisation reste non démontrée."]
    (out / "E5_generalization.md").write_text("\n".join(lines), encoding="utf-8")


def e6(config: dict, frames) -> None:
    variants = {"e_graphsage_repA": dict(representation="A", node_identity=False), "e_graphsage_repB": dict(representation="B", node_identity=False),
                "e_graphsage_repA_id": dict(representation="A", node_identity=True), "e_graphsage_repB_id": dict(representation="B", node_identity=True)}
    for name, graph in variants.items():
        cfg = _variant(config, **graph)
        run_gnn("e_graphsage", cfg, "bin", frames=frames, out_name=name, verbose=False)
        print(f"[E6] {name} fait")
    evaluate_binary(config, list(variants), "e_graphsage_repA", "E6")
    note = ("\n\nLecture : `_id` = embedding d'identité appris par hôte (équivalent d'un graphe « sans remappage » : le modèle peut mémoriser des adresses). "
            "Une hausse forte avec `_id` signale un risque de fuite par identifiant, pas un gain de généralisation (CIC-IDS2017 compte très peu d'IP attaquantes).")
    path = config["paths"]["reports"] / "E6_binary.md"
    path.write_text(path.read_text(encoding="utf-8") + note, encoding="utf-8")


def e7(config: dict, frames) -> None:
    from src.models import ssl_train

    seed = config["seeds"][0]
    ckpt = config["paths"]["checkpoints"] / f"e_graphsage_bin_seed{seed}.pt"
    if not ckpt.exists():
        run_gnn("e_graphsage", config, "bin", frames=frames, seeds=[seed], verbose=False)
    export(config, "e_graphsage", seed)
    encoder = "egraphsage" if config["data_source"] == "real" else f"egraphsage_{config['data_source']}"
    argv = ["ssl_train", "--source", config["data_source"], "--encoder", encoder, "--seeds", *map(str, config["seeds"])]
    if config["train"]["epochs"] <= 3:
        argv += ["--epochs", "3"]
    old, sys.argv = sys.argv, argv
    try:
        ssl_train.main()
    finally:
        sys.argv = old
    models = ["rf", "e_graphsage", f"ssl_mae_{encoder}"]
    evaluate_binary(config, [m for m in models if (predictions_dir(config) / f"{m}_test.parquet").exists()], "e_graphsage", "E7")
    path = config["paths"]["reports"] / "E7_binary.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n\nLe MAE est « inspiré de GraphIDS » (encodeur et MAE entraînés séparément) ; il n'est publiable que sur le vrai encodeur de M1 (règle R1).", encoding="utf-8")


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7}


def index_report(config: dict) -> None:
    out = config["paths"]["reports"]
    lines = ["# Rapports d'expériences", "", f"Source : `{config['data_source']}`.", ""]
    for path in sorted(out.glob("E*.md")):
        lines.append(f"- [{path.name}]({path.name})")
    (out / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", help="e1 ... e7 ou all")
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    parser.add_argument("--quick", action="store_true", help="essai rapide (2 graines, 3 époques)")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    overrides = {"data_source": args.source} if args.source else {}
    if args.seeds:
        overrides["seeds"] = args.seeds
    config = load_exp_config(**overrides)
    if args.quick:
        config = quick(config)
    wanted = list(EXPERIMENTS) if "all" in args.experiments else [e.lower() for e in args.experiments]
    unknown = [e for e in wanted if e not in EXPERIMENTS]
    if unknown:
        parser.error(f"expériences inconnues : {unknown}")
    frames = load_frames(config)
    for name in wanted:
        print(f"\n===== {name.upper()} =====")
        t = time.time()
        EXPERIMENTS[name](config, frames)
        print(f"{name.upper()} terminé en {time.time() - t:.0f} s")
    index_report(config)
    print(f"\nRapports : {config['paths']['reports']}")


if __name__ == "__main__":
    main()
