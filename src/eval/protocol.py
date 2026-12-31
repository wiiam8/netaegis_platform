"""Protocole d'évaluation unique (M2, tâche 4) : lit TOUS les fichiers de prédictions et produit les tableaux.

    python -m src.eval.protocol                      # tout ce qui est trouvé dans le dossier de prédictions
    python -m src.eval.protocol --models rf xgboost e_graphsage graphsage --reference rf --name E1

Pour chaque modèle : métriques par graine (seuil fixé sur la validation, déjà appliqué dans y_pred), moyenne et écart-type,
IC bootstrap en blocs temporels, recall par type d'attaque, temps d'entraînement/inférence, test de Wilcoxon contre la
référence (Holm), McNemar sur la première graine. Écrit reports/experiments/<name>_*.md et .json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.project_metrics import binary_metrics, multiclass_metrics, recall_per_class
from src.eval.project_stats import block_bootstrap, compare_to_reference, make_blocks, mcnemar_exact
from src.models.flows import load_flows
from src.utils.exp_config import load_exp_config, predictions_dir
from src.utils.predictions import read_predictions

KEYS = ["pr_auc", "roc_auc", "f1", "macro_f1", "precision", "recall", "accuracy", "fpr", "fpr_at_tpr", "tpr_at_fpr"]
SHOW = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1", "macro_f1": "Macro-F1", "precision": "Précision", "recall": "Rappel",
        "accuracy": "Accuracy", "fpr": "FPR", "fpr_at_tpr": "FPR@TPR95", "tpr_at_fpr": "TPR@FPR1"}


def discover_models(directory: Path) -> list[str]:
    return sorted(p.name.removesuffix("_test.parquet") for p in directory.glob("*_test.parquet"))


def load_meta(config: dict) -> pd.DataFrame:
    meta = load_flows("test", config["data_source"], ["flow_id", "label_multi", "ts_end", "day"])
    return meta.drop_duplicates("flow_id").set_index("flow_id")


def per_seed_metrics(preds: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    for seed, part in preds[preds["y_true"] >= 0].groupby("seed"):
        m = binary_metrics(part["y_true"], part["score"], part["y_pred"], tpr_target=config["eval"]["tpr_target"], fpr_target=config["eval"]["fpr_target"])
        rows.append({"seed": int(seed), **m})
    return pd.DataFrame(rows).set_index("seed")


def aligned(preds: pd.DataFrame, meta: pd.DataFrame):
    """Matrices (graine x flux) alignées sur les flux communs à toutes les graines."""
    seeds = sorted(preds["seed"].unique())
    first = preds[preds["seed"] == seeds[0]].set_index("flow_id")
    ids = first.index
    for s in seeds[1:]:
        ids = ids.intersection(preds[preds["seed"] == s]["flow_id"])
    ids = ids[ids.isin(meta.index)]
    sc, pr = [], []
    for s in seeds:
        part = preds[preds["seed"] == s].drop_duplicates("flow_id").set_index("flow_id").loc[ids]
        sc.append(part["score"].to_numpy()); pr.append(part["y_pred"].to_numpy())
    y = first.loc[ids, "y_true"].to_numpy()
    return ids, y, sc, pr


def summarize(per_seed: pd.DataFrame) -> dict:
    return {k: (float(per_seed[k].mean()), float(per_seed[k].std(ddof=1)) if len(per_seed) > 1 else float("nan")) for k in KEYS if k in per_seed}


def fmt(mean: float, std: float, digits: int = 4) -> str:
    return "n/a" if mean != mean else (f"{mean:.{digits}f} ± {std:.{digits}f}" if std == std else f"{mean:.{digits}f}")


def evaluate_binary(config: dict, models: list[str], reference: str | None = None, name: str = "E1", bootstrap: bool = True) -> dict:
    directory = predictions_dir(config)
    meta = load_meta(config)
    timings = json.loads((directory / "_timings.json").read_text(encoding="utf-8")) if (directory / "_timings.json").exists() else {}
    cfg_eval = config["eval"]
    results, per_seed_all, boot, recall_tables, aligned_cache = {}, {}, {}, {}, {}
    for model in models:
        path = directory / f"{model}_test.parquet"
        if not path.exists():
            print(f"[avertissement] {path.name} absent : modèle ignoré.")
            continue
        preds = read_predictions(path)
        per_seed = per_seed_metrics(preds, config)
        per_seed_all[model] = per_seed
        results[model] = {"n_seeds": len(per_seed), "summary": summarize(per_seed)}
        ids, y, sc, pr = aligned(preds, meta)
        aligned_cache[model] = (ids, y, sc, pr)
        sub = meta.loc[ids]
        if bootstrap and len(np.unique(y)) == 2:
            boot[model] = block_bootstrap(y, sc, pr, make_blocks(sub["ts_end"].to_numpy(), sub["day"].to_numpy(), cfg_eval["bootstrap_block_s"]),
                                          cfg_eval["bootstrap_n"], cfg_eval["alpha"], cfg_eval["bootstrap_max_flows"])
        rec = pd.DataFrame([recall_per_class(sub["label_multi"], p) for p in pr]).mean()
        recall_tables[model] = rec
        t = timings.get(model, {})
        results[model]["train_s"] = float(np.mean([v["train_s"] for v in t.values()])) if t else float("nan")
        results[model]["infer_s"] = float(np.mean([v["infer_s"] for v in t.values()])) if t else float("nan")
    if not results:
        raise FileNotFoundError(f"Aucune prédiction trouvée dans {directory} pour {models}.")

    comparison = pd.DataFrame()
    mcn = []
    if reference and reference in per_seed_all and len(per_seed_all) > 1:
        comparison = compare_to_reference(per_seed_all, reference, "pr_auc", cfg_eval["alpha"])
        for model in results:
            if model != reference and model in aligned_cache and reference in aligned_cache:
                ids_a, y_a, _, pr_a = aligned_cache[model]
                ids_b, _, _, pr_b = aligned_cache[reference]
                common = ids_a.intersection(ids_b)
                ia, ib = ids_a.get_indexer(common), ids_b.get_indexer(common)
                mcn.append({"model": model, "reference": reference, **mcnemar_exact(y_a[ia], pr_a[0][ia], pr_b[0][ib])})

    lines = [f"# {name} : détection binaire (test)", "",
             f"Source des données : `{config['data_source']}`. Seuil choisi sur la validation. Moyenne ± écart-type sur les graines.", ""]
    if config["data_source"] != "real":
        lines += ["> **Données non réelles : résultats de développement, à ne pas publier.**", ""]
    header = ["Modèle", "Graines"] + [SHOW[k] for k in ("pr_auc", "roc_auc", "f1", "macro_f1", "recall", "fpr", "fpr_at_tpr", "tpr_at_fpr")] + ["Entr. (s)", "Infér. (s)"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model, r in results.items():
        s = r["summary"]
        lines.append("| " + " | ".join([model, str(r["n_seeds"])] + [fmt(*s[k]) for k in ("pr_auc", "roc_auc", "f1", "macro_f1", "recall", "fpr", "fpr_at_tpr", "tpr_at_fpr")]
                                       + [f"{r['train_s']:.1f}", f"{r['infer_s']:.2f}"]) + " |")
    if boot:
        lines += ["", f"## Intervalles de confiance à {100 * (1 - cfg_eval['alpha']):.0f} % (bootstrap en blocs de {cfg_eval['bootstrap_block_s']} s, {cfg_eval['bootstrap_n']} répliques)", "",
                  "| Modèle | PR-AUC | ROC-AUC | F1 | FPR@TPR95 |", "|---|---|---|---|---|"]
        for model, b in boot.items():
            cells = [f"{row.value:.4f} [{row.ci_low:.4f} ; {row.ci_high:.4f}]" for row in b.set_index("metric").loc[["pr_auc", "roc_auc", "f1", "fpr_at_tpr"]].itertuples()]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
    if not comparison.empty:
        lines += ["", f"## Tests statistiques contre `{reference}` (PR-AUC par graine, Wilcoxon apparié, correction de Holm)", "",
                  "| Modèle | Écart moyen | p | p (Holm) | Significatif | Résolvable |", "|---|---|---|---|---|---|"]
        for r in comparison.itertuples():
            lines.append(f"| {r.model} | {r.mean_diff:+.4f} | {r.p:.4f} | {r.p_holm:.4f} | {'oui' if r.significant else 'non'} | {'oui' if r.resolvable else 'non (trop peu de graines)'} |")
        lines += ["", "« Résolvable : non » signifie que le nombre de graines est trop petit pour atteindre p < 0,05 même avec un classement parfait.",
                  "Avec 5 graines, p minimal = 0,0625 ; avec 6, 0,031 ; prévoir au moins 6 graines."]
    if mcn:
        lines += ["", f"## McNemar exact contre `{reference}` (première graine, flux appariés)", "", "| Modèle | Juste seulement modèle | Juste seulement référence | p |", "|---|---|---|---|"]
        lines += [f"| {r['model']} | {r['a_only_correct']} | {r['b_only_correct']} | {r['p']:.4g} |" for r in mcn]
    recall = pd.DataFrame(recall_tables)
    if not recall.empty:
        lines += ["", "## Recall par type d'attaque (moyenne sur les graines)", "", "| Classe | " + " | ".join(recall.columns) + " |", "|---|" + "---|" * len(recall.columns)]
        lines += [f"| {cls} | " + " | ".join(f"{recall.loc[cls, m]:.3f}" for m in recall.columns) + " |" for cls in recall.index]
        counts = meta.loc[aligned_cache[next(iter(aligned_cache))][0], "label_multi"].value_counts()
        lines += ["", "Effectifs de test : " + ", ".join(f"{k} = {v}" for k, v in counts.items()) + ". Un rappel sur moins de 50 flux n'est pas interprétable."]
    out = config["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_binary.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {"results": results, "comparison": comparison.to_dict("records"), "mcnemar": mcn,
               "bootstrap": {m: b.to_dict("records") for m, b in boot.items()}, "recall": recall.to_dict()}
    (out / f"{name}_binary.json").write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    return payload


def evaluate_multiclass(config: dict, models: list[str], name: str = "E2") -> dict:
    directory = predictions_dir(config)
    results, per_class = {}, {}
    for model in models:
        path = directory / f"{model}_multi.parquet"
        if not path.exists():
            print(f"[avertissement] {path.name} absent : modèle ignoré.")
            continue
        preds = pd.read_parquet(path)
        classes = sorted(set(preds["y_true"]))
        runs = [multiclass_metrics(p["y_true"], p["y_pred"], classes) for _, p in preds.groupby("seed")]
        results[model] = {"accuracy": (float(np.mean([r["accuracy"] for r in runs])), float(np.std([r["accuracy"] for r in runs], ddof=1)) if len(runs) > 1 else float("nan")),
                          "macro_f1": (float(np.mean([r["macro_f1"] for r in runs])), float(np.std([r["macro_f1"] for r in runs], ddof=1)) if len(runs) > 1 else float("nan")), "n_seeds": len(runs)}
        per_class[model] = pd.DataFrame([{c: v["recall"] for c, v in r["per_class"].items()} for r in runs]).mean()
        results[model]["support"] = {c: v["support"] for c, v in runs[0]["per_class"].items()}
    if not results:
        raise FileNotFoundError(f"Aucune prédiction multiclasse dans {directory}.")
    lines = [f"# {name} : multiclasse (test)", "", "| Modèle | Graines | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    lines += [f"| {m} | {r['n_seeds']} | {fmt(*r['accuracy'])} | {fmt(*r['macro_f1'])} |" for m, r in results.items()]
    table = pd.DataFrame(per_class)
    lines += ["", "## Recall par classe", "", "| Classe | Effectif test | " + " | ".join(table.columns) + " |", "|---|---|" + "---|" * len(table.columns)]
    first = next(iter(results.values()))["support"]
    lines += [f"| {c} | {first.get(c, '')} | " + " | ".join(f"{table.loc[c, m]:.3f}" for m in table.columns) + " |" for c in table.index]
    out = config["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_multiclass.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"{name}_multiclass.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    return results


def metrics_over_time(config: dict, model: str, bin_s: float = 3600.0) -> pd.DataFrame:
    """Performance dans le temps (E4) : rappel, FPR et nombre d'attaques par tranche de temps, moyennés sur les graines."""
    directory = predictions_dir(config)
    meta = load_meta(config)
    preds = read_predictions(directory / f"{model}_test.parquet")
    preds = preds[preds["y_true"] >= 0].merge(meta[["ts_end", "day"]], left_on="flow_id", right_index=True)
    preds["bin"] = (preds["ts_end"] // bin_s).astype(int)
    rows = []
    for (day, b), g in preds.groupby(["day", "bin"]):
        atk, ben = g[g["y_true"] == 1], g[g["y_true"] == 0]
        rows.append({"day": day, "bin": b, "n": len(g) // g["seed"].nunique(), "attacks": len(atk) // g["seed"].nunique(),
                     "recall": float(atk["y_pred"].mean()) if len(atk) else np.nan, "fpr": float(ben["y_pred"].mean()) if len(ben) else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--name", default="E1")
    parser.add_argument("--multi", action="store_true", help="évaluer les fichiers <modèle>_multi.parquet")
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    parser.add_argument("--no-bootstrap", action="store_true")
    args = parser.parse_args()
    config = load_exp_config(**({"data_source": args.source} if args.source else {}))
    models = args.models or discover_models(predictions_dir(config))
    if args.multi:
        evaluate_multiclass(config, models, args.name)
    else:
        evaluate_binary(config, models, args.reference or config["eval"]["reference_model"], args.name, not args.no_bootstrap)
    print(f"Rapport écrit dans {config['paths']['reports']}")


if __name__ == "__main__":
    main()
