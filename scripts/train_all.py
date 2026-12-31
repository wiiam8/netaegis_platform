"""Entraîne tous les modèles du projet et refait tous les rapports, dans le bon ordre.

    python -m scripts.train_all --list                    # toutes les étapes, dans l'ordre
    python -m scripts.train_all --quick                   # vérifie toute la chaîne sur données factices/synthétiques (quelques minutes)
    python -m scripts.train_all                           # tout, sur les vraies données (long : voir --list)
    python -m scripts.train_all --only xgb_v3 rf          # certaines étapes seulement
    python -m scripts.train_all --from egraphsage_mlp_feat --skip data_p2
    python -m scripts.train_all --dry-run                 # affiche les commandes sans rien lancer

Chaque étape écrit son état dans `logs/train_all/state.json` : une étape terminée est sautée au relancement
(`--force` pour tout refaire). Les journaux sont dans `logs/train_all/<étape>.log`. Le script s'arrête à la
première erreur (`--keep-going` pour continuer).

Le mode `--quick` n'utilise que des données factices : il prouve que la chaîne tourne, pas que les résultats sont bons.
Il sauvegarde puis restaure les dossiers de sortie, pour ne jamais écraser de vrais résultats.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "train_all"
PY = sys.executable
CIC_DIR = "data/raw/GeneratedLabelledFlows/TrafficLabelling"


@dataclass
class Step:
    id: str
    group: str
    title: str
    cmd: list[str]
    duration: str
    needs: tuple[str, ...] = ()          # fichiers / dossiers qui doivent exister (mode réel)
    produces: str = ""
    quick: list[str] | None = None       # commande du mode --quick (None = pas de version rapide)
    tested: str = "réel non testé"       # ce qui a été vérifié avant livraison
    optional: bool = False
    notes: str = ""
    extra: dict = field(default_factory=dict)


def m(module: str, *args: str) -> list[str]:
    return [PY, "-m", module, *args]


def script(path: str, *args: str) -> list[str]:
    return [PY, f"scripts/{path}", *args]


STEPS: list[Step] = [
    # ------------------------------------------------------------------ données (M4)
    Step("data_build", "1. Données V3 (M4)", "Nettoyage, horodatages, split V2, scaler, fuite", m("src.data.build"), "plusieurs minutes à 1 h",
         (CIC_DIR,), "data/processed/", notes="Ne pas utiliser --force sur une première génération."),
    Step("data_relabel", "1. Données V3 (M4)", "Audit des labels", m("src.data.relabel"), "minutes", (CIC_DIR,), "data/processed/label_audit.parquet"),
    Step("data_labels_v2", "1. Données V3 (M4)", "labels_v2.parquet (requis par la construction V3)", m("src.data.labels_v2"), "minutes", (), "data/processed/labels_v2.parquet"),
    Step("data_split_v3", "1. Données V3 (M4)", "Split V3, scaler_v3.joblib, rapport", m("src.data.split_v3"), "minutes à 1 h", (), "data/processed_v3/ + models/scaler_v3.joblib"),
    Step("data_p2", "1. Données V3 (M4)", "Plis P2 (seulement pour l'expérience E5)", m("src.data.p2"), "minutes", (), "data/processed/p2*", optional=True),
    Step("check_real", "1. Données V3 (M4)", "Contrôle : le dépôt voit les bonnes données", m("src.models.check_real"), "secondes", (), "", notes="Doit n'afficher que [OK]."),
    # ------------------------------------------------------------------ modèles classiques (M4)
    Step("xgb_v3", "2. Modèles classiques (M4)", "XGBoost binaire V3 (b0, v2a, v2b)", m("src.models.xgb_v3"), "1 à plusieurs heures", ("data/processed_v3",),
         "predictions/xgboost/, models/", notes="Reprenable : relancer continue là où ça s'est arrêté."),
    Step("rf", "2. Modèles classiques (M4)", "Random Forest binaire V3 (recherche, OOF, 5 graines)", m("src.models.rf"), "plusieurs heures", ("data/processed_v3",), "predictions/rf/"),
    Step("multi_xgb", "2. Modèles classiques (M4)", "Multiclasse XGBoost", m("src.models.multiclass", "train", "xgboost"), "plusieurs heures", ("data/processed_v3",), "predictions/"),
    Step("multi_rf", "2. Modèles classiques (M4)", "Multiclasse Random Forest", m("src.models.multiclass", "train", "rf"), "plusieurs heures", ("data/processed_v3",), "predictions/"),
    Step("multi_eval", "2. Modèles classiques (M4)", "Évaluation multiclasse", m("src.models.multiclass", "evaluate"), "minutes", ("data/processed_v3",), "reports/multiclass_v3.md"),
    # ------------------------------------------------------------------ E-GraphSAGE (M1)
    Step("egraphsage_mlp_feat", "3. E-GraphSAGE (M1)", "Modèle principal : tête MLP + features de flux (graphe des hôtes)",
         m("src.models.train_egraphsage", "--head", "mlp_feat", "--tag", "mlp_feat_det_v3", "--out", "predictions/e_graphsage"), "plusieurs heures (5 graines)",
         ("data/processed_v3",), "predictions/e_graphsage/mlp_feat_det_v3_seed*.parquet",
         tested="non testé (le train factice est 100 %% bénin : le script d'équipe ne peut pas s'y entraîner)"),
    Step("egraphsage_mlp_only", "3. E-GraphSAGE (M1)", "Ablation : MLP sans graphe",
         m("src.models.train_egraphsage", "--head", "mlp_only", "--tag", "mlp_only_det_v3", "--out", "predictions/e_graphsage"), "plusieurs heures",
         ("data/processed_v3",), "predictions/e_graphsage/mlp_only_det_v3_seed*.parquet",
         tested="non testé (le train factice est 100 %% bénin : le script d'équipe ne peut pas s'y entraîner)"),
    Step("egraphsage_e6_B1", "3. E-GraphSAGE (M1)", "Ablation E6 : graphe IP+port (remappage 0)",
         m("src.models.train_egraphsage", "--head", "mlp_feat", "--node-mode", "ip_port", "--remap-seed", "0", "--tag", "e6_B1_det_v3", "--out", "predictions/e_graphsage"),
         "plusieurs heures", ("data/processed_v3",), "predictions/e_graphsage/e6_B1_det_v3_seed*.parquet", optional=True,
         notes="Options reconstituées à partir de scripts/e6_table.py : à confirmer avec M1."),
    Step("egraphsage_linear", "3. E-GraphSAGE (M1)", "Version de l'article : tête linéaire",
         m("src.models.train_egraphsage", "--out", "predictions/e_graphsage"), "plusieurs heures", ("data/processed_v3",),
         "predictions/e_graphsage/e_graphsage_seed*.parquet, models/e_graphsage_seed*.pt",
         notes="Produit aussi models/e_graphsage_seed*.pt, nécessaire à M3."),
    # ------------------------------------------------------------------ GNN comparatifs (M2)
    Step("m2_baselines", "4. GNN comparatifs (M2)", "GraphSAGE, GAT, GCN binaires (5 graines)",
         script("run_m2_gnn_baselines.py", "--out-dir", "predictions/sage_gat_gcn"), "plusieurs heures", ("data/processed_v3",),
         "predictions/sage_gat_gcn/*_det_v3_seed*.parquet",
         quick=script("run_m2_gnn_baselines.py", "--source", "fake", "--seeds", "42", "--convs", "sage", "gcn", "--epochs", "1", "--out-dir", "data/interim/quick_predictions"),
         tested="rapide testé"),
    Step("m2_multiclass", "4. GNN comparatifs (M2)", "GCN multiclasse (11 classes)", script("run_m2_gnn_multiclass.py"), "plusieurs heures",
         ("data/processed_v3",), "predictions/gnn_multiclass/", optional=True),
    Step("m2_handoff", "4. GNN comparatifs (M2)", "Zip de transmission vers M3", script("make_handoff_m3.py"), "secondes", ("predictions/sage_gat_gcn",), "handoff_m2_det.zip",
         notes="Ne pas commiter ce zip."),
    Step("m2_bootstrap", "4. GNN comparatifs (M2)", "Bootstrap apparié (E1/E3)", script("run_m2_paired_bootstrap.py"), "minutes", ("predictions",), "reports/m2_*"),
    Step("m2_perf_time", "4. GNN comparatifs (M2)", "Performance par jour (E4)", script("run_m2_perf_over_time.py"), "minutes", ("predictions",), "reports/m2_perf_par_jour.csv"),
    Step("m2_fpr_day", "4. GNN comparatifs (M2)", "TPR par jour à FPR 1 %", script("run_m2_fixed_fpr_per_day.py"), "minutes", ("predictions",), "reports/m2_tpr_fpr_fixe_par_jour.csv"),
    Step("m2_report", "4. GNN comparatifs (M2)", "Rapport M2", script("run_m2_report.py"), "minutes", ("predictions",), "reports/m2_report_v3.md"),
    # ------------------------------------------------------------------ M3 (auto-supervisé)
    Step("m3_gnn_train", "5. M3 : MAE auto-supervisé", "Entraîne l'E-GraphSAGE de M3 (point de contrôle pour les embeddings)",
         m("src.models.gnn_train", "--model", "e_graphsage", "--seeds", "42"), "30 min à quelques heures", ("data/processed_v3",), "models/exp/e_graphsage_bin_seed42.pt",
         quick=m("src.models.gnn_train", "--model", "e_graphsage", "--source", "synthetic", "--seeds", "42", "--epochs", "1"), tested="rapide testé"),
    Step("m3_embeddings", "5. M3 : MAE auto-supervisé", "Exporte les embeddings d'E-GraphSAGE", m("src.models.export_embeddings", "--model", "e_graphsage"), "minutes",
         ("models/exp/e_graphsage_bin_seed42.pt",), "data/processed/embeddings/egraphsage/",
         quick=m("src.models.export_embeddings", "--source", "synthetic", "--model", "e_graphsage"), tested="rapide testé"),
    Step("m3_ssl", "5. M3 : MAE auto-supervisé", "Entraîne le MAE (règle R1 : bénins du train seulement)", m("src.models.ssl_train", "--source", "real", "--encoder", "egraphsage"), "minutes à 1 h",
         ("data/processed/embeddings/egraphsage",), "reports/m3/",
         quick=m("src.models.ssl_train", "--source", "synthetic", "--encoder", "egraphsage_synthetic", "--epochs", "1", "--seeds", "42"), tested="rapide testé"),
    # ------------------------------------------------------------------ NetAegis
    Step("netaegis_cic", "6. Plateforme NetAegis", "Entraîne la plateforme sur CIC-IDS2017 (XGBoost + anomalies + GNN)",
         m("netaegis.ml.train", "--source", "cic", "--csv-dir", CIC_DIR), "30 min à plusieurs heures", (CIC_DIR,), "models/netaegis/",
         quick=m("netaegis.ml.train", "--source", "sim", "--no-gnn", "--out", "data/interim/quick_netaegis"), tested="rapide testé",
         notes="Remplace les modèles de démonstration. Ajouter --no-gnn pour aller plus vite."),
    # ------------------------------------------------------------------ expériences du projet complet
    Step("exp_all", "7. Expériences E1 à E7, explications, robustesse", "Expériences E1 à E7 (source réelle)", m("src.experiments.run", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "--source", "real"),
         "plusieurs heures", ("data/processed_v3",), "reports/experiments/",
         quick=m("src.experiments.run", "e1", "e3", "e4", "--source", "synthetic", "--quick"), tested="rapide testé"),
    Step("exp_shap", "7. Expériences E1 à E7, explications, robustesse", "SHAP (XGBoost, multiclasse)", m("src.explain.shap_analysis", "--model", "xgboost", "--task", "multi", "--source", "real"),
         "minutes", ("data/processed_v3",), "reports/experiments/shap_*",
         quick=m("src.explain.shap_analysis", "--model", "xgboost", "--task", "multi", "--source", "synthetic"), tested="rapide testé"),
    Step("exp_gnnexplainer", "7. Expériences E1 à E7, explications, robustesse", "GNNExplainer", m("src.explain.gnn_explainer", "--source", "real"), "minutes",
         ("data/processed_v3",), "reports/experiments/gnn_explainer_validation.md",
         quick=m("src.explain.gnn_explainer", "--source", "synthetic"), tested="rapide testé"),
    Step("exp_robustness", "7. Expériences E1 à E7, explications, robustesse", "Robustesse", m("src.eval.robustness", "--source", "real"), "minutes", ("data/processed_v3",),
         "reports/experiments/robustness.md", quick=m("src.eval.robustness", "--source", "synthetic"), tested="rapide testé"),
    # ------------------------------------------------------------------ bilan
    Step("leaderboard", "8. Bilan", "Tableau comparatif de toutes les prédictions", m("scripts.predictions_leaderboard"), "secondes", ("predictions",),
         "reports/predictions_leaderboard.md", tested="testé sur les 30 fichiers reçus"),
    Step("tests", "8. Bilan", "Suite de tests complète", m("pytest", "-q"), "1 minute", (), "", tested="testé"),
]
BY_ID = {s.id: s for s in STEPS}

# dossiers de sortie sauvegardés puis restaurés par --quick
QUICK_GUARD = ["reports/experiments", "reports/m3", "models/exp", "models/m3", "data/interim", "data/processed/explanations.json",
               "data/platform", "logs/train_all"]
QUICK_PRE = [m("src.data.fake"), m("src.data.synthetic")]


def load_state() -> dict:
    f = LOG_DIR / "state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def save_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def fmt(cmd: list[str]) -> str:
    shown = ["python" if c == PY else c for c in cmd]
    return " ".join(shown)


def run(cmd: list[str], log: Path | None, env: dict | None = None) -> int:
    e = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1", **(env or {})}
    if log is None:
        return subprocess.call(cmd, cwd=ROOT, env=e)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"$ {fmt(cmd)}\n\n")
        fh.flush()
        return subprocess.call(cmd, cwd=ROOT, env=e, stdout=fh, stderr=subprocess.STDOUT)


def list_steps() -> None:
    group = None
    for i, s in enumerate(STEPS, 1):
        if s.group != group:
            group = s.group
            print(f"\n== {group}")
        flag = "optionnelle" if s.optional else "          "
        quick = "quick" if s.quick else "     "
        print(f"{i:2d}. {s.id:20s} {flag} [{quick}] {s.duration:28s} {s.title}")
        if s.notes:
            print(f"      note : {s.notes}")
    print("\n[quick] = existe en mode --quick (données factices). Voir docs/ENTRAINER_TOUT.md.")


def select(args) -> list[Step]:
    steps = STEPS
    if args.only:
        unknown = [x for x in args.only if x not in BY_ID]
        if unknown:
            sys.exit(f"Étapes inconnues : {unknown}. Voir --list.")
        steps = [s for s in steps if s.id in args.only]
    if args.start:
        ids = [s.id for s in steps]
        if args.start not in ids:
            sys.exit(f"--from {args.start} : étape inconnue ou exclue.")
        steps = steps[ids.index(args.start):]
    if args.skip:
        steps = [s for s in steps if s.id not in args.skip]
    if not args.with_optional and not args.only:
        steps = [s for s in steps if not s.optional]
    return steps


def missing_inputs(step: Step) -> list[str]:
    return [p for p in step.needs if not (ROOT / p).exists()]


def snapshot(tmp: Path) -> None:
    for rel in QUICK_GUARD:
        src = ROOT / rel
        if src.exists():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)


def restore(tmp: Path) -> None:
    for rel in QUICK_GUARD:
        cur, back = ROOT / rel, tmp / rel
        if rel == "logs/train_all":
            continue                       # on garde les journaux du --quick
        if cur.exists():
            shutil.rmtree(cur) if cur.is_dir() else cur.unlink()
        if back.exists():
            cur.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(back, cur) if back.is_dir() else shutil.copy2(back, cur)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="liste les étapes et quitte")
    ap.add_argument("--quick", action="store_true", help="essai de toute la chaîne sur données factices/synthétiques")
    ap.add_argument("--only", nargs="+", help="seulement ces étapes")
    ap.add_argument("--skip", nargs="+", default=[], help="sauter ces étapes")
    ap.add_argument("--from", dest="start", help="commencer à cette étape")
    ap.add_argument("--with-optional", action="store_true", help="inclure les étapes optionnelles")
    ap.add_argument("--force", action="store_true", help="refaire même les étapes déjà terminées")
    ap.add_argument("--keep-going", action="store_true", help="continuer après une erreur")
    ap.add_argument("--dry-run", action="store_true", help="afficher les commandes sans les lancer")
    args = ap.parse_args()

    if args.list:
        list_steps()
        return 0
    steps = select(args)
    if args.quick:
        steps = [s for s in steps if s.quick is not None]
        print(f"Mode rapide : {len(steps)} étapes sur données factices. Les dossiers de sortie sont sauvegardés puis restaurés.")
    if not steps:
        print("Aucune étape à lancer.")
        return 0

    state = {} if args.quick else load_state()
    tmp = None
    if args.quick and not args.dry_run:
        tmp = Path(tempfile.mkdtemp(prefix="train_all_guard_"))
        snapshot(tmp)
    results = []
    t_all = time.time()
    try:
        if args.quick and not args.dry_run:
            for pre in QUICK_PRE:
                print(f"[préparation] {fmt(pre)}")
                if run(pre, LOG_DIR / "quick_prepare.log") != 0:
                    print("   ÉCHEC de la préparation, voir logs/train_all/quick_prepare.log")
                    return 1
        for s in steps:
            cmd = s.quick if args.quick else s.cmd
            head = f"[{s.id}] {s.title}"
            if not args.quick and not args.force and state.get(s.id, {}).get("status") == "ok":
                print(f"{head} : déjà fait (--force pour refaire)")
                results.append((s.id, "déjà fait", 0))
                continue
            if args.dry_run:
                print(f"{head}\n    {fmt(cmd)}")
                continue
            if not args.quick:
                lack = missing_inputs(s)
                if lack:
                    print(f"{head} : IMPOSSIBLE, il manque {lack}. Voir docs/ENTRAINER_TOUT.md.")
                    results.append((s.id, "manque " + ", ".join(lack), 1))
                    if not args.keep_going:
                        break
                    continue
            print(f"{head} ... ", end="", flush=True)
            t0 = time.time()
            code = run(cmd, LOG_DIR / f"{'quick_' if args.quick else ''}{s.id}.log")
            dt = time.time() - t0
            status = "ok" if code == 0 else "ÉCHEC"
            print(f"{status} ({dt:.0f} s)" + ("" if code == 0 else f"  -> logs/train_all/{'quick_' if args.quick else ''}{s.id}.log"))
            results.append((s.id, status, code))
            if not args.quick:
                state[s.id] = {"status": "ok" if code == 0 else "failed", "seconds": round(dt), "date": time.strftime("%Y-%m-%d %H:%M")}
                save_state(state)
            if code != 0 and not args.keep_going:
                break
    finally:
        if tmp is not None:
            restore(tmp)
            shutil.rmtree(tmp, ignore_errors=True)
    bad = [r for r in results if r[1] not in ("ok", "déjà fait")]
    if not args.dry_run:
        print(f"\nTerminé en {time.time() - t_all:.0f} s : {len(results) - len(bad)} réussies, {len(bad)} en échec ou impossibles.")
        for r in bad:
            print(f"  - {r[0]} : {r[1]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
