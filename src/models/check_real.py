"""Diagnostic « données réelles » de M3 : dit ce qui marche, ce qui manque et la commande pour le corriger.

    python -m src.models.check_real              # diagnostic seul (rien n'est modifié)
    python -m src.models.check_real --run        # diagnostic puis embeddings factices + entraînement MAE
    python -m src.models.check_real --run --seeds 42 --epochs 5     # essai rapide
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.models.embeddings import embedding_path, export_dummy_embeddings, resolve_encoder_name
from src.utils.config import load_config
from src.utils.m3_config import PROJECT_ROOT, load_m3_config

OK, WARN, FAIL = "[OK]  ", "[ATTN]", "[KO]  "


class Report:
    def __init__(self):
        self.lines: list[tuple[str, str, str]] = []

    def add(self, level: str, message: str, fix: str = "") -> None:
        self.lines.append((level, message, fix))

    @property
    def blocking(self) -> bool:
        return any(level == FAIL for level, _, _ in self.lines)

    def print(self) -> None:
        for level, message, fix in self.lines:
            print(f"{level} {message}")
            if fix:
                print(f"         -> {fix}")


def diagnose(config: dict) -> Report:
    report = Report()
    data_cfg = load_config()
    processed, raw = data_cfg["paths"]["processed"], data_cfg["paths"]["raw"]
    raw_dir = raw / data_cfg.get("raw_subdir", "GeneratedLabelledFlows/TrafficLabelling")

    # 1. données de M4
    csvs = list(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    splits = {s: processed / f"{s}.parquet" for s in ("train", "val", "test")}
    missing = [s for s, p in splits.items() if not p.exists()]
    if missing:
        if len(csvs) < 8:
            report.add(FAIL, f"Splits réels absents ({', '.join(missing)}) et CSV bruts incomplets ({len(csvs)}/8).",
                       f"Télécharger GeneratedLabelledFlows.zip (CIC-IDS2017), extraire les 8 CSV dans {raw_dir}")
        report.add(FAIL, f"Splits réels absents : {', '.join(missing)}.",
                   "python -m src.data.build --force   (puis folds, p2, relabel, redundancy, verify_final : voir README)")
        return report
    report.add(OK, "train/val/test.parquet présents.")

    for name in ("features.json", "scaler.joblib"):
        if not (PROJECT_ROOT / "models" / name).exists():
            report.add(FAIL if name == "features.json" else WARN, f"models/{name} absent.", "python -m src.data.build --force")

    # 2. schéma et labels (lecture par colonnes, sans charger les 69 features)
    from src.data.schema import validate_schema  # noqa: F401  (import tôt : échoue clairement si le dépôt est incomplet)

    stats = {}
    for split, path in splits.items():
        meta = pq.ParquetFile(path)
        columns = ["flow_id", "label_bin", "label_multi", "day", "ts_end"]
        absent = [c for c in columns if c not in meta.schema_arrow.names]
        if absent:
            report.add(FAIL, f"{split}.parquet : colonnes manquantes {absent}.", "Régénérer avec python -m src.data.build --force")
            return report
        frame = pd.read_parquet(path, columns=columns)
        stats[split] = frame
        if frame["flow_id"].duplicated().any():
            report.add(FAIL, f"{split} : flow_id dupliqués.", "Prévenir M4 (le schéma impose des flow_id uniques).")
        if not frame["ts_end"].is_monotonic_increasing:
            report.add(WARN, f"{split} : non trié par ts_end (M3 retrie par jour et ts_end, sans conséquence).")
        n_attack = int(frame["label_bin"].sum())
        report.add(OK, f"{split} : {len(frame):,} flux, {n_attack:,} attaques ({n_attack / max(len(frame), 1):.1%}), jours : {sorted(frame['day'].unique())}.")

    train, val, test = stats["train"], stats["val"], stats["test"]
    if (train["label_bin"] == 0).sum() == 0:
        report.add(FAIL, "Aucun flux bénin dans le train : le MAE ne peut pas apprendre.", "Revoir le split avec M4.")
    if (val["label_bin"] == 0).sum() == 0:
        report.add(FAIL, "Aucun flux bénin en validation : le seuil ne peut pas être fixé.", "Revoir le split avec M4.")
    if val["label_bin"].sum() == 0:
        report.add(WARN, "Aucune attaque en validation : PR-AUC/ROC-AUC de validation indéfinis, seuil = quantile 99 % du bénin (méthode benign_quantile, pas max_f1).",
                   "Normal avec le split V1 du guide (attaques du matin 100 % en train). À discuter avec M4 (split V2).")
    if test["label_bin"].sum() == 0 or (test["label_bin"] == 0).sum() == 0:
        report.add(FAIL, "Le test doit contenir bénin ET attaques.", "Revoir le split avec M4.")
    unseen = sorted(set(test.loc[test["label_bin"] == 1, "label_multi"]) - set(train.loc[train["label_bin"] == 1, "label_multi"]))
    if unseen:
        report.add(WARN, f"Attaques du test jamais vues au train : {unseen}. Normal pour un détecteur auto-supervisé (entraîné sur le bénin), mais à annoncer.")

    # 3. embeddings
    encoder = resolve_encoder_name(dict(config, data_source="real"))
    base = config["paths"]["embeddings"]
    if encoder.startswith("dummy"):
        report.add(WARN, "Encodeur factice (R1) : résultats de développement, NON publiables.",
                   "Quand M1 livre : save_embeddings(...) dans data/processed/embeddings/egraphsage/, puis --encoder egraphsage")
    for split in ("train", "val", "test"):
        if not embedding_path(base, encoder, split).exists():
            report.add(WARN, f"Embeddings « {encoder} » absents pour {split}.", "python -m src.models.embeddings --dummy --source real   (ou --run)")
            break
    else:
        report.add(OK, f"Embeddings « {encoder} » présents.")

    # 4. matériel
    try:
        import torch

        device = "GPU CUDA" if torch.cuda.is_available() else "CPU"
        report.add(OK, f"PyTorch {torch.__version__} sur {device}.")
        if device == "CPU":
            report.add(WARN, "Sur CPU, compter ~15 min par graine (20 époques) sur les données complètes.",
                       "Essai rapide : --seeds 42 --epochs 5 ; entraînement complet ensuite.")
    except ImportError:
        report.add(FAIL, "PyTorch non installé.", "python -m pip install -r requirements.txt")
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
    if free_gb < 5:
        report.add(WARN, f"Seulement {free_gb:.1f} Go libres sur le disque.")

    # 5. Zeek (facultatif)
    zeek = config["zeek"]
    clean = data_cfg["paths"]["interim"] / "clean.parquet"
    report.add(OK if clean.exists() else WARN, "clean.parquet (vérité terrain pour le transfert de labels) " + ("présent." if clean.exists() else "absent."),
               "" if clean.exists() else "python -m src.data.build --force")
    report.add(OK if Path(zeek["pcap"]).exists() else WARN, f"PCAP {Path(zeek['pcap']).name} " + ("présent." if Path(zeek["pcap"]).exists() else "absent (démo Zeek facultative)."),
               "" if Path(zeek["pcap"]).exists() else "Télécharger le PCAP du jour choisi (CIC-IDS2017) dans data/zeek/")
    report.add(OK if shutil.which("zeek") else WARN, "Zeek " + ("installé." if shutil.which("zeek") else "introuvable."),
               "" if shutil.which("zeek") else "WSL2 : sudo apt install zeek (ou Docker zeek/zeek)")
    if not (config["paths"]["checkpoints"] / "zeek_rf.joblib").exists():
        report.add(WARN, "Modèle RF réduit Zeek absent.", "python -m src.zeek.feature_cost --source real")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="Lancer embeddings factices + MAE si le diagnostic est OK.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config = load_m3_config()
    config["data_source"] = "real"
    report = diagnose(config)
    report.print()
    if report.blocking:
        print("\nBloqué : appliquer les corrections [KO] ci-dessus puis relancer.")
        return 1
    if not args.run:
        print("\nPrêt. Lancer : python -m src.models.check_real --run")
        return 0

    from src.models import ssl_train

    encoder = resolve_encoder_name(config)
    if encoder.startswith("dummy") and not embedding_path(config["paths"]["embeddings"], encoder, "test").exists():
        print("\n== Embeddings factices ==")
        export_dummy_embeddings(config)
    print("\n== Entraînement MAE ==")
    argv = ["ssl_train", "--source", "real", "--encoder", encoder]
    if args.seeds:
        argv += ["--seeds", *map(str, args.seeds)]
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    sys.argv = argv
    ssl_train.main()
    print("\nTerminé. Dashboard : python -m streamlit run app/streamlit_app.py  (source « Réel (test) »)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
