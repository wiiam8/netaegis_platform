"""Accès aux données du dashboard (fichiers uniquement : flux + prédictions au format commun)."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.flows import feature_columns, load_flows
from src.models.ssl_metrics import fpr_at_tpr, recall_per_class
from src.utils.m3_config import load_m3_config
from src.utils.predictions import read_predictions

FLOW_COLUMNS = ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", "day", "label_multi", "label_bin"]
SOURCES = ("Synthétique", "Factice", "Réel (test)", "Démo Zeek")


@dataclass(frozen=True)
class Source:
    name: str
    flows_path: Path | None       # None : lu via load_flows
    predictions: dict             # modèle -> chemin
    data_source: str | None       # "fake" | "real" | None (Zeek)


def discover(name: str, config: dict | None = None) -> Source:
    config = config or load_m3_config()
    if name == "Démo Zeek":
        demo = config["paths"]["zeek"] / "demo"
        preds = {"rf_reduit_zeek": demo / "predictions.parquet"} if (demo / "predictions.parquet").exists() else {}
        return Source(name, demo / "flows.parquet", preds, None)
    kind = {"Factice": "fake", "Synthétique": "synthetic"}.get(name, "real")
    pred_dir = config["paths"]["predictions"] if kind == "real" else config["paths"]["fake_predictions"].parent / f"{kind}_predictions"
    preds = {p.stem.removesuffix("_test"): p for p in sorted(Path(pred_dir).glob("*_test.parquet"))}
    team_root = config["paths"].get("team_predictions")
    if kind == "real" and team_root and Path(team_root).is_dir():
        preds.update(discover_team_predictions(Path(team_root)))
    return Source(name, None, preds, kind)


_SEED_FILE = re.compile(r"^(?P<tag>.+)_seed\d+\.parquet$")


def discover_team_predictions(root: Path) -> dict:
    """Prédictions de l'équipe : `predictions/<dossier>/<tag>_seed<N>.parquet` (une graine par fichier).

    Renvoie « <dossier>/<tag> » -> chemin sans suffixe ; `load_model_predictions` réunit alors les graines."""
    found = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        tags = sorted({m["tag"] for f in sub.glob("*_seed*.parquet") if (m := _SEED_FILE.match(f.name))})
        found.update({f"{sub.name}/{tag}": sub / tag for tag in tags})
    return found


def load_flow_table(source: Source) -> pd.DataFrame:
    if source.flows_path is not None:
        if not source.flows_path.exists():
            raise FileNotFoundError(f"{source.flows_path} absent : lancer `python -m src.zeek.demo_batch`.")
        return pd.read_parquet(source.flows_path)
    return load_flows("test", source.data_source, FLOW_COLUMNS)


def load_model_predictions(path: Path) -> pd.DataFrame:
    """Un fichier au format commun, ou un préfixe `<tag>` dont on réunit les `<tag>_seed<N>.parquet`."""
    path = Path(path)
    if path.is_file():
        return read_predictions(path)
    files = sorted(path.parent.glob(f"{path.name}_seed*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucune prédiction pour {path}.")
    return pd.concat([read_predictions(f) for f in files], ignore_index=True)


def flow_features(source: Source, flow_id: str) -> pd.Series | None:
    """Features (normalisées) d'un flux, pour l'explication indicative. None pour la démo Zeek."""
    if source.data_source is None:
        return None
    if source.data_source == "real":
        from src.utils.config import load_config

        frame = pd.read_parquet(
            load_config()["paths"]["processed"] / "test.parquet", filters=[("flow_id", "=", flow_id)]
        )
    else:
        frame = load_flows("test", source.data_source)
        frame = frame[frame["flow_id"] == flow_id]
    if frame.empty:
        return None
    return frame.iloc[0][feature_columns(frame)]


def model_metrics(preds: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Métriques par graine (flux labellisés seulement) : PR-AUC, ROC-AUC, FPR@TPR95, F1, recall, FPR."""
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

    rows = []
    for seed, part in preds[preds["y_true"] >= 0].groupby("seed"):
        y, s, p = part["y_true"].to_numpy(), part["score"].to_numpy(), part["y_pred"].to_numpy()
        two = len(np.unique(y)) == 2
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
        rows.append({
            "seed": seed,
            "pr_auc": average_precision_score(y, s) if two else np.nan,
            "roc_auc": roc_auc_score(y, s) if two else np.nan,
            "fpr_at_tpr95": fpr_at_tpr(y, s, 0.95) if two else np.nan,
            "precision": pr, "recall": rc, "f1": f1,
            "fpr": float(p[y == 0].mean()) if (y == 0).any() else np.nan,
        })
    return pd.DataFrame(rows)


def per_class_recall(preds: pd.DataFrame, flows: pd.DataFrame, seed: int | None = None) -> pd.Series:
    merged = preds.merge(flows[["flow_id", "label_multi"]], on="flow_id")
    merged = merged[merged["y_true"] >= 0]
    if seed is not None:
        merged = merged[merged["seed"] == seed]
    return pd.Series(recall_per_class(merged["label_multi"], merged["y_pred"]), name="recall")
