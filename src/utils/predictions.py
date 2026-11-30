"""Format commun des prédictions (guide, section 7) : lecture, écriture, validation."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import PREDICTION_COLUMNS


def make_predictions(
    flow_id,
    y_true,
    score,
    recon_error=None,
    threshold: float | None = None,
    y_pred=None,
    seed: int = 0,
) -> pd.DataFrame:
    """Construit un DataFrame au format commun.

    `y_pred` est déduit de `score >= threshold` si non fourni.
    `y_true = -1` signifie « label inconnu » (démo Zeek sans label).
    """
    score = np.asarray(score, dtype=np.float32)
    if y_pred is None:
        if threshold is None:
            raise ValueError("Fournir y_pred ou threshold.")
        y_pred = (score >= threshold).astype(np.int8)
    frame = pd.DataFrame(
        {
            "flow_id": pd.Series(flow_id, dtype="string").astype(object),
            "y_true": np.asarray(y_true, dtype=np.int8),
            "y_pred": np.asarray(y_pred, dtype=np.int8),
            "score": score,
            "recon_error": (
                np.full(len(score), np.nan, dtype=np.float32)
                if recon_error is None
                else np.asarray(recon_error, dtype=np.float32)
            ),
            "seed": np.full(len(score), seed, dtype=np.int32),
        }
    )
    validate_predictions(frame)
    return frame


def validate_predictions(frame: pd.DataFrame) -> None:
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonnes de prédictions manquantes : {missing}")
    if frame["score"].isna().any():
        raise ValueError("score contient des NaN.")
    if not set(frame["y_pred"].unique()) <= {0, 1}:
        raise ValueError("y_pred doit valoir 0 ou 1.")
    if not set(frame["y_true"].unique()) <= {-1, 0, 1}:
        raise ValueError("y_true doit valoir 0, 1 (ou -1 si inconnu).")
    if frame.duplicated(["flow_id", "seed"]).any():
        raise ValueError("Couples (flow_id, seed) dupliqués.")


def write_predictions(frame: pd.DataFrame, path: str | Path) -> Path:
    validate_predictions(frame)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[PREDICTION_COLUMNS].to_parquet(path, index=False)
    return path


def read_predictions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    validate_predictions(frame)
    return frame[PREDICTION_COLUMNS]


def write_multiclass_predictions(frame: pd.DataFrame, path: str | Path) -> Path:
    """Prédictions multiclasses : flow_id, y_true, y_pred (noms de classes), seed. Fichiers `<modèle>_multi.parquet`."""
    missing = [c for c in ("flow_id", "y_true", "y_pred", "seed") if c not in frame.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[["flow_id", "y_true", "y_pred", "seed"]].to_parquet(path, index=False)
    return path


def log_timing(directory: str | Path, model: str, seed: int, train_s: float, infer_s: float) -> None:
    """Journalise les temps d'entraînement et d'inférence (guide 5.5) dans <dossier>/_timings.json."""
    import json

    path = Path(directory) / "_timings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault(model, {})[str(seed)] = {"train_s": round(float(train_s), 3), "infer_s": round(float(infer_s), 3)}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
