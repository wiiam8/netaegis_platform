"""Accès aux flux (réels ou factices) pour M3, sans chemin en dur."""

import numpy as np
import pandas as pd

from src.data.schema import ID_COLS, META_COLS, TARGET_COLS
from src.utils.config import load_config

_NON_FEATURES = set(ID_COLS + TARGET_COLS + META_COLS)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Règle n°1 : features = toutes les colonnes numériques hors ID/cibles/méta."""
    return [
        c
        for c in frame.columns
        if c not in _NON_FEATURES and pd.api.types.is_numeric_dtype(frame[c].dtype)
    ]


def load_flows(split: str, source: str = "synthetic", columns: list[str] | None = None) -> pd.DataFrame:
    """Charge un split (`train`, `val`, `test`) trié par (day, ts_end).

    source="fake" : data/interim/fake_flows.parquet (python -m src.data.fake).
    source="real" : data/processed/<split>.parquet via src.data.access.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError("split doit être train, val ou test.")
    if source == "real":
        from src.data.access import load_split

        frame = load_split(split, columns)
    elif source in {"fake", "synthetic"}:
        path = load_config()["paths"]["interim"] / ("fake_flows.parquet" if source == "fake" else "synthetic_flows.parquet")
        if not path.exists():
            module = "src.data.fake" if source == "fake" else "src.data.synthetic"
            raise FileNotFoundError(f"{path} absent : lancer `python -m {module}`.")
        frame = pd.read_parquet(path)
        frame = frame[frame["split"].astype(str) == split]
        if columns is not None:
            frame = frame[list(columns)]
    else:
        raise ValueError("source doit être 'fake', 'synthetic' ou 'real'.")
    sort_keys = [c for c in ("day", "ts_end") if c in frame.columns]
    if sort_keys:
        frame = frame.sort_values(sort_keys, kind="stable")
    return frame.reset_index(drop=True)


def safe_float32(matrix: np.ndarray) -> np.ndarray:
    """float32 sans NaN/inf (le schéma les interdit déjà ; garde-fou)."""
    return np.nan_to_num(np.asarray(matrix, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
