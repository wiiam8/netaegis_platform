"""Prétraitement des features : nettoyage, log1p signé, standardisation (paramètres appris sur le train uniquement)."""

import numpy as np
import pandas as pd

from netaegis.schema import FEATURES


def clean(df: pd.DataFrame) -> np.ndarray:
    """DataFrame de flux -> matrice float64 [n, 69] sans NaN/inf (les colonnes absentes sont remplies de 0)."""
    cols = {f: (pd.to_numeric(df[f], errors="coerce").to_numpy(np.float64) if f in df.columns else np.zeros(len(df))) for f in FEATURES}
    x = np.column_stack([cols[f] for f in FEATURES])
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def slog(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class Prep:
    def __init__(self):
        self.mean = np.zeros(len(FEATURES))
        self.scale = np.ones(len(FEATURES))

    def fit(self, df: pd.DataFrame) -> "Prep":
        z = slog(clean(df))
        self.mean, self.scale = z.mean(0), z.std(0)
        self.scale[self.scale < 1e-9] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return ((slog(clean(df)) - self.mean) / self.scale).astype(np.float32)
