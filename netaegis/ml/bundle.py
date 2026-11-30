"""Paquet de modèles de la plateforme (un seul fichier joblib + checkpoint GNN optionnel)."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import joblib


@dataclass
class Bundle:
    version: str
    trained_on: str                       # 'synthetic-sim' | 'cic-ids2017' | 'custom'
    profile: str                          # '24x7' | 'office'
    created: str
    prep: object
    xgb_bin: object
    xgb_multi: object
    multi_classes: list
    iforest: object
    thresholds: dict                      # {'bin': t, 'anomaly': t, 'operating_points': {...}}
    benign_quantiles: dict = field(default_factory=dict)     # feature -> (p5, p50, p95) sur le bénin d'entraînement
    ref_hist: dict = field(default_factory=dict)             # histogramme de référence des scores (dérive)
    metrics: dict = field(default_factory=dict)
    gnn_path: str | None = None
    ensemble_weight: float = 0.5
    notes: list = field(default_factory=list)

    @property
    def is_demo(self) -> bool:
        return self.trained_on != "cic-ids2017" and self.trained_on != "custom"


class BundleError(RuntimeError):
    """Le fichier de modèles est illisible (version de bibliothèque différente, fichier tronqué ou abîmé)."""


@dataclass
class _XGBBlob:
    """Modèle XGBoost au format UBJSON : lisible par les versions futures de xgboost, contrairement à un pickle du Booster."""
    raw: bytes


def _to_blob(clf):
    return _XGBBlob(bytes(clf.get_booster().save_raw("ubj"))) if hasattr(clf, "get_booster") else clf


def _from_blob(obj):
    if not isinstance(obj, _XGBBlob):
        return obj
    import xgboost as xgb
    clf = xgb.XGBClassifier()
    clf.load_model(bytearray(obj.raw))
    return clf


def save_bundle(b: Bundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    portable = replace(b, xgb_bin=_to_blob(b.xgb_bin), xgb_multi=_to_blob(b.xgb_multi))
    joblib.dump(portable, path, compress=3)
    return path


def load_bundle(path: str | Path) -> Bundle:
    try:
        b = joblib.load(path)
    except Exception as exc:
        raise BundleError(f"Impossible de lire {path} ({type(exc).__name__}: {exc}). Cause probable : versions de xgboost / scikit-learn différentes de celles "
                          "qui ont servi à entraîner. Solution : `python -m netaegis.ml.train --source sim --no-gnn` (quelques minutes) "
                          "ou démarrer avec NETAEGIS_AUTO_TRAIN=1.") from exc
    b.xgb_bin, b.xgb_multi = _from_blob(b.xgb_bin), _from_blob(b.xgb_multi)
    return b
