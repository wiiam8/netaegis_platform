"""Mapping des features communes CIC-IDS2017 / Zeek conn.log (guide M3, tâche 4).

Chaque feature CIC calculable depuis conn.log est déclarée dans COMMON_FEATURES avec son niveau :
  exact  : définition équivalente (à l'unité près) ;
  approx : définition proche, écart connu (voir `note`) ; à vérifier par le coût mesuré.
Les 69 - N autres features (IAT, longueurs min/max/std par paquet, fenêtres TCP, Active/Idle...)
n'existent pas dans conn.log : la démo utilise donc un modèle réduit entraîné sur ces N features.
`python -m src.zeek.features` régénère configs/zeek_mapping.yaml à partir de ce registre.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import yaml

from src.utils.m3_config import PROJECT_ROOT

_PROTO = {"tcp": 6.0, "udp": 17.0, "icmp": 1.0}


def _div(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _count(history: pd.Series, letters: str) -> np.ndarray:
    return history.str.count(f"[{letters}]").to_numpy(dtype=np.float64)


@dataclass(frozen=True)
class Mapped:
    status: str
    unit: str
    formula: str
    note: str
    fn: Callable[[pd.DataFrame], np.ndarray]


def _dur_us(z):
    return z["duration"].to_numpy(np.float64) * 1e6


def _dur_s(z):
    return z["duration"].to_numpy(np.float64)


def _tot_pkts(z):
    return (z["orig_pkts"] + z["resp_pkts"]).to_numpy(np.float64)


def _tot_bytes(z):
    return (z["orig_bytes"] + z["resp_bytes"]).to_numpy(np.float64)


COMMON_FEATURES: dict[str, Mapped] = {
    "Protocol": Mapped("exact", "numéro IANA", "tcp=6, udp=17, icmp=1",
                       "Autres protocoles : 0.", lambda z: z["proto"].map(_PROTO).fillna(0.0).to_numpy(np.float64)),
    "Flow Duration": Mapped("approx", "µs", "duration * 1e6",
                            "Timeouts de CICFlowMeter et de Zeek différents : les connexions longues sont découpées autrement.", _dur_us),
    "Total Fwd Packets": Mapped("exact", "paquets", "orig_pkts", "Fwd = initiateur de la connexion.",
                                lambda z: z["orig_pkts"].to_numpy(np.float64)),
    "Total Backward Packets": Mapped("exact", "paquets", "resp_pkts", "Bwd = répondeur.",
                                     lambda z: z["resp_pkts"].to_numpy(np.float64)),
    "Total Length of Fwd Packets": Mapped("approx", "octets", "orig_bytes",
                                          "Zeek compte la charge utile TCP (numéros de séquence) ; retransmissions comptées différemment.",
                                          lambda z: z["orig_bytes"].to_numpy(np.float64)),
    "Total Length of Bwd Packets": Mapped("approx", "octets", "resp_bytes", "Idem côté répondeur.",
                                          lambda z: z["resp_bytes"].to_numpy(np.float64)),
    "Flow Bytes/s": Mapped("approx", "octets/s", "(orig_bytes+resp_bytes)/duration", "0 si duration = 0 (CIC : inf, supprimé au nettoyage).",
                           lambda z: _div(_tot_bytes(z), _dur_s(z))),
    "Flow Packets/s": Mapped("approx", "paquets/s", "(orig_pkts+resp_pkts)/duration", "0 si duration = 0.",
                             lambda z: _div(_tot_pkts(z), _dur_s(z))),
    "Fwd Packets/s": Mapped("approx", "paquets/s", "orig_pkts/duration", "0 si duration = 0.",
                            lambda z: _div(z["orig_pkts"], _dur_s(z))),
    "Bwd Packets/s": Mapped("approx", "paquets/s", "resp_pkts/duration", "0 si duration = 0.",
                            lambda z: _div(z["resp_pkts"], _dur_s(z))),
    "Avg Fwd Segment Size": Mapped("approx", "octets", "orig_bytes/orig_pkts", "Moyenne de charge utile par paquet Fwd.",
                                   lambda z: _div(z["orig_bytes"], z["orig_pkts"])),
    "Avg Bwd Segment Size": Mapped("approx", "octets", "resp_bytes/resp_pkts", "Moyenne de charge utile par paquet Bwd.",
                                   lambda z: _div(z["resp_bytes"], z["resp_pkts"])),
    "Average Packet Size": Mapped("approx", "octets", "(orig_bytes+resp_bytes)/(orig_pkts+resp_pkts)", "Définition CIC légèrement différente (à vérifier).",
                                  lambda z: _div(_tot_bytes(z), _tot_pkts(z))),
    "Subflow Fwd Packets": Mapped("approx", "paquets", "orig_pkts", "Sous-flux CIC ~ flux entier pour la plupart des flux.",
                                  lambda z: z["orig_pkts"].to_numpy(np.float64)),
    "Subflow Fwd Bytes": Mapped("approx", "octets", "orig_bytes", "Idem.", lambda z: z["orig_bytes"].to_numpy(np.float64)),
    "Subflow Bwd Packets": Mapped("approx", "paquets", "resp_pkts", "Idem.", lambda z: z["resp_pkts"].to_numpy(np.float64)),
    "Subflow Bwd Bytes": Mapped("approx", "octets", "resp_bytes", "Idem.", lambda z: z["resp_bytes"].to_numpy(np.float64)),
    "Fwd Header Length": Mapped("approx", "octets", "orig_ip_bytes - orig_bytes",
                                "Inclut l'en-tête IP ; CIC compte l'en-tête de transport : écart systématique, à vérifier.",
                                lambda z: np.maximum((z["orig_ip_bytes"] - z["orig_bytes"]).to_numpy(np.float64), 0)),
    "Bwd Header Length": Mapped("approx", "octets", "resp_ip_bytes - resp_bytes", "Idem.",
                                lambda z: np.maximum((z["resp_ip_bytes"] - z["resp_bytes"]).to_numpy(np.float64), 0)),
    "FIN Flag Count": Mapped("approx", "paquets", "nombre de F/f dans history", "history ne garde pas chaque paquet répété.", lambda z: _count(z["history"], "Ff")),
    "SYN Flag Count": Mapped("approx", "paquets", "nombre de S/h dans history", "S = SYN, h = SYN-ACK (les deux portent SYN).", lambda z: _count(z["history"], "Sh")),
    "RST Flag Count": Mapped("approx", "paquets", "nombre de R/r dans history", "Idem.", lambda z: _count(z["history"], "Rr")),
    "ACK Flag Count": Mapped("approx", "paquets", "nombre de A/a dans history", "Idem.", lambda z: _count(z["history"], "Aa")),
}


def common_feature_names(min_status: str = "approx") -> list[str]:
    allowed = {"exact"} if min_status == "exact" else {"exact", "approx"}
    return [name for name, spec in COMMON_FEATURES.items() if spec.status in allowed]


def zeek_to_cic_features(conn: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Calcule les features communes (non normalisées, float32) depuis un conn.log normalisé."""
    names = names or common_feature_names()
    out = pd.DataFrame({n: COMMON_FEATURES[n].fn(conn) for n in names}, index=conn.index)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)


def scale_with_train_scaler(raw: pd.DataFrame, scaler, all_features: list[str], method: str = "standard") -> pd.DataFrame:
    """Applique à `raw` les paramètres du scaler de M4 pour les colonnes communes (jamais recalculés)."""
    index = {name: i for i, name in enumerate(all_features)}
    out = raw.copy()
    for name in raw.columns:
        i = index[name]
        values = raw[name].to_numpy(np.float64)
        if method == "log1p_standard":
            values = np.log1p(np.maximum(values, 0.0))
        scale = scaler.scale_[i] if scaler.scale_[i] > 0 else 1.0
        out[name] = ((values - scaler.mean_[i]) / scale).astype(np.float32)
    return out


def load_scaler(root: Path | None = None):
    """Charge models/scaler.joblib et l'ordre des features de M4."""
    import json

    root = root or PROJECT_ROOT
    scaler = joblib.load(root / "models" / "scaler.joblib")
    features = json.loads((root / "models" / "features.json").read_text(encoding="utf-8"))
    return scaler, features


def write_mapping_yaml(path: Path | None = None) -> Path:
    path = path or PROJECT_ROOT / "configs" / "zeek_mapping.yaml"
    document = {
        "source": "Zeek conn.log (JSON) -> features CICFlowMeter (CIC-IDS2017)",
        "direction": "Fwd = initiateur (id.orig_h), Bwd = répondeur (id.resp_h).",
        "features": {
            name: {"status": s.status, "unit": s.unit, "formula": s.formula, "note": s.note}
            for name, s in COMMON_FEATURES.items()
        },
    }
    path.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_mapping_yaml())
