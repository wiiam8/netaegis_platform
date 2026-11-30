"""Lecture des CSV CICFlowMeter (CIC-IDS2017 « GeneratedLabelledFlows/TrafficLabelling », ou toute sortie de CICFlowMeter) -> schéma plateforme.

Gère : espaces dans les noms de colonnes, colonnes en double (« Fwd Header Length.1 »), inf/NaN, doublons, encodage cp1252,
horodatage « 7/7/2017 8:59 » (début du flux, heure locale), labels (« Web Attack \x96 Brute Force » -> « Web Attack - Brute Force »).
Les flux sans label (CSV de production) reçoivent label_multi = « UNKNOWN » et ne servent pas à l'entraînement.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from netaegis.schema import FEATURES

ALIASES = {"Source IP": "src_ip", "Src IP": "src_ip", "Destination IP": "dst_ip", "Dst IP": "dst_ip", "Source Port": "src_port", "Src Port": "src_port",
           "Destination Port": "dst_port", "Dst Port": "dst_port", "Flow ID": "_flow_id", "Timestamp": "_timestamp", "Label": "_label",
           "Fwd Header Length.1": "_dup", "Total Length of Fwd Packet": "Total Length of Fwd Packets", "Total Length of Bwd Packet": "Total Length of Bwd Packets",
           "Packet Length Min": "Min Packet Length", "Packet Length Max": "Max Packet Length", "Subflow Fwd Packet": "Subflow Fwd Packets",
           "Subflow Bwd Packet": "Subflow Bwd Packets", "Fwd Segment Size Avg": "Avg Fwd Segment Size", "Bwd Segment Size Avg": "Avg Bwd Segment Size",
           "Total Fwd Packet": "Total Fwd Packets", "Total Bwd packets": "Total Backward Packets", "Fwd Act Data Pkts": "act_data_pkt_fwd",
           "Fwd Seg Size Min": "min_seg_size_forward", "FWD Init Win Bytes": "Init_Win_bytes_forward", "Bwd Init Win Bytes": "Init_Win_bytes_backward",
           "Total Fwd Packet ": "Total Fwd Packets", "Flow Duration ": "Flow Duration"}


def _norm_label(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.replace("\x96", "-", regex=False).str.replace("�", "-", regex=False).str.replace("–", "-", regex=False)
    s = s.str.replace(r"\s+-\s+", " - ", regex=True).str.replace(r"^Web Attack.*Brute Force$", "Web Attack - Brute Force", regex=True)
    s = s.str.replace(r"^Web Attack.*XSS$", "Web Attack - XSS", regex=True).str.replace(r"^Web Attack.*Sql Injection$", "Web Attack - Sql Injection", regex=True)
    return s.replace({"Benign": "BENIGN", "benign": "BENIGN"})


def _parse_ts(col: pd.Series) -> pd.Series:
    """Parse les dates en ne traitant que les valeurs uniques (CIC : résolution à la minute,
    quelques milliers de valeurs pour des millions de lignes) : format="mixed" ligne par ligne
    est des centaines de fois plus lent."""
    col = col.astype(str).str.strip()
    uniq = pd.Series(col.unique())
    parsed = pd.to_datetime(uniq, errors="coerce", format="mixed", dayfirst=False)
    return col.map(dict(zip(uniq, parsed))).astype("datetime64[ns]")


def parse_cic(df: pd.DataFrame, default_day: str = "unknown") -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={k.strip(): v for k, v in ALIASES.items() if k.strip() in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[[c for c in df.columns if c != "_dup"]]
    missing = [f for f in FEATURES if f not in df.columns]
    if len(missing) > 20:
        raise ValueError(f"Ce fichier ne ressemble pas à une sortie CICFlowMeter : {len(missing)} features absentes (ex. {missing[:4]}).")
    for f in missing:
        df[f] = 0.0
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    ts = _parse_ts(df["_timestamp"]) if "_timestamp" in df else pd.Series(pd.NaT, index=df.index)
    start = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().fillna(0.0).to_numpy() if ts.notna().any() else np.arange(len(df), dtype=float)
    start = np.where(ts.notna().to_numpy(), start, np.nan)
    if np.isnan(start).all():
        start = np.arange(len(df), dtype=float)
    start = np.where(np.isnan(start), np.nanmedian(start), start)
    out = pd.DataFrame({
        "src_ip": df.get("src_ip", pd.Series("0.0.0.0", index=df.index)).fillna("0.0.0.0").astype(str), "dst_ip": df.get("dst_ip", pd.Series("0.0.0.0", index=df.index)).fillna("0.0.0.0").astype(str),
        "src_port": pd.to_numeric(df.get("src_port", 0), errors="coerce").fillna(0).astype(np.int32),
        "dst_port": pd.to_numeric(df.get("dst_port", 0), errors="coerce").fillna(0).astype(np.int32),
        "ts_start": start, "ts_end": start + df["Flow Duration"].to_numpy(np.float64).clip(min=0) / 1e6,
    })
    out = pd.concat([out, df[FEATURES].reset_index(drop=True)], axis=1)
    label = _norm_label(df["_label"]) if "_label" in df else pd.Series("UNKNOWN", index=df.index)
    out["label_multi"] = label.to_numpy()
    out["label_bin"] = np.where(out["label_multi"].isin(["BENIGN", "UNKNOWN"]), 0, 1).astype(np.int8)
    key = out["src_ip"] + "|" + out["dst_ip"] + "|" + out["src_port"].astype(str) + "|" + out["dst_port"].astype(str) + "|" + out["ts_start"].round(3).astype(str)
    out.insert(0, "flow_id", [hashlib.sha1(k.encode()).hexdigest()[:16] + f"{i:x}" for i, k in enumerate(key.fillna("").astype(str))])
    out["day"] = pd.to_datetime(out["ts_start"], unit="s").dt.day_name() if ts.notna().any() else default_day
    return out


def read_cic_csv(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    path = Path(path)
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            raw = pd.read_csv(path, encoding=enc, nrows=max_rows, low_memory=False, skipinitialspace=True)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Encodage illisible : {path}")
    out = parse_cic(raw, path.stem)
    return out.drop_duplicates(subset=FEATURES + ["src_ip", "dst_ip", "src_port", "dst_port", "ts_start"]).reset_index(drop=True)


def read_cic_dir(directory: str | Path) -> pd.DataFrame:
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Aucun CSV dans {directory}. Extrayez GeneratedLabelledFlows.zip puis pointez vers le dossier TrafficLabelling.")
    parts = [read_cic_csv(f) for f in files]
    out = pd.concat(parts, ignore_index=True).sort_values("ts_end", kind="stable").reset_index(drop=True)
    out["flow_id"] = [f"{i:08d}-{h}" for i, h in enumerate(out["flow_id"])]
    return out
