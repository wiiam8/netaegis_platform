"""Lecture de conn.log Zeek (sortie JSON) vers un DataFrame normalisé / Parquet.

Génération du log : `zeek -C -r fichier.pcap LogAscii::use_json=T` (voir src/zeek/run_zeek.py).
Colonnes produites :
  uid, ts_start (epoch UTC), duration (s), ts_end_utc, ts_end (même repère que le dataset CIC :
  heure locale lue comme UTC), src_ip/src_port (initiateur), dst_ip/dst_port (répondeur), proto,
  conn_state, history, orig_pkts, resp_pkts, orig_bytes, resp_bytes, orig_ip_bytes, resp_ip_bytes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

_RENAME = {"id.orig_h": "src_ip", "id.orig_p": "src_port", "id.resp_h": "dst_ip", "id.resp_p": "dst_port", "ts": "ts_start"}
_NUMERIC_ZERO = ["orig_pkts", "resp_pkts", "orig_bytes", "resp_bytes", "orig_ip_bytes", "resp_ip_bytes"]


def read_conn_log(path: str | Path, local_offset_hours: float = 3.0) -> pd.DataFrame:
    """Lit un conn.log JSON (éventuellement .gz). Les champs absents (« - ») valent 0 ou ''."""
    frame = pd.read_json(path, lines=True, compression="infer", convert_dates=False, dtype=False)
    return normalize_conn(frame, local_offset_hours)


def normalize_conn(frame: pd.DataFrame, local_offset_hours: float = 3.0) -> pd.DataFrame:
    frame = frame.rename(columns=_RENAME).copy()
    required = {"uid", "ts_start", "src_ip", "src_port", "dst_ip", "dst_port", "proto"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"conn.log : colonnes manquantes {sorted(missing)} (sortie JSON requise).")
    for column in _NUMERIC_ZERO + ["duration"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") if column in frame else 0.0
    frame[_NUMERIC_ZERO + ["duration"]] = frame[_NUMERIC_ZERO + ["duration"]].fillna(0.0)
    for column in ("conn_state", "history"):
        frame[column] = frame[column].fillna("").astype(str) if column in frame else ""
    frame["ts_start"] = pd.to_numeric(frame["ts_start"], errors="coerce").astype("float64")
    frame = frame.dropna(subset=["ts_start"])
    frame["src_port"] = pd.to_numeric(frame["src_port"], errors="coerce").fillna(0).astype("int32")
    frame["dst_port"] = pd.to_numeric(frame["dst_port"], errors="coerce").fillna(0).astype("int32")
    frame["proto"] = frame["proto"].astype(str).str.lower()
    frame["ts_end_utc"] = frame["ts_start"] + frame["duration"]
    frame["ts_end"] = frame["ts_end_utc"] - local_offset_hours * 3600.0
    columns = [
        "uid", "ts_start", "duration", "ts_end_utc", "ts_end", "src_ip", "src_port", "dst_ip", "dst_port",
        "proto", "conn_state", "history", *_NUMERIC_ZERO,
    ]
    return frame[columns].sort_values("ts_end", kind="stable").reset_index(drop=True)


def conn_log_to_parquet(log_path: str | Path, out_path: str | Path, local_offset_hours: float = 3.0) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    read_conn_log(log_path, local_offset_hours).to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="conn.log JSON -> Parquet")
    parser.add_argument("conn_log")
    parser.add_argument("out_parquet")
    parser.add_argument("--offset-hours", type=float, default=3.0)
    args = parser.parse_args()
    print(conn_log_to_parquet(args.conn_log, args.out_parquet, args.offset_hours))
