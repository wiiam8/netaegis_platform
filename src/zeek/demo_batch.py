"""Démo batch Zeek (guide M3, tâches 6, 7, 10) : conn.log -> labels transférés -> prédictions -> dashboard.

    python -m src.zeek.demo_batch --conn-log data/zeek/Friday-WorkingHours/conn.log
    python -m src.zeek.demo_batch --conn-log ... --no-labels    # repli : prédictions sans labels

Sorties (dans data/zeek/demo/) lues par le dashboard (source « Démo Zeek ») :
  flows.parquet        flow_id (= uid Zeek), IP, ports, ts_end, day, label_multi, label_bin
  predictions.parquet  format commun (y_true = -1 si label inconnu)
  label_transfer.md/json  taux d'appariement
Même prétraitement et même scaler que l'entraînement (jamais recalculés sur la démo). Modèle : RF réduit
(models/m3/zeek_rf.joblib, voir feature_cost.py). Démo batch sur un jour : ni temps réel, ni validation terrain.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.m3_config import load_m3_config
from src.utils.predictions import make_predictions, write_predictions
from src.zeek.conn_reader import read_conn_log
from src.zeek.features import load_scaler, scale_with_train_scaler, zeek_to_cic_features
from src.zeek.label_transfer import load_cic_day, matching_report, report_markdown, transfer_labels


def run(conn_log: Path, day: str, with_labels: bool = True, out_dir: Path | None = None, config: dict | None = None) -> Path:
    config = config or load_m3_config()
    zcfg = config["zeek"]
    out_dir = out_dir or config["paths"]["zeek"] / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = read_conn_log(conn_log, float(zcfg["local_offset_hours"]))
    if with_labels:
        cic = load_cic_day(day)
        labelled, pairs = transfer_labels(conn, cic, float(zcfg["overlap_tolerance_s"]))
        report = matching_report(labelled, cic, pairs)
        (out_dir / "label_transfer.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "label_transfer.md").write_text(report_markdown(report, day), encoding="utf-8")
    else:
        labelled = conn.assign(label_multi=None, label_bin=np.int8(-1), transfer_status="unlabeled", n_cic_matches=0)

    bundle = joblib.load(config["paths"]["checkpoints"] / "zeek_rf.joblib")
    features = bundle["features"]
    scaler, all_features = load_scaler()
    method = load_config().get("normalization", {}).get("method", "standard")
    scaled = scale_with_train_scaler(zeek_to_cic_features(labelled, features), scaler, all_features, method)
    score = bundle["model"].predict_proba(scaled[features].to_numpy(np.float32))[:, 1]

    flows = pd.DataFrame({
        "flow_id": labelled["uid"].astype(str), "src_ip": labelled["src_ip"], "dst_ip": labelled["dst_ip"],
        "src_port": labelled["src_port"], "dst_port": labelled["dst_port"], "ts_end": labelled["ts_end"],
        "day": day, "label_multi": labelled["label_multi"].fillna("UNKNOWN"), "label_bin": labelled["label_bin"].astype(np.int8),
        "transfer_status": labelled["transfer_status"],
    })
    flows.to_parquet(out_dir / "flows.parquet", index=False)
    write_predictions(
        make_predictions(flows["flow_id"], flows["label_bin"], score, threshold=0.5, seed=int(config["encoder"]["seed"])),
        out_dir / "predictions.parquet",
    )
    print(f"{len(flows)} flux Zeek -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conn-log", required=True)
    parser.add_argument("--day", default=None)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = load_m3_config()
    run(Path(args.conn_log), args.day or cfg["zeek"]["day"], not args.no_labels, Path(args.out) if args.out else None, cfg)
