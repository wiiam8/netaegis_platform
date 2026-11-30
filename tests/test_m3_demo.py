"""Bout en bout : conn.log -> labels -> features -> RF réduit -> prédictions ; et étude du coût des features."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.utils.m3_config import load_m3_config
from src.zeek import demo_batch, feature_cost
from src.zeek.features import common_feature_names

ALL = json.loads(open("models/features.json", encoding="utf-8").read())
T0 = 1_500_000_000.0


def _config(tmp_path):
    config = load_m3_config()
    config["paths"] = dict(config["paths"], checkpoints=tmp_path / "ckpt", zeek=tmp_path / "zeek", reports=tmp_path / "rep")
    return config


def test_demo_batch_bout_en_bout(tmp_path, monkeypatch):
    config = _config(tmp_path)
    rng = np.random.default_rng(0)
    common = common_feature_names()
    scaler = StandardScaler().fit(rng.normal(5, 2, (200, len(ALL))))
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(rng.normal(size=(100, len(common))), rng.integers(0, 2, 100))
    (tmp_path / "ckpt").mkdir()
    joblib.dump({"model": model, "features": common}, tmp_path / "ckpt" / "zeek_rf.joblib")
    monkeypatch.setattr(demo_batch, "load_scaler", lambda: (scaler, ALL))

    records = [{"ts": T0 + i, "uid": f"u{i}", "id.orig_h": f"10.0.0.{i}", "id.orig_p": 40000 + i, "id.resp_h": "10.0.0.99",
                "id.resp_p": 80, "proto": "tcp", "duration": 1.0, "orig_pkts": 3, "resp_pkts": 2, "orig_bytes": 100,
                "resp_bytes": 200, "orig_ip_bytes": 220, "resp_ip_bytes": 280, "history": "ShADadFf", "conn_state": "SF"}
               for i in range(6)]
    log = tmp_path / "conn.log"
    log.write_text("\n".join(json.dumps(r) for r in records))
    base = T0 - 3 * 3600
    cic = pd.DataFrame({
        "flow_id": [f"c{i}" for i in range(3)], "src_ip": [f"10.0.0.{i}" for i in range(3)], "src_port": [40000 + i for i in range(3)],
        "dst_ip": "10.0.0.99", "dst_port": 80, "ts_end": [base + i + 1.0 for i in range(3)], "Flow Duration": 1e6, "Protocol": 6,
        "label_multi": ["BENIGN", "DDoS", "DDoS"], "label_bin": [0, 1, 1], "day": "Friday",
    })
    monkeypatch.setattr(demo_batch, "load_cic_day", lambda day: cic)

    out = demo_batch.run(log, "Friday", with_labels=True, config=config)
    flows = pd.read_parquet(out / "flows.parquet")
    preds = pd.read_parquet(out / "predictions.parquet")
    assert flows["transfer_status"].value_counts().to_dict() == {"matched": 3, "unmatched": 3}
    assert set(preds["y_true"]) == {-1, 0, 1} and len(preds) == 6
    assert (out / "label_transfer.md").exists()

    out2 = demo_batch.run(log, "Friday", with_labels=False, out_dir=tmp_path / "nolabels", config=config)  # repli sans labels
    assert set(pd.read_parquet(out2 / "predictions.parquet")["y_true"]) == {-1}


def test_feature_cost(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)

    def fake_load(split, source="real", columns=None):
        n = 400
        y = rng.integers(0, 2, n)
        frame = pd.DataFrame(rng.normal(size=(n, len(ALL))).astype(np.float32), columns=ALL)
        frame["Total Fwd Packets"] += y * 3
        frame["flow_id"] = [f"{split}{i}" for i in range(n)]
        frame["label_bin"] = y.astype(np.int8)
        frame["label_multi"] = np.where(y == 1, "DDoS", "BENIGN")
        return frame

    monkeypatch.setattr(feature_cost, "load_flows", fake_load)
    monkeypatch.setattr(feature_cost, "load_m3_config", lambda: _config(tmp_path))
    result = feature_cost.run("real", max_train=400)
    assert result["n_features_full"] == len(ALL) and 0 < result["n_features_common"] < len(ALL)
    assert (tmp_path / "ckpt" / "zeek_rf.joblib").exists() and (tmp_path / "rep" / "zeek_feature_cost.md").exists()
