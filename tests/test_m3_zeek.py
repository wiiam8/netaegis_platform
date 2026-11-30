import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.zeek.conn_reader import read_conn_log
from src.zeek.features import (COMMON_FEATURES, common_feature_names, scale_with_train_scaler, zeek_to_cic_features)
from src.zeek.label_transfer import matching_report, transfer_labels

OFFSET = 3.0
T0 = 1_500_000_000.0  # epoch UTC arbitraire


def _conn(rows):
    lines = []
    for uid, ts, dur, src, sp, dst, dp, proto, hist, op, rp, ob, rb in rows:
        record = {"ts": ts, "uid": uid, "id.orig_h": src, "id.orig_p": sp, "id.resp_h": dst, "id.resp_p": dp,
                  "proto": proto, "orig_pkts": op, "resp_pkts": rp, "orig_bytes": ob, "resp_bytes": rb,
                  "orig_ip_bytes": ob + 40 * op, "resp_ip_bytes": rb + 40 * rp, "history": hist, "conn_state": "SF"}
        if dur is not None:
            record["duration"] = dur
        lines.append(json.dumps(record))
    return "\n".join(lines)


def _cic(rows):
    """rows: flow_id, src, sp, dst, dp, start_local, dur_s, label."""
    return pd.DataFrame({
        "flow_id": [r[0] for r in rows], "src_ip": [r[1] for r in rows], "src_port": [r[2] for r in rows],
        "dst_ip": [r[3] for r in rows], "dst_port": [r[4] for r in rows],
        "ts_end": [r[5] + r[6] for r in rows], "Flow Duration": [r[6] * 1e6 for r in rows],
        "Protocol": 6, "label_multi": [r[7] for r in rows], "label_bin": [int(r[7] != "BENIGN") for r in rows], "day": "Friday",
    })


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "conn.log"
    path.write_text(_conn([
        ("u1", T0, 2.0, "10.0.0.1", 40000, "10.0.0.2", 80, "tcp", "ShADadFf", 6, 5, 300, 1200),
        ("u2", T0 + 10, 1.0, "10.0.0.3", 40001, "10.0.0.2", 80, "tcp", "S", 1, 0, 0, 0),
        ("u3", T0 + 20, None, "10.0.0.4", 40002, "10.0.0.2", 22, "tcp", "S", 1, 0, 0, 0),
        ("u4", T0 + 30, 1.0, "10.0.0.5", 40003, "10.0.0.2", 21, "tcp", "ShADadFf", 4, 4, 10, 10),
    ]))
    return read_conn_log(path, OFFSET)


def test_conn_reader_champs_absents_et_repere_temps(conn):
    assert len(conn) == 4 and conn["duration"].min() == 0.0
    u1 = conn[conn["uid"] == "u1"].iloc[0]
    assert u1["ts_end"] == pytest.approx(T0 + 2.0 - OFFSET * 3600)
    assert list(conn["ts_end"]) == sorted(conn["ts_end"])


def test_transfert_labels_regles_et_sens_inverse(conn):
    base = T0 - OFFSET * 3600
    cic = _cic([
        ("c1", "10.0.0.2", 80, "10.0.0.1", 40000, base, 2.0, "BENIGN"),        # u1 : sens inverse, même label
        ("c2a", "10.0.0.3", 40001, "10.0.0.2", 80, base + 10, 1.0, "DDoS"),     # u2 : deux CIC, labels différents
        ("c2b", "10.0.0.3", 40001, "10.0.0.2", 80, base + 10, 1.0, "BENIGN"),
        ("c4a", "10.0.0.5", 40003, "10.0.0.2", 21, base + 30, 1.0, "FTP-Patator"),  # u4 : deux CIC, même label
        ("c4b", "10.0.0.5", 40003, "10.0.0.2", 21, base + 30.5, 0.5, "FTP-Patator"),
        ("c9", "10.0.0.9", 1, "10.0.0.2", 80, base, 1.0, "Bot"),                # aucun Zeek
    ])
    out, pairs = transfer_labels(conn, cic, tolerance_s=5)
    status = out.set_index("uid")["transfer_status"].to_dict()
    assert status == {"u1": "matched", "u2": "uncertain", "u3": "unmatched", "u4": "matched"}
    labels = out.set_index("uid")["label_multi"]
    assert labels["u1"] == "BENIGN" and labels["u4"] == "FTP-Patator" and pd.isna(labels["u2"])
    assert out.set_index("uid").loc[["u2", "u3"], "label_bin"].tolist() == [-1, -1]
    report = matching_report(out, cic, pairs)
    assert report["zeek_status"] == {"matched": 2, "uncertain": 1, "unmatched": 1}
    assert report["cic_coverage_by_class"]["Bot"]["coverage"] == 0.0
    assert report["cic_coverage_by_class"]["FTP-Patator"]["coverage"] == 1.0


def test_transfert_labels_aucun_appariement(conn):
    out, pairs = transfer_labels(conn, _cic([("c", "1.1.1.1", 1, "2.2.2.2", 2, 0.0, 1.0, "Bot")]))
    assert (out["transfer_status"] == "unmatched").all() and pairs.empty


def test_features_communes_existent_dans_le_schema_reel():
    features = set(json.loads(open("models/features.json", encoding="utf-8").read()))
    assert set(COMMON_FEATURES) <= features
    assert set(common_feature_names("exact")) <= set(common_feature_names("approx"))


def test_features_zeek_valeurs_et_scaler(conn):
    feats = zeek_to_cic_features(conn)
    u1 = feats[conn["uid"] == "u1"].iloc[0]
    assert u1["Protocol"] == 6 and u1["Flow Duration"] == pytest.approx(2e6)
    assert u1["Total Fwd Packets"] == 6 and u1["Total Length of Bwd Packets"] == 1200
    assert u1["Flow Bytes/s"] == pytest.approx(1500 / 2.0) and u1["SYN Flag Count"] == 2
    assert np.isfinite(feats.to_numpy()).all() and (feats.dtypes == np.float32).all()  # durée 0 -> taux 0
    all_features = json.loads(open("models/features.json", encoding="utf-8").read())
    scaler = StandardScaler().fit(np.random.default_rng(0).normal(5, 2, (100, len(all_features))))
    scaled = scale_with_train_scaler(feats, scaler, all_features)
    i = all_features.index("Total Fwd Packets")
    assert scaled["Total Fwd Packets"].iloc[0] == pytest.approx((6 - scaler.mean_[i]) / scaler.scale_[i], rel=1e-4)
