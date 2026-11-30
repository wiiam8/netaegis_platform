"""Tests de bout en bout de la plateforme NetAegis (API réelle, base temporaire, vrai modèle livré)."""

import io
import os
import tempfile
import time

_TMP = tempfile.mkdtemp(prefix="netaegis_test_")
os.environ["NETAEGIS_DATA_DIR"] = _TMP

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from netaegis.incidents import MIN_FLOWS, group_flows
from netaegis.main import app
from netaegis.sim import week

SAMPLES = "samples"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def auth(client):
    r = client.post("/api/auth/login", json={"username": "admin", "password": "netaegis-demo"})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def _wait_scan(client, auth, sid, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/scans/{sid}", headers=auth).json()
        if s["status"] in ("done", "failed"):
            return s
        time.sleep(1)
    raise AssertionError("analyse trop longue")


def test_week_starts_on_a_monday():
    assert pd.Timestamp(week.WEEK_START, unit="s", tz="UTC").day_of_week == 0


def test_health_and_auth_required(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/scans").status_code == 401
    assert client.post("/api/auth/login", json={"username": "admin", "password": "mauvais"}).status_code == 401


def test_pages_are_served(client):
    for path in ("/", "/app", "/static/css/style.css", "/static/js/app.js"):
        assert client.get(path).status_code == 200, path
    assert "script-src 'self'" in client.get("/").headers["content-security-policy"]


def test_pcap_sample_is_scanned_and_attacks_found(client, auth):
    sid = client.post("/api/samples/demo_capture.pcap/scan", headers=auth).json()["id"]
    s = _wait_scan(client, auth, sid)
    assert s["status"] == "done", s.get("error")
    assert s["n_flows"] > 100 and s["n_attacks"] > 50 and s["summary"]["incidents"] >= 1
    types = set(s["summary"]["by_type"])
    assert types & {"PortScan", "SSH-Patator", "DDoS"}
    rep = client.get(f"/api/scans/{sid}/report.pdf", headers=auth)
    assert rep.status_code == 200 and rep.content[:4] == b"%PDF"
    assert client.get(f"/api/scans/{sid}/report.csv", headers=auth).status_code == 200


def test_labelled_csv_has_high_recall_and_explanations(client, auth):
    sid = client.post("/api/samples/demo_flows_labelled.csv/scan", headers=auth).json()["id"]
    s = _wait_scan(client, auth, sid)
    assert s["status"] == "done", s.get("error")
    gt = s["summary"]["ground_truth"]
    assert gt["recall"] > 0.9 and gt["fpr"] < 0.05
    flows = client.get(f"/api/scans/{sid}/flows?attack_only=true&size=5", headers=auth).json()
    fid = flows["rows"][0]["flow_id"]
    ex = client.get(f"/api/scans/{sid}/flows/{fid}/explain", headers=auth).json()
    assert len(ex["explain"]) >= 3 and "vs_benign" in ex["explain"][0]


def test_upload_rejects_bad_extension_and_garbage(client, auth):
    r = client.post("/api/scans", headers=auth, files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code in (400, 415, 422)
    r = client.post("/api/scans", headers=auth, files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    if r.status_code == 200:
        assert _wait_scan(client, auth, r.json()["id"])["status"] == "failed"


def test_sample_path_traversal_is_blocked(client, auth):
    assert client.post("/api/samples/..%2F..%2Fetc%2Fpasswd/scan", headers=auth).status_code in (400, 404)


def test_sensor_ingest_flow_and_incident_workflow(client, auth):
    key = client.post("/api/sensors", headers=auth, json={"name": "sonde-test"}).json()["api_key"]
    assert client.post("/api/ingest", json={"flows": []}).status_code in (401, 422)
    df = pd.read_csv(f"{SAMPLES}/demo_flows_labelled.csv")
    ids = {c.strip(): c for c in df.columns}
    from netaegis.flows.csvio import read_cic_csv
    flows = read_cic_csv(f"{SAMPLES}/demo_flows_labelled.csv").drop(columns=["label_multi", "label_bin"], errors="ignore")
    atk = flows.head(4000)
    body = {"flows": atk.to_dict(orient="records")}
    r = client.post("/api/ingest", headers={"X-API-Key": key}, json=body)
    assert r.status_code == 200, r.text
    st = client.get("/api/live/status", headers=auth).json()
    assert st["flows"] >= 1 and st["sensors"] >= 1
    # rejouer le même lot ne double pas les compteurs (déduplication par flow_id)
    n0 = st["flows"]
    client.post("/api/ingest", headers={"X-API-Key": key}, json=body)
    assert client.get("/api/live/status", headers=auth).json()["flows"] == n0
    rows = client.get("/api/incidents?limit=5", headers=auth).json()["rows"]
    if rows:
        iid = rows[0]["id"]
        assert client.patch(f"/api/incidents/{iid}", headers=auth, json={"status": "ack", "note": "vu"}).status_code == 200
        assert client.get(f"/api/incidents/{iid}", headers=auth).json()["status"] == "ack"


def test_detect_endpoint(client, auth):
    from netaegis.flows.csvio import read_cic_csv
    flows = read_cic_csv(f"{SAMPLES}/demo_flows_labelled.csv").drop(columns=["label_multi", "label_bin"], errors="ignore").head(30)
    r = client.post("/api/detect?explain=true", headers=auth, json={"flows": flows.to_dict(orient="records")})
    assert r.status_code == 200 and len(r.json()["results"]) == 30


def test_viewer_cannot_change_state(client, auth):
    client.post("/api/users", headers=auth, json={"username": "lecteur", "password": "motdepasse-long-123", "role": "viewer"})
    tok = client.post("/api/auth/login", json={"username": "lecteur", "password": "motdepasse-long-123"}).json()["token"]
    h = {"Authorization": "Bearer " + tok}
    assert client.get("/api/incidents", headers=h).status_code == 200
    assert client.post("/api/sensors", headers=h, json={"name": "x"}).status_code == 403
    assert client.delete("/api/live/data", headers=h).status_code == 403


def test_min_flows_suppresses_isolated_flows():
    base = dict(src_ip="10.0.0.1", dst_ip="10.0.0.2", src_port=1000, dst_port=80, ts_end=1000.0, score=0.9, is_attack=True,
                attack_type="PortScan", severity="high", method="supervised", flow_id="a")
    one = pd.DataFrame([base])
    assert group_flows(one) == [] and len(group_flows(one, apply_min=False)) == 1
    many = pd.DataFrame([dict(base, flow_id=str(i), ts_end=1000.0 + i) for i in range(MIN_FLOWS["PortScan"])])
    assert len(group_flows(many)) == 1


def test_csv_timestamps_are_parsed_to_real_dates(tmp_path):
    from netaegis.flows.csvio import read_cic_csv
    d = read_cic_csv(f"{SAMPLES}/demo_flows_labelled.csv")
    assert pd.to_datetime(d.ts_end.min(), unit="s").year == 2026
    # format réel de CIC-IDS2017 : mois/jour/année, sans zéros initiaux
    src = pd.read_csv(f"{SAMPLES}/demo_flows_labelled.csv", nrows=5)
    src[" Timestamp"] = ["7/7/2017 8:59", "7/7/2017 9:00", "7/7/2017 13:05", "7/7/2017 13:06", "7/7/2017 23:59"]
    src.to_csv(tmp_path / "cic.csv", index=False)
    r = read_cic_csv(tmp_path / "cic.csv")
    assert set(pd.to_datetime(r.ts_start, unit="s").dt.strftime("%Y-%m-%d")) == {"2017-07-07"}


def test_bundle_is_portable_and_corrupt_bundle_gives_clear_error(tmp_path):
    import numpy as np
    from netaegis.ml.bundle import BundleError, load_bundle, save_bundle
    from netaegis.ml.detector import Detector
    det = Detector.from_dir("models/netaegis")
    save_bundle(det.b, tmp_path / "b.joblib")
    again = load_bundle(tmp_path / "b.joblib")
    from netaegis.flows.csvio import read_cic_csv
    x = det.b.prep.transform(read_cic_csv(f"{SAMPLES}/demo_flows_labelled.csv").head(50))
    assert np.allclose(det.b.xgb_bin.predict_proba(x), again.xgb_bin.predict_proba(x))
    (tmp_path / "bad.joblib").write_bytes(b"corrompu")
    with pytest.raises(BundleError, match="NETAEGIS_AUTO_TRAIN"):
        load_bundle(tmp_path / "bad.joblib")


def test_agent_ids_are_deterministic_and_json_safe():
    import json as _json
    from netaegis.agent.sensor import to_records
    from netaegis.flows.pcap import pcap_to_flows
    df = pcap_to_flows(f"{SAMPLES}/demo_capture.pcap", max_packets=3000).head(20)
    a, b = to_records(df, "f.pcap"), to_records(df, "f.pcap")
    assert [x["flow_id"] for x in a] == [x["flow_id"] for x in b]
    assert len({x["flow_id"] for x in a}) == len(a)
    _json.dumps(a, allow_nan=False)             # pas de NaN : la plateforme refuserait le JSON
