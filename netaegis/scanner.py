"""Analyse d'un fichier (scan hors ligne) : PCAP / PCAPNG, CSV CICFlowMeter, Parquet, JSON de flux, journal Zeek conn.log (JSON).

Étapes : lecture -> features -> détection (XGBoost + E-GraphSAGE + anomalies) -> incidents -> résumé -> résultats (parquet).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from netaegis.flows.csvio import parse_cic, read_cic_csv
from netaegis.incidents import group_flows
from netaegis.schema import FEATURES

SEV_ORDER = ["critical", "high", "medium", "low", "info"]


def detect_kind(path: Path) -> str:
    ext = path.suffix.lower()
    with open(path, "rb") as fh:
        head = fh.read(8)
    if ext in (".pcap", ".pcapng", ".cap") or head[:4] in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\x0a\x0d\x0d\x0a", b"\x4d\x3c\xb2\xa1"):
        return "pcap"
    if ext == ".parquet":
        return "parquet"
    if ext in (".json", ".jsonl", ".ndjson", ".log"):
        return "zeek" if ext == ".log" else "json"
    if ext in (".csv", ".txt"):
        return "csv"
    raise ValueError(f"Format non reconnu : {path.name} (attendu : .pcap .pcapng .csv .parquet .json .log)")


def load_flows(path: Path, kind: str | None = None, progress=None) -> tuple[pd.DataFrame, str]:
    kind = kind or detect_kind(path)
    if progress:
        progress(0.05, f"Lecture ({kind})")
    if kind == "pcap":
        from netaegis.flows.pcap import pcap_to_flows
        df = pcap_to_flows(path)
        df["label_multi"], df["label_bin"], df["day"] = "UNKNOWN", np.int8(0), "pcap"
        return df, kind
    if kind == "csv":
        return read_cic_csv(path), kind
    if kind == "parquet":
        df = pd.read_parquet(path)
        if "flow_id" not in df:
            df = parse_cic(df)
        return df, kind
    if kind == "json":
        raw = pd.read_json(path, lines=path.suffix.lower() in (".jsonl", ".ndjson"))
        return parse_cic(raw), kind
    if kind == "zeek":
        raise ValueError("Les journaux Zeek conn.log ne sont pas acceptés par l'analyse de fichiers (23 features Zeek sur 69) : voir docs/M3.md pour la démonstration Zeek.")
    raise ValueError(kind)


def _timeline(df: pd.DataFrame, buckets: int = 120) -> dict:
    t = df["ts_end"].to_numpy()
    lo, hi = float(t.min()), float(t.max())
    width = max((hi - lo) / buckets, 1.0)
    width = float(np.ceil(width / 60) * 60) if width >= 60 else 1.0 if width <= 1 else float(np.ceil(width))
    idx = ((t - lo) // width).astype(int)
    n = int(idx.max()) + 1
    flows = np.bincount(idx, minlength=n)
    attacks = np.bincount(idx[df["is_attack"].to_numpy()], minlength=n)
    return {"start": lo, "width": width, "flows": flows.tolist(), "attacks": attacks.tolist()}


def _graph(df: pd.DataFrame, top: int = 40) -> dict:
    """Graphe des hôtes : nœuds = IP les plus actives ou suspectes, arêtes = nombre de flux (rouge si suspects)."""
    att = df[df["is_attack"]]
    weight = pd.concat([df["src_ip"], df["dst_ip"]]).value_counts()
    bad = pd.concat([att["src_ip"], att["dst_ip"]]).value_counts()
    keep = list(bad.head(top // 2).index) + [h for h in weight.index if h not in bad.index][: top - min(len(bad), top // 2)]
    keep = set(keep)
    sub = df[df["src_ip"].isin(keep) & df["dst_ip"].isin(keep)]
    e = sub.groupby(["src_ip", "dst_ip"]).agg(flows=("flow_id", "size"), attacks=("is_attack", "sum")).reset_index().nlargest(250, "flows")
    nodes = {}
    for h in set(e["src_ip"]) | set(e["dst_ip"]):
        out_att = int(att[att["src_ip"] == h].shape[0])
        in_att = int(att[att["dst_ip"] == h].shape[0])
        nodes[h] = {"id": h, "flows": int(weight.get(h, 0)), "attacks_out": out_att, "attacks_in": in_att,
                    "role": "attacker" if out_att > in_att and out_att > 0 else "victim" if in_att > 0 else "normal"}
    return {"nodes": list(nodes.values()), "edges": [{"source": r.src_ip, "target": r.dst_ip, "flows": int(r.flows), "attacks": int(r.attacks)} for r in e.itertuples()]}


def summarize(df: pd.DataFrame, incidents: list[dict], timings: dict) -> dict:
    att = df[df["is_attack"]]
    s = {
        "n_flows": int(len(df)), "n_attacks": int(len(att)), "attack_rate": float(len(att) / max(len(df), 1)),
        "start": float(df["ts_end"].min()), "end": float(df["ts_end"].max()),
        "by_type": {k: int(v) for k, v in att["attack_type"].value_counts().items()},
        "by_severity": {k: int(v) for k, v in att["severity"].value_counts().items()},
        "incidents": len(incidents), "incidents_by_severity": {k: sum(1 for i in incidents if i["severity"] == k) for k in SEV_ORDER if any(i["severity"] == k for i in incidents)},
        "top_attackers": [[k, int(v)] for k, v in att["src_ip"].value_counts().head(8).items()],
        "top_victims": [[k, int(v)] for k, v in att["dst_ip"].value_counts().head(8).items()],
        "top_ports": [[int(k), int(v)] for k, v in att["dst_port"].value_counts().head(8).items()],
        "methods": {k: int(v) for k, v in att["method"].value_counts().items()},
        "timeline": _timeline(df), "graph": _graph(df), "timings": timings,
        "score_hist": np.histogram(df["score"], bins=np.linspace(0, 1, 21))[0].tolist(),
    }
    labelled = df["label_multi"].ne("UNKNOWN")
    if labelled.all() and len(df) and df["label_bin"].nunique() == 2:
        y, p = df["label_bin"].to_numpy(), df["is_attack"].to_numpy().astype(int)
        tp, fp, fn, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
        s["ground_truth"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                             "fpr": fp / max(fp + tn, 1), "per_class": {c: {"n": int((df["label_multi"] == c).sum()), "recall": float(df.loc[df["label_multi"] == c, "is_attack"].mean())}
                                                                      for c in sorted(set(df["label_multi"]) - {"BENIGN"})}}
    return s


def run_scan(path: Path, detector, kind: str | None = None, progress=None, use_gnn: bool = True) -> tuple[pd.DataFrame, list[dict], dict]:
    t0 = time.time()
    flows, kind = load_flows(path, kind, progress)
    if len(flows) == 0:
        raise ValueError("Aucun flux exploitable dans ce fichier (capture vide, ou protocole non pris en charge).")
    t1 = time.time()
    if progress:
        progress(0.35, f"{len(flows):,} flux : détection")
    gnn = detector.gnn
    if not use_gnn:
        detector.gnn = None
    try:
        pred = detector.predict(flows)
    finally:
        detector.gnn = gnn
    t2 = time.time()
    df = pd.concat([flows.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    if progress:
        progress(0.75, "Regroupement en incidents et explications")
    flagged = df[df["is_attack"]]
    incidents = group_flows(flagged)
    by_id = flagged.set_index("flow_id")
    for inc in incidents:
        ids = [i for i in inc.pop("flow_ids") if i in by_id.index]
        sample = by_id.loc[ids].reset_index()
        expl = detector.explain(sample, top=5) if len(sample) else []
        inc["samples"] = [{"flow_id": r.flow_id, "src": r.src_ip, "dst": r.dst_ip, "dst_port": int(r.dst_port), "score": float(r.score), "p_xgb": float(r.p_xgb),
                           "p_gnn": None if pd.isna(r.p_gnn) else float(r.p_gnn), "anomaly": float(r.anomaly), "ts": float(r.ts_end), "explain": e}
                          for r, e in zip(sample.itertuples(), expl)]
        inc["method"] = str(sample["method"].mode().iloc[0]) if len(sample) else ""
    timings = {"read_s": round(t1 - t0, 2), "detect_s": round(t2 - t1, 2), "flows_per_s": int(len(flows) / max(t2 - t1, 1e-6)), "kind": kind,
               "gnn": detector.gnn is not None and use_gnn, "model": detector.b.version, "profile": detector.profile, "threshold": round(detector.threshold, 4)}
    return df, incidents, summarize(df, incidents, timings)
