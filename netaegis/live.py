"""Moteur de détection CONTINU (24 h/24, 7 j/7) : ingestion de flux en lots, scoring, incidents, profil saisonnier, dérive, événements.

Le temps de référence est celui des ÉVÉNEMENTS (ts_end des flux), pas l'horloge de la machine : le même moteur sert donc au direct, à la
relecture accélérée d'une semaine (simulateur) et au rattrapage d'un capteur qui renvoie ses lots en retard.

Ce qui rend le moteur utilisable hors heures de bureau :
  - aucune feature ne dépend de l'heure ; fenêtres de graphe continues (pas de coupure à minuit) ;
  - profil saisonnier du volume (48 cases : heure x jour ouvré/week-end) -> alerte « volume anormal » même à 3 h du matin ;
  - alerte « capteur silencieux » (panne d'un capteur ou coupure de câble) ;
  - seuils recalibrables sur le trafic réel du site (nuit/week-end compris) ; liste blanche (supervision, sauvegardes) ;
  - mesure de dérive (PSI) des scores par rapport à la validation.
"""

import json
import threading
import time
import urllib.request
from collections import deque

import numpy as np
import pandas as pd

from netaegis.core.db import Database, HostStat, HourBaseline, Incident, MinuteStat
from netaegis.incidents import MIN_FLOWS, group_flows
from netaegis.ml.detector import Detector, bump
from netaegis.scanner import _graph

SEV = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def baseline_bucket(ts: float) -> int:
    """Case du profil saisonnier : heure (0-23) + 24 si week-end (1 jan 1970 = jeudi)."""
    day = int(ts // 86400 + 3) % 7              # 0 lundi ... 6 dimanche
    return int(ts % 86400 // 3600) + (24 if day >= 5 else 0)


class LiveEngine:
    def __init__(self, db: Database, detector: Detector, settings):
        self.db, self.det, self.cfg = db, detector, settings
        self.lock = threading.RLock()
        self.buffer = pd.DataFrame()
        self.events: deque = deque(maxlen=2000)
        self.event_id = 0
        self.seen_ids: deque = deque(maxlen=300_000)
        self.seen_set: set = set()
        self.open: dict[str, tuple[int, float]] = {}
        self.pending: dict[str, dict] = {}              # preuves en attente : un incident s'ouvre à partir de MIN_FLOWS flux
        self.hour_counts: dict[int, int] = {}
        self.finalized_hours: set = set()
        self.score_hist: deque = deque(maxlen=48)      # (heure, histogramme) : fenêtre de 48 h pour la dérive
        self.state = {"started": time.time(), "last_event_ts": 0.0, "flows": 0, "attacks": 0, "suppressed": 0, "batches": 0, "last_ingest_wall": 0.0, "last_batch_ms": 0.0}
        self._hydrate()

    # ------------------------------------------------------------------ état persistant
    def _hydrate(self):
        ov = self.db.get_setting("threshold_override")
        if ov:
            self.det.override = ov
        self.det.allow = self.db.get_setting("allowlist", [])
        prof = self.db.get_setting("profile", self.cfg.profile)
        try:
            self.det.set_profile(prof)
        except ValueError:
            pass
        with self.db.session() as s:
            for i in s.query(Incident).filter(Incident.source == "live", Incident.status.in_(["new", "ack"])).all():
                k = (i.detail or {}).get("key")
                if k:
                    self.open[k] = (i.id, i.last_seen)
            row = s.query(MinuteStat).order_by(MinuteStat.minute.desc()).first()
            if row:
                self.state["last_event_ts"] = row.minute * 60.0

    def set_profile(self, name: str):
        self.det.set_profile(name)
        self.db.set_setting("profile", name)

    def set_allowlist(self, rules: list[dict]):
        self.det.allow = rules
        self.db.set_setting("allowlist", rules)

    def calibrate(self, flows: pd.DataFrame) -> dict:
        """Recalibre les seuils sur un échantillon de trafic SAIN du site (idéalement une semaine complète, nuits et week-ends compris)."""
        if len(flows) < 500:
            raise ValueError("Au moins 500 flux sains sont nécessaires pour calibrer (idéalement plusieurs jours).")
        saved, self.det.override = self.det.override, None
        try:
            s = self.det.scores(flows.reset_index(drop=True))
        finally:
            self.det.override = saved
        ops = {k: float(np.quantile(s["score"], 1 - f)) for k, f in (("p001", 0.001), ("p005", 0.005), ("p020", 0.02))}
        ov = {"operating_points": ops, "anomaly": float(np.quantile(s["anomaly"], 0.997)), "n_flows": int(len(flows)), "at": time.time(),
              "previous": self.det.b.thresholds["operating_points"]}
        self.det.override = ov
        self.db.set_setting("threshold_override", ov)
        return ov

    def clear_calibration(self):
        self.det.override = None
        self.db.set_setting("threshold_override", None)

    # ------------------------------------------------------------------ événements / webhook
    def publish(self, kind: str, **payload):
        with self.lock:
            self.event_id += 1
            self.events.append({"id": self.event_id, "type": kind, **payload})

    def _webhook(self, inc: dict):
        url = self.cfg.webhook_url
        if not url or SEV[inc["severity"]] < SEV.get(self.cfg.webhook_min_severity, 3):
            return
        body = json.dumps({"text": f"[NetAegis] {inc['severity'].upper()} {inc['attack_type']} : {inc['src']} -> {inc['dst']} ({inc['n_flows']} flux)", **inc}, default=str).encode()
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=4).read()
        except Exception:
            pass                                      # une notification ratée ne doit jamais bloquer la détection

    # ------------------------------------------------------------------ ingestion
    def ingest(self, flows: pd.DataFrame, sensor: str | None = None) -> dict:
        t0 = time.time()
        with self.lock:
            if "flow_id" in flows:
                fresh = ~flows["flow_id"].astype(str).isin(self.seen_set)
                flows = flows[fresh]
            if flows.empty:
                return {"accepted": 0, "attacks": 0, "duplicates_ignored": True}
            flows = flows.reset_index(drop=True)
            for fid in flows["flow_id"].astype(str):
                if len(self.seen_ids) == self.seen_ids.maxlen:
                    self.seen_set.discard(self.seen_ids[0])
                self.seen_ids.append(fid)
                self.seen_set.add(fid)
            latest = float(flows["ts_end"].max())
            ctx = self.buffer[self.buffer["ts_end"] >= latest - 300] if len(self.buffer) else None
            pred = self.det.predict(flows, context=ctx)
            df = pd.concat([flows, pred], axis=1)
            self.buffer = pd.concat([self.buffer, df], ignore_index=True)
            self.buffer = self.buffer[self.buffer["ts_end"] >= latest - 900].tail(30000).reset_index(drop=True)

            self._minute_stats(df)
            self._hosts(df)
            new = self._incidents(df[df["is_attack"]])
            self._hours(df, latest)
            self._score_hist(df)
            self.state.update(last_event_ts=max(latest, self.state["last_event_ts"]), last_ingest_wall=time.time(), batches=self.state["batches"] + 1)
            self.state["flows"] += len(df)
            self.state["attacks"] += int(df["is_attack"].sum())
            self.state["last_batch_ms"] = (time.time() - t0) * 1000
            self.publish("tick", ts=latest, flows=int(len(df)), attacks=int(df["is_attack"].sum()))
            if sensor:
                self._touch_sensor(sensor, len(df))
            return {"accepted": int(len(df)), "attacks": int(df["is_attack"].sum()), "new_incidents": new, "ms": round(self.state["last_batch_ms"], 1)}

    def _touch_sensor(self, name: str, n: int):
        from netaegis.core.db import Sensor
        with self.db.session() as s:
            row = s.query(Sensor).filter(Sensor.name == name).first()
            if row:
                row.last_seen, row.flows_total = time.time(), (row.flows_total or 0) + n

    def _minute_stats(self, df: pd.DataFrame):
        m = (df["ts_end"] // 60).astype(int)
        with self.db.session() as s:
            for minute, g in df.groupby(m):
                row = s.get(MinuteStat, int(minute)) or MinuteStat(minute=int(minute), flows=0, attacks=0, by_type={})
                row.flows = (row.flows or 0) + len(g)
                row.attacks = (row.attacks or 0) + int(g["is_attack"].sum())
                bt = dict(row.by_type or {})
                for k, v in g.loc[g["is_attack"], "attack_type"].value_counts().items():
                    bt[k] = bt.get(k, 0) + int(v)
                row.by_type = bt
                s.merge(row)

    def _hosts(self, df: pd.DataFrame):
        out = df.groupby("src_ip").agg(n=("flow_id", "size"), a=("is_attack", "sum"), last=("ts_end", "max"), first=("ts_end", "min"))
        inn = df.groupby("dst_ip").agg(n=("flow_id", "size"), a=("is_attack", "sum"), last=("ts_end", "max"), first=("ts_end", "min"))
        types = df[df["is_attack"]].groupby(["src_ip", "attack_type"]).size()
        with self.db.session() as s:
            for ip in set(out.index) | set(inn.index):
                row = s.get(HostStat, ip) or HostStat(ip=ip, first_seen=float("inf"), last_seen=0.0, flows_out=0, flows_in=0, attacks_out=0, attacks_in=0, types={})
                for tbl, fo, fa in ((out, "flows_out", "attacks_out"), (inn, "flows_in", "attacks_in")):
                    if ip in tbl.index:
                        r = tbl.loc[ip]
                        setattr(row, fo, (getattr(row, fo) or 0) + int(r["n"]))
                        setattr(row, fa, (getattr(row, fa) or 0) + int(r["a"]))
                        row.first_seen, row.last_seen = min(row.first_seen, float(r["first"])), max(row.last_seen, float(r["last"]))
                if ip in types.index.get_level_values(0):
                    t = dict(row.types or {})
                    for k, v in types[ip].items():
                        t[k] = t.get(k, 0) + int(v)
                    row.types = t
                s.merge(row)

    def _incidents(self, flagged: pd.DataFrame) -> int:
        if len(self.buffer):
            horizon = float(self.buffer["ts_end"].max()) - 900
            for k in [k for k, p in self.pending.items() if p["last"] < horizon]:
                del self.pending[k]
        if flagged.empty:
            return 0
        created = 0
        by_id = flagged.set_index("flow_id")
        with self.db.session() as s:
            for g in group_flows(flagged, gap_s=900, apply_min=False):
                ids = [i for i in g.pop("flow_ids") if i in by_id.index]
                key = g["key"]
                hit = self.open.get(key)
                if hit and g["first_seen"] - hit[1] <= 900:
                    inc = s.get(Incident, hit[0])
                    if inc and inc.status in ("new", "ack"):
                        old = inc.severity
                        inc.n_flows += g["n_flows"]
                        inc.last_seen = max(inc.last_seen, g["last_seen"])
                        inc.max_score = max(inc.max_score, g["max_score"])
                        sev = g["severity"] if SEV[g["severity"]] > SEV[inc.severity] else inc.severity
                        if inc.n_flows >= 500 and old in ("low", "medium"):
                            sev = bump(sev)
                        inc.severity, inc.updated = sev, time.time()
                        d = dict(inc.detail or {})
                        d["src_label"], d["dst_label"] = g["src"], g["dst"]
                        d["ports"] = sorted(set(d.get("ports", [])) | set(g["ports"]))[:12]
                        inc.src, inc.dst, inc.detail = g["src"], g["dst"], d
                        self.open[key] = (inc.id, inc.last_seen)
                        if sev != old:
                            self.publish("escalation", id=inc.id, severity=sev, attack_type=inc.attack_type)
                        continue
                g, ids = self._pending(g, ids)
                if g is None:
                    continue
                sample = self.buffer[self.buffer["flow_id"].isin(ids)].drop_duplicates("flow_id").nlargest(5, "score").reset_index(drop=True)
                expl = self.det.explain(sample, top=5) if len(sample) else []
                detail = {"key": key, "ports": g["ports"], "top_sources": g["top_sources"], "top_targets": g["top_targets"], "n_src": g["n_src"], "n_dst": g["n_dst"],
                          "method": str(sample["method"].mode().iloc[0]) if len(sample) else "",
                          "samples": [{"flow_id": r.flow_id, "src": r.src_ip, "dst": r.dst_ip, "dst_port": int(r.dst_port), "score": float(r.score), "ts": float(r.ts_end), "explain": e}
                                      for r, e in zip(sample.itertuples(), expl)]}
                inc = Incident(source="live", attack_type=g["attack_type"], severity=g["severity"], src=g["src"], dst=g["dst"], first_seen=g["first_seen"],
                               last_seen=g["last_seen"], n_flows=g["n_flows"], max_score=g["max_score"], detail=detail)
                s.add(inc)
                s.flush()
                self.open[key] = (inc.id, inc.last_seen)
                created += 1
                self.publish("incident", id=inc.id, severity=inc.severity, attack_type=inc.attack_type, src=inc.src, dst=inc.dst, n_flows=inc.n_flows, ts=inc.first_seen)
                self._webhook({"id": inc.id, "severity": inc.severity, "attack_type": inc.attack_type, "src": inc.src, "dst": inc.dst, "n_flows": inc.n_flows})
        return created

    def _pending(self, g: dict, ids: list):
        """Accumule les preuves d'un candidat d'incident ; renvoie (incident, ids) une fois le seuil MIN_FLOWS atteint, sinon (None, ids)."""
        p = self.pending.get(g["key"])
        if p and g["first_seen"] - p["last"] > 900:
            p = None
        if p is None:
            p = {"n": 0, "first": g["first_seen"], "last": g["last_seen"], "max": 0.0, "ports": set(), "src": {}, "dst": {}, "ids": []}
        p["n"] += g["n_flows"]
        p["first"], p["last"], p["max"] = min(p["first"], g["first_seen"]), max(p["last"], g["last_seen"]), max(p["max"], g["max_score"])
        p["ports"] |= set(g["ports"])
        for k, v in g["top_sources"]:
            p["src"][k] = p["src"].get(k, 0) + v
        for k, v in g["top_targets"]:
            p["dst"][k] = p["dst"].get(k, 0) + v
        p["ids"] = (p["ids"] + ids)[-40:]
        if p["n"] < MIN_FLOWS.get(g["attack_type"], 1):
            self.pending[g["key"]] = p
            return None, ids
        self.pending.pop(g["key"], None)
        top = lambda d: [[k, int(v)] for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:5]]
        return dict(g, n_flows=p["n"], first_seen=p["first"], last_seen=p["last"], max_score=p["max"], ports=sorted(p["ports"])[:12], top_sources=top(p["src"]), top_targets=top(p["dst"])), p["ids"]

    # ------------------------------------------------------------------ saisonnalité du volume
    def _hours(self, df: pd.DataFrame, latest: float):
        for h, n in df.groupby((df["ts_end"] // 3600).astype(int)).size().items():
            self.hour_counts[int(h)] = self.hour_counts.get(int(h), 0) + int(n)
        cur = int(latest // 3600)
        for h in sorted(k for k in self.hour_counts if k < cur and k not in self.finalized_hours):
            self.finalized_hours.add(h)
            self._volume_check(h, self.hour_counts[h])
        for h in [k for k in self.hour_counts if k < cur - 6]:
            self.hour_counts.pop(h, None)

    def _volume_check(self, hour: int, count: int):
        b = baseline_bucket(hour * 3600)
        with self.db.session() as s:
            row = s.get(HourBaseline, b) or HourBaseline(bucket=b, n=0, mean=0.0, m2=0.0)
            alert = None
            if row.n >= 3:
                sd = max(np.sqrt(row.m2 / (row.n - 1)), 0.15 * row.mean, 5.0)
                z = (count - row.mean) / sd
                if z >= 4 and count >= 2 * row.mean:
                    alert = ("Volume anomaly", "high" if z >= 8 else "medium", z)
                elif z <= -4 and row.mean >= 100 and count <= 0.3 * row.mean:
                    alert = ("Traffic drop", "medium", z)
            row.n += 1
            d = count - row.mean
            row.mean += d / row.n
            row.m2 += d * (count - row.mean)
            s.merge(row)
            if alert:
                kind, sev, z = alert
                inc = Incident(source="live", attack_type=kind, severity=sev, src="network", dst="*", first_seen=hour * 3600.0, last_seen=hour * 3600.0 + 3599, n_flows=count,
                               max_score=min(1.0, abs(z) / 10), detail={"key": f"{kind}|{hour}", "baseline_mean": row.mean, "z": float(z), "method": "seasonal-baseline",
                                                                           "ports": [], "samples": []})
                s.add(inc)
                s.flush()
                self.publish("incident", id=inc.id, severity=sev, attack_type=kind, src="network", dst="*", n_flows=count, ts=hour * 3600.0)

    # ------------------------------------------------------------------ dérive
    def _score_hist(self, df: pd.DataFrame):
        h = int(df["ts_end"].max() // 3600)
        counts = np.histogram(df["score"], bins=np.linspace(0, 1, 21))[0]
        if self.score_hist and self.score_hist[-1][0] == h:
            self.score_hist[-1] = (h, self.score_hist[-1][1] + counts)
        else:
            self.score_hist.append((h, counts))

    def drift(self) -> dict:
        ref = np.array(self.det.b.ref_hist.get("counts", []), dtype=float)
        if not len(ref) or not self.score_hist:
            return {"psi": None, "status": "insufficient-data", "hours": 0}
        cur = np.sum([c for _, c in self.score_hist], axis=0).astype(float)
        # le bénin de validation sert de référence ; le trafic live contient aussi des attaques : on ne compare que les scores < 0,5
        r, c = ref[:10] / max(ref[:10].sum(), 1) + 1e-4, cur[:10] / max(cur[:10].sum(), 1) + 1e-4
        psi = float(np.sum((c - r) * np.log(c / r)))
        return {"psi": psi, "status": "ok" if psi < 0.1 else "watch" if psi < 0.25 else "drift", "hours": len(self.score_hist), "n": int(cur.sum())}

    # ------------------------------------------------------------------ lecture
    def graph(self, window_s: float = 900) -> dict:
        with self.lock:
            if self.buffer.empty:
                return {"nodes": [], "edges": []}
            return _graph(self.buffer[self.buffer["ts_end"] >= self.buffer["ts_end"].max() - window_s])

    def events_since(self, last_id: int) -> list[dict]:
        with self.lock:
            return [e for e in self.events if e["id"] > last_id]
