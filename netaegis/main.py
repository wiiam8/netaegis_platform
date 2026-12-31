"""NetAegis : API REST + interface web (FastAPI).   Lancement : uvicorn netaegis.main:app --host 0.0.0.0 --port 8000"""

import asyncio
import io
import json
import logging
import os
import secrets
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from netaegis import scanner
from netaegis.core import security as sec
from netaegis.core.config import ROOT, get_settings
from netaegis.core.db import Audit, Database, HostStat, HourBaseline, Incident, MinuteStat, Scan, Sensor, User
from netaegis.live import LiveEngine, baseline_bucket
from netaegis.ml.bundle import BundleError
from netaegis.ml.detector import PROFILES, Detector
from netaegis.report import build_pdf
from netaegis.schema import FEATURES
from netaegis.sim.replay import Replayer

log = logging.getLogger("netaegis")
WEB = Path(__file__).parent / "web"
SAMPLES = ROOT / "samples"


class State:
    settings = None
    db: Database = None
    detector: Detector | None = None
    engine: LiveEngine | None = None
    replayer: Replayer | None = None
    pool: ThreadPoolExecutor = None
    login_fail: dict = {}
    started = time.time()


S = State()


def _load_detector() -> Detector:
    """Charge les modèles livrés ; s'ils sont illisibles (autre version de xgboost / scikit-learn) et que NETAEGIS_AUTO_TRAIN=1, entraîne un modèle de
    démonstration dans data_dir/models_auto (jamais par-dessus le dossier de modèles : un modèle réel ne doit pas être écrasé par une démo)."""
    try:
        return Detector.from_dir(S.settings.model_dir, S.settings.profile)
    except BundleError as exc:
        if not S.settings.auto_train:
            raise
        auto = S.settings.data_dir / "models_auto"
        log.warning("%s", exc)
        if not (auto / "bundle.joblib").exists():
            log.warning("Entraînement d'un modèle de démonstration dans %s (quelques minutes, une seule fois)…", auto)
            from netaegis.ml.train import run_sim
            run_sim(auto, base_rate=500.0, with_gnn=False, verbose=False)
        return Detector.from_dir(auto, S.settings.profile)


def init_state(settings=None) -> None:
    S.settings = settings or get_settings()
    S.db = Database(S.settings.database_url)
    S.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")
    bundle = S.settings.model_dir / "bundle.joblib"
    if bundle.exists():
        S.detector = _load_detector()
        if not S.settings.use_gnn:
            S.detector.gnn = None
        S.engine = LiveEngine(S.db, S.detector, S.settings)
        S.replayer = Replayer(S.engine, S.settings.data_dir / "sim")
    else:
        log.warning("Aucun modèle dans %s : lancez `python -m netaegis.ml.train` (l'API démarre en mode dégradé).", S.settings.model_dir)
    with S.db.session() as s:
        if s.query(User).count() == 0:
            s.add(User(username=S.settings.admin_user, pw_hash=sec.hash_password(S.settings.admin_password), role="admin"))
            log.warning("Compte administrateur créé : %s%s", S.settings.admin_user, " (mot de passe de démonstration : à changer)" if S.settings.generated_password else "")
        for sc in s.query(Scan).filter(Scan.status.in_(["queued", "running"])).all():
            sc.status, sc.error = "failed", "Interrompu par un redémarrage du serveur."


@asynccontextmanager
async def lifespan(app: FastAPI):
    if S.db is None:
        init_state()
    task = asyncio.create_task(_watchdog())
    yield
    task.cancel()
    S.pool.shutdown(wait=False, cancel_futures=True)


async def _watchdog():
    """Capteur silencieux : alerte quand un capteur actif ne donne plus signe de vie (panne, coupure réseau, agent arrêté)."""
    while True:
        await asyncio.sleep(60)
        try:
            now = time.time()
            with S.db.session() as s:
                for sn in s.query(Sensor).filter(Sensor.active.is_(True), Sensor.last_seen > 0).all():
                    key = f"sensor-offline|{sn.name}"
                    if now - sn.last_seen > 600 and S.engine and key not in S.engine.open:
                        inc = Incident(source="live", attack_type="Sensor offline", severity="high", src=sn.name, dst="*", first_seen=now, last_seen=now, n_flows=0, max_score=1.0,
                                       detail={"key": key, "method": "heartbeat", "ports": [], "samples": [], "last_seen": sn.last_seen})
                        s.add(inc)
                        s.flush()
                        S.engine.open[key] = (inc.id, now)
                        S.engine.publish("incident", id=inc.id, severity="high", attack_type="Sensor offline", src=sn.name, dst="*", n_flows=0, ts=now)
                    elif now - sn.last_seen <= 600:
                        S.engine and S.engine.open.pop(f"sensor-offline|{sn.name}", None)
        except Exception:                              # noqa: BLE001
            log.exception("watchdog")


app = FastAPI(title="NetAegis", version="1.0.0", description="Détection d'intrusion réseau par graphes (E-GraphSAGE + XGBoost + anomalies).", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
if get_settings().cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    csp = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; font-src 'self'; frame-ancestors 'none'"
    if request.url.path == "/api/docs":     # Swagger UI est servi par jsDelivr (internet requis) : CSP assouplie sur cette seule page
        csp = ("default-src 'self'; img-src 'self' data: https://fastapi.tiangolo.com https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
               "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; connect-src 'self'; frame-ancestors 'none'")
    resp.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Content-Security-Policy": csp})
    return resp


# ----------------------------------------------------------------------------- auth
def user_from(request: Request, token: str | None = Query(None)) -> dict:
    h = request.headers.get("authorization", "")
    tok = h[7:] if h.lower().startswith("bearer ") else token
    data = sec.read_token(tok, S.settings.secret) if tok else None
    if not data:
        raise HTTPException(401, "Authentification requise.")
    return data


def need(role: str):
    def dep(u: dict = Depends(user_from)) -> dict:
        if sec.ROLES.get(u["role"], 0) < sec.ROLES[role]:
            raise HTTPException(403, f"Rôle « {role} » requis.")
        return u
    return dep


def engine() -> LiveEngine:
    if S.engine is None:
        raise HTTPException(503, "Aucun modèle chargé. Entraînez-en un : python -m netaegis.ml.train --source sim")
    return S.engine


class Login(BaseModel):
    username: str
    password: str


@app.post("/api/auth/login")
def login(body: Login, request: Request):
    ip = request.client.host if request.client else "?"
    fails = [t for t in S.login_fail.get(ip, []) if time.time() - t < 300]
    if len(fails) >= 10:
        raise HTTPException(429, "Trop de tentatives. Réessayez dans quelques minutes.")
    with S.db.session() as s:
        u = s.query(User).filter(User.username == body.username).first()
        if u and u.locked_until > time.time():
            raise HTTPException(423, "Compte verrouillé temporairement.")
        if not u or not u.active or not sec.verify_password(body.password, u.pw_hash):
            S.login_fail[ip] = fails + [time.time()]
            if u:
                u.failed = (u.failed or 0) + 1
                if u.failed >= 8:
                    u.locked_until, u.failed = time.time() + 900, 0
            s.commit()
            S.db.audit(body.username, "login_failed", ip)
            raise HTTPException(401, "Identifiants invalides.")
        u.failed = 0
        role, name = u.role, u.username
        weak = sec.verify_password("netaegis-demo", u.pw_hash)
    S.db.audit(name, "login", ip)
    return {"token": sec.make_token(name, role, S.settings.secret, S.settings.token_minutes), "user": {"username": name, "role": role}, "default_password": weak}


@app.get("/api/auth/me")
def me(u: dict = Depends(user_from)):
    return {"username": u["sub"], "role": u["role"]}


class PwChange(BaseModel):
    old: str
    new: str = Field(min_length=12)


@app.post("/api/auth/password")
def change_password(body: PwChange, u: dict = Depends(user_from)):
    with S.db.session() as s:
        row = s.query(User).filter(User.username == u["sub"]).first()
        if not row or not sec.verify_password(body.old, row.pw_hash):
            raise HTTPException(400, "Ancien mot de passe incorrect.")
        row.pw_hash = sec.hash_password(body.new)
    S.db.audit(u["sub"], "password_change")
    return {"ok": True}


class NewUser(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=12)
    role: str = "analyst"


@app.get("/api/users")
def users(u: dict = Depends(need("admin"))):
    with S.db.session() as s:
        return [{"id": x.id, "username": x.username, "role": x.role, "active": x.active, "created": x.created} for x in s.query(User).all()]


@app.post("/api/users", status_code=201)
def add_user(body: NewUser, u: dict = Depends(need("admin"))):
    if body.role not in sec.ROLES:
        raise HTTPException(400, "Rôle invalide.")
    with S.db.session() as s:
        if s.query(User).filter(User.username == body.username).first():
            raise HTTPException(409, "Ce nom d'utilisateur existe déjà.")
        s.add(User(username=body.username, pw_hash=sec.hash_password(body.password), role=body.role))
    S.db.audit(u["sub"], "user_create", body.username)
    return {"ok": True}


@app.delete("/api/users/{uid}")
def del_user(uid: int, u: dict = Depends(need("admin"))):
    with S.db.session() as s:
        row = s.get(User, uid)
        if not row:
            raise HTTPException(404)
        if row.username == u["sub"]:
            raise HTTPException(400, "Vous ne pouvez pas supprimer votre propre compte.")
        s.delete(row)
    S.db.audit(u["sub"], "user_delete", str(uid))
    return {"ok": True}


# ----------------------------------------------------------------------------- santé / métriques
@app.get("/api/health")
def health():
    return {"status": "ok" if S.engine else "degraded", "model": bool(S.engine), "uptime_s": int(time.time() - S.started), "version": app.version}


@app.get("/metrics")
def metrics():
    st = S.engine.state if S.engine else {}
    lines = [f"netaegis_flows_total {st.get('flows', 0)}", f"netaegis_attacks_total {st.get('attacks', 0)}", f"netaegis_batches_total {st.get('batches', 0)}",
             f"netaegis_last_batch_ms {st.get('last_batch_ms', 0):.1f}", f"netaegis_uptime_seconds {int(time.time() - S.started)}", f"netaegis_model_loaded {1 if S.engine else 0}"]
    return Response("\n".join(lines) + "\n", media_type="text/plain")


# ----------------------------------------------------------------------------- modèle
@app.get("/api/model")
def model_info(u: dict = Depends(user_from)):
    if S.detector is None:
        return {"loaded": False, "message": "Aucun modèle. Lancez : python -m netaegis.ml.train --source sim"}
    b, d = S.detector.b, S.detector
    ov = d.override
    return {"loaded": True, "version": b.version, "trained_on": b.trained_on, "is_demo": b.is_demo, "profile": d.profile, "profiles": list(PROFILES), "created": b.created,
            "threshold": d.threshold, "operating_points": (ov or {}).get("operating_points") or b.thresholds["operating_points"], "anomaly_threshold": (ov or {}).get("anomaly", b.thresholds["anomaly"]),
            "calibration": ov, "gnn": d.gnn is not None, "classes": b.multi_classes, "training_profile": b.profile, "metrics": b.metrics, "notes": b.notes,
            "n_features": len(FEATURES), "drift": S.engine.drift() if S.engine else None, "allowlist": d.allow}


class ProfileBody(BaseModel):
    profile: str


@app.post("/api/model/profile")
def set_profile(body: ProfileBody, u: dict = Depends(need("analyst"))):
    try:
        engine().set_profile(body.profile)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    S.db.audit(u["sub"], "profile", body.profile)
    return {"profile": body.profile, "threshold": S.detector.threshold}


@app.put("/api/allowlist")
def put_allowlist(rules: list[dict], u: dict = Depends(need("analyst"))):
    clean = [{k: r.get(k) for k in ("src", "dst", "port", "note") if r.get(k) not in (None, "")} for r in rules[:200]]
    engine().set_allowlist(clean)
    S.db.audit(u["sub"], "allowlist", f"{len(clean)} règles")
    return clean


@app.post("/api/model/calibrate")
async def calibrate(file: UploadFile = File(...), u: dict = Depends(need("admin"))):
    path = await _save_upload(file)
    try:
        flows, _ = scanner.load_flows(path)
        ov = engine().calibrate(flows)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        path.unlink(missing_ok=True)
    S.db.audit(u["sub"], "calibrate", f"{ov['n_flows']} flux")
    return ov


@app.delete("/api/model/calibrate")
def clear_calibration(u: dict = Depends(need("admin"))):
    engine().clear_calibration()
    S.db.audit(u["sub"], "calibrate_clear")
    return {"ok": True}


# ----------------------------------------------------------------------------- scans
async def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "x").suffix.lower()[:10]
    path = S.settings.data_dir / "uploads" / f"{uuid.uuid4().hex}{suffix}"
    limit, size = S.settings.max_upload_mb * 1024 * 1024, 0
    with open(path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close(); path.unlink(missing_ok=True)
                raise HTTPException(413, f"Fichier trop volumineux (maximum {S.settings.max_upload_mb} Mo).")
            out.write(chunk)
    return path


def _run_scan_job(scan_id: str, path: Path, use_gnn: bool, keep: bool = False):
    def progress(p, stage):
        with S.db.session() as s:
            sc = s.get(Scan, scan_id)
            sc.status, sc.progress, sc.stage = "running", p, stage
    try:
        progress(0.02, "Démarrage")
        df, incidents, summary = scanner.run_scan(path, S.detector, None, progress, use_gnn)
        out = S.settings.data_dir / "scans" / f"{scan_id}.parquet"
        keep_cols = ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                     "label_multi", "score", "p_xgb", "p_gnn", "anomaly", "is_attack", "attack_type", "confidence", "severity", "method", *FEATURES]
        df[[c for c in dict.fromkeys(keep_cols) if c in df.columns]].to_parquet(out, index=False)
        with S.db.session() as s:
            for inc in incidents:
                samples = inc.pop("samples", [])
                top_s, top_t, ports = inc.pop("top_sources"), inc.pop("top_targets"), inc.pop("ports")
                s.add(Incident(source=scan_id, attack_type=inc["attack_type"], severity=inc["severity"], src=inc["src"], dst=inc["dst"], first_seen=inc["first_seen"],
                               last_seen=inc["last_seen"], n_flows=inc["n_flows"], max_score=inc["max_score"],
                               detail={"key": inc["key"], "ports": ports, "top_sources": top_s, "top_targets": top_t, "n_src": inc["n_src"], "n_dst": inc["n_dst"],
                                       "method": inc.get("method", ""), "samples": samples}))
            sc = s.get(Scan, scan_id)
            sc.status, sc.progress, sc.stage, sc.finished = "done", 1.0, "Terminé", time.time()
            sc.n_flows, sc.n_attacks, sc.summary = summary["n_flows"], summary["n_attacks"], summary
    except Exception as exc:                          # noqa: BLE001
        log.exception("scan %s", scan_id)
        with S.db.session() as s:
            sc = s.get(Scan, scan_id)
            sc.status, sc.error, sc.finished = "failed", f"{exc}", time.time()
    finally:
        if not keep:
            path.unlink(missing_ok=True)


def _new_scan(name: str, filename: str, user: str, path: Path, use_gnn: bool, keep: bool = False) -> str:
    if S.detector is None:
        raise HTTPException(503, "Aucun modèle chargé.")
    sid = uuid.uuid4().hex[:12]
    try:
        kind = scanner.detect_kind(path)
    except ValueError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(415, str(exc))
    with S.db.session() as s:
        s.add(Scan(id=sid, name=name or filename, filename=filename, kind=kind, owner=user))
    S.pool.submit(_run_scan_job, sid, path, use_gnn, keep)
    S.db.audit(user, "scan_start", f"{filename} ({kind})")
    return sid


@app.post("/api/scans", status_code=202)
async def create_scan(file: UploadFile = File(...), name: str = Form(""), use_gnn: bool = Form(True), u: dict = Depends(need("analyst"))):
    path = await _save_upload(file)
    return {"id": _new_scan(name, file.filename or path.name, u["sub"], path, use_gnn)}


@app.get("/api/samples")
def samples(u: dict = Depends(user_from)):
    meta = json.loads((SAMPLES / "samples.json").read_text()) if (SAMPLES / "samples.json").exists() else []
    return [m for m in meta if (SAMPLES / m["file"]).exists()]


@app.post("/api/samples/{name}/scan", status_code=202)
def scan_sample(name: str, u: dict = Depends(need("analyst"))):
    src = SAMPLES / Path(name).name
    if not src.exists():
        raise HTTPException(404, "Exemple introuvable.")
    tmp = S.settings.data_dir / "uploads" / f"{uuid.uuid4().hex}{src.suffix}"
    shutil.copy(src, tmp)
    return {"id": _new_scan(f"Exemple : {src.name}", src.name, u["sub"], tmp, True)}


def _scan_row(sc: Scan, full: bool = False) -> dict:
    d = {"id": sc.id, "name": sc.name, "filename": sc.filename, "kind": sc.kind, "status": sc.status, "progress": sc.progress, "stage": sc.stage, "created": sc.created,
         "finished": sc.finished, "n_flows": sc.n_flows, "n_attacks": sc.n_attacks, "error": sc.error, "owner": sc.owner}
    if full:
        d["summary"] = sc.summary
    else:
        sm = sc.summary or {}
        d["incidents"] = sm.get("incidents", 0)
        d["by_severity"] = sm.get("incidents_by_severity", {})
    return d


@app.get("/api/scans")
def list_scans(limit: int = 50, u: dict = Depends(user_from)):
    with S.db.session() as s:
        return [_scan_row(x) for x in s.query(Scan).order_by(Scan.created.desc()).limit(limit).all()]


@app.get("/api/scans/{sid}")
def get_scan(sid: str, u: dict = Depends(user_from)):
    with S.db.session() as s:
        sc = s.get(Scan, sid)
        if not sc:
            raise HTTPException(404, "Analyse introuvable.")
        return _scan_row(sc, True)


@app.delete("/api/scans/{sid}")
def delete_scan(sid: str, u: dict = Depends(need("analyst"))):
    with S.db.session() as s:
        sc = s.get(Scan, sid)
        if not sc:
            raise HTTPException(404)
        s.query(Incident).filter(Incident.source == sid).delete()
        s.delete(sc)
    (S.settings.data_dir / "scans" / f"{sid}.parquet").unlink(missing_ok=True)
    S.db.audit(u["sub"], "scan_delete", sid)
    return {"ok": True}


_cache: dict = {}


def _scan_frame(sid: str) -> pd.DataFrame:
    p = S.settings.data_dir / "scans" / f"{sid}.parquet"
    if not p.exists():
        raise HTTPException(404, "Résultats indisponibles (analyse en cours ou supprimée).")
    m = p.stat().st_mtime
    if sid not in _cache or _cache[sid][0] != m:
        if len(_cache) > 3:
            _cache.pop(next(iter(_cache)))
        _cache[sid] = (m, pd.read_parquet(p))
    return _cache[sid][1]


@app.get("/api/scans/{sid}/flows")
def scan_flows(sid: str, page: int = 1, size: int = Query(50, le=500), attack_only: bool = False, type: str = "", q: str = "", sort: str = "score", desc: bool = True,
               u: dict = Depends(user_from)):
    df = _scan_frame(sid)
    if attack_only:
        df = df[df["is_attack"]]
    if type:
        df = df[df["attack_type"] == type]
    if q:
        m = df["src_ip"].str.contains(q, regex=False) | df["dst_ip"].str.contains(q, regex=False) | df["dst_port"].astype(str).eq(q)
        df = df[m]
    if sort in df.columns:
        df = df.sort_values(sort, ascending=not desc, kind="stable")
    total = len(df)
    cols = ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "score", "p_gnn", "attack_type",
            "severity", "is_attack", "label_multi"]
    page_df = df.iloc[(page - 1) * size: page * size][[c for c in cols if c in df.columns]]
    return {"total": total, "page": page, "size": size, "rows": json.loads(page_df.to_json(orient="records"))}


@app.get("/api/scans/{sid}/flows/{fid}/explain")
def explain_flow(sid: str, fid: str, u: dict = Depends(user_from)):
    df = _scan_frame(sid)
    row = df[df["flow_id"] == fid]
    if row.empty:
        raise HTTPException(404, "Flux introuvable.")
    e = S.detector.explain(row, top=10)[0]
    r = row.iloc[0]
    return {"flow_id": fid, "src": r["src_ip"], "dst": r["dst_ip"], "dst_port": int(r["dst_port"]), "score": float(r["score"]), "p_xgb": float(r["p_xgb"]),
            "p_gnn": None if pd.isna(r.get("p_gnn")) else float(r["p_gnn"]), "attack_type": r["attack_type"], "explain": e, "global_importance": S.detector.global_importance(8)}


def _incident_row(i: Incident, full: bool = False) -> dict:
    d = {"id": i.id, "source": i.source, "attack_type": i.attack_type, "severity": i.severity, "src": i.src, "dst": i.dst, "first_seen": i.first_seen, "last_seen": i.last_seen,
         "n_flows": i.n_flows, "max_score": i.max_score, "status": i.status, "note": i.note, "assignee": i.assignee, "updated": i.updated}
    det = i.detail or {}
    d["ports"] = det.get("ports", [])
    d["method"] = det.get("method", "")
    if full:
        d["detail"] = det
    return d


@app.get("/api/scans/{sid}/incidents")
def scan_incidents(sid: str, u: dict = Depends(user_from)):
    with S.db.session() as s:
        rows = s.query(Incident).filter(Incident.source == sid).order_by(Incident.first_seen).all()
        return [_incident_row(i, True) for i in rows]


@app.get("/api/scans/{sid}/report.{fmt}")
def scan_report(sid: str, fmt: str, u: dict = Depends(user_from)):
    with S.db.session() as s:
        sc = s.get(Scan, sid)
        if not sc or sc.status != "done":
            raise HTTPException(404, "Analyse introuvable ou non terminée.")
        incs = [_incident_row(i, True) for i in s.query(Incident).filter(Incident.source == sid).order_by(Incident.first_seen).all()]
        name = sc.name
        if fmt == "pdf":
            data = build_pdf(sc, incs)
            return Response(data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="netaegis-{sid}.pdf"'})
        if fmt == "json":
            return JSONResponse({"scan": _scan_row(sc, True), "incidents": incs}, headers={"Content-Disposition": f'attachment; filename="netaegis-{sid}.json"'})
    if fmt == "csv":
        df = _scan_frame(sid)
        buf = io.StringIO()
        df[df["is_attack"]][["flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "ts_end", "attack_type", "severity", "score", "method"]].to_csv(buf, index=False)
        return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="netaegis-{sid}-alertes.csv"'})
    raise HTTPException(404, "Format inconnu (pdf, csv, json).")


# ----------------------------------------------------------------------------- détection directe (JSON) et ingestion capteurs
class FlowBatch(BaseModel):
    flows: list[dict] = Field(max_length=20000)


def _frame_from(flows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(flows)
    if df.empty:
        raise HTTPException(400, "Lot vide.")
    miss = [f for f in FEATURES if f not in df.columns]
    if len(miss) > 30:
        raise HTTPException(400, f"Features manquantes ({len(miss)}/69). Exemple : {miss[:5]}. Format attendu : voir /api/docs.")
    for c in miss:
        df[c] = 0.0
    now = time.time()
    if "ts_end" not in df:
        df["ts_end"] = now
    for c, v in (("src_ip", "0.0.0.0"), ("dst_ip", "0.0.0.0"), ("src_port", 0), ("dst_port", 0)):
        if c not in df:
            df[c] = v
    if "flow_id" not in df:
        df["flow_id"] = [uuid.uuid4().hex[:16] for _ in range(len(df))]
    df["ts_end"] = pd.to_numeric(df["ts_end"], errors="coerce").fillna(now)
    return df


@app.post("/api/detect")
def detect(body: FlowBatch, explain: bool = False, u: dict = Depends(need("analyst"))):
    if S.detector is None:
        raise HTTPException(503, "Aucun modèle chargé.")
    df = _frame_from(body.flows)
    pred = S.detector.predict(df)
    out = pd.concat([df[["flow_id"]], pred], axis=1)
    res = json.loads(out.to_json(orient="records"))
    if explain:
        for r, e in zip(res, S.detector.explain(df, top=5)):
            r["explain"] = e
    return {"model": S.detector.b.version, "threshold": S.detector.threshold, "results": res}


def sensor_auth(x_api_key: str = Header(None)) -> str:
    if not x_api_key:
        raise HTTPException(401, "En-tête X-API-Key requis.")
    with S.db.session() as s:
        row = s.query(Sensor).filter(Sensor.key_hash == sec.hash_key(x_api_key), Sensor.active.is_(True)).first()
        if not row:
            raise HTTPException(401, "Clé de capteur invalide.")
        return row.name


@app.post("/api/ingest")
def ingest(body: FlowBatch, sensor: str = Depends(sensor_auth)):
    return engine().ingest(_frame_from(body.flows), sensor=sensor)


class SensorNew(BaseModel):
    name: str = Field(min_length=2, max_length=80)


@app.get("/api/sensors")
def sensors(u: dict = Depends(user_from)):
    with S.db.session() as s:
        return [{"id": x.id, "name": x.name, "prefix": x.key_prefix, "active": x.active, "created": x.created, "last_seen": x.last_seen, "flows_total": x.flows_total,
                 "online": bool(x.last_seen and time.time() - x.last_seen < 600)} for x in s.query(Sensor).all()]


@app.post("/api/sensors", status_code=201)
def add_sensor(body: SensorNew, u: dict = Depends(need("admin"))):
    key, h, prefix = sec.new_api_key()
    with S.db.session() as s:
        if s.query(Sensor).filter(Sensor.name == body.name).first():
            raise HTTPException(409, "Un capteur porte déjà ce nom.")
        s.add(Sensor(name=body.name, key_hash=h, key_prefix=prefix))
    S.db.audit(u["sub"], "sensor_create", body.name)
    return {"name": body.name, "api_key": key, "note": "Cette clé ne sera plus affichée : conservez-la."}


@app.delete("/api/sensors/{sid}")
def del_sensor(sid: int, u: dict = Depends(need("admin"))):
    with S.db.session() as s:
        row = s.get(Sensor, sid)
        if not row:
            raise HTTPException(404)
        s.delete(row)
    S.db.audit(u["sub"], "sensor_delete", str(sid))
    return {"ok": True}


# ----------------------------------------------------------------------------- live
@app.get("/api/live/status")
def live_status(u: dict = Depends(user_from)):
    e = engine()
    st = dict(e.state)
    with S.db.session() as s:
        new = s.query(Incident).filter(Incident.source == "live", Incident.status == "new").count()
        crit = s.query(Incident).filter(Incident.source == "live", Incident.status == "new", Incident.severity.in_(["critical", "high"])).count()
        n_sensors = s.query(Sensor).filter(Sensor.active.is_(True)).count()
        online = s.query(Sensor).filter(Sensor.active.is_(True), Sensor.last_seen > time.time() - 600).count()
    sim = S.replayer.status if S.replayer else {}
    return {**st, "open_incidents": new, "urgent_incidents": crit, "sensors": n_sensors, "sensors_online": online, "sim": sim, "profile": S.detector.profile,
            "threshold": S.detector.threshold, "gnn": S.detector.gnn is not None, "now": time.time()}


@app.get("/api/live/timeline")
def live_timeline(hours: float = 24, end: float | None = None, buckets: int = 96, u: dict = Depends(user_from)):
    e = engine()
    end = end or e.state["last_event_ts"] or time.time()
    start = end - hours * 3600
    with S.db.session() as s:
        rows = s.query(MinuteStat).filter(MinuteStat.minute >= int(start // 60), MinuteStat.minute <= int(end // 60)).all()
    width = max(60.0, float(np.ceil(hours * 3600 / buckets / 60) * 60))
    n = int(np.ceil((end - start) / width))
    flows, att = np.zeros(n), np.zeros(n)
    by_type: dict = {}
    for r in rows:
        i = min(int((r.minute * 60 - start) // width), n - 1)
        flows[i] += r.flows
        att[i] += r.attacks
        for k, v in (r.by_type or {}).items():
            by_type.setdefault(k, np.zeros(n))[i] += v
    return {"start": start, "end": end, "width": width, "flows": flows.tolist(), "attacks": att.tolist(), "by_type": {k: v.tolist() for k, v in by_type.items()}}


@app.get("/api/live/heatmap")
def live_heatmap(days: int = 7, u: dict = Depends(user_from)):
    """Matrice jour de semaine x heure (volume et part d'attaques) : montre d'un coup d'œil ce qui se passe la nuit et le week-end."""
    e = engine()
    end = e.state["last_event_ts"] or time.time()
    with S.db.session() as s:
        rows = s.query(MinuteStat).filter(MinuteStat.minute >= int((end - days * 86400) // 60)).all()
    flows, att = np.zeros((7, 24)), np.zeros((7, 24))
    for r in rows:
        t = r.minute * 60
        d, h = int(t // 86400 + 3) % 7, int(t % 86400 // 3600)
        flows[d, h] += r.flows
        att[d, h] += r.attacks
    return {"flows": flows.tolist(), "attacks": att.tolist(), "days": ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]}


@app.get("/api/live/baseline")
def live_baseline(u: dict = Depends(user_from)):
    with S.db.session() as s:
        rows = {r.bucket: r for r in s.query(HourBaseline).all()}
    out = []
    for b in range(48):
        r = rows.get(b)
        out.append({"bucket": b, "weekend": b >= 24, "hour": b % 24, "n": r.n if r else 0, "mean": r.mean if r else 0.0, "std": float(np.sqrt(r.m2 / (r.n - 1))) if r and r.n > 1 else 0.0})
    return out


@app.get("/api/live/hosts")
def live_hosts(limit: int = 15, u: dict = Depends(user_from)):
    with S.db.session() as s:
        rows = s.query(HostStat).order_by((HostStat.attacks_out + HostStat.attacks_in).desc()).limit(limit).all()
        return [{"ip": r.ip, "flows_out": r.flows_out, "flows_in": r.flows_in, "attacks_out": r.attacks_out, "attacks_in": r.attacks_in, "types": r.types, "last_seen": r.last_seen,
                 "risk": round(min(1.0, (r.attacks_out + r.attacks_in) / max(r.flows_out + r.flows_in, 1) * 3 + (r.attacks_out + r.attacks_in) / 2000), 3)} for r in rows]


@app.get("/api/live/types")
def live_types(hours: float = 168, u: dict = Depends(user_from)):
    e = engine()
    end = e.state["last_event_ts"] or time.time()
    with S.db.session() as s:
        rows = s.query(MinuteStat).filter(MinuteStat.minute >= int((end - hours * 3600) // 60)).all()
    tot: dict = {}
    for r in rows:
        for k, v in (r.by_type or {}).items():
            tot[k] = tot.get(k, 0) + v
    return {"types": tot, "flows": sum(r.flows for r in rows), "attacks": sum(r.attacks for r in rows)}


@app.get("/api/live/graph")
def live_graph(window_s: float = 900, u: dict = Depends(user_from)):
    return engine().graph(window_s)


@app.get("/api/live/stream")
async def live_stream(request: Request, u: dict = Depends(user_from)):
    e = engine()

    async def gen():
        last = e.event_id
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                return
            for ev in e.events_since(last):
                last = ev["id"]
                yield f"id: {ev['id']}\nevent: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"
            yield ": ping\n\n"
            await asyncio.sleep(1.0)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/live/data")
def reset_live(u: dict = Depends(need("admin"))):
    """Efface les données live (démo)."""
    e = engine()
    with e.lock:
        with S.db.session() as s:
            for t in (MinuteStat, HostStat, HourBaseline):
                s.query(t).delete()
            s.query(Incident).filter(Incident.source == "live").delete()
        e.open.clear(); e.pending.clear(); e.buffer = e.buffer.iloc[0:0]; e.hour_counts.clear(); e.finalized_hours.clear(); e.score_hist.clear(); e.seen_set.clear(); e.seen_ids.clear()
        e.state.update(flows=0, attacks=0, last_event_ts=0.0, batches=0)
    S.db.audit(u["sub"], "live_reset")
    return {"ok": True}


# ----------------------------------------------------------------------------- incidents
@app.get("/api/incidents")
def incidents(source: str = "live", status: str = "", severity: str = "", type: str = "", q: str = "", limit: int = Query(50, le=500), offset: int = 0, order: str = "recent",
              u: dict = Depends(user_from)):
    with S.db.session() as s:
        qs = s.query(Incident).filter(Incident.source == source)
        if status:
            qs = qs.filter(Incident.status.in_(status.split(",")))
        if severity:
            qs = qs.filter(Incident.severity.in_(severity.split(",")))
        if type:
            qs = qs.filter(Incident.attack_type == type)
        if q:
            qs = qs.filter((Incident.src.contains(q)) | (Incident.dst.contains(q)))
        total = qs.count()
        qs = qs.order_by(Incident.last_seen.desc() if order == "recent" else Incident.n_flows.desc())
        return {"total": total, "rows": [_incident_row(i) for i in qs.offset(offset).limit(limit).all()]}


@app.get("/api/incidents/stats")
def incident_stats(source: str = "live", u: dict = Depends(user_from)):
    with S.db.session() as s:
        rows = s.query(Incident).filter(Incident.source == source).all()
    by_sev, by_type, by_status = {}, {}, {}
    for r in rows:
        by_sev[r.severity] = by_sev.get(r.severity, 0) + 1
        by_type[r.attack_type] = by_type.get(r.attack_type, 0) + 1
        by_status[r.status] = by_status.get(r.status, 0) + 1
    return {"total": len(rows), "by_severity": by_sev, "by_type": by_type, "by_status": by_status}


@app.get("/api/incidents/{iid}")
def incident(iid: int, u: dict = Depends(user_from)):
    with S.db.session() as s:
        row = s.get(Incident, iid)
        if not row:
            raise HTTPException(404, "Incident introuvable.")
        return _incident_row(row, True)


class IncidentPatch(BaseModel):
    status: str | None = None
    note: str | None = None
    assignee: str | None = None


@app.patch("/api/incidents/{iid}")
def patch_incident(iid: int, body: IncidentPatch, u: dict = Depends(need("analyst"))):
    if body.status and body.status not in ("new", "ack", "resolved", "false_positive"):
        raise HTTPException(400, "Statut invalide.")
    with S.db.session() as s:
        row = s.get(Incident, iid)
        if not row:
            raise HTTPException(404)
        if body.status:
            row.status = body.status
            if S.engine and body.status in ("resolved", "false_positive"):
                S.engine.open.pop((row.detail or {}).get("key", ""), None)
        if body.note is not None:
            row.note = body.note[:2000]
        if body.assignee is not None:
            row.assignee = body.assignee[:64]
        row.updated = time.time()
        out = _incident_row(row)
    S.db.audit(u["sub"], "incident_update", f"{iid} {body.status or ''}")
    return out


class BulkPatch(BaseModel):
    ids: list[int]
    status: str


@app.post("/api/incidents/bulk")
def bulk_incidents(body: BulkPatch, u: dict = Depends(need("analyst"))):
    if body.status not in ("new", "ack", "resolved", "false_positive"):
        raise HTTPException(400, "Statut invalide.")
    with S.db.session() as s:
        for row in s.query(Incident).filter(Incident.id.in_(body.ids[:1000])).all():
            row.status, row.updated = body.status, time.time()
            if S.engine and body.status in ("resolved", "false_positive"):
                S.engine.open.pop((row.detail or {}).get("key", ""), None)
    S.db.audit(u["sub"], "incident_bulk", f"{len(body.ids)} -> {body.status}")
    return {"ok": True}


# ----------------------------------------------------------------------------- simulateur
class SimStart(BaseModel):
    speed: float = Field(3600, ge=60, le=200000)
    days: int = Field(7, ge=1, le=7)
    gnn: bool = True


@app.get("/api/sim/status")
def sim_status(u: dict = Depends(user_from)):
    return S.replayer.status if S.replayer else {"running": False}


@app.post("/api/sim/start")
def sim_start(body: SimStart, u: dict = Depends(need("analyst"))):
    e = engine()
    try:
        S.replayer.start(body.speed, body.days, gnn=body.gnn)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    S.db.audit(u["sub"], "sim_start", f"x{body.speed} {body.days}j")
    return S.replayer.status


@app.post("/api/sim/stop")
def sim_stop(u: dict = Depends(need("analyst"))):
    engine()
    S.replayer.stop()
    return {"ok": True}


@app.get("/api/audit")
def audit(limit: int = 100, u: dict = Depends(need("admin"))):
    with S.db.session() as s:
        return [{"ts": a.ts, "user": a.user, "action": a.action, "detail": a.detail} for a in s.query(Audit).order_by(Audit.id.desc()).limit(limit).all()]


# ----------------------------------------------------------------------------- interface web
@app.get("/")
def landing():
    return FileResponse(WEB / "index.html")


@app.get("/app")
def spa():
    return FileResponse(WEB / "app.html")


if WEB.exists():
    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
