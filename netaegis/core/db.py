"""Base de données (SQLAlchemy 2) : SQLite par défaut (mode WAL), PostgreSQL via DATABASE_URL."""

import json
import time
from contextlib import contextmanager

from sqlalchemy import JSON, Boolean, Column, Float, Integer, String, Text, create_engine, event, select
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False)
    pw_hash = Column(String(256), nullable=False)
    role = Column(String(16), nullable=False, default="analyst")        # admin | analyst | viewer
    active = Column(Boolean, default=True)
    created = Column(Float, default=time.time)
    failed = Column(Integer, default=0)
    locked_until = Column(Float, default=0.0)


class Sensor(Base):
    __tablename__ = "sensors"
    id = Column(Integer, primary_key=True)
    name = Column(String(80), unique=True, nullable=False)
    key_hash = Column(String(128), nullable=False)
    key_prefix = Column(String(12))
    active = Column(Boolean, default=True)
    created = Column(Float, default=time.time)
    last_seen = Column(Float, default=0.0)
    flows_total = Column(Integer, default=0)


class Scan(Base):
    __tablename__ = "scans"
    id = Column(String(32), primary_key=True)
    name = Column(String(200))
    filename = Column(String(300))
    kind = Column(String(16))
    status = Column(String(16), default="queued")
    progress = Column(Float, default=0.0)
    stage = Column(String(80), default="")
    created = Column(Float, default=time.time)
    finished = Column(Float, default=0.0)
    n_flows = Column(Integer, default=0)
    n_attacks = Column(Integer, default=0)
    summary = Column(JSON, default=dict)
    error = Column(Text, default="")
    owner = Column(String(64), default="")


class Incident(Base):
    __tablename__ = "incidents"
    id = Column(Integer, primary_key=True)
    source = Column(String(32), index=True)               # 'live' ou id de scan
    attack_type = Column(String(64), index=True)
    severity = Column(String(12), index=True)
    src = Column(String(120))
    dst = Column(String(120))
    first_seen = Column(Float, index=True)
    last_seen = Column(Float, index=True)
    n_flows = Column(Integer, default=0)
    max_score = Column(Float, default=0.0)
    status = Column(String(16), default="new", index=True)  # new | ack | resolved | false_positive
    note = Column(Text, default="")
    assignee = Column(String(64), default="")
    detail = Column(JSON, default=dict)                    # ports, exemples de flux + explications, méthode
    updated = Column(Float, default=time.time)


class MinuteStat(Base):
    __tablename__ = "minute_stats"
    minute = Column(Integer, primary_key=True)             # epoch // 60 (temps des événements)
    flows = Column(Integer, default=0)
    attacks = Column(Integer, default=0)
    by_type = Column(JSON, default=dict)


class HourBaseline(Base):
    """Profil saisonnier du volume : 48 cases (heure x jour ouvré/week-end), moyenne et variance en ligne (Welford)."""
    __tablename__ = "hour_baseline"
    bucket = Column(Integer, primary_key=True)
    n = Column(Integer, default=0)
    mean = Column(Float, default=0.0)
    m2 = Column(Float, default=0.0)


class HostStat(Base):
    __tablename__ = "host_stats"
    ip = Column(String(64), primary_key=True)
    first_seen = Column(Float)
    last_seen = Column(Float)
    flows_out = Column(Integer, default=0)
    flows_in = Column(Integer, default=0)
    attacks_out = Column(Integer, default=0)
    attacks_in = Column(Integer, default=0)
    types = Column(JSON, default=dict)


class Audit(Base):
    __tablename__ = "audit"
    id = Column(Integer, primary_key=True)
    ts = Column(Float, default=time.time)
    user = Column(String(64))
    action = Column(String(64))
    detail = Column(Text, default="")


class Setting(Base):
    __tablename__ = "settings"
    key = Column(String(64), primary_key=True)
    value = Column(Text)


class Database:
    def __init__(self, url: str):
        kwargs = {"connect_args": {"check_same_thread": False, "timeout": 30}} if url.startswith("sqlite") else {"pool_pre_ping": True}
        self.engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _pragma(conn, _):
                cur = conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.close()
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self):
        s = self.Session()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def get_setting(self, key: str, default=None):
        with self.session() as s:
            row = s.get(Setting, key)
            return json.loads(row.value) if row else default

    def set_setting(self, key: str, value) -> None:
        with self.session() as s:
            row = s.get(Setting, key)
            if row:
                row.value = json.dumps(value)
            else:
                s.add(Setting(key=key, value=json.dumps(value)))

    def audit(self, user: str, action: str, detail: str = "") -> None:
        with self.session() as s:
            s.add(Audit(user=user, action=action, detail=detail[:500]))
