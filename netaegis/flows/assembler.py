"""Assemblage de paquets en flux bidirectionnels (façon CICFlowMeter) puis calcul des features.

Un flux = 5-uplet (protocole, IP/port de chaque côté) ; le premier paquet vu définit le sens « aller ».
Fin d'un flux : RST, FIN dans les deux sens (au paquet suivant), timeout de flux de 120 s (comme CICFlowMeter),
ou inactivité > `idle_timeout` (mode flux continu), ou fin de capture (`flush`).
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from netaegis.flows.features import FIN, RST, flow_features
from netaegis.schema import FEATURES

FLOW_TIMEOUT_S = 120.0


@dataclass
class _Flow:
    proto: int
    src: str
    sport: int
    dst: str
    dport: int
    start: float
    ts: list = field(default_factory=list)
    plen: list = field(default_factory=list)
    hlen: list = field(default_factory=list)
    d: list = field(default_factory=list)
    fl: list = field(default_factory=list)
    win: list = field(default_factory=list)
    fin_dirs: set = field(default_factory=set)
    closing: bool = False

    def add(self, ts, plen, hlen, d, fl, win):
        self.ts.append(ts); self.plen.append(plen); self.hlen.append(hlen); self.d.append(d); self.fl.append(fl); self.win.append(win)


def _record(f: _Flow) -> dict:
    ts = np.asarray(f.ts)
    order = np.argsort(ts, kind="stable")
    arrays = [np.asarray(a)[order] for a in (f.ts, f.plen, f.hlen, f.d, f.fl, f.win)]
    feats = flow_features(*arrays, f.proto)
    fid = hashlib.sha1(f"{f.proto}|{f.src}|{f.sport}|{f.dst}|{f.dport}|{f.start:.6f}".encode()).hexdigest()[:16]
    return {"flow_id": fid, "src_ip": f.src, "dst_ip": f.dst, "src_port": f.sport, "dst_port": f.dport,
            "ts_start": float(arrays[0][0]), "ts_end": float(arrays[0][-1]), **dict(zip(FEATURES, feats))}


class FlowAssembler:
    def __init__(self, flow_timeout: float = FLOW_TIMEOUT_S, idle_timeout: float | None = None):
        self.flow_timeout, self.idle_timeout = flow_timeout, idle_timeout
        self.active: dict[tuple, _Flow] = {}
        self.done: list[dict] = []
        self.packets = 0

    def feed(self, ts: float, proto: int, src: str, sport: int, dst: str, dport: int, plen: int, hlen: int, flags: int = 0, win: int = -1) -> None:
        self.packets += 1
        key = (proto,) + tuple(sorted(((src, sport), (dst, dport))))
        flow = self.active.get(key)
        if flow is not None and ts - flow.start > self.flow_timeout:
            self.done.append(_record(self.active.pop(key)))
            flow = None
        if flow is None:
            flow = self.active[key] = _Flow(proto, src, sport, dst, dport, ts)
        direction = 0 if (src, sport) == (flow.src, flow.sport) else 1
        flow.add(ts, plen, hlen, direction, flags, win)
        if proto == 6:
            if flags & RST:
                self.done.append(_record(self.active.pop(key)))
                return
            if flow.closing:
                self.done.append(_record(self.active.pop(key)))
                return
            if flags & FIN:
                flow.fin_dirs.add(direction)
                flow.closing = len(flow.fin_dirs) == 2

    def expire(self, now: float) -> None:
        if self.idle_timeout is None:
            return
        for key in [k for k, f in self.active.items() if now - f.ts[-1] > self.idle_timeout]:
            self.done.append(_record(self.active.pop(key)))

    def flush(self) -> None:
        for key in list(self.active):
            self.done.append(_record(self.active.pop(key)))

    def take(self) -> pd.DataFrame:
        out, self.done = self.done, []
        return pd.DataFrame(out) if out else pd.DataFrame(columns=["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_start", "ts_end", *FEATURES])
