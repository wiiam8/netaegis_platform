"""Relecture ACCÉLÉRÉE d'une semaine de trafic dans le moteur live (démo 24 h/24, 7 j/7 et test de charge)."""

import threading
import time
from pathlib import Path

import pandas as pd

from netaegis.sim.week import WEEK_START, generate_week


class Replayer:
    def __init__(self, engine, cache_dir: Path):
        self.engine, self.cache_dir = engine, Path(cache_dir)
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.status = {"running": False, "progress": 0.0, "sim_time": None, "speed": 0, "flows_sent": 0, "total": 0, "error": "", "stage": "idle"}

    def start(self, speed: float = 3600.0, days: int = 7, seed: int = 99, chunk_s: float = 300.0, gnn: bool = True) -> None:
        if self.thread and self.thread.is_alive():
            raise RuntimeError("Une simulation est déjà en cours.")
        self.stop_flag.clear()
        self.status = {"running": True, "progress": 0.0, "sim_time": None, "speed": speed, "flows_sent": 0, "total": 0, "error": "", "stage": "génération du trafic"}
        self.thread = threading.Thread(target=self._run, args=(speed, days, seed, chunk_s, gnn), daemon=True, name="replay")
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag.set()

    def _run(self, speed, days, seed, chunk_s, gnn):
        saved_gnn = self.engine.det.gnn
        try:
            path = self.cache_dir / f"sim_week_{seed}_{days}d.parquet"
            if path.exists():
                df = pd.read_parquet(path)
            else:
                df = generate_week(seed=seed, days=days, base_rate=1500.0, attacks_per_week=14)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                df.to_parquet(path, index=False)
            df = df.sort_values("ts_end").reset_index(drop=True)
            df["flow_id"] = "rp" + str(seed) + "-" + df["flow_id"].astype(str)
            self.status.update(total=len(df), stage="relecture")
            if not gnn:
                self.engine.det.gnn = None
            t_lo, t_hi = float(df["ts_end"].min()), float(df["ts_end"].max())
            cur, sent = t_lo, 0
            while cur < t_hi and not self.stop_flag.is_set():
                tick = time.time()
                chunk = df[(df["ts_end"] >= cur) & (df["ts_end"] < cur + chunk_s)]
                if len(chunk):
                    self.engine.ingest(chunk.drop(columns=[c for c in ("label_multi", "label_bin", "day") if c in chunk.columns]), sensor=None)
                    sent += len(chunk)
                cur += chunk_s
                self.status.update(progress=(cur - t_lo) / max(t_hi - t_lo, 1), sim_time=cur, flows_sent=sent)
                wait = chunk_s / speed - (time.time() - tick)
                if wait > 0:
                    self.stop_flag.wait(wait)
            self.status["stage"] = "arrêtée" if self.stop_flag.is_set() else "terminée"
        except Exception as exc:                          # noqa: BLE001 - on remonte l'erreur dans le statut
            self.status.update(error=f"{type(exc).__name__}: {exc}", stage="erreur")
        finally:
            self.engine.det.gnn = saved_gnn
            self.status["running"] = False
