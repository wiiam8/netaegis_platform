"""Jeu SYNTHÉTIQUE au schéma réel, pour tester toute la chaîne avant l'arrivée des vraies données.

    python -m src.data.synthetic            # -> data/interim/synthetic_flows.parquet (~30 000 flux, 5 jours)

Différences avec le jeu factice de M4 (src/data/fake.py, dont le train ne contient que du bénin) :
  - mêmes noms de features que le vrai jeu (models/features.json), déjà normalisées ;
  - des attaques dans train, val ET test (split chronologique PAR SEGMENT d'attaque, comme la variante V2 de M4) ;
  - une structure de graphe : un attaquant frappe une victime en rafale (DoS, brute force), un scanner balaie des
    hôtes (PortScan, peu visible dans les features), un bot parle à un serveur C&C (signal faible) ;
  - quelques classes inédites au test (« Infiltration ») pour tester la généralisation.
Ce n'est PAS un substitut aux données réelles : aucun résultat obtenu ici ne se publie.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.m3_config import PROJECT_ROOT

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
# classe -> (jour, flux, décalage des features, features touchées, port destination, motif)
ATTACKS = {
    "FTP-Patator": ("Tuesday", 900, 1.6, 10, 21, "burst"),
    "SSH-Patator": ("Tuesday", 900, 1.6, 10, 22, "burst"),
    "DoS Hulk": ("Wednesday", 1500, 2.0, 14, 80, "burst"),
    "DoS slowloris": ("Wednesday", 700, 1.2, 8, 80, "burst"),
    "Web Attack - Brute Force": ("Thursday", 600, 1.0, 8, 80, "burst"),
    "PortScan": ("Friday", 1600, 0.5, 6, -1, "scan"),
    "DDoS": ("Friday", 1800, 2.2, 14, 80, "burst"),
    "Bot": ("Friday", 500, 0.5, 6, 8080, "beacon"),
    "Infiltration": ("Thursday", 40, 1.5, 10, 445, "burst"),
}
UNSEEN_AT_TRAIN = {"Infiltration"}


def _features_names() -> list[str]:
    path = PROJECT_ROOT / "models" / "features.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return [f"f{i:02d}" for i in range(69)]


def generate(benign_per_day: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    features = _features_names()
    n_f = len(features)
    internal = [f"192.168.10.{i}" for i in range(2, 42)]
    external = [f"203.0.113.{i}" for i in range(1, 60)]
    servers = internal[:6]
    attacker_of = {c: f"172.16.0.{10 + i}" for i, c in enumerate(ATTACKS)}
    rows = []
    t0 = 1_499_000_000.0

    def block(n, day_i, t_lo, t_hi, label, src, dst, dport, shift, touched, sport_fixed=None):
        ts = np.sort(rng.uniform(t_lo, t_hi, n)) + day_i * 86400 + t0
        x = rng.standard_normal((n, n_f)).astype(np.float32)
        if shift:
            cols = rng.choice(n_f, touched, replace=False) if label not in block.cache else block.cache[label]
            block.cache[label] = cols
            x[:, cols] += shift
        return pd.DataFrame({
            "src_ip": src, "dst_ip": dst, "src_port": sport_fixed if sport_fixed is not None else rng.integers(1024, 65535, n),
            "dst_port": dport, "ts_end": ts, "day": DAYS[day_i], "label_multi": label, **{f: x[:, j] for j, f in enumerate(features)},
        })
    block.cache = {}

    for d in range(5):
        n = benign_per_day
        src = rng.choice(internal + external, n)
        dst = rng.choice(internal, n, p=np.r_[np.full(6, 0.08), np.full(len(internal) - 6, 0.52 / (len(internal) - 6))])
        dport = rng.choice([80, 443, 53, 22, 25, 8080, 3389], n, p=[0.3, 0.35, 0.2, 0.04, 0.04, 0.04, 0.03])
        rows.append(block(n, d, 8 * 3600, 17 * 3600, "BENIGN", src, dst, dport, 0.0, 0, None))
    for label, (day, n, shift, touched, dport, pattern) in ATTACKS.items():
        d = DAYS.index(day)
        start = rng.uniform(9 * 3600, 14 * 3600)
        length = rng.uniform(1800, 3600)
        attacker = attacker_of[label]
        if pattern == "scan":
            victims = np.array(internal)
            dst = rng.choice(victims, n)
            port = rng.integers(1, 10000, n)
            rows.append(block(n, d, start, start + length, label, attacker, dst, port, shift, touched))
        elif pattern == "beacon":
            rows.append(block(n, d, start, start + 3 * length, label, rng.choice(internal[6:12], n), rng.choice(external[:2], n), dport, shift, touched))
        else:
            victim = servers[list(ATTACKS).index(label) % len(servers)]
            rows.append(block(n, d, start, start + length, label, attacker, victim, dport, shift, touched))

    frame = pd.concat(rows, ignore_index=True)
    frame["label_bin"] = (frame["label_multi"] != "BENIGN").astype(np.int8)
    frame = frame.sort_values(["day", "ts_end"], kind="stable").reset_index(drop=True)
    frame["flow_id"] = [f"syn-{i:07d}" for i in range(len(frame))]

    # split chronologique PAR SEGMENT (jour, classe) : 60 % train, 15 % val, 25 % test ; les classes inédites vont au test.
    rank = frame.groupby(["day", "label_multi"]).cumcount() / frame.groupby(["day", "label_multi"])["ts_end"].transform("size")
    split = np.where(rank < 0.60, "train", np.where(rank < 0.75, "val", "test"))
    split[frame["label_multi"].isin(UNSEEN_AT_TRAIN).to_numpy()] = "test"
    frame["split"] = pd.Categorical(split, categories=["train", "val", "test"])
    for column in ("src_port", "dst_port"):
        frame[column] = frame[column].astype(np.int32)
    ordered = ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", *features, "label_bin", "label_multi", "split", "day"]
    return frame[ordered]


def synthetic_path(config: dict | None = None) -> Path:
    config = config or load_config()
    return Path(config["paths"]["interim"]) / "synthetic_flows.parquet"


def main() -> None:
    path = synthetic_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = generate()
    frame.to_parquet(path, index=False)
    print(f"{len(frame):,} flux -> {path}")
    print(pd.crosstab(frame["label_multi"], frame["split"]))


if __name__ == "__main__":
    main()
