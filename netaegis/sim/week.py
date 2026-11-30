"""Simulateur d'une SEMAINE de trafic 24 h/24, 7 j/7 (nuits, week-ends, sauvegardes, campagnes d'attaque à toute heure).

CIC-IDS2017 ne couvre que les heures de bureau (environ 9 h-17 h, lundi-vendredi) : un modèle n'y voit jamais le trafic de nuit,
de week-end ni les tâches planifiées. Ce simulateur sert à (1) tester la plateforme en continu, (2) mesurer les fausses alertes hors
heures de bureau, (3) rejouer une semaine entière en quelques minutes pour la démo. Les données sont SIMULÉES : ne rien en publier.

    python -m netaegis.sim.week --out data/sim/week1.parquet --seed 1 --scale 1.0
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from netaegis.schema import ATTACK_CLASSES, FEATURES
from netaegis.sim.profiles import ATTACKS, BENIGN, DEFAULT_PORT, flow_vector

WEEK_START = 1_768_176_000.0            # lundi 12 janvier 2026, 00:00 UTC
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# part des profils bénins : bureau (jour ouvré) contre nuit / week-end
MIX_DAY = {"web_https": 0.34, "web_http": 0.08, "dns": 0.26, "ntp": 0.02, "ssh": 0.03, "mail": 0.12, "bulk": 0.02, "keepalive": 0.10, "healthcheck": 0.03, "api_burst": 0.08}
MIX_NIGHT = {"web_https": 0.10, "web_http": 0.02, "dns": 0.20, "ntp": 0.04, "ssh": 0.04, "mail": 0.05, "bulk": 0.22, "keepalive": 0.22, "healthcheck": 0.10, "api_burst": 0.02}


def hourly_rate(day: int, hour: float, base: float) -> float:
    """Flux bénins par heure : pic en journée ouvrée, plancher de nuit, week-end bas."""
    office = np.exp(-((hour - 13.5) / 3.6) ** 2)
    weekday = 1.0 if day < 5 else 0.18
    return base * (0.06 + 0.94 * office * weekday + 0.05 * (1 - weekday))


def office_hours(ts) -> np.ndarray:
    t = np.asarray(ts) - WEEK_START
    day, hour = (t // 86400) % 7, (t % 86400) / 3600
    return (day < 5) & (hour >= 8) & (hour < 18)


def make_hosts(rng):
    internal = [f"10.20.{rng.integers(0, 3)}.{i}" for i in range(10, 70)]
    servers = {"dns": "10.20.0.2", "web": "10.20.0.10", "mail": "10.20.0.11", "db": "10.20.0.12", "ssh": "10.20.0.13", "backup": "10.20.0.14"}
    external = [f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(120)]
    attackers = [f"{rng.choice([45, 91, 103, 185, 194])}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(30)]
    return internal, servers, external, attackers


def _benign_endpoints(kind, rng, internal, servers, external):
    cli = rng.choice(internal)
    return {
        "dns": (cli, servers["dns"]), "ntp": (cli, rng.choice(external)), "ssh": (cli, servers["ssh"]), "mail": (cli, servers["mail"]),
        "bulk": (servers["backup"], rng.choice(external)) if rng.random() < 0.7 else (cli, servers["backup"]),
        "keepalive": (cli, rng.choice(external)), "web_https": (cli, rng.choice(external)),
        "web_http": (cli, servers["web"] if rng.random() < 0.4 else rng.choice(external)),
        "healthcheck": (servers["dns"], rng.choice(internal + list(servers.values()))), "api_burst": (cli, rng.choice(external)),
    }[kind]


def campaigns(rng, days: int, per_week: int, attackers, internal, servers, external):
    """Campagnes d'attaque réparties sur TOUTE la semaine (les attaquants ne respectent pas les horaires de bureau)."""
    plan = []
    classes = list(ATTACKS)
    for k in range(per_week * days // 7):
        label = classes[k % len(classes)] if k < len(classes) else str(rng.choice(classes))
        start = WEEK_START + rng.uniform(0, days * 86400 - 4000)
        n = {"PortScan": 900, "DDoS": 1600, "DoS Hulk": 1200, "DoS slowloris": 260, "FTP-Patator": 700, "SSH-Patator": 700,
             "Web Attack - Brute Force": 500, "Bot": 240, "Infiltration": 60}[label] * rng.uniform(0.6, 1.3)
        length = {"slowloris": 2400}.get(label.split()[-1], rng.uniform(300, 1800))
        victim = {"FTP-Patator": servers["web"], "SSH-Patator": servers["ssh"], "Web Attack - Brute Force": servers["web"]}.get(label, rng.choice([servers["web"], servers["mail"], servers["db"]]))
        if label == "Bot":
            victim = rng.choice(external)
        plan.append({"label": label, "start": start, "n": int(n), "length": float(length), "victim": victim,
                     "src": list(rng.choice(attackers, 12 if label == "DDoS" else 1)) if label not in ("Bot", "Infiltration") else [rng.choice(internal)]})
    return plan


def generate_week(seed: int = 1, days: int = 7, base_rate: float = 1500.0, attacks_per_week: int = 14, profile: str = "24x7",
                  progress=None, site_seed: int = 7) -> pd.DataFrame:
    """profile : '24x7' (semaine complète) ou 'office' (uniquement 8 h-18 h en semaine, comme CIC-IDS2017)."""
    rng = np.random.default_rng(seed)
    internal, servers, external, _ = make_hosts(np.random.default_rng(site_seed))   # même site d'une semaine à l'autre
    attackers = make_hosts(rng)[3]                                                  # mais de nouveaux attaquants
    rows, meta = [], []

    def emit(kind, label, src, dst, sport, dport, t0, feats_gen):
        feats, gen = feats_gen
        dur = feats[FEATURES.index("Flow Duration")] / 1e6
        rows.append(feats)
        meta.append((src, dst, sport, dport, t0, t0 + dur, label))

    for day in range(days):
        for hour in range(24):
            lam = hourly_rate(day, hour + 0.5, base_rate)
            if profile == "office" and not (day < 5 and 8 <= hour < 18):
                continue
            n = rng.poisson(lam)
            mix = MIX_DAY if (day < 5 and 8 <= hour < 18) else MIX_NIGHT
            kinds = rng.choice(list(mix), n, p=np.array(list(mix.values())) / sum(mix.values()))
            starts = WEEK_START + day * 86400 + hour * 3600 + np.sort(rng.uniform(0, 3600, n))
            for kind, t0 in zip(kinds, starts):
                src, dst = _benign_endpoints(kind, rng, internal, servers, external)
                emit(kind, "BENIGN", src, dst, int(rng.integers(1024, 65535)), DEFAULT_PORT[kind], t0, flow_vector(kind, rng))
        if progress:
            progress(day + 1, days)
    for c in campaigns(rng, days, attacks_per_week, attackers, internal, servers, external):
        if profile == "office" and not office_hours([c["start"]])[0]:
            c["start"] = WEEK_START + int((c["start"] - WEEK_START) // 86400 % 5) * 86400 + rng.uniform(9, 16) * 3600
        ts = np.sort(c["start"] + rng.uniform(0, c["length"], c["n"]))
        for t0 in ts:
            src = c["src"][int(rng.integers(len(c["src"])))]
            dport = int(rng.integers(1, 10000)) if c["label"] == "PortScan" else DEFAULT_PORT[c["label"]]
            dst = c["victim"] if c["label"] != "PortScan" else rng.choice(internal + list(servers.values()))
            emit(c["label"], c["label"], src, dst, int(rng.integers(1024, 65535)), dport, t0, flow_vector(c["label"], rng))

    frame = pd.DataFrame(np.vstack(rows), columns=FEATURES)
    m = pd.DataFrame(meta, columns=["src_ip", "dst_ip", "src_port", "dst_port", "ts_start", "ts_end", "label_multi"])
    out = pd.concat([m, frame], axis=1).sort_values("ts_end", kind="stable").reset_index(drop=True)
    out.insert(0, "flow_id", [f"sim{seed}-{i:07d}" for i in range(len(out))])
    out["label_bin"] = (out["label_multi"] != "BENIGN").astype(np.int8)
    t = out["ts_end"].to_numpy() - WEEK_START
    out["day"] = [DAY_NAMES[int(x)] for x in (t // 86400) % 7]
    out["src_port"] = out["src_port"].astype(np.int32)
    out["dst_port"] = out["dst_port"].astype(np.int32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/sim/week1.parquet")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--base-rate", type=float, default=1500.0, help="flux bénins/heure au pic (journée ouvrée)")
    ap.add_argument("--profile", default="24x7", choices=["24x7", "office"])
    ap.add_argument("--attacks-per-week", type=int, default=14)
    a = ap.parse_args()
    df = generate_week(a.seed, a.days, a.base_rate, a.attacks_per_week, a.profile, lambda i, n: print(f"jour {i}/{n}", flush=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} flux -> {a.out}")
    print(df.label_multi.value_counts().to_string())


if __name__ == "__main__":
    main()
