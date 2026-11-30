"""Regroupement des flux suspects en INCIDENTS (un analyste ne lit pas 10 000 alertes : il traite une campagne).

Clés de regroupement : DDoS/DoS -> (type, victime) ; PortScan/Bot/anomalie -> (type, source) ; force brute -> (type, source, victime).
Un incident est coupé quand le silence dépasse `gap_s` (15 min par défaut).
"""

import numpy as np
import pandas as pd

from netaegis.ml.detector import bump

# Nombre minimal de flux suspects (dans une fenêtre de 15 min) avant d'ouvrir un incident. Un flux isolé reste visible dans la liste des flux
# mais ne déclenche pas d'alerte : sans cela un hôte légitime « bruyant » (supervision, scanner interne) noie l'analyste sous les incidents.
# Compromis assumé : une attaque « lente » (moins de N flux par quart d'heure) n'ouvre pas d'incident. Ajustable ici.
MIN_FLOWS = {"PortScan": 15, "Unknown anomaly": 8, "Web Attack - Brute Force": 8, "FTP-Patator": 8, "SSH-Patator": 8, "Bot": 5,
             "DDoS": 10, "DoS Hulk": 10, "DoS slowloris": 5, "Infiltration": 1}

BY_VICTIM = {"DDoS", "DoS Hulk", "DoS slowloris"}
BY_SOURCE = {"PortScan", "Bot", "Unknown anomaly", "Infiltration"}


def _key(row_type: str, src: str, dst: str) -> tuple:
    if row_type in BY_VICTIM:
        return (row_type, "*", dst)
    if row_type in BY_SOURCE:
        return (row_type, src, "*")
    return (row_type, src, dst)


def group_flows(flows: pd.DataFrame, gap_s: float = 900.0, min_flows: int = 1, apply_min: bool = True) -> list[dict]:
    """`flows` : flux suspects (src_ip, dst_ip, dst_port, ts_end, attack_type, score, severity, flow_id). Renvoie une liste d'incidents."""
    if flows.empty:
        return []
    f = flows.sort_values("ts_end").copy()
    f["_k"] = [_key(t, s, d) for t, s, d in zip(f["attack_type"], f["src_ip"], f["dst_ip"])]
    out = []
    for key, g in f.groupby("_k", sort=False):
        t = g["ts_end"].to_numpy()
        cuts = np.where(np.diff(t) > gap_s)[0] + 1
        for part in np.split(np.arange(len(g)), cuts):
            h = g.iloc[part]
            if len(h) < max(min_flows, MIN_FLOWS.get(key[0], 1) if apply_min else 1):
                continue
            srcs, dsts = h["src_ip"].nunique(), h["dst_ip"].nunique()
            sev = h["severity"].iloc[h["severity"].map({"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}).argmax()]
            if len(h) >= 500:
                sev = bump(sev)
            out.append({
                "attack_type": key[0], "severity": sev, "key": "|".join(map(str, key)),
                "src": h["src_ip"].iloc[0] if srcs == 1 else f"{srcs} sources", "dst": h["dst_ip"].iloc[0] if dsts == 1 else f"{dsts} cibles",
                "n_src": int(srcs), "n_dst": int(dsts),
                "first_seen": float(h["ts_end"].min()), "last_seen": float(h["ts_end"].max()), "n_flows": int(len(h)),
                "max_score": float(h["score"].max()),
                "ports": [int(p) for p in h["dst_port"].value_counts().head(8).index],
                "top_sources": [[k, int(v)] for k, v in h["src_ip"].value_counts().head(5).items()],
                "top_targets": [[k, int(v)] for k, v in h["dst_ip"].value_counts().head(5).items()],
                "flow_ids": [str(x) for x in h.nlargest(5, "score")["flow_id"]],
            })
    return sorted(out, key=lambda i: i["first_seen"])
