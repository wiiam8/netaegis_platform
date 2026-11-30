"""Calcul des 69 features CICFlowMeter à partir des paquets d'un flux.

Entrées (tableaux numpy triés par temps, un élément par paquet) :
  ts   : horodatage en secondes          plen : octets de charge utile (payload)
  hlen : longueur d'en-tête de transport (TCP 20-60, UDP 8)         d : 0 = sens aller (initiateur), 1 = retour
  fl   : bits TCP (FIN 1, SYN 2, RST 4, PSH 8, ACK 16, URG 32, ECE 64, CWR 128)    win : fenêtre TCP (-1 hors TCP)

Définitions : celles de CICFlowMeter (durées en µs). Écarts connus (à connaître avant de comparer aux CSV officiels) :
  - Flow Bytes/s et Packets/s valent 0 si la durée est nulle (le CSV officiel contient inf/NaN, supprimés au nettoyage) ;
  - « Average Packet Size » = moyenne de la charge utile (le CSV officiel l'obtient par une formule voisine) ;
  - les timeouts de flux (120 s) et d'activité (5 s) sont ceux de CICFlowMeter, mais l'ordre de fin de flux peut différer.
"""

import numpy as np

from netaegis.schema import FEATURES

ACTIVITY_TIMEOUT_US = 5_000_000.0
SUBFLOW_GAP_US = 1_000_000.0
FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = 1, 2, 4, 8, 16, 32, 64, 128


def _std(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _len_stats(x: np.ndarray):
    return (float(x.max()), float(x.min()), float(x.mean()), _std(x)) if len(x) else (0.0, 0.0, 0.0, 0.0)


def _iat_stats(t: np.ndarray):
    if len(t) < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    i = np.diff(t) * 1e6
    return float(i.sum()), float(i.mean()), _std(i), float(i.max()), float(i.min())


def flow_features(ts, plen, hlen, d, fl, win, proto: int) -> np.ndarray:
    ts, plen, hlen = np.asarray(ts, np.float64), np.asarray(plen, np.float64), np.asarray(hlen, np.float64)
    d, fl, win = np.asarray(d), np.asarray(fl), np.asarray(win)
    n = len(ts)
    fwd, bwd = d == 0, d == 1
    nf, nb = int(fwd.sum()), int(bwd.sum())
    dur_us = float((ts[-1] - ts[0]) * 1e6) if n else 0.0
    dur_s = dur_us / 1e6
    tot_f, tot_b = float(plen[fwd].sum()), float(plen[bwd].sum())

    fmax, fmin, fmean, fstd = _len_stats(plen[fwd])
    bmax, bmin, bmean, bstd = _len_stats(plen[bwd])
    _, f_mean_all, f_std_all, f_max_all, f_min_all = _iat_stats(ts)
    flow_iat = (f_mean_all, f_std_all, f_max_all, f_min_all)
    fi = _iat_stats(ts[fwd])
    bi = _iat_stats(ts[bwd])

    gaps = np.diff(ts) * 1e6 if n > 1 else np.zeros(0)
    cuts = np.where(gaps > ACTIVITY_TIMEOUT_US)[0]
    idle = gaps[cuts]
    starts, ends = np.r_[0, cuts + 1], np.r_[cuts, n - 1]
    active = (ts[ends] - ts[starts]) * 1e6 if n else np.zeros(0)
    n_sub = 1 + int((gaps > SUBFLOW_GAP_US).sum())

    def flag(bit, mask=None):
        m = (fl & bit) > 0
        return float((m & mask).sum() if mask is not None else m.sum())

    win_f = win[fwd]
    win_b = win[bwd]
    pk_all = (plen.max(), plen.min(), plen.mean(), _std(plen)) if n else (0, 0, 0, 0)
    per_s = (lambda v: v / dur_s if dur_s > 0 else 0.0)

    v = {
        "Protocol": float(proto), "Flow Duration": dur_us,
        "Total Fwd Packets": float(nf), "Total Backward Packets": float(nb),
        "Total Length of Fwd Packets": tot_f, "Total Length of Bwd Packets": tot_b,
        "Fwd Packet Length Max": fmax, "Fwd Packet Length Min": fmin, "Fwd Packet Length Mean": fmean, "Fwd Packet Length Std": fstd,
        "Bwd Packet Length Max": bmax, "Bwd Packet Length Min": bmin, "Bwd Packet Length Mean": bmean, "Bwd Packet Length Std": bstd,
        "Flow Bytes/s": per_s(tot_f + tot_b), "Flow Packets/s": per_s(float(n)),
        "Flow IAT Mean": flow_iat[0], "Flow IAT Std": flow_iat[1], "Flow IAT Max": flow_iat[2], "Flow IAT Min": flow_iat[3],
        "Fwd IAT Total": fi[0], "Fwd IAT Mean": fi[1], "Fwd IAT Std": fi[2], "Fwd IAT Max": fi[3], "Fwd IAT Min": fi[4],
        "Bwd IAT Total": bi[0], "Bwd IAT Mean": bi[1], "Bwd IAT Std": bi[2], "Bwd IAT Max": bi[3], "Bwd IAT Min": bi[4],
        "Fwd PSH Flags": flag(PSH, fwd), "Fwd URG Flags": flag(URG, fwd),
        "Fwd Header Length": float(hlen[fwd].sum()), "Bwd Header Length": float(hlen[bwd].sum()),
        "Fwd Packets/s": per_s(float(nf)), "Bwd Packets/s": per_s(float(nb)),
        "Min Packet Length": float(pk_all[1]), "Max Packet Length": float(pk_all[0]), "Packet Length Mean": float(pk_all[2]),
        "Packet Length Std": float(pk_all[3]), "Packet Length Variance": float(pk_all[3]) ** 2,
        "FIN Flag Count": flag(FIN), "SYN Flag Count": flag(SYN), "RST Flag Count": flag(RST), "PSH Flag Count": flag(PSH),
        "ACK Flag Count": flag(ACK), "URG Flag Count": flag(URG), "CWE Flag Count": flag(CWR), "ECE Flag Count": flag(ECE),
        "Down/Up Ratio": float(int(nb / nf)) if nf else 0.0, "Average Packet Size": float(pk_all[2]),
        "Avg Fwd Segment Size": fmean, "Avg Bwd Segment Size": bmean,
        "Subflow Fwd Packets": nf / n_sub, "Subflow Fwd Bytes": tot_f / n_sub, "Subflow Bwd Packets": nb / n_sub, "Subflow Bwd Bytes": tot_b / n_sub,
        "Init_Win_bytes_forward": float(win_f[0]) if len(win_f) else -1.0, "Init_Win_bytes_backward": float(win_b[0]) if len(win_b) else -1.0,
        "act_data_pkt_fwd": float((plen[fwd] > 0).sum()), "min_seg_size_forward": float(hlen[fwd].min()) if nf else 0.0,
        "Active Mean": float(active.mean()) if len(active) else 0.0, "Active Std": _std(active),
        "Active Max": float(active.max()) if len(active) else 0.0, "Active Min": float(active.min()) if len(active) else 0.0,
        "Idle Mean": float(idle.mean()) if len(idle) else 0.0, "Idle Std": _std(idle),
        "Idle Max": float(idle.max()) if len(idle) else 0.0, "Idle Min": float(idle.min()) if len(idle) else 0.0,
    }
    return np.array([v[k] for k in FEATURES], dtype=np.float32)
