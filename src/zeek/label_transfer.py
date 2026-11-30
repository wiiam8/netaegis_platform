"""Transfert des labels CIC-IDS2017 vers les flux Zeek d'un jour (guide M3, tâche 7).

Principe : un flux Zeek et un flux CIC sont appariés s'ils ont le même 5-tuple (dans les DEUX
sens, protocole inclus) et des intervalles de temps qui se chevauchent (tolérance =
résolution d'horodatage CIC). Règles d'ambiguïté :
  1 flux CIC apparié                       -> copier son label
  plusieurs flux CIC, même label           -> copier
  plusieurs flux CIC, labels différents    -> « uncertain » (exclu)
  aucun flux CIC                           -> « unmatched » (exclu)
Repère temporel : `ts_end` CIC = heure locale lue comme UTC ; le début CIC vaut
ts_end - Flow Duration/1e6 (cf. src/data/relabel.py). Les temps Zeek sont ramenés à ce repère
par `conn_reader` (offset configurable).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config

_PROTO_NAME = {6: "tcp", 17: "udp", 1: "icmp"}
CIC_COLUMNS = ["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", "Flow Duration", "Protocol", "label_multi", "label_bin", "day"]


def load_cic_day(day: str, clean_path: str | Path | None = None) -> pd.DataFrame:
    """Charge les flux CIC non normalisés d'un jour depuis data/interim/clean.parquet."""
    path = Path(clean_path) if clean_path else load_config()["paths"]["interim"] / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lancer `python -m src.data.build`.")
    frame = pd.read_parquet(path, columns=CIC_COLUMNS, filters=[("day", "=", day)])
    if frame.empty:
        raise ValueError(f"Aucun flux CIC pour le jour {day!r}.")
    return frame.reset_index(drop=True)


def _canonical_key(src_ip, src_port, dst_ip, dst_port, proto) -> pd.Series:
    """Clé indépendante du sens : (extrémité min, extrémité max, protocole)."""
    a = pd.Series(src_ip).astype(str) + ":" + pd.Series(src_port).astype(str)
    b = pd.Series(dst_ip).astype(str) + ":" + pd.Series(dst_port).astype(str)
    lo, hi = a.where(a <= b, b), b.where(a <= b, a)
    return lo + "|" + hi + "|" + pd.Series(proto).astype(str)


def transfer_labels(zeek: pd.DataFrame, cic: pd.DataFrame, tolerance_s: float = 60.0) -> pd.DataFrame:
    """Ajoute à `zeek` : label_multi, label_bin, transfer_status, n_cic_matches.

    `zeek` vient de conn_reader (ts_start/ts_end_utc/ts_end, uid...). `cic` de load_cic_day.
    """
    cic = cic.copy()
    cic["_proto"] = cic["Protocol"].astype(int).map(_PROTO_NAME).fillna("other")
    cic["_key"] = _canonical_key(cic["src_ip"], cic["src_port"], cic["dst_ip"], cic["dst_port"], cic["_proto"]).to_numpy()
    cic["_c_end"] = cic["ts_end"].astype(float)
    cic["_c_start"] = cic["_c_end"] - cic["Flow Duration"].astype(float) / 1e6

    z = zeek[["uid"]].copy()
    z["_key"] = _canonical_key(zeek["src_ip"], zeek["src_port"], zeek["dst_ip"], zeek["dst_port"], zeek["proto"]).to_numpy()
    z["_z_end"] = zeek["ts_end"].astype(float).to_numpy()
    z["_z_start"] = (zeek["ts_end"] - zeek["duration"]).astype(float).to_numpy()

    pairs = z.merge(cic[["_key", "_c_start", "_c_end", "label_multi", "flow_id"]], on="_key", how="inner")
    overlap = (pairs["_z_start"] <= pairs["_c_end"] + tolerance_s) & (pairs["_c_start"] <= pairs["_z_end"] + tolerance_s)
    pairs = pairs[overlap]

    grouped = pairs.groupby("uid", sort=False)["label_multi"]
    n_matches = grouped.size().rename("n_cic_matches")
    n_labels = grouped.nunique().rename("_n_labels")
    first = grouped.first().rename("label_multi")
    info = pd.concat([n_matches, n_labels, first], axis=1)

    out = zeek.merge(info, left_on="uid", right_index=True, how="left")
    out["n_cic_matches"] = out["n_cic_matches"].fillna(0).astype(int)
    status = np.where(out["n_cic_matches"] == 0, "unmatched", np.where(out["_n_labels"] > 1, "uncertain", "matched"))
    out["transfer_status"] = status
    out.loc[out["transfer_status"] != "matched", "label_multi"] = None
    out["label_bin"] = np.where(out["label_multi"].isna(), -1, (out["label_multi"] != "BENIGN").astype(int)).astype(np.int8)
    out["_matched_cic"] = out["transfer_status"] == "matched"
    return out.drop(columns=["_n_labels", "_matched_cic"]), pairs


def matching_report(labelled: pd.DataFrame, cic: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Taux d'appariement : côté Zeek (par statut) et côté CIC (couverture par classe)."""
    status = labelled["transfer_status"].value_counts().to_dict()
    n = len(labelled)
    covered_ids = set(pairs["flow_id"])
    cic_cov = (
        cic.assign(covered=cic["flow_id"].isin(covered_ids))
        .groupby("label_multi")["covered"]
        .agg(["size", "sum"])
        .rename(columns={"size": "n_cic", "sum": "n_covered"})
    )
    cic_cov["coverage"] = cic_cov["n_covered"] / cic_cov["n_cic"]
    zeek_by_class = labelled[labelled["transfer_status"] == "matched"]["label_multi"].value_counts()
    return {
        "n_zeek": int(n),
        "zeek_status": {k: int(v) for k, v in status.items()},
        "zeek_status_rate": {k: float(v) / n for k, v in status.items()},
        "zeek_matched_by_class": {k: int(v) for k, v in zeek_by_class.items()},
        "cic_coverage_by_class": {
            k: {"n_cic": int(r.n_cic), "n_covered": int(r.n_covered), "coverage": float(r.coverage)}
            for k, r in cic_cov.iterrows()
        },
    }


def report_markdown(report: dict, day: str) -> str:
    lines = [f"# Transfert de labels CIC -> Zeek ({day})", "", "## Côté Zeek", "", "| statut | flux | taux |", "|---|---|---|"]
    for key, value in report["zeek_status"].items():
        lines.append(f"| {key} | {value} | {report['zeek_status_rate'][key]:.1%} |")
    lines += ["", "## Côté CIC (flux CIC retrouvés par au moins un flux Zeek)", "", "| classe | flux CIC | retrouvés | couverture |", "|---|---|---|---|"]
    for key, r in sorted(report["cic_coverage_by_class"].items()):
        lines.append(f"| {key} | {r['n_cic']} | {r['n_covered']} | {r['coverage']:.1%} |")
    lines += ["", "Les flux `uncertain` et `unmatched` sont exclus des évaluations. Appariement imparfait par construction "
              "(timeouts et direction différents entre CICFlowMeter et Zeek)."]
    return "\n".join(lines)
