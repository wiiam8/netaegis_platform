"""Graphe causal des flux (M1) : table d'arêtes, fenêtres glissantes causales, snapshots PyG.

Un flux est une ARÊTE (hôte source -> hôte destination) avec ses features, son label et `ts_end`.
Aucune IP en clair dans les features ; les IP servent seulement à construire la structure.

Causalité (guide, 5.2 et 5.3) : un flux n'est connu qu'à sa fin. Pour prédire les flux d'un pas
(ts_end dans [s*P, (s+1)*P[), le contexte est l'ensemble des flux du MÊME jour dont ts_end est dans
[T-W, T[ avec T = (s+1)*P, tous splits confondus (features et structure seulement : les labels ne
servent jamais de feature). Aucun flux postérieur à la fin du pas n'est visible. L'avance maximale
visible par un flux est donc < P (borne documentée : P est inférieur à la résolution d'horodatage de 1 min de 7 fichiers CIC sur 8,
l'ordre fin à l'intérieur d'une minute est de toute façon inconnaissable). Hiérarchie des splits : voir `make_snapshot`.
"""

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
import torch

SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


@dataclass
class EdgeTable:
    """Tous les flux, triés par (jour, ts_end). Les fenêtres sont des tranches contiguës par jour."""

    x: np.ndarray                 # [E, F] float32 (features normalisées)
    src: np.ndarray               # [E] int64 : id de nœud (représentation A ou B)
    dst: np.ndarray
    ts: np.ndarray                # [E] float64
    day: np.ndarray               # [E] int32
    split: np.ndarray             # [E] int8 (0 train, 1 val, 2 test, -1 autre)
    y_bin: np.ndarray             # [E] int8
    y_multi: np.ndarray           # [E] int16 : indice dans `classes`, -1 si hors classes
    flow_id: np.ndarray           # [E] objet
    day_bounds: list[tuple[int, int]]
    features: list[str]
    classes: list[str]
    n_nodes: int
    representation: str = "A"
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ts)


@dataclass
class Snapshot:
    """Graphe d'une fenêtre : arêtes [lo, hi) de la table, prédiction sur `pred_mask`."""

    x: torch.Tensor               # [m, F]
    edge_index: torch.Tensor      # [2, m] indices locaux de nœuds
    node_global: torch.Tensor     # [n] ids globaux (pour l'embedding d'identité facultatif)
    y: torch.Tensor               # [m] binaire
    y_multi: torch.Tensor         # [m] classe ou -1
    pred_mask: torch.Tensor       # [m] bool : flux à prédire (dernier pas, split cible)
    edge_global: torch.Tensor      # [m] indices dans la table

    @property
    def n_nodes(self) -> int:
        return int(self.node_global.numel())


def build_edge_table(
    frames: dict[str, pd.DataFrame],
    features: list[str],
    classes: list[str],
    representation: str = "A",
    seed: int = 0,
) -> EdgeTable:
    """Construit la table d'arêtes depuis {split: DataFrame} (schéma M4 : flow_id, IP, ports, ts_end, labels, day).

    representation A : nœuds = IP (hôtes). B : nœuds = (IP, port). Les identifiants sont remappés
    aléatoirement (graine fixe) : aucune information d'adresse n'est exposée.
    """
    if representation not in {"A", "B"}:
        raise ValueError("representation doit valoir 'A' ou 'B'.")
    parts = []
    for name, frame in frames.items():
        part = frame[["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end", "day", "label_bin", "label_multi"]].copy()
        part["_split"] = SPLIT_CODE.get(name, -1)
        part["_row"] = np.arange(len(frame))
        part["_src_frame"] = name
        parts.append((part, frame[features].to_numpy(np.float32)))
    meta = pd.concat([p for p, _ in parts], ignore_index=True)
    x = np.concatenate([m for _, m in parts], axis=0)

    day_codes, day_names = pd.factorize(meta["day"].astype(str), sort=True)
    order = np.lexsort((meta["ts_end"].to_numpy(), day_codes))
    meta, x, day_codes = meta.iloc[order].reset_index(drop=True), x[order], day_codes[order]

    if representation == "A":
        keys_src, keys_dst = meta["src_ip"].astype(str), meta["dst_ip"].astype(str)
    else:
        keys_src = meta["src_ip"].astype(str) + ":" + meta["src_port"].astype(str)
        keys_dst = meta["dst_ip"].astype(str) + ":" + meta["dst_port"].astype(str)
    codes, uniques = pd.factorize(pd.concat([keys_src, keys_dst], ignore_index=True))
    perm = np.random.default_rng(seed).permutation(len(uniques))  # remappage aléatoire des identifiants
    codes = perm[codes]
    n = len(meta)

    class_index = {c: i for i, c in enumerate(classes)}
    y_multi = meta["label_multi"].astype(str).map(class_index).fillna(-1).astype(np.int16).to_numpy()
    bounds, start = [], 0
    for d in range(len(day_names)):
        count = int((day_codes == d).sum())
        bounds.append((start, start + count))
        start += count
    return EdgeTable(
        x=x, src=codes[:n].astype(np.int64), dst=codes[n:].astype(np.int64), ts=meta["ts_end"].to_numpy(np.float64),
        day=day_codes.astype(np.int32), split=meta["_split"].to_numpy(np.int8), y_bin=meta["label_bin"].to_numpy(np.int8),
        y_multi=y_multi, flow_id=meta["flow_id"].to_numpy(object), day_bounds=bounds, features=list(features),
        classes=list(classes), n_nodes=len(uniques), representation=representation, extra={"days": list(day_names)},
    )


def resolve_step(window_s: float, step_s: float | None) -> float:
    if step_s:
        return float(step_s)
    return max(float(window_s) / 4.0, 1.0) if window_s else 60.0


def snapshot_specs(table: EdgeTable, target: str | tuple[str, ...], window_s: float, step_s: float | None, max_edges: int) -> list[tuple[int, int, int]]:
    """Liste de (lo, hi, pred_lo) : la fenêtre est table[lo:hi], les flux cibles sont ceux de [pred_lo, hi) du split cible.

    window_s = 0 : tout le passé du jour (plafonné à `max_edges`). Chaque flux cible apparaît dans exactement un snapshot.
    """
    targets = {target} if isinstance(target, str) else set(target)
    target_codes = np.array([SPLIT_CODE[t] for t in targets])
    P = resolve_step(window_s, step_s)
    specs: list[tuple[int, int, int]] = []
    for a, b in table.day_bounds:
        ts = table.ts[a:b]
        is_target = np.isin(table.split[a:b], target_codes)
        if not is_target.any():
            continue
        steps = np.unique(np.floor(ts[is_target] / P).astype(np.int64))
        for s in steps:
            t_end, t_start = (s + 1) * P, s * P
            pred_lo = a + int(np.searchsorted(ts, t_start, "left"))
            hi = a + int(np.searchsorted(ts, t_end, "left"))
            lo = a if not window_s else a + int(np.searchsorted(ts, t_end - window_s, "left"))
            cursor = pred_lo
            while cursor < hi:
                chunk_hi = min(hi, cursor + max(max_edges // 2, 1))
                lo_chunk = max(lo, chunk_hi - max_edges)
                if is_target[cursor - a:chunk_hi - a].any():
                    specs.append((lo_chunk, chunk_hi, cursor))
                cursor = chunk_hi
    return specs


def make_snapshot(table: EdgeTable, spec: tuple[int, int, int], target: str | tuple[str, ...]) -> Snapshot:
    """Graphe d'une fenêtre. Le contexte respecte la hiérarchie des splits (guide 5.2) :
    cible train -> contexte train seulement ; cible val -> train + val ; cible test -> tout.
    Les poids ne voient ainsi jamais un flux de val/test pendant l'entraînement."""
    lo, hi, pred_lo = spec
    targets = {target} if isinstance(target, str) else set(target)
    codes = np.array([SPLIT_CODE[t] for t in targets])
    split = table.split[lo:hi]
    keep = (split >= 0) & (split <= codes.max())
    rows = np.arange(lo, hi)[keep]
    endpoints = np.concatenate([table.src[rows], table.dst[rows]])
    nodes, inverse = np.unique(endpoints, return_inverse=True)
    m = len(rows)
    pred = (rows >= pred_lo) & np.isin(table.split[rows], codes)
    return Snapshot(
        x=torch.from_numpy(table.x[rows]),
        edge_index=torch.from_numpy(np.stack([inverse[:m], inverse[m:]]).astype(np.int64)),
        node_global=torch.from_numpy(nodes),
        y=torch.from_numpy(table.y_bin[rows].astype(np.int64)),
        y_multi=torch.from_numpy(table.y_multi[rows].astype(np.int64)),
        pred_mask=torch.from_numpy(pred),
        edge_global=torch.from_numpy(rows),
    )


def iter_snapshots(table: EdgeTable, specs, target) -> Iterator[Snapshot]:
    for spec in specs:
        yield make_snapshot(table, spec, target)


def window_size_report(table: EdgeTable, target: str, windows: list[float], max_edges: int, sample: int = 400, seed: int = 0) -> pd.DataFrame:
    """Distribution du nombre de flux par fenêtre (guide M2 tâche 7 : à mesurer avant de choisir W)."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in windows:
        specs = snapshot_specs(table, target, w, None, max_edges)
        if not specs:
            continue
        pick = rng.choice(len(specs), min(sample, len(specs)), replace=False)
        sizes = np.array([specs[i][1] - specs[i][0] for i in pick])
        rows.append({"window_s": w, "step_s": resolve_step(w, None), "snapshots": len(specs), "min": sizes.min(),
                     "median": float(np.median(sizes)), "p95": float(np.quantile(sizes, 0.95)), "max": sizes.max(),
                     "capped_share": float((sizes >= max_edges).mean())})
    return pd.DataFrame(rows)
