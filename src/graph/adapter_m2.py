"""Adaptateur M2 : snapshots causaux de M1 (src/graph/build.py) -> contrat de
src/models/sage_gat_gcn.py.

Correspondance des champs :
  target_mask -> pred_mask   (flux à prédire = cibles du snapshot)
  ts          -> ts_end
  row_id      -> flow_id     (entier interne ; les flow_id chaînes de M4 sont remis
                              à la fin avec g.flow_ids[row_id], voir le script)
  t           = ts max des cibles (= ts max du snapshot, par construction de M1)
  step        = pas de M1 (0 = un snapshot par valeur distincte de ts_end)

`x` (vecteur de 1 de M1) est supprimé : FlowGNN calcule ses propres features de
nœud à partir des arêtes, et `x` coûte (nb nœuds x nb features) en mémoire.
"""
from __future__ import annotations

from torch_geometric.data import Data

from src.graph.build import causal_snapshots


def adapt_snapshot(snap: Data, step: float) -> Data:
    tt = snap.ts[snap.target_mask]
    snap.num_nodes = int(snap.n_id.numel())  # à fixer avant de supprimer x
    if snap.x is not None:
        del snap.x
    snap.pred_mask = snap.target_mask
    snap.ts_end = snap.ts
    snap.flow_id = snap.row_id
    snap.t = float(tt.max())
    snap.step = float(step)
    return snap


def collect(
    g: Data,
    split: str,
    step: float,
    window: float | None,
    keep_prob: float = 1.0,
    seed: int = 0,
    shuffle: bool = False,
) -> list[Data]:
    """Snapshots adaptés d'un split. keep_prob < 1 : TRAIN uniquement (jamais val/test)."""
    if split != "train" and keep_prob < 1.0:
        raise ValueError("keep_prob < 1 interdit sur val/test : des flux ne seraient pas prédits.")
    return [
        adapt_snapshot(s, step)
        for s in causal_snapshots(
            g, split, step=step, window=window, keep_prob=keep_prob, seed=seed, shuffle=shuffle
        )
    ]
