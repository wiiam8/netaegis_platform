"""E2 : version multiclasse de GraphSAGE / GAT / GCN (11 classes, protocole de M4).

Ce module N'ALTÈRE PAS src/models/sage_gat_gcn.py : les résultats binaires restent
reproductibles à l'identique. Il en réutilise le modèle (FlowGNN) en remplaçant la tête.

Contrat des snapshots : celui de sage_gat_gcn (via adapt_snapshot) + `y_multi` [E] long,
indice de classe 0..10 (0 = BENIGN), ou -1 pour une classe exclue (Infiltration, etc.).
Les flux de classe -1 ne comptent ni dans la perte ni dans le score de validation.

Entraînement : perte d'entropie croisée pondérée, poids équilibrés N / (K x n_classe)
calculés sur les flux d'entraînement effectivement utilisés (même formule que M4).
Arrêt anticipé : macro-F1 de validation, sur les seules classes présentes en validation
(la validation V3 ne contient ni DDoS, ni DoS Hulk, ni PortScan, d'après M1).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch_geometric.data import Data

from src.graph.adapter_m2 import adapt_snapshot
from src.graph.build import causal_snapshots
from src.models.sage_gat_gcn import FlowGNN, assert_causal, set_seed

CLASSES = [
    "BENIGN", "Bot", "DDoS", "DoS Hulk", "DoS Slowhttptest", "DoS slowloris",
    "FTP-Patator", "PortScan", "SSH-Patator", "Web Attack - Brute Force", "Web Attack - XSS",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
BOT_IDX = CLASS_TO_IDX["Bot"]


class FlowGNNMulti(FlowGNN):
    """FlowGNN dont la tête de classification sort `num_classes` logits par flux."""

    def __init__(self, conv: str, edge_dim: int, num_classes: int, hidden: int = 128,
                 num_layers: int = 2, heads: int = 4, dropout: float = 0.2) -> None:
        super().__init__(conv, edge_dim, hidden=hidden, num_layers=num_layers,
                         heads=heads, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, data: Data) -> torch.Tensor:
        h = self.encode_nodes(data)
        src, dst = data.edge_index
        z = torch.cat([h[src], h[dst], data.edge_attr], dim=1)
        return self.head(z)  # [E, num_classes]


def collect_multi(g: Data, split: str, step: float, window: float | None, *,
                  benign_keep: float = 1.0, seed: int = 0) -> list[Data]:
    """Snapshots adaptés avec y_multi. Pour le train : tous les snapshots contenant au
    moins une cible d'attaque sont conservés (les classes rares ne doivent pas être
    perdues), les autres le sont avec la probabilité `benign_keep`."""
    if split != "train" and benign_keep < 1.0:
        raise ValueError("benign_keep < 1 interdit hors train : des flux ne seraient pas prédits.")
    rng = np.random.default_rng(seed)
    out = []
    for snap in causal_snapshots(g, split, step=step, window=window, keep_prob=1.0,
                                 seed=seed, shuffle=False):
        if benign_keep < 1.0:
            tgt = g.y_multi[snap.row_id[snap.target_mask]]
            if not bool((tgt > 0).any()) and rng.random() > benign_keep:
                continue
        adapt_snapshot(snap, step)
        snap.y_multi = g.y_multi[snap.row_id]
        out.append(snap)
    return out


def class_weights(snaps: list[Data], n_classes: int, device: str = "cpu") -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for s in snaps:
        y = s.y_multi[s.pred_mask]
        y = y[y >= 0]
        counts += np.bincount(y.numpy(), minlength=n_classes)
    if (counts == 0).any():
        missing = [CLASSES[i] for i in np.flatnonzero(counts == 0)]
        raise ValueError(f"Classes absentes des snapshots d'entraînement : {missing}")
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def predict_multi(model: FlowGNNMulti, snaps: list[Data], device: str = "cpu") -> pd.DataFrame:
    """Une ligne par flux cible : flow_id (indice interne), y_true, y_pred (argmax), score (proba max)."""
    model.eval()
    parts = []
    for snap in snaps:
        assert_causal(snap)
        d = snap.to(device)
        prob = torch.softmax(model(d), dim=-1)
        m = d.pred_mask
        pm = prob[m]
        parts.append(pd.DataFrame({
            "flow_id": d.flow_id[m].cpu().numpy(),
            "y_true": d.y_multi[m].cpu().numpy(),
            "y_pred": pm.argmax(dim=-1).cpu().numpy(),
            "score": pm.max(dim=-1).values.cpu().numpy(),
        }))
    df = pd.concat(parts, ignore_index=True)
    if df["flow_id"].duplicated().any():
        raise ValueError("Un même flux est prédit dans plusieurs snapshots.")
    return df


def _val_macro_f1(df: pd.DataFrame) -> float:
    d = df[df["y_true"] >= 0]
    present = sorted(d["y_true"].unique().tolist())
    return float(f1_score(d["y_true"], d["y_pred"], labels=present, average="macro", zero_division=0))


def fit_multi(model: FlowGNNMulti, train_snaps: list[Data], val_snaps: list[Data], *,
              epochs: int = 15, lr: float = 1e-3, weight_decay: float = 1e-5, patience: int = 5,
              seed: int = 42, device: str = "cpu", accum: int = 8,
              clip_grad: float | None = 1.0, verbose: bool = False) -> dict:
    set_seed(seed)
    model.to(device)
    weights = class_weights(train_snaps, len(CLASSES), device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    def _step() -> None:
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()
        opt.zero_grad()

    best, best_state, best_epoch, bad, history = -1.0, None, -1, 0, []
    for epoch in range(epochs):
        model.train()
        total, n_acc = 0.0, 0
        opt.zero_grad()
        for idx in torch.randperm(len(train_snaps), generator=gen).tolist():
            assert_causal(train_snaps[idx])
            d = train_snaps[idx].to(device)
            mask = d.pred_mask & (d.y_multi >= 0)
            if not bool(mask.any()):
                continue
            logits = model(d)
            loss = F.cross_entropy(logits[mask], d.y_multi[mask], weight=weights)
            (loss / accum).backward()
            n_acc += 1
            if n_acc == accum:
                _step()
                n_acc = 0
            total += loss.item()
        if n_acc > 0:
            _step()
        score = _val_macro_f1(predict_multi(model, val_snaps, device))
        history.append({"epoch": epoch + 1, "train_loss": total, "val_macro_f1": score})
        if verbose:
            print(f"        epoque {epoch + 1}/{epochs}  perte={total:.1f}  "
                  f"val_macroF1={score:.4f}  (meilleur {max(best, score):.4f})", flush=True)
        if score > best:
            best, best_state, best_epoch, bad = score, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_macro_f1": best, "best_epoch": best_epoch, "history": history}
