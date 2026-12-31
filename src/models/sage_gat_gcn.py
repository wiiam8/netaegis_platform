"""M2 : GraphSAGE encodeur, GAT et GCN (modèles comparatifs E1/E3/E4).

Interface commune : le même FlowGNN, seul `conv` change ("sage" | "gat" | "gcn").

Principe (guide V3, tâche M2.5) :
  1. features de nœud construites à partir des arêtes du snapshot (moyennes des
     features des flux entrants/sortants + log-degrés) : aucune IP en clair ;
  2. embeddings de nœuds par 2 couches de convolution (graphe rendu bidirectionnel) ;
  3. classifieur de flux sur [emb(src), emb(dst), features du flux].

Contrat d'un snapshot (objet PyG `Data`) :
  edge_index  [2, E] long   indices de nœuds locaux au snapshot (IP remappées)
  edge_attr   [E, F] float  features normalisées du flux
  y           [E]    float  label binaire du flux (0/1)
  ts_end      [E]    float  fin du flux
  flow_id     [E]    long   identifiant unique du flux
  pred_mask   [E]    bool   flux à prédire (dernier pas) ; les autres = contexte
  t           float  OBLIGATOIRE : instant du snapshot, tous les ts_end doivent être <= t
  step        float  pas de glissement ; si fourni, les flux `pred_mask` doivent avoir
                     ts_end dans ]t - step, t] (dernier pas uniquement)

Causalité : un snapshot ne contient que des flux avec ts_end <= t (voir
`assert_causal`, appelé avant chaque entraînement et chaque prédiction ; un snapshot
sans `t` est refusé). La construction des snapshots reste côté M1 (src/graph/build.py).

Fuite résiduelle à documenter : les embeddings de nœuds sont calculés une fois par
snapshot, donc un flux du dernier pas peut voir des flux de ce même pas qui se
terminent juste après lui. L'écart maximal est `step`. C'est l'approximation de la
section 5.3 du guide : plus `step` est petit, plus elle est faible.

Limites à annoncer dans le rapport :
  * SAGE et GCN n'utilisent pas edge_attr dans la convolution (seulement via les
    features de nœud et la tête) ; GAT l'utilise via `edge_dim`. Comparaison à
    interpréter avec cette asymétrie en tête.
  * Le seuil de décision est choisi sur la validation uniquement.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import scatter

CONVS = ("sage", "gat", "gcn")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def assert_causal(data: Data) -> None:
    """Test anti-fuite : aucune arête du snapshot ne finit après l'instant t.

    Un snapshot sans `t` est refusé : la vérification ne peut pas être contournée.
    Si `step` est fourni, les flux à prédire doivent appartenir au dernier pas.
    """
    t = getattr(data, "t", None)
    if t is None:
        raise AssertionError(
            "Snapshot sans instant `t` : impossible de vérifier la causalité."
        )
    t = float(t)
    if bool((data.ts_end > t + 1e-9).any()):
        raise AssertionError("Snapshot non causal : au moins un flux a ts_end > t.")
    step = getattr(data, "step", None)
    if step is not None:
        too_old = data.pred_mask & (data.ts_end <= t - float(step) - 1e-9)
        if bool(too_old.any()):
            raise AssertionError(
                "Des flux à prédire sont hors du dernier pas : ts_end <= t - step."
            )


def node_features_from_edges(
    edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
) -> torch.Tensor:
    """[moy. features sortantes, moy. features entrantes, log1p(deg out), log1p(deg in)]."""
    src, dst = edge_index
    out_mean = scatter(edge_attr, src, dim=0, dim_size=num_nodes, reduce="mean")
    in_mean = scatter(edge_attr, dst, dim=0, dim_size=num_nodes, reduce="mean")
    ones = torch.ones(src.numel(), 1, device=edge_attr.device, dtype=edge_attr.dtype)
    out_deg = scatter(ones, src, dim=0, dim_size=num_nodes, reduce="sum")
    in_deg = scatter(ones, dst, dim=0, dim_size=num_nodes, reduce="sum")
    return torch.cat([out_mean, in_mean, torch.log1p(out_deg), torch.log1p(in_deg)], dim=1)


class FlowGNN(nn.Module):
    def __init__(
        self,
        conv: str,
        edge_dim: int,
        hidden: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if conv not in CONVS:
            raise ValueError(f"conv doit être dans {CONVS}, reçu {conv!r}.")
        if conv == "gat" and hidden % heads != 0:
            raise ValueError("hidden doit être divisible par heads pour GAT.")
        self.conv_name = conv
        self.dropout = dropout
        node_dim = 2 * edge_dim + 2
        layers = []
        for i in range(num_layers):
            d_in = node_dim if i == 0 else hidden
            if conv == "sage":
                layers.append(SAGEConv(d_in, hidden))
            elif conv == "gat":
                layers.append(
                    GATConv(d_in, hidden // heads, heads=heads, edge_dim=edge_dim, dropout=dropout)
                )
            else:
                layers.append(GCNConv(d_in, hidden))
        self.convs = nn.ModuleList(layers)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode_nodes(self, data: Data) -> torch.Tensor:
        x = node_features_from_edges(data.edge_index, data.edge_attr, data.num_nodes)
        ei = torch.cat([data.edge_index, data.edge_index.flip(0)], dim=1)
        ea = torch.cat([data.edge_attr, data.edge_attr], dim=0)
        for conv in self.convs:
            x = conv(x, ei, ea) if self.conv_name == "gat" else conv(x, ei)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self, data: Data) -> torch.Tensor:
        h = self.encode_nodes(data)
        src, dst = data.edge_index
        z = torch.cat([h[src], h[dst], data.edge_attr], dim=1)
        return self.head(z).squeeze(-1)  # logits, un par flux


@torch.no_grad()
def predict_scores(model: FlowGNN, snaps: list[Data], device: str = "cpu") -> pd.DataFrame:
    """Scores sur les flux `pred_mask` uniquement (un flux ne doit être prédit qu'une fois)."""
    model.eval()
    parts = []
    for snap in snaps:
        assert_causal(snap)
        d = snap.to(device)
        p = torch.sigmoid(model(d))
        m = d.pred_mask
        parts.append(
            pd.DataFrame(
                {
                    "flow_id": d.flow_id[m].cpu().numpy(),
                    "y_true": d.y[m].cpu().numpy().astype(int),
                    "score": p[m].cpu().numpy(),
                }
            )
        )
    df = pd.concat(parts, ignore_index=True)
    if df["flow_id"].duplicated().any():
        raise ValueError("Un même flow_id est prédit dans plusieurs snapshots.")
    return df


def select_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Seuil maximisant le F1, à appeler sur la VALIDATION uniquement."""
    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def fit(
    model: FlowGNN,
    train_snaps: list[Data],
    val_snaps: list[Data],
    *,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 5,
    benign_keep: float = 1.0,
    seed: int = 42,
    device: str = "cpu",
    accum: int = 1,
    clip_grad: float | None = None,
    verbose: bool = False,
) -> dict:
    """Entraînement pondéré (pos_weight), early stopping sur PR-AUC de validation.

    benign_keep < 1 : sous-échantillonne le bénin dans la perte (train uniquement).
    accum : nb de snapshots par pas de gradient (1 = un pas par snapshot ; M1 utilise 8).
    clip_grad : norme max des gradients (None = pas de clipping).
    verbose : affiche perte et PR-AUC de validation à chaque époque.
    """
    set_seed(seed)
    model.to(device)
    y_all = torch.cat([s.y[s.pred_mask] for s in train_snaps])
    n_pos = float(y_all.sum())
    pos_weight = torch.tensor((len(y_all) - n_pos) / max(n_pos, 1.0), device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    def _step() -> None:
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        opt.step()
        opt.zero_grad()

    best_ap, best_state, best_epoch, bad, history = -1.0, None, -1, 0, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        n_acc = 0
        opt.zero_grad()
        for idx in torch.randperm(len(train_snaps), generator=gen).tolist():
            assert_causal(train_snaps[idx])
            d = train_snaps[idx].to(device)
            mask = d.pred_mask.clone()
            if benign_keep < 1.0:
                drop = (d.y == 0) & mask & (torch.rand(mask.shape, generator=gen).to(device) > benign_keep)
                mask &= ~drop
            if not bool(mask.any()):
                continue
            logits = model(d)
            loss = F.binary_cross_entropy_with_logits(
                logits[mask], d.y[mask].float(), pos_weight=pos_weight
            )
            (loss / accum).backward()
            n_acc += 1
            if n_acc == accum:
                _step()
                n_acc = 0
            total += loss.item()
        if n_acc > 0:
            _step()
        val = predict_scores(model, val_snaps, device)
        ap = float(average_precision_score(val["y_true"], val["score"]))
        history.append({"epoch": epoch, "train_loss": total, "val_pr_auc": ap})
        if verbose:
            print(
                f"        epoque {epoch + 1}/{epochs}  perte={total:.1f}  "
                f"val_PR-AUC={ap:.4f}  (meilleur {max(best_ap, ap):.4f})",
                flush=True,
            )
        if ap > best_ap:
            best_ap, best_state, best_epoch, bad = ap, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_val_pr_auc": best_ap, "best_epoch": best_epoch, "history": history}


def run_one(
    conv: str,
    seed: int,
    train_snaps: list[Data],
    val_snaps: list[Data],
    test_snaps: list[Data],
    out_path: str | Path | None = None,
    model_kwargs: dict | None = None,
    **fit_kwargs,
) -> pd.DataFrame:
    """Une graine, un modèle -> prédictions au format commun du guide
    (flow_id, y_true, y_pred, score, recon_error, seed)."""
    set_seed(seed)
    edge_dim = train_snaps[0].edge_attr.size(1)
    model = FlowGNN(conv, edge_dim, **(model_kwargs or {}))
    fit(model, train_snaps, val_snaps, seed=seed, **fit_kwargs)

    device = fit_kwargs.get("device", "cpu")
    val = predict_scores(model, val_snaps, device)
    thr = select_threshold(val["y_true"].to_numpy(), val["score"].to_numpy())  # val seulement

    test = predict_scores(model, test_snaps, device)
    test["y_pred"] = (test["score"] >= thr).astype(int)
    test["recon_error"] = np.nan  # réservé au MAE de M3 ; vide pour les modèles supervisés
    test["seed"] = seed
    test = test[["flow_id", "y_true", "y_pred", "score", "recon_error", "seed"]]
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        test.to_parquet(out_path, index=False)
    return test
