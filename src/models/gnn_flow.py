"""Modèles comparatifs (M2) : GraphSAGE, GAT et GCN (PyTorch Geometric), même interface qu'E-GraphSAGE.

Les nœuds reçoivent la moyenne des features de leurs arêtes ; après les couches de convolution, un flux est classé
à partir de [emb(src), emb(dst), features du flux] (guide M2, tâche 5).
"""

import torch
from torch import nn

from src.models.egraphsage_flow import EGraphSAGE, edge_mean_node_features


class FlowGNN(nn.Module):
    def __init__(self, kind: str, edge_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2, heads: int = 4,
                 n_classes: int = 2, identity_map: torch.Tensor | None = None):
        super().__init__()
        from torch_geometric.nn import GATConv, GCNConv, SAGEConv

        if kind not in {"graphsage", "gat", "gcn"}:
            raise ValueError("kind doit valoir graphsage, gat ou gcn.")
        self.kind, self.n_classes = kind, n_classes
        self.inp = nn.Linear(edge_dim, hidden)
        make = {
            "graphsage": lambda: SAGEConv(hidden, hidden),
            "gat": lambda: GATConv(hidden, hidden // heads, heads=heads, dropout=dropout),
            "gcn": lambda: GCNConv(hidden, hidden),
        }[kind]
        self.convs = nn.ModuleList([make() for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(hidden, n_classes)
        self.register_buffer("identity_map", identity_map if identity_map is not None else torch.zeros(0, dtype=torch.long))
        self.identity = nn.Embedding(int(identity_map.max()) + 1, hidden, padding_idx=0) if identity_map is not None else None

    def node_embeddings(self, g) -> torch.Tensor:
        h = torch.relu(self.inp(edge_mean_node_features(g.x, g.edge_index, g.n_nodes)))
        if self.identity is not None:
            h = h + self.identity(self.identity_map[g.node_global])
        edge_index = torch.cat([g.edge_index, g.edge_index.flip(0)], dim=1)  # graphe non orienté pour la convolution
        for conv in self.convs:
            h = self.drop(torch.relu(conv(h, edge_index)))
        return h

    def edge_embedding(self, g, edge_weight=None, x=None) -> torch.Tensor:
        h = self.node_embeddings(g)
        src, dst = g.edge_index
        return self.mlp(torch.cat([h[src], h[dst], g.x if x is None else x], dim=-1))

    def forward(self, g, edge_weight=None, x=None) -> torch.Tensor:
        return self.cls(self.edge_embedding(g, edge_weight, x))


MODEL_NAMES = ("e_graphsage", "graphsage", "gat", "gcn")


def build_model(name: str, edge_dim: int, model_cfg: dict, n_classes: int = 2, identity_map: torch.Tensor | None = None) -> nn.Module:
    common = dict(hidden=int(model_cfg["hidden"]), layers=int(model_cfg["layers"]), dropout=float(model_cfg["dropout"]),
                  n_classes=n_classes, identity_map=identity_map)
    if name == "e_graphsage":
        return EGraphSAGE(edge_dim, edge_skip=bool(model_cfg.get("edge_skip", True)), **common)
    if name in {"graphsage", "gat", "gcn"}:
        return FlowGNN(name, edge_dim, heads=int(model_cfg["heads"]), **common)
    raise ValueError(f"Modèle inconnu : {name} (attendu : {MODEL_NAMES}).")
