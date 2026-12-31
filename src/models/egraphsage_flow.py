"""E-GraphSAGE (Lo et al., 2022) : GraphSAGE à caractéristiques d'arêtes, classification des flux (M1).

Nœuds = hôtes (ou IP+port), arêtes = flux. Les nœuds démarrent à un vecteur constant (comme l'article) ;
à chaque couche un nœud agrège les features des arêtes voisines (transformées avec l'état du voisin), puis
l'embedding d'une arête est la concaténation des embeddings de ses deux extrémités, classée par un MLP.
Détails de l'article à vérifier avant de parler de « reproduction » : nous disons « inspiré d'E-GraphSAGE ».

`encode(model, snapshot)` fournit les embeddings par flux pour M3 (MAE auto-supervisé).
"""

import torch
from torch import nn


def scatter_mean(values: torch.Tensor, index: torch.Tensor, n: int, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Moyenne par nœud (compte non pondéré ; `weight` pondère les messages, pour l'explicabilité)."""
    if weight is not None:
        values = values * weight.unsqueeze(-1)
    out = torch.zeros(n, values.shape[-1], dtype=values.dtype, device=values.device).index_add_(0, index, values)
    count = torch.zeros(n, dtype=values.dtype, device=values.device).index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    return out / count.clamp(min=1).unsqueeze(-1)


def edge_mean_node_features(x: torch.Tensor, edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """Features de nœud simples : moyenne des features des arêtes incidentes (sortantes et entrantes)."""
    src, dst = edge_index
    both = torch.cat([x, x]), torch.cat([src, dst])
    return scatter_mean(both[0], both[1], n)


class EGraphSAGE(nn.Module):
    kind = "e_graphsage"

    def __init__(self, edge_dim: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2, n_classes: int = 2,
                 identity_map: torch.Tensor | None = None, edge_skip: bool = True):
        """edge_skip=True : le classifieur reçoit aussi les features du flux (connexion directe). edge_skip=False : version fidèle
        à l'article (embedding d'arête = [h_src ; h_dst] seulement). Avec la version fidèle, un nœud « hub » qui agrège des milliers
        de flux bénins dilue les features du flux attaquant (constaté sur données synthétiques : effondrement vers « bénin »)."""
        super().__init__()
        self.hidden, self.n_classes, self.edge_skip = hidden, n_classes, edge_skip
        self.register_buffer("h0", torch.ones(1, hidden))
        self.msg_in = nn.ModuleList([nn.Linear(hidden + edge_dim, hidden) for _ in range(layers)])
        self.msg_out = nn.ModuleList([nn.Linear(hidden + edge_dim, hidden) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Linear(3 * hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * hidden + (edge_dim if edge_skip else 0), hidden), nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(hidden, n_classes)
        # E6 « sans remappage » : embedding appris par hôte vu à l'entraînement (0 = inconnu). Risque de fuite par identifiant.
        self.register_buffer("identity_map", identity_map if identity_map is not None else torch.zeros(0, dtype=torch.long))
        self.identity = nn.Embedding(int(identity_map.max()) + 1, hidden, padding_idx=0) if identity_map is not None else None

    def node_embeddings(self, g, edge_weight: torch.Tensor | None = None, x: torch.Tensor | None = None) -> torch.Tensor:
        x = g.x if x is None else x
        src, dst = g.edge_index
        n = g.n_nodes
        h = self.h0.expand(n, -1)
        if self.identity is not None:
            h = h + self.identity(self.identity_map[g.node_global])
        for k in range(len(self.upd)):
            m_in = torch.relu(self.msg_in[k](torch.cat([h[src], x], dim=-1)))    # reçu par dst
            m_out = torch.relu(self.msg_out[k](torch.cat([h[dst], x], dim=-1)))  # reçu par src
            agg_in = scatter_mean(m_in, dst, n, edge_weight)
            agg_out = scatter_mean(m_out, src, n, edge_weight)
            h = self.drop(torch.relu(self.upd[k](torch.cat([h, agg_in, agg_out], dim=-1))))
        return h

    def edge_embedding(self, g, edge_weight=None, x=None) -> torch.Tensor:
        h = self.node_embeddings(g, edge_weight, x)
        src, dst = g.edge_index
        parts = [h[src], h[dst]] + ([g.x if x is None else x] if self.edge_skip else [])
        return self.edge_mlp(torch.cat(parts, dim=-1))

    def forward(self, g, edge_weight=None, x=None) -> torch.Tensor:
        return self.cls(self.edge_embedding(g, edge_weight, x))


@torch.no_grad()
def encode(model: EGraphSAGE, g) -> torch.Tensor:
    """Embeddings par flux [m, hidden] (guide M1, tâche 10 : encode(graphe) -> embeddings par flux)."""
    model.eval()
    return model.edge_embedding(g)
