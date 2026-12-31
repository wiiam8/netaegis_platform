from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import Data
    from torch_geometric.explain import Explainer, GNNExplainer
    from torch_geometric.nn import SAGEConv

    HAS_PYG = True
except ImportError:
    Data = Any  # type: ignore[misc, assignment]
    Explainer = None  # type: ignore[misc, assignment]
    GNNExplainer = None  # type: ignore[misc, assignment]
    SAGEConv = None  # type: ignore[misc, assignment]
    HAS_PYG = False


SCOPE_NOTE = (
    "Prototype initial M2 sur graphe synthetique et modele d'exemple non entraine "
    "(hors entrainement complet E-GraphSAGE et hors resultats *_det_v3)."
)

LIMITATIONS = [
    "Resultat calcule sur un graphe synthetique et un modele prototype sans entrainement complet : ne pas interpreter comme une explication validee d'attaque reelle.",
    "L'adaptation fine aux aretes d'E-GraphSAGE et la validation par retrait d'elements sont a finaliser par/avec M1.",
    "L'explicabilite sur les aretes (edge_mask) necessite de la prudence et doit etre verifiee sur l'architecture cible.",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EdgeClassifierSAGE(nn.Module):
    """Prototype simple : SAGEConv sur les nœuds + MLP sur [h_src, h_dst, edge_attr]."""

    def __init__(self, in_channels: int, edge_channels: int, hidden_channels: int = 32) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2 + edge_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.encode_nodes(x, edge_index)
        src, dst = edge_index[0], edge_index[1]
        parts = [h[src], h[dst]]
        if edge_attr is not None:
            parts.append(edge_attr)
        edge_repr = torch.cat(parts, dim=-1)
        return self.edge_mlp(edge_repr).squeeze(-1)


def build_synthetic_graph(num_nodes: int = 20, num_edges: int = 40, seed: int = 42) -> Data:
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn((num_nodes, 8), generator=rng)
    src = torch.randint(0, num_nodes, (num_edges,), generator=rng)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=rng)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.randn((num_edges, 6), generator=rng)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def run_proto(
    edge_idx: int = 0,
    epochs: int = 50,
    seed: int = 42,
    num_nodes: int = 20,
    num_edges: int = 40,
    out_path: Path = Path("reports/gnnexplainer_proto_sample.json"),
) -> dict[str, Any]:
    if not HAS_PYG:
        raise RuntimeError(
            "PyTorch Geometric (torch_geometric) n'est pas installe dans cet environnement. "
            "Installe-le ou execute ce prototype dans l'environnement PyG de l'equipe."
        )

    set_seed(seed)
    data = build_synthetic_graph(num_nodes=num_nodes, num_edges=num_edges, seed=seed)
    model = EdgeClassifierSAGE(
        in_channels=data.x.size(-1),
        edge_channels=data.edge_attr.size(-1),
        hidden_channels=32,
    )
    model.eval()

    class NodeScoreWrapper(nn.Module):
        def __init__(self, base_model: EdgeClassifierSAGE, target_edge: int) -> None:
            super().__init__()
            self.base_model = base_model
            self.target_edge = target_edge

        def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_attr: torch.Tensor | None = None,
        ) -> torch.Tensor:
            edge_logits = self.base_model(x, edge_index, edge_attr)
            node_out = torch.zeros((x.size(0), 1), dtype=edge_logits.dtype, device=edge_logits.device)
            dst_node = edge_index[1, self.target_edge]
            node_out[dst_node, 0] = edge_logits[self.target_edge]
            return node_out

    safe_edge_idx = max(0, min(edge_idx, data.edge_index.size(1) - 1))
    target_dst = int(data.edge_index[1, safe_edge_idx].item())

    explainer = Explainer(
        model=NodeScoreWrapper(model, safe_edge_idx),
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="regression",
            task_level="node",
            return_type="raw",
        ),
    )

    explanation = explainer(
        x=data.x,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        index=target_dst,
    )

    edge_mask = explanation.edge_mask.detach().cpu().tolist() if explanation.edge_mask is not None else []
    node_mask = explanation.node_mask.detach().cpu().mean(dim=0).tolist() if explanation.node_mask is not None else []

    top_edges = sorted(
        [{"edge_index": i, "importance": float(w)} for i, w in enumerate(edge_mask)],
        key=lambda r: r["importance"],
        reverse=True,
    )[:5]

    payload: dict[str, Any] = {
        "metadata": {
            "role": "M2_prototype",
            "target_consumer": "M1_e_graphsage",
            "seed": seed,
            "epochs": epochs,
            "requested_edge_index": edge_idx,
            "target_edge_index": safe_edge_idx,
            "target_dst_node": target_dst,
            "num_nodes": int(data.x.size(0)),
            "num_edges": int(data.edge_index.size(1)),
            "scope": SCOPE_NOTE,
        },
        "top_edges": top_edges,
        "mean_node_feature_importance": [float(v) for v in node_mask],
        "limitations": LIMITATIONS,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype GNNExplainer reproductible (M2 -> M1)")
    parser.add_argument("--edge-idx", type=int, default=0, help="Indice de l'arete cible")
    parser.add_argument("--epochs", type=int, default=50, help="Nombre d'epoques d'explication GNNExplainer")
    parser.add_argument("--seed", type=int, default=42, help="Graine aleatoire pour la reproductibilite")
    parser.add_argument("--num-nodes", type=int, default=20, help="Nombre de nœuds du graphe prototype")
    parser.add_argument("--num-edges", type=int, default=40, help="Nombre d'aretes du graphe prototype")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/gnnexplainer_proto_sample.json"),
        help="Chemin du fichier JSON de sortie",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_proto(
        edge_idx=args.edge_idx,
        epochs=args.epochs,
        seed=args.seed,
        num_nodes=args.num_nodes,
        num_edges=args.num_edges,
        out_path=args.out,
    )
    print(f"Prototype GNNExplainer execute -> {args.out}")
    print("Top aretes:", res["top_edges"])


if __name__ == "__main__":
    main()
