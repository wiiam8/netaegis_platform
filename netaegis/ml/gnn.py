"""Score E-GraphSAGE pour la plateforme : un graphe de flux continu (24 h/24, sans coupure à minuit) -> probabilité d'attaque par flux.

Réutilise les modules de recherche (`src.graph.build`, `src.models`). Causalité : fenêtre glissante (W, pas P), prédiction sur le dernier pas.
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from netaegis.schema import FEATURES


def _frame(df: pd.DataFrame, x: np.ndarray) -> pd.DataFrame:
    f = df[["flow_id", "src_ip", "dst_ip", "src_port", "dst_port", "ts_end"]].copy()
    f["src_ip"], f["dst_ip"] = f["src_ip"].astype(str), f["dst_ip"].astype(str)
    f["day"] = "all"                                   # une seule « journée » : les fenêtres traversent minuit
    lab = df["label_multi"].astype(str) if "label_multi" in df else pd.Series("BENIGN", index=df.index)
    f["label_multi"] = lab.to_numpy()
    f["label_bin"] = (lab != "BENIGN").astype(np.int8).to_numpy()
    for i, name in enumerate(FEATURES):
        f[name] = x[:, i]
    return f.reset_index(drop=True)


def train_gnn(frames: dict[str, pd.DataFrame], xs: dict[str, np.ndarray], out_path: Path, epochs: int = 8, steps: int = 150,
              window_s: float = 300.0, max_edges: int = 20000, seed: int = 42, verbose: bool = True) -> dict:
    """Entraîne E-GraphSAGE (binaire) sur {train, val} (+ test pour l'évaluation) et écrit le checkpoint."""
    from src.graph.snapshots import build_edge_table
    from src.models.gnn_train import device_from, score_specs, train_one
    from src.graph.snapshots import snapshot_specs
    from src.utils.exp_config import load_exp_config

    config = load_exp_config(**{"graph.window_s": window_s, "graph.max_edges": max_edges, "train.epochs": epochs,
                                "train.steps_per_epoch": steps, "train.val_steps": 80, "train.device": "cpu"})
    classes = ["BENIGN", "ATTACK"]
    table = build_edge_table({k: _frame(frames[k], xs[k]) for k in ("train", "val", "test")}, FEATURES, classes, "A", seed)
    device = device_from("cpu")
    model, info, _ = train_one("e_graphsage", table, config, "bin", seed, device, verbose)
    torch.save({"state_dict": model.state_dict(), "name": "e_graphsage", "task": "bin", "classes": classes, "features": FEATURES,
                "config": {k: config[k] for k in ("graph", "model")}, "seed": seed, "identity": None}, out_path)
    return {"train_s": info["train_s"], "val_best": info["val_best"], "path": str(out_path)}


class GnnScorer:
    def __init__(self, path: str | Path):
        from src.models.export_embeddings import load_checkpoint_model

        self.model, self.ckpt = load_checkpoint_model(path, torch.device("cpu"))
        cfg = self.ckpt["config"]["graph"]
        self.window_s, self.step_s, self.max_edges = float(cfg["window_s"]), cfg["step_s"], int(cfg["max_edges"])
        self.path = str(path)

    @torch.no_grad()
    def score(self, df: pd.DataFrame, x: np.ndarray, only: set | None = None) -> pd.Series:
        """Probabilité d'attaque par flux (index = flow_id). `only` : ne prédire que ces flux (le reste sert de contexte)."""
        from src.graph.snapshots import build_edge_table, make_snapshot, snapshot_specs

        if len(df) == 0:
            return pd.Series(dtype=float)
        table = build_edge_table({"test": _frame(df, x)}, FEATURES, ["BENIGN", "ATTACK"], "A", 0)
        out = {}
        for spec in snapshot_specs(table, "test", self.window_s, self.step_s, self.max_edges):
            g = make_snapshot(table, spec, "test")
            prob = torch.softmax(self.model(g), -1)[:, 1]
            idx = g.edge_global[g.pred_mask].numpy()
            for i, p in zip(idx, prob[g.pred_mask].numpy()):
                out[table.flow_id[i]] = float(p)
        s = pd.Series(out)
        return s[s.index.isin(only)] if only is not None else s
