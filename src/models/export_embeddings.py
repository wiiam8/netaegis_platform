"""Livraison de l'encodeur de M1 à M3 (guide M1 tâche 10) : `encode(graphe) -> embeddings par flux`.

    python -m src.models.export_embeddings --model e_graphsage --seed 42

Charge le checkpoint entraîné par `gnn_train`, calcule l'embedding de CHAQUE flux avec son contexte causal (mêmes fenêtres que
l'entraînement, hiérarchie des splits respectée) et écrit data/processed/embeddings/<nom>/<split>.npz (flow_id, emb float32).
Le MAE de M3 s'entraîne ensuite : python -m src.models.ssl_train --encoder <nom>.
"""

import argparse

import numpy as np
import torch

from src.graph.build import make_snapshot, snapshot_specs
from src.models.embeddings import save_embeddings
from src.models.gnn_train import _to, device_from, load_frames, make_table
from src.models.sage_gat_gcn import build_model
from src.utils.exp_config import load_exp_config


def load_checkpoint_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]["model"]
    n_classes = 2 if ckpt["task"] == "bin" else len(ckpt["classes"])
    identity = ckpt.get("identity")
    model = build_model(ckpt["name"], len(ckpt["features"]), cfg, n_classes, identity.to(device) if identity is not None else None).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


@torch.no_grad()
def export(config: dict, model_name: str = "e_graphsage", seed: int = 42, task: str = "bin", out_name: str | None = None) -> list:
    device = device_from(config["train"]["device"])
    ckpt_path = config["paths"]["checkpoints"] / f"{model_name}_{task}_seed{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} absent : lancer `python -m src.models.gnn_train --model {model_name}` d'abord.")
    model, ckpt = load_checkpoint_model(ckpt_path, device)
    frames = load_frames(config)
    table = make_table(frames, config, ckpt["classes"])
    g_cfg = config["graph"]
    base = "egraphsage" if model_name == "e_graphsage" else model_name
    out_name = out_name or (base if config["data_source"] == "real" else f"{base}_{config['data_source']}")  # jamais de mélange réel/non réel
    written = []
    for split in ("train", "val", "test"):
        idx, emb = [], []
        for spec in snapshot_specs(table, split, float(g_cfg["window_s"]), g_cfg["step_s"], int(g_cfg["max_edges"])):
            g = _to(make_snapshot(table, spec, split), device)
            e = model.edge_embedding(g)[g.pred_mask]
            idx.append(g.edge_global[g.pred_mask].cpu().numpy())
            emb.append(e.cpu().numpy())
        idx, emb = np.concatenate(idx), np.concatenate(emb)
        order = np.argsort(idx, kind="stable")
        written.append(save_embeddings(config["paths"]["embeddings"], out_name, split, table.flow_id[idx[order]], emb[order]))
        print(f"{split}: {emb.shape} -> {written[-1]}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="e_graphsage")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    parser.add_argument("--out", default=None, help="nom du dossier d'embeddings (défaut : egraphsage, suffixé _synthetic/_fake hors données réelles)")
    args = parser.parse_args()
    export(load_exp_config(**({"data_source": args.source} if args.source else {})), args.model, args.seed, out_name=args.out)


if __name__ == "__main__":
    main()
