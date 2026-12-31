"""Entraînement multi-graines des GNN de flux (E-GraphSAGE, GraphSAGE, GAT, GCN) sur fenêtres glissantes causales.

    python -m src.models.gnn_train --model e_graphsage            # binaire, config configs/experiments.yaml
    python -m src.models.gnn_train --model gat --task multi
    python -m src.models.gnn_train --model e_graphsage --window 60 --out e_graphsage_w60

Protocole : perte pondérée ou focale, sous-échantillonnage du bénin sur les CIBLES d'entraînement seulement (le contexte
des fenêtres reste complet), arrêt précoce sur la validation, seuil choisi sur la validation (max F1), prédictions au
format commun (val et test), temps d'entraînement et d'inférence journalisés.
"""

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score

from src.eval.project_metrics import choose_threshold
from src.graph.snapshots import EdgeTable, build_edge_table, make_snapshot, snapshot_specs
from src.models.flows import feature_columns, load_flows
from src.models.gnn_flow import MODEL_NAMES, build_model
from src.utils.exp_config import load_exp_config, predictions_dir
from src.utils.predictions import log_timing, make_predictions, write_multiclass_predictions, write_predictions
from src.utils.seeding import seed_everything


def device_from(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def get_classes(frames: dict[str, pd.DataFrame], config: dict) -> list[str]:
    """Classes du multiclasse : celles de configs/classes.yaml (réel) ou présentes dans les trois splits (factice)."""
    if config["data_source"] == "real":
        from src.data.access import multiclass_classes

        return multiclass_classes()
    minimum = int(config["tabular"]["min_class_flows"])
    counts = [frame["label_multi"].astype(str).value_counts() for frame in frames.values()]
    ok = set.intersection(*[set(c[c >= minimum].index) for c in counts])
    return ["BENIGN"] + sorted(ok - {"BENIGN"})


def load_frames(config: dict, columns: list[str] | None = None) -> dict[str, pd.DataFrame]:
    return {s: load_flows(s, config["data_source"], columns) for s in ("train", "val", "test")}


def make_table(frames: dict[str, pd.DataFrame], config: dict, classes: list[str] | None = None) -> EdgeTable:
    features = feature_columns(frames["train"])
    classes = classes or get_classes(frames, config)
    return build_edge_table(frames, features, classes, config["graph"]["representation"])


def _identity_map(table: EdgeTable) -> torch.Tensor:
    """Hôtes vus à l'entraînement -> 1..K ; les autres -> 0 (embedding nul)."""
    train = table.split == 0
    seen = np.unique(np.concatenate([table.src[train], table.dst[train]]))
    mapping = np.zeros(table.n_nodes, dtype=np.int64)
    mapping[seen] = np.arange(1, len(seen) + 1)
    return torch.from_numpy(mapping)


def _to(g, device):
    for name in ("x", "edge_index", "node_global", "y", "y_multi", "pred_mask", "edge_global"):
        setattr(g, name, getattr(g, name).to(device))
    return g


def _loss(logits, target, weight, cfg_train):
    if cfg_train["loss"] == "focal":
        ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        return (((1 - pt) ** float(cfg_train["focal_gamma"])) * ce).mean()
    return F.cross_entropy(logits, target, weight=weight)


def _targets(g, task: str):
    return g.y if task == "bin" else g.y_multi


@torch.no_grad()
def score_specs(model, table: EdgeTable, specs, target: str, task: str, device) -> tuple[np.ndarray, np.ndarray]:
    """(indices de table, probabilités [n, C]) des flux cibles, dans l'ordre des snapshots."""
    model.eval()
    idx, probs = [], []
    for spec in specs:
        g = _to(make_snapshot(table, spec, target), device)
        p = torch.softmax(model(g), dim=-1)[g.pred_mask]
        idx.append(g.edge_global[g.pred_mask].cpu().numpy())
        probs.append(p.cpu().numpy())
    if not idx:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.float32)
    idx, probs = np.concatenate(idx), np.concatenate(probs)
    order = np.argsort(idx, kind="stable")
    return idx[order], probs[order]


def _val_metric(model, table, specs, task, device) -> float:
    idx, probs = score_specs(model, table, specs, "val", task, device)
    if len(idx) == 0:
        return float("nan")
    if task == "bin":
        y = table.y_bin[idx]
        return float(average_precision_score(y, probs[:, 1])) if len(np.unique(y)) == 2 else float(-probs[y == 0, 1].mean())
    y = table.y_multi[idx]
    keep = y >= 0
    return float(f1_score(y[keep], probs[keep].argmax(1), average="macro", zero_division=0))


def train_one(name: str, table: EdgeTable, config: dict, task: str, seed: int, device, verbose: bool = True):
    g_cfg, t_cfg = config["graph"], config["train"]
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    n_classes = 2 if task == "bin" else len(table.classes)
    W, P, cap = float(g_cfg["window_s"]), g_cfg["step_s"], int(g_cfg["max_edges"])
    train_specs = snapshot_specs(table, "train", W, P, cap)
    val_specs = snapshot_specs(table, "val", W, P, cap)
    if not train_specs:
        raise ValueError("Aucun snapshot d'entraînement (split train vide ?).")
    if len(np.unique(table.y_bin[table.split == 0])) < 2:
        raise ValueError("Le train ne contient qu'une seule classe : un GNN supervisé ne peut pas apprendre (voir le split de M4).")
    val_subset = [val_specs[i] for i in rng.choice(len(val_specs), min(len(val_specs), int(t_cfg["val_steps"])), replace=False)] if val_specs else []

    identity = _identity_map(table).to(device) if g_cfg["node_identity"] else None
    model = build_model(name, table.x.shape[1], config["model"], n_classes, identity).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["lr"]), weight_decay=float(t_cfg["weight_decay"]))

    labels = (table.y_bin if task == "bin" else table.y_multi)[table.split == 0]
    counts = np.array([(labels == c).sum() for c in range(n_classes)], dtype=np.float64)
    counts[0] *= float(t_cfg["benign_keep"])
    weight = torch.tensor(np.clip(counts.sum() / (n_classes * np.maximum(counts, 1)), 0, 50), dtype=torch.float32, device=device)

    best, best_state, bad, history = -np.inf, None, 0, []
    start = time.time()
    for epoch in range(int(t_cfg["epochs"])):
        model.train()
        picks = rng.choice(len(train_specs), min(len(train_specs), int(t_cfg["steps_per_epoch"])), replace=False)
        losses, optimizer_steps = [], 0
        optimizer.zero_grad()
        for i, k in enumerate(picks, 1):
            g = _to(make_snapshot(table, train_specs[k], "train"), device)
            target = _targets(g, task)
            keep = g.pred_mask & (target >= 0)
            benign = target == 0
            keep &= ~benign | (torch.rand(len(target), device=device) < float(t_cfg["benign_keep"]))
            if not keep.any():
                continue
            loss = _loss(model(g)[keep], target[keep], weight, t_cfg) / int(t_cfg["accum"])
            loss.backward()
            losses.append(loss.item() * int(t_cfg["accum"]))
            if i % int(t_cfg["accum"]) == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                optimizer_steps += 1
        score = _val_metric(model, table, val_subset, task, device) if val_subset else -np.mean(losses or [0])
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses or [np.nan])), "val_score": score})
        if verbose:
            print(f"[{name} s{seed}] epoch {epoch + 1}: perte {history[-1]['train_loss']:.4f}  val {score:.4f}")
        if score > best + 1e-5:
            best, bad, best_state = score, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= int(t_cfg["patience"]) and epoch + 1 >= int(t_cfg.get("min_epochs", 0)):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"train_s": time.time() - start, "history": history, "val_best": float(best)}, (val_specs, W, P, cap)


def _split_frame(table: EdgeTable, idx: np.ndarray, probs: np.ndarray, task: str, threshold: float | None, seed: int, classes: list[str]):
    flow_id = table.flow_id[idx]
    if task == "bin":
        return make_predictions(flow_id, table.y_bin[idx], probs[:, 1], threshold=threshold, seed=seed)
    y = table.y_multi[idx]
    keep = y >= 0
    names = np.array(classes)
    return pd.DataFrame({"flow_id": flow_id[keep], "y_true": names[y[keep]], "y_pred": names[probs[keep].argmax(1)], "seed": seed})


def run_gnn(name: str, config: dict, task: str = "bin", frames=None, table: EdgeTable | None = None, out_name: str | None = None,
            seeds: list[int] | None = None, verbose: bool = True, save: bool = True) -> dict:
    """Entraîne `name` sur toutes les graines ; écrit <out>_val/_test.parquet (ou <out>_multi.parquet). Renvoie un résumé."""
    if table is None:
        frames = frames or load_frames(config)
        table = make_table(frames, config)
    seeds = seeds or config["seeds"]
    device = device_from(config["train"]["device"])
    out_name = out_name or name
    out_dir = predictions_dir(config)
    ckpt_dir = config["paths"]["checkpoints"]
    pred = {"val": [], "test": []}
    summary = []
    for seed in seeds:
        model, info, (val_specs, W, P, cap) = train_one(name, table, config, task, seed, device, verbose)
        test_specs = snapshot_specs(table, "test", W, P, cap)
        t0 = time.time()
        v_idx, v_prob = score_specs(model, table, val_specs, "val", task, device)
        t_idx, t_prob = score_specs(model, table, test_specs, "test", task, device)
        infer_s = time.time() - t0
        threshold = choose_threshold(table.y_bin[v_idx], v_prob[:, 1], "max_f1") if task == "bin" and len(np.unique(table.y_bin[v_idx])) == 2 else 0.5
        pred["val"].append(_split_frame(table, v_idx, v_prob, task, threshold, seed, table.classes))
        pred["test"].append(_split_frame(table, t_idx, t_prob, task, threshold, seed, table.classes))
        log_timing(out_dir, out_name, seed, info["train_s"], infer_s)
        summary.append({"seed": seed, "threshold": threshold, **{k: info[k] for k in ("train_s", "val_best")}, "infer_s": infer_s})
        if save:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "name": name, "task": task, "classes": table.classes, "features": table.features,
                        "config": {k: config[k] for k in ("graph", "model")}, "seed": seed,
                        "identity": _identity_map(table) if config["graph"]["node_identity"] else None},
                       ckpt_dir / f"{out_name}_{task}_seed{seed}.pt")
    if save:
        if task == "bin":
            for split in ("val", "test"):
                write_predictions(pd.concat(pred[split], ignore_index=True), out_dir / f"{out_name}_{split}.parquet")
        else:
            write_multiclass_predictions(pd.concat(pred["test"], ignore_index=True), out_dir / f"{out_name}_multi.parquet")
    return {"model": out_name, "task": task, "runs": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--task", default="bin", choices=["bin", "multi"])
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--window", type=float, help="W en secondes (0 = sans fenêtre)")
    parser.add_argument("--representation", choices=["A", "B"])
    parser.add_argument("--identity", action="store_true", help="embedding d'identité par hôte (E6 sans remappage)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--out", help="nom de sortie des fichiers de prédictions")
    args = parser.parse_args()
    overrides = {}
    if args.source: overrides["data_source"] = args.source
    if args.window is not None: overrides["graph.window_s"] = args.window
    if args.representation: overrides["graph.representation"] = args.representation
    if args.identity: overrides["graph.node_identity"] = True
    if args.epochs: overrides["train.epochs"] = args.epochs
    config = load_exp_config(**overrides)
    result = run_gnn(args.model, config, args.task, out_name=args.out, seeds=args.seeds)
    print(pd.DataFrame(result["runs"]).to_string(index=False))


if __name__ == "__main__":
    main()
