"""Robustesse (M2, tâche 10) : (a) bruit sur les features, (b) test des dépendances : arêtes retirées / mélangées.

    python -m src.eval.robustness --source synthetic

(a) XGBoost entraîné normalement, test bruité (écart-type = fraction de l'écart-type de chaque feature) : PR-AUC en fonction du bruit.
(b) E-GraphSAGE (checkpoint binaire) évalué sur le test avec contexte normal, sans contexte (poids 0 sur les voisins) et avec
    voisins mélangés. Si le score ne change pas, le modèle n'utilise pas la structure : à dire tel quel dans le rapport (E6).
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.graph.snapshots import make_snapshot, snapshot_specs
from src.models.export_embeddings import load_checkpoint_model
from src.models.flows import feature_columns
from src.models.gnn_train import _to, device_from, load_frames, make_table
from src.models.rf_tabular import _fit, _grid
from src.utils.exp_config import load_exp_config


def feature_noise(config: dict, levels=(0.0, 0.1, 0.3, 1.0), frames=None) -> pd.DataFrame:
    frames = frames or load_frames(config)
    feats = feature_columns(frames["train"])
    Xtr, ytr = frames["train"][feats].to_numpy(np.float32), frames["train"]["label_bin"].to_numpy()
    Xte, yte = frames["test"][feats].to_numpy(np.float32), frames["test"]["label_bin"].to_numpy()
    params = _grid(config["tabular"]["xgb_grid"])[0]
    seed = config["seeds"][0]
    model = _fit("xgboost", params, Xtr, ytr, seed, 2, int(config["tabular"]["max_train_rows"]))
    sd, rng, rows = Xtr.std(0), np.random.default_rng(seed), []
    for lv in levels:
        noisy = Xte + rng.normal(0, 1, Xte.shape).astype(np.float32) * sd * lv
        rows.append({"bruit (× écart-type)": lv, "PR-AUC": float(average_precision_score(yte, model.predict_proba(noisy)[:, 1]))})
    return pd.DataFrame(rows)


@torch.no_grad()
def structure_ablation(config: dict, model_name: str = "e_graphsage", frames=None) -> pd.DataFrame:
    seed = config["seeds"][0]
    device = device_from(config["train"]["device"])
    model, ckpt = load_checkpoint_model(config["paths"]["checkpoints"] / f"{model_name}_bin_seed{seed}.pt", device)
    table = make_table(frames or load_frames(config), config, ckpt["classes"])
    g_cfg = config["graph"]
    specs = snapshot_specs(table, "test", float(g_cfg["window_s"]), g_cfg["step_s"], int(g_cfg["max_edges"]))
    rng = np.random.default_rng(seed)
    ys, scores = [], {"contexte normal": [], "sans contexte (seules les arêtes prédites)": [], "features des voisins mélangées": []}
    for spec in specs:
        g = _to(make_snapshot(table, spec, "test"), device)
        m = g.pred_mask
        if int(m.sum()) == 0:
            continue
        n = g.x.shape[0]
        idx = torch.where(m)[0]
        # « sans contexte » : on annule le message des arêtes hors du dernier pas
        w0 = m.float()
        # « mélangés » : les features des voisins sont permutées entre elles
        perm = torch.where(~m)[0]
        x_shuf = g.x.clone()
        if len(perm):
            x_shuf[perm] = g.x[perm[torch.as_tensor(rng.permutation(len(perm)), device=device)]]
        for name, out in (("contexte normal", model(g)), ("sans contexte (seules les arêtes prédites)", model(g, edge_weight=w0)), ("features des voisins mélangées", model(g, x=x_shuf))):
            scores[name].append(torch.softmax(out, -1)[idx][:, 1].cpu().numpy())
        ys.append(g.y[idx].cpu().numpy())
    y = np.concatenate(ys)
    return pd.DataFrame([{"condition": k, "PR-AUC": float(average_precision_score(y, np.concatenate(v)))} for k, v in scores.items()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    args = parser.parse_args()
    config = load_exp_config(**({"data_source": args.source} if args.source else {}))
    frames = load_frames(config)
    out = config["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    noise = feature_noise(config, frames=frames)
    lines = ["# Robustesse", "", f"Source : `{config['data_source']}`.", "", "## Bruit sur les features (XGBoost)", "", noise.round(4).to_markdown(index=False)]
    try:
        ab = structure_ablation(config, frames=frames)
        lines += ["", "## Dépendance à la structure (E-GraphSAGE binaire)", "", ab.round(4).to_markdown(index=False)]
    except Exception as exc:  # checkpoint absent, par exemple
        lines += ["", f"## Dépendance à la structure : non calculée ({exc})"]
    (out / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
