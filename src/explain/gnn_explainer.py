"""GNNExplainer adapté à la classification d'ARÊTES pour E-GraphSAGE (prototype M2, version finale M1).

    python -m src.explain.gnn_explainer --source synthetic

Principe (Ying et al., 2019, adapté) : pour un flux cible, on apprend un masque doux sur les flux voisins (poids des messages)
et un masque sur les features, qui conservent la prédiction du modèle avec le moins d'éléments possible :
    perte = -log p_classe_initiale(masques) + a·taille(masque) + b·entropie(masque).
Validation par retrait (guide M1 tâche 9) : retirer les k flux jugés importants doit faire plus baisser la probabilité que retirer
k flux aléatoires du même voisinage. Sortie : data/processed/explanations.json (lu par la page « Explications » du dashboard).

Limites à annoncer : (1) seul E-GraphSAGE est supporté (il accepte des poids de messages) ; (2) l'importance mesure l'effet sur la
sortie du modèle, pas une causalité réseau ; (3) le masque de features est partagé par tous les flux du voisinage ; (4) un flux
sans voisin donne une explication par features seulement.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.graph.snapshots import make_snapshot, snapshot_specs
from src.models.export_embeddings import load_checkpoint_model
from src.models.gnn_train import _to, device_from, load_frames, make_table
from src.utils.exp_config import load_exp_config, predictions_dir
from src.utils.predictions import read_predictions


def relevant_edges(edge_index: torch.Tensor, target: int, hops: int) -> torch.Tensor:
    """Indices des arêtes dont les messages peuvent influencer la prédiction de l'arête `target` (sous-graphe de calcul)."""
    src, dst = edge_index
    nodes = torch.zeros(int(edge_index.max()) + 1, dtype=torch.bool)
    nodes[src[target]] = True
    nodes[dst[target]] = True
    for _ in range(max(hops - 1, 0)):
        touched = nodes[src] | nodes[dst]
        nodes[src[touched]] = True
        nodes[dst[touched]] = True
    mask = nodes[src] | nodes[dst]
    mask[target] = False                      # la cible n'est jamais masquée : on explique par ses voisins
    return torch.where(mask)[0]


@torch.no_grad()
def _prob(model, g, target: int, cls: int, weight: torch.Tensor | None = None, x: torch.Tensor | None = None) -> float:
    return float(F.softmax(model(g, edge_weight=weight, x=x)[target], dim=-1)[cls])


def explain_flow(model, g, target: int, cfg: dict, seed: int = 0) -> dict:
    """Explication d'un flux : importance des arêtes voisines et des features, avec validation par retrait."""
    torch.manual_seed(seed)
    model.eval()
    layers = len(model.upd)
    n_feat = g.x.shape[1]
    logits = model(g)[target].detach()
    cls = int(logits.argmax())
    rel = relevant_edges(g.edge_index.cpu(), target, layers).to(g.x.device)
    edge_logit = torch.nn.Parameter(torch.randn(len(rel), device=g.x.device) * 0.1 + 1.0)
    feat_logit = torch.nn.Parameter(torch.randn(n_feat, device=g.x.device) * 0.1 + 1.0)
    optimizer = torch.optim.Adam([edge_logit, feat_logit], lr=float(cfg["gnn_lr"]))
    for _ in range(int(cfg["gnn_epochs"])):
        optimizer.zero_grad()
        weight = torch.ones(g.x.shape[0], device=g.x.device)
        m = torch.sigmoid(edge_logit)
        weight = weight.index_put((rel,), m)
        f = torch.sigmoid(feat_logit)
        out = model(g, edge_weight=weight, x=g.x * f)[target]
        ent = lambda p: -(p * torch.log(p + 1e-8) + (1 - p) * torch.log(1 - p + 1e-8)).mean()
        loss = F.cross_entropy(out.unsqueeze(0), torch.tensor([cls], device=g.x.device)) \
            + float(cfg["size_coeff"]) * m.sum() + float(cfg["entropy_coeff"]) * ent(m) \
            + float(cfg["feature_size_coeff"]) * f.sum() / n_feat + float(cfg["entropy_coeff"]) * ent(f)
        loss.backward()
        optimizer.step()
    m = torch.sigmoid(edge_logit).detach()
    f = torch.sigmoid(feat_logit).detach()

    # validation par retrait : éléments importants contre aléatoires (même nombre)
    k = int(min(cfg["removal_k"], len(rel))) if len(rel) else 0
    base = _prob(model, g, target, cls)
    drop_edges_imp = drop_edges_rand = float("nan")
    if k:
        weight = torch.ones(g.x.shape[0], device=g.x.device)
        weight[rel[torch.topk(m, k).indices]] = 0.0
        drop_edges_imp = base - _prob(model, g, target, cls, weight)
        rng = np.random.default_rng(seed)
        drops = []
        for _ in range(int(cfg["random_draws"])):
            weight = torch.ones(g.x.shape[0], device=g.x.device)
            weight[rel[torch.as_tensor(rng.choice(len(rel), k, replace=False), device=rel.device)]] = 0.0
            drops.append(base - _prob(model, g, target, cls, weight))
        drop_edges_rand = float(np.mean(drops))
    kf = int(cfg["removal_k"])
    x_imp = g.x.clone(); x_imp[:, torch.topk(f, kf).indices] = 0.0
    rng = np.random.default_rng(seed)
    x_rnd_drops = []
    for _ in range(int(cfg["random_draws"])):
        x_r = g.x.clone(); x_r[:, torch.as_tensor(rng.choice(n_feat, kf, replace=False), device=g.x.device)] = 0.0
        x_rnd_drops.append(base - _prob(model, g, target, cls, x=x_r))
    return {"class": cls, "prob": base, "edge_importance": m.cpu().numpy(), "rel_edges": rel.cpu().numpy(), "feature_importance": f.cpu().numpy(),
            "fidelity": {"drop_important": float(drop_edges_imp), "drop_random": float(drop_edges_rand),
                         "feature_drop_important": float(base - _prob(model, g, target, cls, x=x_imp)), "feature_drop_random": float(np.mean(x_rnd_drops)),
                         "k_edges": k, "k_features": kf}}


def pick_flows(config: dict, table, model_name: str, n: int) -> list[int]:
    """Flux à expliquer : vrais positifs les mieux notés, faux positifs, attaques manquées (indices dans la table)."""
    preds = read_predictions(predictions_dir(config) / f"{model_name}_test.parquet")
    p = preds[preds["seed"] == config["seeds"][0]]
    row_of = pd.Series(np.arange(len(table)), index=table.flow_id)
    p = p.assign(row=row_of.reindex(p["flow_id"]).to_numpy()).dropna(subset=["row"])
    tp = p[(p.y_true == 1) & (p.y_pred == 1)].nlargest(max(n // 2, 1), "score")
    fp = p[(p.y_true == 0) & (p.y_pred == 1)].nlargest(max(n // 4, 1), "score")
    fn = p[(p.y_true == 1) & (p.y_pred == 0)].nsmallest(max(n - len(tp) - len(fp), 1), "score")
    return pd.concat([tp, fp, fn])["row"].astype(int).tolist()


def run(config: dict, model_name: str = "e_graphsage", seed: int | None = None) -> list[dict]:
    seed = seed if seed is not None else config["seeds"][0]
    device = device_from(config["train"]["device"])
    model, ckpt = load_checkpoint_model(config["paths"]["checkpoints"] / f"{model_name}_bin_seed{seed}.pt", device)
    if ckpt["name"] != "e_graphsage":
        raise ValueError("L'explicateur ne supporte que E-GraphSAGE (messages pondérables).")
    table = make_table(load_frames(config), config, ckpt["classes"])
    g_cfg, ex = config["graph"], config["explain"]
    specs = snapshot_specs(table, "test", float(g_cfg["window_s"]), g_cfg["step_s"], int(g_cfg["max_edges"]))
    rows = pick_flows(config, table, model_name, int(ex["gnn_n_flows"]))
    results = []
    for row in rows:
        spec = next((s for s in specs if s[0] <= row < s[1] and row >= s[2]), None)
        if spec is None:
            continue
        g = _to(make_snapshot(table, spec, "test"), device)
        target = int((g.edge_global == row).nonzero()[0])
        res = explain_flow(model, g, target, ex)
        feats = np.argsort(-res["feature_importance"])[:10]
        edges = res["rel_edges"][np.argsort(-res["edge_importance"])[:8]]
        results.append({
            "flow_id": str(table.flow_id[row]), "method": "GNNExplainer adapté (arêtes + features), E-GraphSAGE",
            "predicted_class": ckpt["classes"][0] if False else ("attaque" if res["class"] == 1 else "bénin"), "probability": round(res["prob"], 4),
            "true_label": str(table.classes[table.y_multi[row]]) if table.y_multi[row] >= 0 else "autre",
            "top_features": [{"feature": table.features[i], "importance": float(res["feature_importance"][i])} for i in feats],
            "top_edges": [{"flow_id": str(table.flow_id[int(g.edge_global[e])]), "importance": round(float(res["edge_importance"][list(res["rel_edges"]).index(e)]), 4),
                           "same_src": bool(g.edge_index[0, e] == g.edge_index[0, target] or g.edge_index[1, e] == g.edge_index[0, target]),
                           "label": str(table.classes[table.y_multi[int(g.edge_global[e])]]) if table.y_multi[int(g.edge_global[e])] >= 0 else "autre"} for e in edges],
            "n_context_edges": int(len(res["rel_edges"])),
            "fidelity": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["fidelity"].items()},
        })
    path = config["paths"]["explanations"]
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    keep = [e for e in existing if e["flow_id"] not in {r["flow_id"] for r in results}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(keep + results, indent=2, ensure_ascii=False), encoding="utf-8")
    fid = pd.DataFrame([{"flow": r["flow_id"], **r["fidelity"]} for r in results])
    if not fid.empty:
        lines = ["# GNNExplainer : validation par retrait", "", f"{len(results)} flux expliqués (source `{config['data_source']}`).", "",
                 "Retirer les éléments jugés importants doit faire plus baisser la probabilité de la classe prédite que retirer le même nombre d'éléments au hasard.", "",
                 "| Mesure | Éléments importants | Éléments aléatoires |", "|---|---|---|",
                 f"| Chute de probabilité en retirant {fid['k_edges'].max()} flux voisins | {fid['drop_important'].mean():.4f} | {fid['drop_random'].mean():.4f} |",
                 f"| Chute de probabilité en annulant {fid['k_features'].max()} features | {fid['feature_drop_important'].mean():.4f} | {fid['feature_drop_random'].mean():.4f} |", "",
                 f"Part des flux où l'arête importante fait plus baisser que l'aléatoire : {(fid['drop_important'] > fid['drop_random']).mean():.0%} ; features : {(fid['feature_drop_important'] > fid['feature_drop_random']).mean():.0%}.",
                 "", "Limites : voir l'en-tête de `src/explain/gnn_explainer.py` (E-GraphSAGE seulement, effet sur le modèle et non causalité réseau)."]
        out = config["paths"]["reports"]; out.mkdir(parents=True, exist_ok=True)
        (out / "gnn_explainer_validation.md").write_text("\n".join(lines), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="e_graphsage")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--source", choices=["fake", "synthetic", "real"])
    args = parser.parse_args()
    results = run(load_exp_config(**({"data_source": args.source} if args.source else {})), args.model, args.seed)
    print(f"{len(results)} explications -> explanations.json")


if __name__ == "__main__":
    main()
